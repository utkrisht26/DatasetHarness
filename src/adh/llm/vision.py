"""Turn a staged image or clip into what a vision model can look at.

Everything becomes one or more small JPEGs in ``image_url`` message parts, the form every
LangChain chat model accepts. Downscaling is not only about cost: a 4000 px original can
overflow a local model's context window, and the extra pixels do not change a caption.

Prompts put the visual parts **first** and the task text after them. The captioner and a
judge running on the same model then share the image as a common prompt prefix, so the
second look reuses the first one's work (on a CPU that saves about 30 seconds an image).
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

from adh.media.probe import probe_media

IMAGE_MAX_SIDE = 768
# Frames are smaller because there are several of them.
FRAME_MAX_SIDE = 448
FRAME_COUNT = 4
_JPEG_QUALITY = 88


class UnreadableMediaError(ValueError):
    """The asset cannot be decoded, so no model can caption or check it."""


@dataclass(frozen=True)
class View:
    """An asset as a model sees it."""

    medium: str  # the word for it in prompts: "image", "video" or "animation"
    parts: tuple[dict, ...]  # image_url message parts: one image, or frames in time order


def look_at(path: str | Path) -> View:
    """The asset as message parts: one image, or frames spread over a clip."""
    asset = Path(path)
    try:
        kind = probe_media(asset)
        if kind.media_type == "video":
            return View("video", _parts(_video_frames(asset), FRAME_MAX_SIDE))
        if kind.animated:
            return View("animation", _parts(_gif_frames(asset), FRAME_MAX_SIDE))
        return View("image", _parts([_open_image(asset)], IMAGE_MAX_SIDE))
    except ImportError:  # says nothing about the asset
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow and FFmpeg each have errors of their own
        raise UnreadableMediaError(f"cannot decode {asset.name}: {exc}") from exc


def _parts(images: list, max_side: int) -> tuple[dict, ...]:
    return tuple(_part(image, max_side) for image in images)


def _part(image, max_side: int) -> dict:
    from PIL import ImageOps

    # Phones store rotation in EXIF; without this the model sees a sideways picture.
    picture = _flatten(ImageOps.exif_transpose(image))
    picture.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=_JPEG_QUALITY)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def _flatten(image):
    """RGB copy with transparency on white (a plain convert would turn it black)."""
    from PIL import Image

    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, "white")
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return image.convert("RGB")


def _open_image(path: Path):
    from PIL import Image

    image = Image.open(path)
    image.load()
    return image


def _gif_frames(path: Path) -> list:
    from PIL import Image

    with Image.open(path) as gif:
        total = getattr(gif, "n_frames", 1)
        frames = []
        for index in _spread(total):
            gif.seek(index)
            frames.append(gif.convert("RGBA"))
        return frames


def _video_frames(path: Path) -> list:
    """Frames at evenly spaced times, skipping the very start and end (often black)."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("no video stream")
        stream = container.streams.video[0]
        duration = float(container.duration or 0) / av.time_base
        frames = []
        for index in range(FRAME_COUNT):
            target = duration * (index + 0.5) / FRAME_COUNT
            container.seek(int(target * av.time_base), backward=True)
            frame = _frame_at(container, stream, target)
            if frame is not None:
                frames.append(frame.to_image())
        if not frames:
            raise ValueError("no decodable frame")
        return frames


def _frame_at(container, stream, target: float):
    """The first frame at or after ``target`` seconds, else the last one before it."""
    last = None
    for frame in container.decode(stream):
        last = frame
        if frame.time is None or frame.time >= target:
            break
    return last


def _spread(total: int) -> list[int]:
    count = min(max(total, 1), FRAME_COUNT)
    return sorted({int(total * (i + 0.5) / count) for i in range(count)})
