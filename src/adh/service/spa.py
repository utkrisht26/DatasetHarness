"""Static SPA mount for the adh-frontend build (React Router catch-all).

Shared by the gateway app and the legacy standalone crawl app so the fallback
routing logic lives in exactly one place.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


def find_frontend_dist() -> Path | None:
    """Locate a built frontend: ./frontend/dist or the sibling adh-frontend repo."""
    candidates = (Path.cwd() / "frontend/dist", Path.cwd().parent / "adh-frontend/dist")
    return next((dist for dist in candidates if dist.exists()), None)


def mount_spa(app: FastAPI, dist_dir: str | Path | None = None) -> None:
    """Serve the SPA with API-path passthrough. No-op when no build exists."""
    found = dist_dir or find_frontend_dist()
    if found is None:
        return
    dist = Path(found).resolve()

    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{catchall:path}", include_in_schema=False)
    def serve_spa(catchall: str):
        if catchall.startswith(("api", "docs", "openapi.json", "healthz", "usage")):
            raise HTTPException(status_code=404, detail="Not Found")
        # The path comes from the client, and this route needs no key: "..", an absolute
        # path or a link out of the build must not reach another file of this machine.
        file_path = (dist / catchall).resolve()
        inside = file_path.is_relative_to(dist) and file_path.is_file()
        return FileResponse(file_path if inside else dist / "index.html")
