"""Delivery — JSONL/Parquet shards + manifest + auto docs (Engine B 4.1), offline."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from adh.contract import Record, SourceChannel, VerifiabilityTier
from adh.delivery import dataset_card_md, datasheet_md, emit_docs, write_dataset


def _spec(output_format="jsonl"):
    from adh.contract import JobSpec

    return JobSpec(
        name="rust-qa",
        description="Q/A on rust async macros.",
        motivation="SFT data.",
        intended_uses=["supervised-fine-tuning"],
        verifiability_tier=2,
        task_categories=["question-answering"],
        languages=["en"],
        target_size={"records": 10},
        record_schema_ref="schemas/qa_record.schema.json",
        allowed_licenses=["MIT"],
        generator_models=["anthropic:claude-haiku-4-5"],
        judge_config={"models": ["anthropic:x", "openai:y"], "min_score": 3.5},
        decontaminate_against=["./eval/heldout_rust_qa.jsonl"],
        output_license="MIT",
        output_format=output_format,
        splits={"train": 0.8, "validation": 0.1, "test": 0.1},
    )


def _record(i: int, split: str) -> Record:
    return Record(
        record_id=f"rec-{i}",
        job_id="rust-qa",
        split=split,
        input=f"Question {i}?",
        output=f"Answer {i}.",
        source_channel=SourceChannel.WEB,
        source_url="https://docs.rs/tokio",
        model_id="anthropic:claude-haiku-4-5",
        prompt_hash="sha256:abc",
        generated_at=datetime.now(timezone.utc),
        pipeline_step="text-generation",
        verifiability_tier=VerifiabilityTier.SOFT,
        judge_scores={"overall": 4.0},
        judge_models=["m1", "m2"],
        dedup_cluster_id="clu-1",
    )


def _records():
    return [_record(0, "train"), _record(1, "train"), _record(2, "validation"), _record(3, "test")]


def test_write_jsonl_shards_and_manifest(tmp_path):
    result = write_dataset(_records(), spec=_spec("jsonl"), out_dir=tmp_path)
    assert result.counts_by_split == {"train": 2, "validation": 1, "test": 1}
    assert (tmp_path / "train.jsonl").exists()
    lines = (tmp_path / "train.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["job_id"] == "rust-qa"
    manifest = [json.loads(x) for x in result.manifest_path.read_text().splitlines()]
    assert manifest[0]["kind"] == "dataset" and manifest[0]["total_records"] == 4
    shard_rows = [m for m in manifest if m["kind"] == "shard"]
    assert all("sha256" in s and s["n_records"] >= 1 for s in shard_rows)


@pytest.mark.parametrize("fmt", ["jsonl", "parquet"])
def test_rewrite_removes_shards_the_new_build_no_longer_has(tmp_path, fmt):
    # Live rebuild of rust-async-live-small: build 2 split train/validation, build 3
    # split train/test — the stale validation shard stayed on disk, so loading the
    # folder (HF auto-detects splits) returned a record not in the dataset.
    if fmt == "parquet":
        pytest.importorskip("pyarrow")
    ext = "parquet" if fmt == "parquet" else "jsonl"
    write_dataset(
        [_record(0, "train"), _record(1, "validation")], spec=_spec(fmt), out_dir=tmp_path
    )
    assert (tmp_path / f"validation.{ext}").exists()

    write_dataset([_record(2, "train"), _record(3, "test")], spec=_spec(fmt), out_dir=tmp_path)

    assert not (tmp_path / f"validation.{ext}").exists()
    shards = {p.name for p in tmp_path.glob(f"*.{ext}")} - {"manifest.jsonl"}
    assert shards == {f"train.{ext}", f"test.{ext}"}


def test_a_line_separator_inside_a_text_is_not_a_new_record(tmp_path):
    """U+2028 is common in text from the web; reading the dataset back ended in a crash."""
    from adh.delivery.evals import evaluate_dataset

    record = _record(0, "train").model_copy(update={"output": "first\u2028second\x85third"})
    write_dataset([record], spec=_spec(), out_dir=tmp_path)

    assert evaluate_dataset(tmp_path).total_records == 1


def test_rewrite_never_deletes_outside_the_dataset_dir(tmp_path):
    out = tmp_path / "dataset"
    outside = tmp_path / "keep.jsonl"
    outside.write_text("precious\n")
    out.mkdir()
    (out / "manifest.jsonl").write_text(
        json.dumps({"kind": "shard", "split": "x", "path": "../keep.jsonl"}) + "\n"
    )

    write_dataset([_record(0, "train")], spec=_spec("jsonl"), out_dir=out)

    assert outside.read_text() == "precious\n"


def test_write_parquet_roundtrips(tmp_path):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    result = write_dataset(_records(), spec=_spec("parquet"), out_dir=tmp_path)
    assert result.format == "parquet"
    table = pq.read_table(tmp_path / "train.parquet")
    assert table.num_rows == 2
    # non-scalar fields are JSON-encoded strings
    scores = json.loads(table.column("judge_scores")[0].as_py())
    assert scores == {"overall": 4.0}


def test_evals_read_parquet_decodes_nested_fields(tmp_path):
    """The §4.2 gate validates semantic rows: the writer's JSON encoding of
    nested fields is inverted on read, so a parquet dataset can pass its own
    schema (derived_from must be an array, not the string '[]')."""
    pytest.importorskip("pyarrow")
    from adh.delivery.evals import _read_parquet_rows

    write_dataset(_records(), spec=_spec("parquet"), out_dir=tmp_path)

    rows = _read_parquet_rows(tmp_path / "train.parquet")

    assert len(rows) == 2
    row = rows[0]
    assert isinstance(row["derived_from"], list)  # not "'[]'"
    assert row["judge_scores"] == {"overall": 4.0}  # decoded dict, not str
    assert row["judge_models"] == ["m1", "m2"]
    # free text is never JSON-decoded even when it looks like JSON
    texty = _record(9, "train")
    texty.input = '["not", "decoded"]'
    write_dataset([texty], spec=_spec("parquet"), out_dir=tmp_path / "again")
    reread = _read_parquet_rows(tmp_path / "again" / "train.parquet")
    assert reread[0]["input"] == '["not", "decoded"]'


def test_emit_docs_writes_datasheet_croissant_card(tmp_path):
    stats = {
        "total_records": 4,
        "counts_by_split": {"train": 2, "validation": 1, "test": 1},
        "generated": 6,
        "accepted": 4,
        "accept_rate": 4 / 6,
    }
    written = emit_docs(_spec(), stats=stats, files=["train.jsonl"], out_dir=tmp_path)
    names = {p.name for p in written}
    assert names == {"datasheet.md", "croissant.json", "README.md"}
    assert "Datasheet — rust-qa" in (tmp_path / "datasheet.md").read_text()
    croissant = json.loads((tmp_path / "croissant.json").read_text())
    assert croissant["@type"] == "Dataset" and croissant["license"] == "MIT"
    assert "task_categories:" in (tmp_path / "README.md").read_text()


def test_datasheet_reports_drop_breakdown():
    stats = {
        "total_records": 2,
        "generated": 5,
        "accepted": 2,
        "accept_rate": 0.4,
        "dropped_quality": 1,
        "dropped_jury": 2,
    }
    md = datasheet_md(_spec(), stats)
    assert "accept rate 40.0%" in md
    assert "quality: 1" in md and "jury: 2" in md


def test_card_puts_a_large_dataset_in_the_right_size_bucket():
    card = dataset_card_md(_spec(), {"total_records": 2_000_000})

    assert "1M<n<10M" in card
