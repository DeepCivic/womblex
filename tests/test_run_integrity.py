"""`womblex run` carries on past a batch that fails its post-write integrity check."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from tests._synthetic import REGISTER_CSV
from womblex.cli.pipeline import cmd_run
from womblex.store import output
from womblex.store.run_manifest import read_run_record


def _config(tmp_path: Path, input_root: Path) -> Path:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"dataset:\n  name: integ\n"
        f"paths:\n  input_root: {input_root}\n  output_root: {tmp_path / 'out'}\n"
        f"  checkpoint_dir: {tmp_path / 'ckpt'}\n"
        "redaction:\n  enabled: false\n"
    )
    return cfg


def _args(cfg: Path, *, resume: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        config=cfg, resume=resume, no_verify_resume=False, limit=None, skip=0,
        batch_size=1, run_id="r",
    )


@pytest.fixture
def failing_first_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Three one-document batches, the first of which fails verification."""
    input_root = tmp_path / "in"
    input_root.mkdir()
    for i in range(3):
        shutil.copy(REGISTER_CSV, input_root / f"doc-{i:02d}.csv")
    real = output.verify_shard_persistence

    def verify(path: Path, expected: int, prev: int) -> int:
        if path.name == "batch-0001.parquet":
            raise output.ShardVerificationError(f"forced failure: {path}")
        return real(path, expected, prev)

    monkeypatch.setattr(output, "verify_shard_persistence", verify)
    return _config(tmp_path, input_root)


def test_failed_check_runs_later_batches_and_lands(failing_first_batch: Path, tmp_path: Path) -> None:
    assert cmd_run(_args(failing_first_batch)) == 1

    shard_dir = tmp_path / "out" / "r" / "documents"
    for n in (1, 2, 3):
        assert (shard_dir / f"batch-{n:04d}._manifest.parquet").exists()
    record = read_run_record(tmp_path / "out" / "r" / "manifest.parquet")
    assert record is not None
    assert any("shard integrity" in p and "batch 1 " in p for p in record["partial"])

    state = json.loads((tmp_path / "ckpt" / "r" / "integ_checkpoint.json").read_text())
    assert state["last_batch"] == 3
    assert [f["batch"] for f in state["failed_batches"]] == [1]
    assert "doc-00" not in state["processed_ids"]
    assert {"doc-01", "doc-02"} <= set(state["processed_ids"])


def test_resume_re_extracts_a_failed_batch(
    failing_first_batch: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cmd_run(_args(failing_first_batch)) == 1
    monkeypatch.undo()  # the check passes from now on

    assert cmd_run(_args(failing_first_batch, resume=True)) == 0
    shard_dir = tmp_path / "out" / "r" / "documents"
    assert not (shard_dir / "batch-0001._manifest.parquet").exists()
    assert (shard_dir / "batch-0001._manifest.parquet.corrupt").exists()
    assert (shard_dir / "batch-0004._manifest.parquet").exists()
    state = json.loads((tmp_path / "ckpt" / "r" / "integ_checkpoint.json").read_text())
    assert state["failed_batches"] == []
    assert "doc-00" in state["processed_ids"]


def test_a_failed_document_exits_1_and_resume_tries_it_again(tmp_path: Path) -> None:
    input_root = tmp_path / "in"
    input_root.mkdir()
    shutil.copy(REGISTER_CSV, input_root / "same.csv")
    bad = input_root / "same.pdf"  # shares its stem with the good one
    bad.write_bytes(b"not a pdf")
    cfg = _config(tmp_path, input_root)
    manifest = tmp_path / "out" / "r" / "manifest.parquet"

    def rows() -> dict[str, str]:
        table = pq.read_table(str(manifest))
        assert table.num_rows == 2  # one row per document, however often it was tried
        return dict(zip(table.column("filename").to_pylist(), table.column("status").to_pylist()))

    assert cmd_run(_args(cfg)) == 1
    assert rows() == {"same.csv": "completed", "same.pdf": "error"}
    assert cmd_run(_args(cfg, resume=True)) == 1  # tried again, failed again
    assert rows() == {"same.csv": "completed", "same.pdf": "error"}

    # The same bytes now extract: what failed was the run's surroundings, not the file.
    with pytest.MonkeyPatch.context() as mp:
        from womblex.ingest.extract import ExtractionResult
        from womblex.operations import extract

        mp.setattr(extract, "detect_file_type", lambda *_a: None)
        mp.setattr(extract, "extract_text", lambda *_a, **_k: [ExtractionResult(method="t")])
        assert cmd_run(_args(cfg, resume=True)) == 0
    assert rows() == {"same.csv": "completed", "same.pdf": "completed"}
    record = read_run_record(manifest)
    assert record is not None and record["inputs"]["statuses"] == {"completed": 2}
    assert cmd_run(_args(cfg, resume=True)) == 0  # nothing left

    next((tmp_path / "out" / "r" / "documents").glob("*._manifest.parquet")).write_bytes(b"torn")
    assert cmd_run(_args(cfg, resume=True)) == 1  # nothing left, but a batch cannot say what it held


def test_a_partial_document_exits_1_and_is_not_extracted_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from womblex.ingest.extract import ExtractionResult
    from womblex.operations import extract

    input_root = tmp_path / "in"
    input_root.mkdir()
    shutil.copy(REGISTER_CSV, input_root / "a.csv")
    monkeypatch.setattr(extract, "extract_text",
                        lambda *_a, **_k: [ExtractionResult(method="t", page_errors={2: "timed out"})])
    cfg = _config(tmp_path, input_root)

    assert cmd_run(_args(cfg)) == 1
    assert cmd_run(_args(cfg, resume=True)) == 1  # nothing to extract, and the run still lacks the pages
    assert not (tmp_path / "out" / "r" / "documents" / "batch-0002._manifest.parquet").exists()

    monkeypatch.setattr(extract, "extract_text", lambda *_a, **_k: [ExtractionResult(method="t")])
    shutil.copy(REGISTER_CSV, input_root / "b.csv")
    assert cmd_run(_args(cfg, resume=True)) == 1  # the new file is read, the old one is as it was


def test_a_retry_of_an_unreadable_file_leaves_one_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from womblex.operations import extract
    from womblex.store import manifest_rows

    def locked(path, *args, **kwargs):  # what a permission-denied file does on open
        if Path(path).name == "a.csv":
            raise PermissionError(13, "Permission denied", str(path))
        return open(path, *args, **kwargs)

    def unreadable(*_a, **_k):
        raise PermissionError(13, "Permission denied")

    input_root = tmp_path / "in"
    input_root.mkdir()
    shutil.copy(REGISTER_CSV, input_root / "a.csv")
    cfg = _config(tmp_path, input_root)
    manifest = tmp_path / "out" / "r" / "manifest.parquet"

    def rows() -> list[tuple]:
        return [(r["status"], r["extraction_method"] == "unreadable", r["replaces"], r["is_current"])
                for r in pq.read_table(str(manifest)).to_pylist()]

    with monkeypatch.context() as mp:
        mp.setattr(manifest_rows, "open", locked, raising=False)
        mp.setattr(extract, "extract_text", unreadable)
        assert cmd_run(_args(cfg)) == 1
        assert cmd_run(_args(cfg, resume=True)) == 1
        assert rows() == [("error", True, None, True)]  # tried twice, one document
    assert cmd_run(_args(cfg, resume=True)) == 0
    assert rows() == [("completed", False, None, True)]  # and no earlier version for it to replace
    record = read_run_record(manifest)
    assert record is not None and record["inputs"]["statuses"] == {"completed": 1}
