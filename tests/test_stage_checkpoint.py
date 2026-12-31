"""Which batches a stage resume skips: by the batch and the documents it held, not by a shared file stem."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from womblex.store.checkpoint import CheckpointManager
from womblex.store.output import MANIFEST_SCHEMA
from womblex.store.stage_checkpoint import batch_done, record_batch


def _batch(d: Path, num: int, docs: dict[str, str]) -> Path:
    """A batch manifest of ``source_hash -> doc_id`` and a sidecar beside it."""
    d.mkdir(parents=True, exist_ok=True)
    rows = [{**{f.name: None for f in MANIFEST_SCHEMA}, "source_hash": h, "doc_id": i} for h, i in docs.items()]
    pq.write_table(pa.Table.from_pylist(rows, schema=MANIFEST_SCHEMA), str(d / f"batch-{num:04d}._manifest.parquet"))
    (d / f"batch-{num:04d}.out.parquet").touch()
    return d / f"batch-{num:04d}.parquet"


def _out(base: Path) -> Path:
    return base.with_name(f"{base.stem}.out.parquet")


def _mgr(tmp_path: Path) -> CheckpointManager:
    mgr = CheckpointManager(tmp_path / "ck", "d")
    mgr.load()
    return mgr


def test_a_batch_is_not_done_because_another_holds_a_file_of_the_same_stem(tmp_path):
    pdf, docx = _batch(tmp_path, 1, {"h1": "report"}), _batch(tmp_path, 2, {"h2": "report"})
    mgr = _mgr(tmp_path)
    record_batch(pdf, mgr)

    resumed = _mgr(tmp_path)
    assert batch_done(pdf, resumed, _out(pdf))
    assert not batch_done(docx, resumed, _out(docx))


def test_a_batch_whose_documents_changed_or_whose_sidecar_is_gone_is_not_done(tmp_path):
    base = _batch(tmp_path, 1, {"h1": "a"})
    mgr = _mgr(tmp_path)
    record_batch(base, mgr)
    _batch(tmp_path, 1, {"h1-new": "a"})
    assert not batch_done(base, mgr, _out(base))

    record_batch(base, mgr)
    _out(base).unlink()
    assert not batch_done(base, mgr, _out(base))


def test_an_errored_document_leaves_its_batch_unfinished(tmp_path):
    base = _batch(tmp_path, 1, {"h1": "a", "h2": "b"})
    mgr = _mgr(tmp_path)
    record_batch(base, mgr, succeeded=1, failed=1, errored={"h2"})
    assert mgr.state.processed_ids == {"a"} and not batch_done(base, mgr, _out(base))


def test_a_checkpoint_older_than_batches_is_still_honoured(tmp_path):
    done, new = _batch(tmp_path, 1, {"h1": "a"}), _batch(tmp_path, 2, {"h2": "b"})
    mgr = _mgr(tmp_path)
    record_batch(done, mgr)
    old = {k: v for k, v in mgr.state.to_dict().items() if k not in ("finished_batches", "legacy_ids")}
    mgr.checkpoint_file.write_text(json.dumps(old))

    resumed = _mgr(tmp_path)
    assert batch_done(done, resumed, _out(done)) and not batch_done(new, resumed, _out(new))
    record_batch(new, resumed)
    assert batch_done(done, _mgr(tmp_path), _out(done))  # and after the next save

    resumed.drop(["a"], batches=["batch-0002"])
    assert not batch_done(done, resumed, _out(done)) and not batch_done(new, resumed, _out(new))


def test_an_older_checkpoint_does_not_answer_for_a_batch_run_since(tmp_path):
    """A batch run again under an older checkpoint, with a failure or over new documents, is judged by that run."""
    base = _batch(tmp_path, 1, {"h1": "a", "h2": "b"})
    mgr = _mgr(tmp_path)
    mgr.state.legacy_ids = {"a", "b"}
    record_batch(base, mgr, succeeded=1, failed=1, errored={"h2"})
    assert not batch_done(base, _mgr(tmp_path), _out(base))

    record_batch(base, mgr)
    assert batch_done(base, _mgr(tmp_path), _out(base))
    _batch(tmp_path, 1, {"h1-new": "a", "h2": "b"})
    assert not batch_done(base, _mgr(tmp_path), _out(base))
