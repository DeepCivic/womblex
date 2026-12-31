"""Which batches a downstream stage has finished, in its own checkpoint.

A stage writes one sidecar per batch, so its resume decision is per batch. A batch is finished when
its sidecars exist and the checkpoint holds its stem with the digest of the documents it had then. A
``doc_id`` cannot answer that: it is the file stem, which ``report.pdf`` and ``report.docx`` share, so
finishing one would read as finishing the other's batch.

A checkpoint written before batches were recorded is still honoured by ``doc_id``, so resuming an
older run does not repeat (or pay again for) what it finished. Once a batch has an entry of its own, the
entry alone decides.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Collection
from pathlib import Path

from womblex.store.checkpoint import CheckpointManager
from womblex.store.output import read_manifest

logger = logging.getLogger(__name__)


def batch_docs(base_path: Path) -> list[tuple[str, str]]:
    """Each ``(source_hash, doc_id)`` of the batch's manifest; empty when it cannot be read."""
    try:
        table = read_manifest(base_path)
    except Exception as e:  # an unreadable manifest is a batch that is not finished
        logger.warning("%s: manifest not readable, the batch is not checkpointed: %s", base_path.stem, e)
        return []
    return list(zip(table.column("source_hash").to_pylist(), table.column("doc_id").to_pylist()))


def manifest_readable(base_path: Path) -> bool:
    """Whether the batch says which documents it holds; a stage fails one that does not, warned about here."""
    try:
        read_manifest(base_path)
    except Exception as e:
        logger.warning("%s: manifest not readable: %s", base_path.stem, e)
        return False
    return True


def _digest(docs: list[tuple[str, str]]) -> str:
    return hashlib.sha256("\n".join(sorted(h or "" for h, _ in docs)).encode()).hexdigest()


def batch_done(base_path: Path, mgr: CheckpointManager | None, *sidecars: Path) -> bool:
    """True when *mgr* records the batch as finished over the documents it holds now and every one of
    *sidecars* exists."""
    if mgr is None or not all(p.exists() for p in sidecars):
        return False
    docs = batch_docs(base_path)
    if not docs:
        return False
    recorded = mgr.state.finished_batches.get(base_path.stem)
    if recorded is not None:
        return recorded == _digest(docs)
    return all(doc_id in mgr.state.legacy_ids for _, doc_id in docs)


def record_batch(
    base_path: Path, mgr: CheckpointManager | None, *,
    succeeded: int | None = None, failed: int | None = None, errored: Collection[str] = (),
) -> None:
    """Checkpoint the batch (no-op without *mgr*, or without a readable manifest).

    The documents whose ``source_hash`` is in *errored* are left out of the processed ids, and the
    batch is then not finished, so a resume runs it again. *succeeded* defaults to the documents not
    in it, *failed* to those that are.
    """
    if mgr is None or not (docs := batch_docs(base_path)):
        return
    # No digest, not no entry: an older checkpoint's ids would otherwise still answer for the batch.
    mgr.state.finished_batches[base_path.stem] = "" if errored else _digest(docs)
    done = [doc_id for h, doc_id in docs if h not in errored]
    mgr.update(
        doc_ids=done, succeeded=len(done) if succeeded is None else succeeded,
        failed=len(docs) - len(done) if failed is None else failed,
        batch_num=int(base_path.stem.replace("batch-", "") or 0),
    )


__all__ = ["batch_docs", "batch_done", "manifest_readable", "record_batch"]
