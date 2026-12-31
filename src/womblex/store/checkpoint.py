"""Checkpoint management for resumable batch runs.

Saves progress after each batch so long jobs can resume after interruption.
Checkpoints are JSON files containing processed document IDs and batch metadata.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)


CHECKPOINT_GLOB = "*_checkpoint.json"

#: Shortest ``started_at`` → ``updated_at`` span that can carry a rate.
#: Below this the two timestamps are effectively the same write — a run whose
#: first batch has just landed — and dividing by it manufactures a throughput
#: figure out of clock jitter rather than measuring one.
_MIN_RATE_SPAN_SECONDS = 1.0


def relpath_key(path: Path, root: Path | None) -> str:
    """*path* under *root* as a posix string, or its name when it is not under it."""
    if root is not None:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            pass
    return path.name


@dataclass
class CheckpointState:
    """State of a pipeline run for resumability."""

    processed_ids: set[str] = field(default_factory=set)
    #: Source paths relative to the ingest root, extension included. A
    #: ``doc_id`` is the file stem, so ``report.pdf`` and ``report.docx`` share
    #: one; resume tells them apart by this set. Empty in an older checkpoint.
    processed_paths: set[str] = field(default_factory=set)
    total_processed: int = 0
    total_succeeded: int = 0
    total_failed: int = 0
    last_batch: int = 0
    started_at: str = ""
    updated_at: str = ""
    #: Batches whose shards failed the post-write integrity check: batch number,
    #: shard path, error, and the doc ids and paths left out of the processed
    #: sets so `--resume` re-extracts them. Empty in an older checkpoint.
    failed_batches: list[dict] = field(default_factory=list)
    #: A downstream stage's finished batches: stem -> digest of the documents it held, or an
    #: empty string where some failed (`store/stage_checkpoint.py`). Empty for extraction,
    #: which resumes by path.
    finished_batches: dict[str, str] = field(default_factory=dict)
    #: The ids a checkpoint older than ``finished_batches`` held, still honoured by its stage.
    legacy_ids: set[str] = field(default_factory=set)

    def to_dict(self) -> dict:
        return {
            "processed_ids": list(self.processed_ids),
            "processed_paths": sorted(self.processed_paths),
            "total_processed": self.total_processed,
            "total_succeeded": self.total_succeeded,
            "total_failed": self.total_failed,
            "last_batch": self.last_batch,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "failed_batches": self.failed_batches,
            "finished_batches": self.finished_batches,
            "legacy_ids": sorted(self.legacy_ids),
        }

    @classmethod
    def from_dict(cls, data: dict) -> CheckpointState:
        return cls(
            processed_ids=set(data.get("processed_ids", [])),
            processed_paths=set(data.get("processed_paths", [])),
            total_processed=data.get("total_processed", 0),
            total_succeeded=data.get("total_succeeded", 0),
            total_failed=data.get("total_failed", 0),
            last_batch=data.get("last_batch", 0),
            # `or ""` rather than a default: a key present with a null value
            # returns None from .get, which would put None in a str field and
            # crash anything that parses it.
            started_at=data.get("started_at") or "",
            updated_at=data.get("updated_at") or "",
            failed_batches=list(data.get("failed_batches") or []),
            finished_batches=dict(data.get("finished_batches") or {}),
            legacy_ids=set(data.get("legacy_ids") or []) if "finished_batches" in data
            else set(data.get("processed_ids", [])),
        )


@dataclass(frozen=True)
class CheckpointProgress:
    """One checkpoint file read for display, rather than for resuming.

    ``documents_per_minute`` is the run's average over its own lifetime
    (``started_at`` → ``updated_at``), not an instantaneous rate: a
    checkpoint is written once per batch, so anything finer would be
    fiction. ``None`` when the timestamps are unusable or too close together
    to divide by — see :data:`_MIN_RATE_SPAN_SECONDS`.
    """

    name: str
    processed: int
    succeeded: int
    failed: int
    last_batch: int
    started_at: str
    updated_at: str
    documents_per_minute: float | None


def read_checkpoints(checkpoint_dir: Path) -> list[CheckpointProgress]:
    """Every ``*_checkpoint.json`` in *checkpoint_dir*, as progress summaries.

    Read-only and tolerant: an unreadable checkpoint is warned about and
    skipped rather than failing the caller, since progress is an annotation
    and one bad file should not blank the others. Returns ``[]`` for a
    directory that does not exist — a stage that has never run.
    """
    if not checkpoint_dir.is_dir():
        return []
    progress: list[CheckpointProgress] = []
    for path in sorted(checkpoint_dir.glob(CHECKPOINT_GLOB)):
        # Parsing *and* projection sit inside the guard: a checkpoint whose
        # JSON is well-formed can still be unusable (a null timestamp, a
        # top-level list), and skipping only parse failures would let those
        # escape as a 500 from a reader documented to skip and warn.
        try:
            with open(path) as f:
                state = CheckpointState.from_dict(json.load(f))
            entry = CheckpointProgress(
                name=path.stem.removesuffix("_checkpoint"),
                processed=state.total_processed,
                succeeded=state.total_succeeded,
                failed=state.total_failed,
                last_batch=state.last_batch,
                started_at=state.started_at,
                updated_at=state.updated_at,
                documents_per_minute=_rate(state),
            )
        except (OSError, json.JSONDecodeError, AttributeError, TypeError, ValueError) as e:
            logger.warning("Skipping unreadable checkpoint %s: %s", path.name, e)
            continue
        progress.append(entry)
    return progress


def _rate(state: CheckpointState) -> float | None:
    try:
        started = datetime.fromisoformat(state.started_at)
        updated = datetime.fromisoformat(state.updated_at)
    except (TypeError, ValueError):
        return None
    seconds = (updated - started).total_seconds()
    if seconds < _MIN_RATE_SPAN_SECONDS:
        return None
    return state.total_processed / (seconds / 60.0)


class CheckpointManager:
    """Manages checkpoint state for a pipeline run."""

    def __init__(self, checkpoint_dir: Path, dataset_name: str):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_file = checkpoint_dir / f"{dataset_name}_checkpoint.json"
        self.state = CheckpointState()

    def load(self) -> CheckpointState:
        """Load existing checkpoint if available."""
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file) as f:
                    data = json.load(f)
                self.state = CheckpointState.from_dict(data)
                logger.info(
                    "Loaded checkpoint: %d documents already processed (batch %d)",
                    self.state.total_processed,
                    self.state.last_batch,
                )
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("Failed to load checkpoint, starting fresh: %s", e)
                self.state = CheckpointState()
        else:
            self.state = CheckpointState()
            self.state.started_at = datetime.now(UTC).isoformat()
        return self.state

    def save(self) -> None:
        """Save current checkpoint state, replacing the file whole: an interrupted save leaves the last one."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state.updated_at = datetime.now(UTC).isoformat()
        partial = self.checkpoint_file.with_name(self.checkpoint_file.name + ".partial")
        with open(partial, "w") as f:
            json.dump(self.state.to_dict(), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(partial, self.checkpoint_file)
        logger.debug("Saved checkpoint: %d processed", self.state.total_processed)

    def update(
        self,
        doc_ids: list[str],
        succeeded: int,
        failed: int,
        batch_num: int,
        paths: list[str] | None = None,
        *,
        integrity_error: str | None = None,
        shard: str | None = None,
    ) -> None:
        """Update checkpoint after a batch completes.

        With *integrity_error* the batch is recorded in ``failed_batches`` and
        its documents are not marked processed, so `--resume` re-extracts them.
        """
        if integrity_error is not None:
            self.state.failed_batches.append({
                "batch": batch_num, "shard": shard, "error": integrity_error,
                "doc_ids": list(doc_ids), "paths": list(paths or []),
            })
        else:
            self.state.processed_ids.update(doc_ids)
            self.state.processed_paths.update(paths or [])
            self.state.total_processed += len(doc_ids)
        self.state.total_succeeded += succeeded
        self.state.total_failed += failed
        self.state.last_batch = batch_num
        self.save()

    def drop(self, doc_ids: list[str] | set[str], *, batches: Collection[str] = ()) -> None:
        """Remove ``doc_ids`` from the processed set, and *batches* from the finished ones, and save.

        ``last_batch`` is intentionally left alone — batch numbers are
        identifiers, not array slots. Re-extracted docs land in new
        batches past the high-water mark.

        ``total_succeeded`` is decremented optimistically; we can't tell
        from the checkpoint whether a dropped doc originally succeeded
        or failed (the manifest knows but it's the thing we're dropping
        because of). Counters are observability, not load-bearing.
        """
        unfinished = [self.state.finished_batches.pop(stem, None) for stem in batches]
        to_drop = set(doc_ids) & (self.state.processed_ids | self.state.legacy_ids)
        if not to_drop and not any(unfinished):
            return
        self.state.processed_ids.difference_update(to_drop)
        self.state.legacy_ids.difference_update(to_drop)
        # A path shares its doc_id's stem; dropping by stem re-extracts a
        # same-stem sibling too, which is safer than leaving one unextracted.
        self.state.processed_paths = {
            p for p in self.state.processed_paths if Path(p).stem not in to_drop
        }
        self.state.total_processed = max(0, self.state.total_processed - len(to_drop))
        self.state.total_succeeded = max(0, self.state.total_succeeded - len(to_drop))
        self.save()
        logger.info("Checkpoint: dropped %d doc_id(s) for re-extraction", len(to_drop))

    def filter_unprocessed(self, paths: list[Path], root: Path | None = None) -> list[Path]:
        """Filter out already-processed documents.

        A document is matched by its path under *root* (extension included)
        when the checkpoint recorded paths for its stem; a checkpoint written
        before paths were recorded falls back to the stem alone.
        """
        recorded_stems = {Path(p).stem for p in self.state.processed_paths}

        def processed(path: Path) -> bool:
            if path.stem in recorded_stems:
                return relpath_key(path, root) in self.state.processed_paths
            return path.stem in self.state.processed_ids

        return [p for p in paths if not processed(p)]

    def clear(self) -> None:
        """Clear checkpoint state (for fresh runs)."""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
        self.state = CheckpointState()
        self.state.started_at = datetime.now(UTC).isoformat()
        logger.info("Cleared checkpoint")
