"""The vectors of a batch `embed` has not finished, kept so a retry does not buy them again.

A batch's `*.embeddings.parquet` is written only when every request for it succeeded. Until then each
answered request is kept as one file, `<run>/partial/embed/<batch>/<key>.npy`, where the key is a digest
of the embedding settings, the server's address and the request's own texts: a retry sends only the
requests with no file, and a changed chunk, setting or server never picks up a stale vector. It sits outside
`documents/`, in the object store on a store run, since a fleet retry starts in an empty directory. The
batch's files are removed once its sidecar is written (on a store run, published).

Keeping them is a saving, never a condition: a file that cannot be written or read costs a request,
not the batch.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from pathlib import Path

import numpy as np

from womblex.store.remote import RemoteStore

logger = logging.getLogger(__name__)

PARTIAL_DIRNAME = "partial"


def request_key(settings: str, texts: list[str]) -> str:
    """The digest of one request: *settings* (the embedding config and server address) and its *texts*."""
    return hashlib.sha256(json.dumps([settings, texts]).encode()).hexdigest()


class EmbedPartials:
    """The answered requests of a run's unfinished batches, under `<run>/partial/embed/`."""

    def __init__(self, store: RemoteStore, shard_prefix: str) -> None:
        self._store = store
        self._root = f"{shard_prefix.strip('/').rpartition('/')[0]}/{PARTIAL_DIRNAME}/embed".strip("/")

    @classmethod
    def local(cls, shard_dir: Path) -> EmbedPartials:
        resolved = shard_dir.resolve()
        return cls(RemoteStore.from_uri(str(resolved.parent)), resolved.name)

    def load(self, batch: str) -> dict[str, np.ndarray]:
        """*batch*'s kept answers by request key; an unreadable one is left out and asked for again."""
        found: dict[str, np.ndarray] = {}
        try:
            for key in self._store.list_files(f"{self._root}/{batch}", "*.npy"):
                try:
                    with self._store.open(key) as handle:
                        found[key.rsplit("/", 1)[-1].removesuffix(".npy")] = np.load(
                            io.BytesIO(handle.read()), allow_pickle=False)
                except Exception as e:
                    logger.warning("embed: kept vectors %s not readable, asking again: %s", key, e)
        except Exception as e:
            logger.warning("embed: kept vectors of %s not listed, asking again: %s", batch, e)
        return found

    def save(self, batch: str, key: str, vectors: list[list[float]]) -> None:
        """Keep one answered request, as the float32 values the sidecar holds."""
        try:
            buffer = io.BytesIO()
            np.save(buffer, np.asarray(vectors, dtype=np.float32), allow_pickle=False)
            buffer.seek(0)
            self._store.write_stream(buffer, f"{self._root}/{batch}/{key}.npy")
        except Exception as e:
            logger.warning("embed: vectors of %s not kept, a retry would ask for them again: %s", batch, e)

    def clear(self, batch: str) -> None:
        """Remove *batch*'s kept answers: its sidecar holds them now."""
        try:
            for key in self._store.list_files(f"{self._root}/{batch}", "*.npy"):
                self._store.delete(key)
        except Exception as e:
            logger.warning("embed: kept vectors of %s not removed: %s", batch, e)


__all__ = ["PARTIAL_DIRNAME", "EmbedPartials", "request_key"]
