"""A batch `embed` could not finish keeps what it was answered, and its retry asks only for the rest."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._shard import contact_shard
from womblex.analyse.embed_stage import embed_shards
from womblex.cloud.stage_contracts import STAGE_CONTRACTS, RunContext
from womblex.cloud.stage_runner import run_stage_remote
from womblex.config import EmbeddingConfig, WomblexConfig
from womblex.store.embed_output import embeddings_path_for, read_embeddings
from womblex.store.output import read_manifest, write_chunks
from womblex.store.remote import RemoteStore

PREFIX = "runs/r/documents"
CHUNKS = 300  # three requests of the hosted embedder's 128
KEPT = "partial/embed/batch-0001"


class _Client:
    """Embeds each text to a vector of its own, failing the call numbered *fail_on*."""

    def __init__(self, fail_on: int = 0, base_url: str = "http://a:1/v1/") -> None:
        self.base_url = base_url
        self.sent: list[list[str]] = []
        self._fail_on = fail_on
        self.embeddings = SimpleNamespace(create=self._create)

    def with_options(self, **_kw) -> _Client:
        return self

    def _create(self, *, texts, **_kw):
        self.sent.append(list(texts))
        if len(self.sent) == self._fail_on:
            raise ConnectionError("API down")
        return SimpleNamespace(embeddings=[
            SimpleNamespace(index=i, embedding=[int(t.split()[1]) / 3, 0.1]) for i, t in enumerate(texts)])


def _write_chunks(docs: Path, text: str = "chunk {}") -> None:
    base = docs / "batch-0001.parquet"
    source = read_manifest(base).column("source_hash").to_pylist()[0]
    write_chunks([
        {"source_hash": source, "chunk_index": i, "text": text.format(i), "start_char": 0, "end_char": 1,
         "content_type": "narrative", "has_redaction": False, "page_start": 1, "page_end": 1}
        for i in range(CHUNKS)], base)


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    d = tmp_path / PREFIX
    contact_shard(d)
    _write_chunks(d)
    return d


def _vectors(docs: Path) -> list[list[float]]:
    return read_embeddings(docs).column("vector").to_pylist()


def test_a_retry_sends_only_the_requests_that_were_not_answered(docs: Path, tmp_path: Path):
    first, second = _Client(fail_on=3), _Client()

    assert embed_shards(docs, EmbeddingConfig(), client=first).batches_failed == 1
    assert not embeddings_path_for(docs / "batch-0001.parquet").exists()
    assert len(list((docs.parent / KEPT).glob("*.npy"))) == 2

    assert embed_shards(docs, EmbeddingConfig(), client=second).chunks_embedded == CHUNKS
    assert second.sent == [first.sent[2]]
    assert not list((docs.parent / KEPT).glob("*"))

    resumed = _vectors(docs)
    embed_shards(docs, EmbeddingConfig(), client=_Client())
    assert resumed == _vectors(docs)  # the same values as a run that never failed


def test_changed_chunks_settings_or_server_are_asked_for_again(docs: Path):
    embed_shards(docs, EmbeddingConfig(), client=_Client(fail_on=3))
    other = _Client()
    embed_shards(docs, EmbeddingConfig(task="retrieval/query"), client=other)
    assert len(other.sent) == 3

    embed_shards(docs, EmbeddingConfig(), client=_Client(fail_on=3))
    moved = _Client(base_url="http://a:2/v1/")  # the same host and model name, another server
    embed_shards(docs, EmbeddingConfig(), client=moved)
    assert len(moved.sent) == 3

    embed_shards(docs, EmbeddingConfig(), client=_Client(fail_on=3))
    _write_chunks(docs, "reworded {}")
    changed = _Client()
    embed_shards(docs, EmbeddingConfig(), client=changed)
    assert len(changed.sent) == 3


def test_an_unreadable_kept_answer_costs_a_request_not_the_batch(docs: Path):
    embed_shards(docs, EmbeddingConfig(), client=_Client(fail_on=3))
    next((docs.parent / KEPT).glob("*.npy")).write_bytes(b"torn")
    client = _Client()
    assert embed_shards(docs, EmbeddingConfig(), client=client).batches_failed == 0
    assert len(client.sent) == 2


def test_a_store_run_keeps_them_in_the_store_until_the_unit_is_published(docs: Path, tmp_path: Path, monkeypatch):
    store, contract = RemoteStore.from_uri(str(tmp_path)), STAGE_CONTRACTS["embed"]
    config = WomblexConfig.model_validate({
        "dataset": {"name": "t"}, "paths": {"input_root": ".", "output_root": ".", "checkpoint_dir": "."}})

    def run(client: _Client):
        return run_stage_remote(contract, store, PREFIX, config, ctx=RunContext(client=client))

    assert run(_Client(fail_on=3)).failed == 1

    from womblex.cloud import stage_runner
    publish = stage_runner._publish
    monkeypatch.setattr(stage_runner, "_publish", lambda *_a: (_ for _ in ()).throw(OSError("store down")))
    unpublished = _Client()
    assert run(unpublished).failed == 1 and len(unpublished.sent) == 1
    assert len(store.list_files(f"runs/r/{KEPT}", "*.npy")) == 3  # paid for, and not yet published

    monkeypatch.setattr(stage_runner, "_publish", publish)
    last = _Client()
    assert run(last).processed == 1 and last.sent == []
    assert len(_vectors(docs)) == CHUNKS
    assert store.list_files(f"runs/r/{KEPT}", "*.npy") == []


def test_a_batch_with_no_chunks_is_passed_over(docs: Path):
    (docs / "batch-0002._manifest.parquet").write_bytes((docs / "batch-0001._manifest.parquet").read_bytes())
    assert embed_shards(docs, EmbeddingConfig(), client=_Client()).batches_written == 1
    (docs / "batch-0001.chunks.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="run the chunk stage first"):
        embed_shards(docs, EmbeddingConfig(), client=_Client())
