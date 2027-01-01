"""A document `money`, `stats` or `link` could not process is a failure of its batch, on every path."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from tests._shard import build_shard, element
from womblex.cli.money import cmd_money
from womblex.cloud.stage_contracts import STAGE_CONTRACTS
from womblex.cloud.stage_runner import run_stage_remote
from womblex.cloud.unit_receipt import incomplete_units
from womblex.config import ChunkingConfig, EnrichmentConfig, WomblexConfig
from womblex.link import text_candidates
from womblex.link.stage import link_shards
from womblex.process import money_stage, stats_stage
from womblex.process.chunk_stage import chunk_shards
from womblex.store.checkpoint import CheckpointManager
from womblex.store.output import chunks_path_for
from womblex.store.remote import RemoteStore

PREFIX = "runs/r/documents"
STAGES = ["money", "stats", "link"]


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    d = tmp_path / PREFIX
    build_shard(d, [element(0, "paragraph", source_hash=h, text="Dunkeld Council paid $5,000 in 2019-20.")
                    for h in ("good", "bad")])
    return d


@pytest.fixture
def config(tmp_path: Path) -> WomblexConfig:
    register = tmp_path / "register.csv"
    register.write_text("id,name\n1,Dunkeld Council\n")
    return WomblexConfig.model_validate({
        "dataset": {"name": "t"}, "paths": {"input_root": ".", "output_root": ".", "checkpoint_dir": "."},
        "linking": {"candidate_source": "text",
                    "reference": {"path": str(register), "id_col": "id", "name_col": "name"}}})


@pytest.fixture
def broken(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """The source hashes whose processing raises, in each of the three stages."""
    hashes: set[str] = {"bad"}

    def guard(real, where):
        def wrapped(*args, **kw):
            if args[where] in hashes:
                raise RuntimeError("boom")
            return real(*args, **kw)
        return wrapped

    monkeypatch.setattr(money_stage, "_narrative_rows", guard(money_stage._narrative_rows, 0))
    monkeypatch.setattr(stats_stage, "_document_rows", guard(stats_stage._document_rows, 0))
    monkeypatch.setattr(text_candidates.PhraseBook, "find", guard(text_candidates.PhraseBook.find, 2))
    return hashes


def _run(stage: str, docs: Path, config: WomblexConfig, mgr: CheckpointManager):
    body = {"money": lambda: money_stage.money_shards(docs, config.money, checkpoint_mgr=mgr),
            "stats": lambda: stats_stage.stats_shards(docs, config.stats, checkpoint_mgr=mgr),
            "link": lambda: link_shards(docs, config.linking, checkpoint_mgr=mgr)}
    return body[stage]()


@pytest.mark.parametrize("stage", STAGES)
def test_a_resume_runs_the_batch_again_until_every_document_is_done(stage, docs, config, broken, tmp_path):
    mgr = CheckpointManager(tmp_path / "ckpt", stage)

    first = _run(stage, docs, config, mgr)
    assert (first.batches_written, first.docs_failed, first.batches_failed) == (1, 1, 0)
    assert mgr.state.processed_ids == {"good"}

    broken.clear()
    second = _run(stage, docs, config, mgr)
    assert (second.batches_written, second.docs_failed) == (1, 0)
    assert _run(stage, docs, config, mgr).batches_written == 0


@pytest.mark.parametrize("stage", STAGES)
def test_a_store_unit_is_published_incomplete_or_not_at_all(stage, docs, config, broken, tmp_path):
    store, contract = RemoteStore.from_uri(str(tmp_path)), STAGE_CONTRACTS[stage]
    suffix = contract.outputs(config)[0]

    broken.add("good")
    assert run_stage_remote(contract, store, PREFIX, config).failed == 1
    assert not list(docs.glob(f"*{suffix}"))  # an empty sidecar would read as finished

    broken.discard("good")
    assert run_stage_remote(contract, store, PREFIX, config).exit_code == 1
    assert list(docs.glob(f"*{suffix}")) and incomplete_units(store, PREFIX, stage) == {"batch-0001"}

    broken.clear()
    assert run_stage_remote(contract, store, PREFIX, config).processed == 1
    assert not incomplete_units(store, PREFIX, stage)


def test_link_counts_a_document_with_nothing_to_link_as_done(docs, config, broken):
    """One failure beside a document with no text is not "every document failed"."""
    build_shard(docs, [element(0, "paragraph", source_hash="bad", text="Dunkeld Council."),
                       element(0, "image", source_hash="photo", text="")])
    result = link_shards(docs, config.linking)
    assert (result.batches_written, result.docs_failed, result.batches_failed) == (1, 1, 0)


def test_the_command_exits_1_while_a_document_fails(docs, broken):
    args = argparse.Namespace(
        shards=docs, config=None, checkpoint_dir=None, dataset="t", no_resume=False, no_verify_resume=False,
        text_source=None)
    assert cmd_money(args) == 1
    broken.clear()
    assert cmd_money(args) == 0


def test_a_batch_with_an_unreadable_manifest_is_a_failed_one(docs, tmp_path):
    from womblex.analyse.enrich_stage import enrich_shards

    build_shard(docs, [element(0, "paragraph", source_hash="other", text="Other words.")], batch="0002")
    (docs / "batch-0001._manifest.parquet").write_bytes(b"torn")

    chunked = chunk_shards(docs, ChunkingConfig())
    assert (chunked.batches_written, chunked.batches_failed) == (1, 1)
    assert not chunks_path_for(docs / "batch-0001.parquet").exists()

    contract = STAGE_CONTRACTS["chunk"]
    assert run_stage_remote(contract, RemoteStore.from_uri(str(tmp_path)), PREFIX, _plain(), force=True).failed == 1

    for path in docs.glob("batch-0002.*"):
        path.unlink()
    enriched = enrich_shards(docs, EnrichmentConfig(), client=None)  # nothing is sent, so no client is touched
    assert (enriched.batches_written, enriched.batches_failed) == (0, 1)


def _plain() -> WomblexConfig:
    return WomblexConfig.model_validate({
        "dataset": {"name": "t"}, "paths": {"input_root": ".", "output_root": ".", "checkpoint_dir": "."}})
