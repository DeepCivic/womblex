"""A stage that could not process its documents is a failed one, on every path (offline, fake clients).

The remote runner stages in only the inputs a contract declares, so these run the real `enrich`,
`embed` and `chunk` bodies through it rather than checking the contract table.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._shard import cell, contact_shard, element
from tests.test_enrich_packing import _FakeClient
from womblex.cloud.stage_contracts import STAGE_CONTRACTS, RunContext, StageDocumentsFailed
from womblex.cloud.stage_runner import run_stage_local, run_stage_remote
from womblex.cloud.unit_receipt import already_published, incomplete_units
from womblex.config import ChunkingConfig, WomblexConfig
from womblex.process.chunk_stage import chunk_shards
from womblex.store.enrichment_output import read_enrichment_entities
from womblex.store.output import read_chunks
from womblex.store.remote import RemoteStore

PREFIX = "runs/r/documents"


def _config(**kw) -> WomblexConfig:
    return WomblexConfig.model_validate({
        "dataset": {"name": "t"}, "paths": {"input_root": ".", "output_root": ".", "checkpoint_dir": "."}, **kw})


class _Down:
    """Every call to the API fails."""

    def __init__(self) -> None:
        self.embeddings = self.enrichments = SimpleNamespace(create=self._fail)

    def with_options(self, **_kw) -> _Down:
        return self

    def _fail(self, **_kw):
        raise ConnectionError("API down")


class _TablesFail(_FakeClient):
    """The narrative's request succeeds and the table's fails."""

    def __init__(self) -> None:
        super().__init__()
        inner = self.enrichments.create

        def create(**kw):
            if any(t.startswith("|") for t in kw["texts"]):
                raise ConnectionError("rate limited")
            return inner(**kw)

        self.enrichments = SimpleNamespace(create=create)


@pytest.fixture
def run(tmp_path: Path) -> tuple[RemoteStore, Path]:
    docs = tmp_path / PREFIX
    contact_shard(docs)
    chunk_shards(docs, ChunkingConfig())
    return RemoteStore.from_uri(str(tmp_path)), docs


def test_enrich_runs_on_a_store_with_tables_on(run):
    store, docs = run
    cfg = _config()
    assert cfg.enrichment.include_tables

    summary = run_stage_remote(STAGE_CONTRACTS["enrich"], store, PREFIX, cfg, ctx=RunContext(client=_FakeClient()))

    assert (summary.processed, summary.failed) == (1, 0)
    assert "table_markdown" in read_enrichment_entities(docs / "batch-0001.parquet").column("text_layer").to_pylist()


@pytest.mark.parametrize("stage", ["enrich", "embed"])
def test_an_outage_fails_the_stage_and_publishes_nothing(run, stage):
    store, docs = run
    contract, cfg = STAGE_CONTRACTS[stage], _config()

    for _ in range(2):  # the second run is not skipped on the first's output
        summary = run_stage_remote(contract, store, PREFIX, cfg, ctx=RunContext(client=_Down()))
        assert (summary.failed, summary.skipped, summary.exit_code) == (1, 0, 1)

    assert not [p.name for suffix in contract.outputs(cfg) for p in docs.glob(f"*{suffix}")]
    assert not already_published(contract, cfg, store, PREFIX, ["batch-0001"], by="other")

    local = run_stage_local(contract, docs, cfg, ctx=RunContext(client=_Down()))
    assert local.exit_code == 1 and local.error


def test_a_partly_failed_unit_is_published_failed_and_run_again(run):
    store, docs = run
    contract, cfg = STAGE_CONTRACTS["enrich"], _config(enrichment={"max_texts_per_request": 1})

    first = run_stage_remote(contract, store, PREFIX, cfg, ctx=RunContext(client=_TablesFail()))

    assert (first.processed, first.failed) == (0, 1)
    assert set(read_enrichment_entities(docs / "batch-0001.parquet").column("text_layer").to_pylist()) == {"elements"}
    assert incomplete_units(store, PREFIX, "enrich") == {"batch-0001"}
    assert not already_published(contract, cfg, store, PREFIX, ["batch-0001"], by="other")

    second = run_stage_remote(contract, store, PREFIX, cfg, ctx=RunContext(client=_FakeClient()))
    third = run_stage_remote(contract, store, PREFIX, cfg, ctx=RunContext(client=_Down()))

    assert (second.processed, second.failed) == (1, 0)
    assert not incomplete_units(store, PREFIX, "enrich")
    assert (third.skipped, third.failed) == (1, 0)


def test_a_partly_failed_unit_is_not_retried_and_survives_the_engines_pickling():
    pytest.importorskip("dbos")
    from womblex.cloud.workflows import _not_a_failure_to_retry

    # nosemgrep: runwai-python-unsafe-pickle -- the bytes are this line's own; DBOS records errors this way
    partial = pickle.loads(pickle.dumps(StageDocumentsFailed("some failed", partial=True)))
    assert partial.partial and str(partial) == "some failed"
    assert not _not_a_failure_to_retry(partial)
    assert _not_a_failure_to_retry(StageDocumentsFailed("all failed"))


def test_an_unusable_tokeniser_fails_the_chunk_stage(run, monkeypatch):
    _store, docs = run
    monkeypatch.setattr("womblex.process.chunk_stage.tokenizer_available", lambda _t: False)

    summary = run_stage_local(STAGE_CONTRACTS["chunk"], docs, _config())

    assert summary.exit_code == 1 and "tokeniser" in (summary.error or "")


def test_repaired_table_cells_reach_a_store_run(tmp_path):
    from tests._shard import build_shard

    cfg = _config(processing={"text_source": "spellfix"}, spellfix={"enabled": True})
    elements = [element(0, "paragraph", text="Intro paragraph here.", extractor="native_text"),
                element(1, "table", header_rows=[0], extractor="native_text")]
    cells = [cell(1, 0, 0, "Item"), cell(1, 1, 0, "The sec\ufffdon was cer\ufffdfied")]
    texts = {}
    for mode in ("local", "remote"):
        docs = tmp_path / mode / PREFIX
        build_shard(docs, elements, cells)
        for stage in ("spellfix", "chunk"):
            contract = STAGE_CONTRACTS[stage]
            summary = (run_stage_local(contract, docs, cfg) if mode == "local" else
                       run_stage_remote(contract, RemoteStore.from_uri(str(tmp_path / mode)), PREFIX, cfg))
            assert summary.exit_code == 0
        texts[mode] = [r["text"] for r in read_chunks(docs).to_pylist() if r["content_type"] == "table"]

    assert "certified" in texts["local"][0]
    assert texts["remote"] == texts["local"]


def test_a_batch_enrich_failed_for_is_passed_over_by_link_and_graph_refresh(tmp_path, caplog):
    from tests._shard import contact_shard
    from womblex.analyse.graph_refresh import refresh_graph_edges
    from womblex.config import LinkingConfig, ReferenceConfig
    from womblex.link.stage import link_shards

    contact_shard(tmp_path)
    assert refresh_graph_edges(tmp_path).batches_written == 0
    assert "has no enrichment" in caplog.text

    register = tmp_path / "register.csv"
    register.write_text("id,name\n1,Wombat Pty Ltd\n")
    config = LinkingConfig(reference=ReferenceConfig(
        path=register, id_col="id", name_col="name", match_fuzzy_cols=["name"]))
    with pytest.raises(FileNotFoundError, match="run the enrich stage first"):
        link_shards(tmp_path, config)
