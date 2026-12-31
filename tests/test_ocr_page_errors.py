"""A page an OCR model did not read, or did not finish, is recorded on the document (fake clients)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from tests._synthetic import SCANS_DIR
from womblex.batch import process_batch
from womblex.config import WomblexConfig
from womblex.ingest.views import ExtractionResult, _ranges
from womblex.providers._failures import failure_reason
from womblex.providers.bedrock.ocr import MistralOCRReader
from womblex.providers.ollama.ocr import OllamaOCRReader
from womblex.store.output import read_elements, read_manifest

PAGE = np.full((40, 40, 3), 255, dtype=np.uint8)
ARN = "arn:aws:iam::123456789012:user/x"


class _Throttled(Exception):
    """The shape of botocore's ClientError: its message carries an account id."""

    def __init__(self) -> None:
        super().__init__(f"User: {ARN} is not authorized")
        self.response = {"Error": {"Code": "ThrottlingException"}}


def _answer(text: str, stop: str = "end_turn") -> dict:
    return {"output": {"message": {"content": [{"text": text}]}}, "stopReason": stop}


class _Bedrock:
    """Answers each page from *script* in turn: a response, or an exception to raise."""

    def __init__(self, script: list) -> None:
        self._script = iter(script)

    def converse(self, **_kw) -> dict:
        step = next(self._script)
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture
def scan(tmp_path: Path) -> Path:
    """A scan of three pages."""
    page = Image.open(SCANS_DIR / "page-sparse.png").convert("L")
    page.thumbnail((400, 400))
    path = tmp_path / "in" / "scan.tiff"
    path.parent.mkdir()
    page.save(path, save_all=True, append_images=[page, page])
    return path


def _extract(scan: Path, script: list, monkeypatch, shards: Path):
    monkeypatch.setattr(MistralOCRReader, "_ensure_client", lambda s: setattr(s, "_client", client))
    client = _Bedrock(script)
    config = WomblexConfig.model_validate({
        "dataset": {"name": "t"},
        "paths": {"input_root": scan.parent, "output_root": shards, "checkpoint_dir": shards},
        "extraction": {"ocr": {"engine": "mistral-ocr"}}, "redaction": {"enabled": False},
    })
    outcome = process_batch([scan], config, batch_num=1, shard_dir=shards)
    return outcome.batch, read_manifest(outcome.shard_path).to_pylist()[0], read_elements(outcome.shard_path)


def test_an_outage_on_every_page_is_a_failed_document(scan, monkeypatch, tmp_path):
    batch, row, elements = _extract(scan, [_Throttled()] * 3, monkeypatch, tmp_path / "out")

    assert (batch.succeeded, batch.partial, batch.failed) == (0, 0, 1)
    assert row["status"] == "error" and elements.num_rows == row["elements_count"] == 0
    assert "3 of 3 page(s)" in row["error"] and "page 0-2" in row["error"]
    assert "_Throttled ThrottlingException" in row["error"]
    assert ARN not in row["error"] and "123456789012" not in row["error"]


def test_a_document_missing_some_pages_is_partial_and_keeps_the_rest(scan, monkeypatch, tmp_path):
    script = [_answer("page nought"), _Throttled(), _answer("cut off he", "max_tokens")]
    batch, row, elements = _extract(scan, script, monkeypatch, tmp_path / "out")

    assert (batch.succeeded, batch.partial, batch.failed) == (0, 1, 0)
    assert row["status"] == "partial"
    assert "page 1-2" in row["error"] and "max_tokens at maxTokens=" in row["error"]
    assert [t for t in elements.column("text").to_pylist() if t] == ["page nought", "cut off he"]


def test_a_fully_read_document_is_completed(scan, monkeypatch, tmp_path):
    _, row, _ = _extract(scan, [_answer("a"), _answer(""), _answer("c")], monkeypatch, tmp_path / "out")
    assert (row["status"], row["error"]) == ("completed", "")  # a blank page is an answer, not a failure


@pytest.mark.parametrize("body, reason", [
    ({"choices": [{"message": {"content": "all"}, "finish_reason": "stop"}]}, None),
    ({"choices": [{"message": {"content": "all"}}]}, None),
    ({"choices": [{"message": {"content": "so"}, "finish_reason": "length"}]}, "cut short (length)"),
    ({"choices": []}, "malformed"),
    (None, "HTTPStatusError 503"),
])
def test_ollama_says_why_a_page_was_not_read(body, reason):
    reader = OllamaOCRReader(base_url="http://ollama.internal:11434")
    reader._client = httpx.Client(transport=httpx.MockTransport(
        lambda _r: httpx.Response(200, json=body) if body is not None else httpx.Response(503)))

    error = reader.read_page(PAGE).error

    assert error is None if reason is None else reason in (error or "")
    assert "ollama.internal" not in (error or "")


def test_an_unread_image_on_a_native_page_is_an_error_of_that_page(monkeypatch):
    from womblex.ingest import strategies_scanned
    from womblex.ingest.interfaces.protocols import OCRPageResult
    from womblex.ingest.pdf.types import Rect

    page = SimpleNamespace(
        rect=Rect(0, 0, 600, 800), number=4, render=lambda **_k: PAGE,
        images=lambda: [SimpleNamespace(rect=Rect(10, 10, 300, 300))])
    monkeypatch.setattr(strategies_scanned, "get_ocr_reader", lambda **_k: SimpleNamespace(
        read_page=lambda _img: OCRPageResult(reading_order_native=True, confidence=0.0, error="down")))

    assert strategies_scanned._ocr_image_regions(page, [], 200, "eng") == ([], [], ["an image on the page: down"])


def test_the_summary_groups_pages_and_caps_reasons():
    assert _ranges([0, 1, 2, 5, 7, 8]) == "0-2, 5, 7-8"
    result = ExtractionResult(page_errors={n: f"r{n}" for n in range(5)})
    assert result.problem is not None and "r2; and 2 other reason(s)" in result.problem
    assert failure_reason(ValueError("secret")) == "ValueError"
