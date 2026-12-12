"""The SageMaker transport: envelope, signing, routing and error unwrapping.

No network and no AWS account: requests land on an ``httpx.MockTransport`` and
are signed with fixed credentials.
"""

from __future__ import annotations

import json
import os

import httpx
import pytest
from botocore.credentials import Credentials

from womblex.providers.isaacus import sagemaker_http
from womblex.providers.isaacus.client import (
    ENDPOINTS_ENV,
    PROFILE_ENV,
    REGION_ENV,
    make_sagemaker_client,
    parse_endpoints,
)
from womblex.providers.isaacus.sagemaker_http import SageMakerTransport

API = "https://api.isaacus.com/v1"


class _Session:
    def __init__(self, **_kw: object) -> None:
        self.region_name = "ap-southeast-2"

    def get_credentials(self) -> Credentials:
        return Credentials("AKIDEXAMPLE", "not-a-secret")  # pragma: allowlist secret -- test literal


@pytest.fixture(autouse=True)
def _fixed_credentials(monkeypatch):
    monkeypatch.setattr("boto3.Session", _Session)


def _client(spec: str, handler, region: str | None = "ap-southeast-2") -> httpx.Client:
    transport = SageMakerTransport(parse_endpoints(spec), region=region,
                                   transport=httpx.MockTransport(handler))
    return httpx.Client(transport=transport)


def _recorder(seen: list[httpx.Request], response: httpx.Response | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response or httpx.Response(200, json={"ok": True})
    return handler


def test_a_request_is_wrapped_signed_and_sent_to_the_invocations_url():
    seen: list[httpx.Request] = []
    with _client("embed-001", _recorder(seen)) as client:
        resp = client.post(f"{API}/embeddings", json={"model": "kanon-2-embedder", "texts": ["Kākāpō"]},
                           headers={"Authorization": "Bearer real-key", "X-Trace": "t1"})
    assert resp.json() == {"ok": True}
    (sent,) = seen
    assert str(sent.url) == ("https://runtime.sagemaker.ap-southeast-2.amazonaws.com"
                             "/endpoints/embed-001/invocations")
    assert sent.headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/ap-southeast-2/sagemaker/aws4_request" in sent.headers["authorization"]
    envelope = json.loads(sent.content)
    assert envelope["path"] == "/v1/embeddings" and envelope["method"] == "POST"
    assert envelope["data"] == {"model": "kanon-2-embedder", "texts": ["Kākāpō"]}
    assert envelope["headers"]["x-trace"] == "t1"
    # The caller's own key never leaves: SigV4 is the only credential sent.
    assert "authorization" not in envelope["headers"] and b"real-key" not in sent.content


def test_a_model_goes_to_its_own_endpoint_and_an_unlisted_one_to_the_universal():
    seen: list[httpx.Request] = []
    with _client("embed-001=kanon-2-embedder,universal-001@us-east-1", _recorder(seen)) as client:
        client.post(f"{API}/enrichments", json={"model": "kanon-2-enricher", "texts": ["a"]})
        client.post(f"{API}/embeddings", json={"model": "kanon-2-embedder", "texts": ["a"]})
    assert [s.url.host for s in seen] == ["runtime.sagemaker.us-east-1.amazonaws.com",
                                          "runtime.sagemaker.ap-southeast-2.amazonaws.com"]
    assert [s.url.path for s in seen] == ["/endpoints/universal-001/invocations",
                                          "/endpoints/embed-001/invocations"]


def test_endpoints_serving_a_model_take_turns():
    seen: list[httpx.Request] = []
    with _client("a-001,b-001", _recorder(seen)) as client:
        for _ in range(3):
            client.post(f"{API}/embeddings", json={"model": "kanon-2-embedder", "texts": ["a"]})
    assert [s.url.path.split("/")[2] for s in seen] == ["a-001", "b-001", "a-001"]


def test_a_model_no_endpoint_serves_is_refused_before_sending():
    seen: list[httpx.Request] = []
    with _client("embed-001=kanon-2-embedder", _recorder(seen)) as client, \
            pytest.raises(RuntimeError, match="kanon-2-enricher"):
        client.post(f"{API}/enrichments", json={"model": "kanon-2-enricher", "texts": ["a"]})
    assert seen == []


def test_the_callers_timeout_reaches_the_wire():
    seen: list[httpx.Request] = []
    with _client("embed-001", _recorder(seen)) as client:
        client.post(f"{API}/embeddings", json={"model": "m", "texts": ["a"]}, timeout=123.0)
    assert seen[0].extensions["timeout"]["read"] == 123.0


def test_the_containers_error_is_unwrapped_from_sagemakers():
    wrapped = httpx.Response(424, json={
        "OriginalStatusCode": 422, "OriginalMessage": json.dumps({"detail": "texts must not be empty"})})
    with _client("embed-001", _recorder([], wrapped)) as client:
        resp = client.post(f"{API}/embeddings", json={"model": "m", "texts": []})
    assert resp.status_code == 422 and resp.json() == {"detail": "texts must not be empty"}


@pytest.mark.parametrize("response", [
    httpx.Response(403, json={"message": "The security token included in the request is invalid."}),
    httpx.Response(500, text="upstream gone"),
    httpx.Response(424, json={"OriginalStatusCode": 422, "OriginalMessage": "not json"}),
])
def test_an_error_sagemaker_did_not_wrap_passes_through(response):
    with _client("embed-001", _recorder([], response)) as client:
        resp = client.post(f"{API}/embeddings", json={"model": "m", "texts": ["a"]})
    assert resp.status_code == response.status_code and resp.content == response.content


def test_a_non_json_body_is_refused():
    with _client("embed-001", _recorder([])) as client, pytest.raises(ValueError, match="JSON"):
        client.post(f"{API}/embeddings", content=b"texts=a", headers={"content-type": "text/plain"})


def test_the_sdk_round_trips_through_the_transport(monkeypatch):
    """The SDK's own request and response types, end to end, with no key in the environment."""
    pytest.importorskip("isaacus")
    seen: list[httpx.Request] = []
    body = {"embeddings": [{"index": 0, "embedding": [0.25, 0.5]}], "usage": {"input_tokens": 3}}
    monkeypatch.setattr(sagemaker_http.httpx, "HTTPTransport", lambda: httpx.MockTransport(
        _recorder(seen, httpx.Response(200, json=body))))
    monkeypatch.delenv("ISAACUS_API_KEY", raising=False)
    monkeypatch.delenv(PROFILE_ENV, raising=False)
    monkeypatch.setenv(REGION_ENV, "ap-southeast-2")
    monkeypatch.setenv(ENDPOINTS_ENV, "embed-001=kanon-2-embedder")

    client = make_sagemaker_client(parse_endpoints("embed-001=kanon-2-embedder"), ["kanon-2-embedder"])
    resp = client.embeddings.create(model="kanon-2-embedder", texts=["a"], task="retrieval/document")

    assert resp.embeddings[0].embedding == [0.25, 0.5]
    assert json.loads(seen[0].content)["data"]["task"] == "retrieval/document"
    # The SDK's default timeout, not httpx's five seconds.
    assert seen[0].extensions["timeout"]["read"] > 5
    assert "ISAACUS_API_KEY" not in os.environ
