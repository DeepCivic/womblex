"""The Isaacus SDK's requests, sent to a private SageMaker deployment.

A SageMaker deployment of Isaacus serves the Isaacus API behind SageMaker
Runtime's ``InvokeEndpoint``. Each SDK request is wrapped in an envelope that
names its API path, method, headers and JSON body. The envelope is POSTed to
the endpoint's ``/invocations`` URL, signed with AWS SigV4. An error the
container returns arrives wrapped in SageMaker's own (``OriginalStatusCode``,
``OriginalMessage``) and is unwrapped, so the SDK reads it as the API's.

:class:`SageMakerTransport` does this under the SDK's ``httpx.Client``, so the
SDK runs unchanged. It speaks the envelope that Isaacus's ``isaacus-sagemaker``
package (MIT) defines, and replaces that package with the standard library's
``json``, httpx and botocore, all of them already core dependencies.
"""

from __future__ import annotations

import itertools
import json
import threading
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx

if TYPE_CHECKING:
    from womblex.providers.isaacus.client import SageMakerEndpoint

#: Headers the envelope never carries: hop-by-hop ones, and the SDK's
#: ``Authorization`` (a placeholder on SageMaker, which SigV4 replaces).
_NOT_FORWARDED = frozenset({
    "host", "content-length", "connection", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade",
    "authorization",
})


class _Router:
    """Round-robin endpoint choice: a model's own endpoints and the universal ones, else the universal."""

    def __init__(self, endpoints: Sequence[SageMakerEndpoint]) -> None:
        universal = [e for e in endpoints if e.models is None]
        models = dict.fromkeys(m for e in endpoints for m in e.models or ())
        self._by_model: dict[str, Iterator[SageMakerEndpoint]] = {
            m: itertools.cycle([e for e in endpoints if e.models and m in e.models] + universal)
            for m in models
        }
        self._universal = itertools.cycle(universal) if universal else None
        self._lock = threading.Lock()

    def pick(self, model: str | None) -> SageMakerEndpoint | None:
        with self._lock:
            choice = self._by_model.get(model) if model else None
            choice = choice or self._universal
            return next(choice) if choice else None


def _json_body(request: httpx.Request) -> Any:
    content = request.read()
    if "application/json" in request.headers.get("content-type", ""):
        return json.loads(content)
    if content:
        raise ValueError("SageMaker carries only JSON request bodies")
    return None


def _unwrap_error(response: httpx.Response) -> httpx.Response:
    """The container's own error from SageMaker's wrapper, else *response* untouched."""
    if response.status_code < 400 or "application/json" not in response.headers.get("content-type", ""):
        return response
    try:
        payload = json.loads(response.read())
        status = int(payload["OriginalStatusCode"])
        original = json.loads(payload["OriginalMessage"])
    except (ValueError, TypeError, KeyError):
        return response
    if status < 400:
        return response
    headers = {k: v for k, v in response.headers.items()
               if k.lower() not in ("content-length", "content-encoding", "content-type")}
    return httpx.Response(status, headers=headers, json=original)


class SageMakerTransport(httpx.BaseTransport):
    """Sends each Isaacus API request to the SageMaker endpoint that serves its model.

    ``region`` is the default for an endpoint that names none. Credentials come
    from boto3's chain under ``profile``, resolved on the first request. The
    request's own extensions (the SDK's timeout among them) carry over.
    """

    def __init__(self, endpoints: Sequence[SageMakerEndpoint], *, region: str | None,
                 profile: str | None = None, transport: httpx.BaseTransport | None = None) -> None:
        if not endpoints:
            raise ValueError("SageMakerTransport needs at least one endpoint")
        self._router = _Router(endpoints)
        self._region = region
        self._profile = profile
        self._inner = transport or httpx.HTTPTransport()
        self._credentials: Any = None
        self._lock = threading.Lock()

    def _signing_credentials(self) -> Any:
        with self._lock:
            if self._credentials is None:
                import boto3

                session = boto3.Session(**({"profile_name": self._profile} if self._profile else {}))
                self._credentials = session.get_credentials()
                if self._credentials is None:
                    raise RuntimeError(f"No AWS credentials for SageMaker (profile {self._profile or 'default'})")
            return self._credentials

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        body = _json_body(request)
        model = body.get("model") if isinstance(body, dict) else None
        endpoint = self._router.pick(model if isinstance(model, str) else None)
        if endpoint is None:
            raise RuntimeError(f"No SageMaker endpoint serves model {model!r}")
        region = endpoint.region or self._region
        if not region:
            raise RuntimeError(f"No AWS region for SageMaker endpoint {endpoint.name}")
        url = (f"https://runtime.sagemaker.{region}.amazonaws.com"
               f"/endpoints/{quote(endpoint.name, safe='')}/invocations")
        envelope = {
            "path": request.url.path,
            "method": request.method,
            "headers": {k: v for k, v in request.headers.items() if k.lower() not in _NOT_FORWARDED},
            "data": body,
        }
        payload = json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode()
        signed = AWSRequest(method="POST", url=url, data=payload, headers={
            "Content-Type": "application/json",
            "Accept": request.headers.get("accept", "application/json"),
        })
        SigV4Auth(self._signing_credentials(), "sagemaker", region).add_auth(signed)
        outgoing = httpx.Request("POST", url, headers={k: str(v) for k, v in signed.headers.items()},
                                 content=payload, extensions=request.extensions)
        return _unwrap_error(self._inner.handle_request(outgoing))

    def close(self) -> None:
        self._inner.close()
