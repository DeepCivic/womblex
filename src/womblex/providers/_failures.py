"""Why a page request failed, in words safe to publish.

The reason reaches the manifest, whose sensitivity is ``none``. An exception's own message can carry
an endpoint URL or an AWS account id (an access-denied ARN), so only its class and the service's
error code or HTTP status are used; the message goes to the log.
"""

from __future__ import annotations


def failure_reason(exc: Exception) -> str:
    """``ClientError ThrottlingException``, ``HTTPStatusError 503``, ``ConnectTimeout``."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):  # botocore
        code = (response.get("Error") or {}).get("Code")
    else:  # httpx
        code = getattr(response, "status_code", None)
    name = type(exc).__name__
    return f"{name} {code}" if code else name


__all__ = ["failure_reason"]
