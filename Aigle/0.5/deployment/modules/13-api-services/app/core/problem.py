"""BF05-17 / VIE01-442: one error shape for everything the gateway itself answers with.

Every gateway-produced error is a problem document (RFC 9457), served as
application/problem+json:

    {"type": "about:blank", "title": "Forbidden", "status": 403,
     "detail": "...", "request_id": "..."}

- `type` is "about:blank" for a plain HTTP error, or "urn:raptor:error:<code>" when the error has
  a machine-readable code (e.g. content_policy_violation, quota_exceeded) that clients branch on.
- `detail` is always a short sentence meant for the caller -- never a downstream body or parser text.
- `request_id` is the request's X-Request-ID (generated when the caller sent none), the key to the
  gateway's logs for this request.
- Extra fields an error already carried (policy_id, limit_per_hour, ...) stay as top-level members.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from contextvars import ContextVar
from http import HTTPStatus
from typing import Any

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response

_logger = logging.getLogger("gateway.errors")

PROBLEM_MEDIA_TYPE = "application/problem+json"
_CODE_TYPE_PREFIX = "urn:raptor:error:"
# The current request's ID, set by RequestLoggingMiddleware, so code with no Request at hand (the
# service layer) can still log a service's error body against it.
current_request_id: ContextVar[str | None] = ContextVar("current_request_id", default=None)
# Never copied from a dict detail into the document: the standard members are set here, and
# "error" becomes `type`.
_RESERVED = frozenset({"type", "title", "status", "detail", "request_id", "error", "message"})


def request_id(request: Request) -> str:
    """The request's X-Request-ID; one is generated (and kept for the rest of the request) if the
    caller sent none."""
    rid = (request.headers.get("x-request-id")
           or getattr(request.state, "correlation_id", None)
           or getattr(request.state, "guardrail_request_id", None))
    if not rid:
        rid = str(uuid.uuid4())
        request.state.correlation_id = rid
    return rid


def _title(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


def problem_response(
    request: Request,
    status: int,
    detail: str | None = None,
    *,
    code: str | None = None,
    headers: dict[str, str] | None = None,
    **extensions: Any,
) -> JSONResponse:
    """A problem document for *status*. *detail* defaults to the status' own title."""
    title = _title(status)
    body: dict[str, Any] = {
        "type": f"{_CODE_TYPE_PREFIX}{code}" if code else "about:blank",
        "title": title,
        "status": status,
        "detail": detail or title,
        "request_id": request_id(request),
    }
    body.update({k: v for k, v in extensions.items() if k not in _RESERVED})
    return JSONResponse(status_code=status, content=body, headers=headers, media_type=PROBLEM_MEDIA_TYPE)


def from_http_exception_detail(detail: Any) -> tuple[str | None, str | None, dict[str, Any]]:
    """Split an HTTPException's detail into (detail sentence, code, extra members).

    A string is the sentence. A dict is the gateway's own structured form,
    {"error": <code>, "message"/"detail": <sentence>, <extra members>...}. Anything else (a list, a
    nested object) is not shown to the caller: the status' title stands in for it.
    """
    if isinstance(detail, str):
        return detail, None, {}
    if isinstance(detail, dict):
        error = detail.get("error")
        if isinstance(error, dict):  # OpenAI-style {"error": {"code", "message", ...}}: keep the code only
            return None, error.get("code") if isinstance(error.get("code"), str) else None, {}
        code = error if isinstance(error, str) else None
        sentence = next((detail[k] for k in ("message", "detail") if isinstance(detail.get(k), str)), None)
        extra = {k: v for k, v in detail.items() if k not in _RESERVED}
        return sentence, code, extra
    return None, None, {}


def upstream_status(status: int) -> int:
    """The status the gateway answers with when a service behind it answered *status*.

    A 4xx keeps its status (the caller asked for something missing, invalid, forbidden, ...),
    except 401: the gateway has already checked the caller's login, so a 401 from behind it is the
    gateway's own credential failing -- passing it on would tell the client to log in again.
    503 and 504 keep theirs ("try again later" / "took too long"); any other 5xx is 502.
    """
    if 400 <= status < 500 and status != 401:
        return status
    if status in (503, 504):
        return status
    return 502


_CODE_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")


def _upstream_code(body: str | None) -> str | None:
    """A machine-readable code from a service's error body: OpenAI-style {"error": {"code": ...}}
    (e.g. Module 07's model_not_found) or flat {"error": "<code>", ...} (e.g. Module 35's
    consent_required), also nested under "detail". Only an identifier-shaped code is taken, as the
    service sent it (UNKNOWN_FIELDS-style too); no text from the body ever is."""
    try:
        data = json.loads(body or "")
    except ValueError:
        return None
    for holder in (data, data.get("detail") if isinstance(data, dict) else None):
        error = holder.get("error") if isinstance(holder, dict) else None
        code = error.get("code") if isinstance(error, dict) else error
        if isinstance(code, str) and _CODE_RE.match(code):
            return code
    return None


_UPSTREAM_REJECTED = "An upstream service rejected the request"
# status -> (sentence, code) for the upstream failures that are not the caller's fault
_UPSTREAM_FAILED = {
    502: ("An upstream service returned an error", "upstream_error"),
    503: ("An upstream service is unavailable", "upstream_unavailable"),
    504: ("An upstream service did not answer in time", "upstream_timeout"),
}


def _retry_after(headers: Any, status: int) -> dict[str, str] | None:
    value = headers.get("retry-after") if headers is not None else None
    return {"Retry-After": value} if value and status in (429, 503) else None


def _log_upstream(rid: str | None, url: Any, status: int, body: str | None) -> None:
    # Routine 4xx (404, 409, ...) at INFO, so real upstream failures stand out at WARNING. Decided
    # by the status the caller gets: an upstream 401 is our own credential failing (502).
    level = logging.WARNING if upstream_status(status) >= 500 else logging.INFO
    _logger.log(level, "upstream error: request_id=%s url=%s status=%s body=%s", rid, url, status, (body or "")[:1000])


def upstream_http_exception(resp: httpx.Response, *, keep_structured: bool = False) -> HTTPException:
    """For code with no Request at hand (the service layer): log the service's error body against the
    current request ID and return the HTTPException to raise instead -- status mapped as
    upstream_status(), no text from the body.

    With *keep_structured*, a 4xx whose JSON detail is {"error": <CODE>, ...} is kept as the detail:
    Module 25's refusals of the caller's own v2 request (UNKNOWN_FIELDS with the field names, ...)
    are the documented answer, not internals.
    """
    _log_upstream(current_request_id.get(), _request_url(resp), resp.status_code, resp.text)
    mapped = upstream_status(resp.status_code)
    if keep_structured and mapped < 500:
        try:
            structured = resp.json().get("detail")
        except (ValueError, AttributeError):
            structured = None
        if isinstance(structured, dict) and isinstance(structured.get("error"), str):
            return HTTPException(status_code=mapped, detail=structured)
    sentence, default_code = _UPSTREAM_FAILED.get(mapped, (_UPSTREAM_REJECTED, None))
    # A service's own code only when the caller gets the service's own status: once remapped
    # (its 401 about *our* credential, its 500 -> 502) the code would describe the wrong problem.
    code = (_upstream_code(resp.text) if mapped == resp.status_code else None) or default_code
    headers = _retry_after(resp.headers, mapped)
    return HTTPException(status_code=mapped, detail={"error": code, "message": sentence} if code else sentence,
                         headers=headers)


def upstream_problem(request: Request, status: int, body: str | bytes | None, *, url: Any = None,
                     headers: Any = None) -> JSONResponse:
    """Log a service's error reply against the request ID and answer the caller without its body."""
    if isinstance(body, bytes):
        body = body.decode("utf-8", "replace")
    _log_upstream(request_id(request), url, status, body)
    mapped = upstream_status(status)
    code = _upstream_code(body) if mapped == status else None   # see upstream_http_exception
    sentence, default_code = _UPSTREAM_FAILED.get(mapped, (_UPSTREAM_REJECTED, None))
    return problem_response(request, mapped, sentence, code=code or default_code,
                            headers=_retry_after(headers, mapped))


def _request_url(obj: Any) -> Any:
    try:
        return obj.request.url
    except (AttributeError, RuntimeError):  # httpx raises RuntimeError when no request is attached
        return None


def proxy_json_response(request: Request, response: httpx.Response) -> Response:
    """A service's JSON reply passed on as is when it succeeded; a problem document (the service's
    body logged, not returned) when it failed."""
    if response.status_code >= 400:
        return upstream_problem(request, response.status_code, response.text,
                                url=_request_url(response), headers=response.headers)
    return JSONResponse(status_code=response.status_code, content=response.json() if response.content else None)


def _unreachable_status(exc: Exception) -> int:
    if isinstance(exc, httpx.TimeoutException):
        return 504
    if isinstance(exc, httpx.ConnectError):
        return 503
    return 502                                  # connection dropped mid-reply, protocol error, ...


def unreachable_http_exception(exc: Exception) -> HTTPException:
    """upstream_unreachable for code with no Request at hand (the service layer)."""
    _logger.warning("upstream unreachable: request_id=%s url=%s error=%r", current_request_id.get(),
                    _request_url(exc), exc)
    status = _unreachable_status(exc)
    sentence, code = _UPSTREAM_FAILED[status]
    return HTTPException(status_code=status, detail={"error": code, "message": sentence})


def upstream_unreachable(request: Request, exc: Exception) -> JSONResponse:
    """A service behind the gateway timed out (504), could not be reached (503) or broke off its
    reply (502); the exception text (hosts, ports) only goes to the log."""
    _logger.warning("upstream unreachable: request_id=%s url=%s error=%r", request_id(request),
                    _request_url(exc), exc)
    status = _unreachable_status(exc)
    sentence, code = _UPSTREAM_FAILED[status]
    return problem_response(request, status, sentence, code=code)
