"""
Custom Starlette middleware providing request tracing and logging with minimal overhead.
"""

import json
import uuid
from typing import List

from starlette.concurrency import iterate_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from utils.log import logger, request_id_var

MAX_LOG_PAYLOAD_SIZE = 2000
SENSITIVE_KEYS = {
    "passportNumber",
    "dateOfBirth",
    "dateOfIssue",
    "dateOfExpiry",
    "personalIdNumber",
    "address",
}
def _sanitize_payload(payload):
    if isinstance(payload, dict):
        sanitized = {}
        for key, value in payload.items():
            # Skip serviceName field
            if key == "serviceName":
                continue
            if key in SENSITIVE_KEYS:
                sanitized[key] = "***"
            else:
                sanitized[key] = _sanitize_payload(value)
        return sanitized
    if isinstance(payload, list):
        return [_sanitize_payload(item) for item in payload]
    return payload


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Middleware that assigns a unique UUID to each request for tracing.

    The UUID is stored in request.state.request_id and added to the response headers
    under 'X-Request-ID' to support distributed tracing and debugging.
    """

    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        try:
            response: Response = await call_next(request)
        except Exception as exc:
            logger.exception("REQUEST FAILED | id=%s | error=%s", request_id, exc)
            raise
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = getattr(request.state, "request_id", "-")
        client_host = request.client.host if request.client else "-"

        # Log request metadata without consuming the body (file uploads handled in endpoints)
        content_type = request.headers.get("content-type", "")
        has_files = "multipart/form-data" in content_type

        logger.info(
            "REQUEST START | %s %s | client=%s | id=%s%s",
            request.method,
            request.url.path,
            client_host,
            request_id,
            " | multipart/form-data" if has_files else "",
        )

        try:
            response: Response = await call_next(request)
        except Exception as exc:
            logger.exception("REQUEST FAILED | id=%s | method=%s | path=%s | error=%s",
                           request_id, request.method, request.url.path, exc)
            raise

        # Consume response body for logging with error handling
        body_chunks: List[bytes] = []
        try:
            async for chunk in response.body_iterator:
                body_chunks.append(chunk)
            response.body_iterator = iterate_in_threadpool(iter(body_chunks))  # type: ignore[arg-type]
        except Exception as exc:
            logger.warning("Failed to consume response body for logging | id=%s | error=%s", request_id, exc)
            # Create empty body chunks if consumption fails
            body_chunks = []

        body_bytes = b"".join(body_chunks)
        truncated = len(body_bytes) > MAX_LOG_PAYLOAD_SIZE
        preview_bytes = body_bytes[:MAX_LOG_PAYLOAD_SIZE]

        try:
            body_text = preview_bytes.decode("utf-8")
        except Exception:
            body_text = ""

        response_payload: str | dict | None
        preview: str | None = None
        try:
            response_payload = json.loads(body_text) if body_text else None
            if response_payload is not None:
                # Remove serviceName from response payload before logging
                response_payload = _sanitize_payload(response_payload)
                preview = json.dumps(response_payload)
        except json.JSONDecodeError:
            response_payload = body_text
            preview = body_text

        if preview is None:
            preview = "<unreadable or binary response>"

        if truncated:
            preview = f"{preview}...(truncated)"

        structured_log = {
            "context": {
                "statusCode": response.status_code,
                "trackingId": request_id,
                "message": (
                    "Passport details has been extracted successfully"
                    if response.status_code < 400
                    else "Passport extraction failed"
                ),
                "transactionId": request.headers.get("X-Transaction-ID"),
            },
            "error": response.status_code >= 400,
        }

        log_method = logger.info
        if structured_log["error"]:
            # response_payload already sanitized (serviceName removed) above
            sanitized_error = response_payload if isinstance(response_payload, (dict, list, str)) else preview
            structured_log["errorPayload"] = sanitized_error if sanitized_error else preview
            log_method = logger.error if response.status_code >= 500 else logger.warning

        log_method(json.dumps(structured_log, indent=4, ensure_ascii=False))

        return response
