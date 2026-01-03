"""
Passport OCR + Claude-3-Haiku FastAPI API
=========================================

Enterprise-ready FastAPI service for passport OCR + LLM extraction with rate limiting,
file size guards, structured metrics, and health reporting.
"""

import asyncio
import os
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

try:
    from elasticapm.contrib.starlette import ElasticAPM, make_apm_client
except ImportError:  # pragma: no cover - optional dependency
    ElasticAPM = None
    make_apm_client = None

from config.passport_fields import fields as PASSPORT_FIELDS
from config.settings import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    DOCUMENT_TYPE_KEY,
    LLM_TASK_TIMEOUT,
    MAX_FILE_SIZE_MB,
    MAX_TOTAL_UPLOAD_MB,
    MAX_UPLOAD_FILES,
    OCR_TASK_TIMEOUT,
    RATE_LIMIT_PERIOD,
    RATE_LIMIT_REQUESTS,
)
from modules.aws_textract import perform_ocr_on_file, textract_health
from modules.confident_score import calculate_average_confidence
from modules.data_formating import (
    bedrock_health,
    create_bedrock_model_payload,
    process_bedrock_claude_response,
)
from utils.log import logger, get_apm_client, apm_health, SERVICE_NAME, elasticsearch_health
from config.jett_config import elastic_config
from utils.middleware_log import LoggingMiddleware, RequestIDMiddleware
from utils.file_validation import (
    validate_file_content,
    validate_and_sanitize_image,
)
from utils.metrics import (
    ACTIVE_PIPELINES,
    FILE_SIZE_BYTES,
    LLM_FAILURE_COUNTER,
    pipeline_timer,
    record_file_status,
    record_request_outcome,
)

# Parallel processing workers
MAX_WORKERS = 3
T = TypeVar("T")

MAX_FILE_SIZE_BYTES = int(MAX_FILE_SIZE_MB * 1024 * 1024)
MAX_TOTAL_UPLOAD_BYTES = int(MAX_TOTAL_UPLOAD_MB * 1024 * 1024)
ALLOWED_EXTENSIONS_DISPLAY = ", ".join(ext.upper() for ext in sorted(ALLOWED_EXTENSIONS))
CANONICAL_FIELD_MAP = {
    "".join(ch for ch in field.lower() if ch.isalnum()): field for field in PASSPORT_FIELDS
}
APP_START_TIME = time.monotonic()


class PipelineTimeoutError(RuntimeError):
    """Raised when a blocking operation exceeds its allotted timeout."""


async def run_blocking_with_timeout(
    func: Callable[..., T],
    *args: Any,
    timeout: float,
    operation: str,
) -> T:
    """
    Execute a blocking callable in a thread executor with a timeout.
    """
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(None, func, *args),
            timeout=timeout,
        )
    except asyncio.TimeoutError as exc:
        raise PipelineTimeoutError(f"{operation} timed out after {timeout} seconds.") from exc

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[f"{RATE_LIMIT_REQUESTS}/{RATE_LIMIT_PERIOD}"],
)

# ----------------------------------------------------------------------
# FastAPI App Initialization
# ----------------------------------------------------------------------
app = FastAPI(
    title="Passport OCR + Claude-3-Haiku API",
    description="Upload passport images → Textract OCR → Structured extraction (in-memory, no temp files saved)",
)

# Register Middleware & Exception Handlers
app.add_middleware(LoggingMiddleware)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(SlowAPIMiddleware)
app.state.limiter = limiter


def _configure_apm(application: FastAPI) -> None:
    global _apm_client

    if ElasticAPM is None or make_apm_client is None:
        logger.warning("Elastic APM client not installed - skipping APM instrumentation")
        return

    # Reuse the client that utils.log already initialized so we avoid
    # Elastic APM warnings about multiple clients in a single process.
    shared_client = get_apm_client()
    if shared_client is not None:
        if _apm_client is None:
            _apm_client = shared_client
            application.add_middleware(ElasticAPM, client=_apm_client)
            logger.info("Elastic APM instrumentation enabled for service %s (shared client)", SERVICE_NAME)
        else:
            logger.info("Elastic APM client already initialized - skipping reconfiguration")
        return

    server_url = elastic_config.get("tracing")
    if not server_url:
        logger.warning("Elastic APM tracing URL missing - skipping APM instrumentation")
        return

    apm_settings = {
        "SERVICE_NAME": SERVICE_NAME,
        "SERVER_URL": server_url,
        "ENVIRONMENT": os.getenv("ASPNETCORE_ENVIRONMENT", "unknown"),
    }

    capture_body = elastic_config.get("capturebody")
    if capture_body:
        apm_settings["CAPTURE_BODY"] = capture_body

    capture_headers = elastic_config.get("captureheaders")
    if capture_headers:
        apm_settings["CAPTURE_HEADERS"] = capture_headers

    ignore_urls = elastic_config.get("transactionignoreurls")
    if ignore_urls:
        apm_settings["TRANSACTION_IGNORE_URLS"] = ignore_urls

    try:
        if _apm_client is not None:
            logger.info("Elastic APM client already initialized - skipping reconfiguration")
            return
        apm_client = make_apm_client(apm_settings)
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Failed to initialize Elastic APM client: %s", exc)
        return

    _apm_client = apm_client
    application.add_middleware(ElasticAPM, client=_apm_client)
    logger.info("Elastic APM instrumentation enabled for service %s", SERVICE_NAME)


_apm_client = None
_configure_apm(app)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    record_request_outcome("rate_limited")
    return error_response(
        request,
        status_code=429,
        message="Rate limit exceeded. Please slow down your requests.",
    )


Instrumentator(
    should_group_status_codes=True,
    should_ignore_untemplated=True,
    excluded_handlers={"/metrics"},
).instrument(app).expose(app, include_in_schema=False)


# ----------------------------------------------------------------------
# Response Helpers
# ----------------------------------------------------------------------
def _build_context_payload(
    request: Request,
    status_code: int,
    message: str,
    response_data: Any = None,
    *,
    error: bool = False,
) -> Dict[str, Any]:
    return {
        "context": {
            "statusCode": status_code,
            "trackingId": getattr(request.state, "request_id", None),
            "message": message,
            "transactionId": request.headers.get("X-Transaction-ID"),
        },
        "response": response_data,
        "error": error,
    }


def success_response(
    request: Request,
    response_data: Any,
    message: str = "Passport details has been extracted successfully",
) -> JSONResponse:
    payload = _build_context_payload(
        request,
        status_code=200,
        message=message,
        response_data=response_data,
        error=False,
    )
    return JSONResponse(status_code=200, content=payload)


def error_response(
    request: Request,
    status_code: int,
    message: str,
    response_data: Any = None,
) -> JSONResponse:
    payload = _build_context_payload(
        request,
        status_code=status_code,
        message=message,
        response_data=response_data,
        error=True,
    )
    return JSONResponse(status_code=status_code, content=payload)


# ----------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------
def normalize_extension(filename: str) -> str:
    """
    Return the lowercase extension without the leading dot for the provided filename.
    """
    if not filename:
        return ""
    _, ext = os.path.splitext(filename.strip())
    return ext.lstrip(".").lower()


def normalize_schema_field(field_name: str) -> str:
    """
    Normalize schema keys (case/spacing) to match canonical passport field names.
    """
    if not field_name:
        return ""
    normalized = "".join(ch for ch in field_name.lower() if ch.isalnum())
    return CANONICAL_FIELD_MAP.get(normalized, field_name)


def align_structured_schema(raw_structured_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Align structured data keys with canonical field naming while retaining documentTtype.
    """
    aligned: Dict[str, Any] = {}
    for key, value in raw_structured_data.items():
        if key == DOCUMENT_TYPE_KEY:
            aligned[key] = value
            continue
        canonical_key = normalize_schema_field(key)
        aligned[canonical_key] = value
    return aligned


def is_valid_file(upload: UploadFile) -> bool:
    """
    Check if an uploaded file has a valid extension and MIME type.
    Enforces PCI data-entry protections by validating both extension and content-type.
    """
    filename = (upload.filename or "").strip()
    if not filename:
        logger.error("Upload failed: No filename provided.")
        return False

    normalized_ext = normalize_extension(filename)
    if not normalized_ext:
        logger.error("Upload failed: File '%s' is missing an extension.", filename)
        return False

    # Validate file extension against whitelist
    if normalized_ext not in ALLOWED_EXTENSIONS:
        logger.error(
            "Upload failed: Invalid file extension '%s' for file '%s'.",
            normalized_ext or "<none>",
            filename,
        )
        return False

    # Validate MIME type matches expected type for extension
    content_type = (upload.content_type or "").strip().lower()
    expected_mime = ALLOWED_MIME_TYPES.get(normalized_ext)
    
    if not expected_mime:
        logger.error(
            "Upload failed: No MIME type mapping for extension '%s' (file '%s').",
            normalized_ext,
            filename,
        )
        return False

    if not content_type:
        logger.error(
            "Upload failed: Missing Content-Type header for file '%s'.",
            filename,
        )
        return False

    # Normalize MIME type comparison (handle charset, etc.)
    content_type_base = content_type.split(";")[0].strip()
    if content_type_base != expected_mime:
        logger.error(
            "Upload failed: MIME type mismatch for file '%s'. Expected '%s', got '%s'.",
            filename,
            expected_mime,
            content_type_base,
        )
        return False

    return True


async def read_file_with_limits(upload: UploadFile) -> bytes:
    """
    Read the uploaded file into memory while enforcing file size limits.
    """
    await upload.seek(0)
    data = await upload.read(MAX_FILE_SIZE_BYTES + 1)
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File '{upload.filename}' exceeds the maximum size of {MAX_FILE_SIZE_MB} MB.",
        )
    FILE_SIZE_BYTES.observe(len(data))
    return data


def validate_and_sanitize_file(
    file_content: bytes, filename: str, extension: str, expected_mime: str
) -> bytes:
    """
    Comprehensive file validation and sanitization:
    1. Verify magic bytes match file extension
    2. Detect actual MIME type from content
    3. For images: validate with Pillow, check dimensions, re-encode to strip metadata
    4. Return sanitized file content
    
    Args:
        file_content: File content as bytes
        filename: Original filename
        extension: File extension (lowercase, without dot)
        expected_mime: Expected MIME type from header
    
    Returns:
        Sanitized file content as bytes
    
    Raises:
        HTTPException: If validation fails
    """
    # Step 1: Validate magic bytes and detect actual MIME type
    is_valid, detected_mime = validate_file_content(file_content, extension, expected_mime)
    if not is_valid:
        logger.error(
            "File validation failed for %s: magic bytes or MIME type mismatch",
            filename,
        )
        raise HTTPException(
            status_code=400,
            detail=f"File '{filename}' failed security validation. Invalid file signature or content type.",
        )
    
    # Step 2: For images, validate and sanitize with Pillow
    if extension.lower() in ("jpg", "jpeg", "png"):
        try:
            sanitized_content, output_format = validate_and_sanitize_image(
                file_content, extension
            )
            logger.info(
                "File %s sanitized: %s bytes -> %s bytes (format: %s)",
                filename,
                len(file_content),
                len(sanitized_content),
                output_format,
            )
            return sanitized_content
        except ValueError as exc:
            logger.error("Image validation failed for %s: %s", filename, exc)
            raise HTTPException(
                status_code=400,
                detail=f"File '{filename}' is not a valid image or exceeds size limits.",
            ) from exc
    
    # Step 3: For PDFs, validate by opening with PyMuPDF
    if extension.lower() == "pdf":
        try:
            from utils.file_validation import validate_pdf
            validate_pdf(file_content)
            logger.info("PDF %s validated successfully", filename)
            return file_content
        except ValueError as exc:
            logger.error("PDF validation failed for %s: %s", filename, exc)
            raise HTTPException(
                status_code=400,
                detail=f"File '{filename}' is not a valid PDF or is corrupted.",
            ) from exc
    
    # For other file types, return as-is (magic bytes already validated)
    return file_content


def run_ocr_in_memory(file_content: bytes, original_filename: str) -> Tuple[str, str]:
    """
    Perform OCR on an in-memory file using AWS Textract.
    For images: processes entirely in memory without writing to disk.
    For PDFs: requires temp file (PyMuPDF limitation) but validates first.
    """
    extension = normalize_extension(original_filename)
    
    # For images, process entirely in memory without writing to disk
    if extension.lower() in ("jpg", "jpeg", "png"):
        try:
            from modules.aws_textract import extract_text_from_image_bytes
            lines = extract_text_from_image_bytes(file_content, original_filename)
            text = "\n".join(lines).strip()
            return original_filename, text
        except Exception as exc:
            logger.exception("OCR failed for %s: %s", original_filename, exc)
            raise RuntimeError("OCR processing failed") from exc
    
    # For PDFs, PyMuPDF requires a file path (library limitation)
    # We still validate the file before processing
    tmp_path = None
    try:
        suffix = os.path.splitext(original_filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            tmp.write(file_content)
        text, _ = perform_ocr_on_file(tmp_path, original_filename=original_filename)
        return original_filename, text
    except Exception as exc:
        logger.exception("OCR failed for %s: %s", original_filename, exc)
        raise RuntimeError("OCR processing failed") from exc
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
            except OSError as exc:  # pragma: no cover - defensive
                logger.warning("Failed to delete temporary file %s: %s", tmp_path, exc)


async def extract_structured_data(raw_text: str) -> Dict[str, str]:
    """
    Extract structured data from OCR raw text using Claude 3 model via Bedrock.
    Includes 30-second timeout to prevent hanging.
    """
    if not raw_text.strip():
        # Log detailed error for diagnostics
        logger.error("Empty OCR output provided to LLM extraction.")
        # Raise generic error (details logged separately, not exposed to users)
        raise ValueError("LLM processing failed")

    payload = create_bedrock_model_payload(raw_text)
    try:
        result = await run_blocking_with_timeout(
            process_bedrock_claude_response,
            payload,
            timeout=LLM_TASK_TIMEOUT,
            operation="Bedrock LLM call",
        )
        return result

    except PipelineTimeoutError as exc:
        logger.error("Bedrock LLM call timed out after %s seconds", LLM_TASK_TIMEOUT)
        LLM_FAILURE_COUNTER.inc()
        raise

    except Exception as exc:
        logger.exception("LLM call failed: %s", exc)
        LLM_FAILURE_COUNTER.inc()
        raise


async def _run_ocr_task(content: bytes, filename: str) -> Optional[Tuple[str, str]]:
    """
    Execute OCR in a worker thread with a timeout and error instrumentation.
    """
    try:
        file_name, text = await run_blocking_with_timeout(
            run_ocr_in_memory,
            content,
            filename,
            timeout=OCR_TASK_TIMEOUT,
            operation=f"OCR task for {filename}",
        )
        status = "ocr_success" if text else "ocr_empty"
        record_file_status(status)
        if not text:
            # Log detailed error for diagnostics
            logger.error("OCR produced no text for file: %s", file_name)
            # Raise generic error (file name logged separately, not exposed to users)
            raise RuntimeError("OCR processing failed")
        return file_name, text
    except PipelineTimeoutError as exc:
        logger.error(
            "OCR timed out for %s after %s seconds", filename, OCR_TASK_TIMEOUT
        )
        record_file_status("ocr_timeout")
        raise
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("OCR task failed for %s: %s", filename, exc)
        record_file_status("ocr_failed")
        raise


async def ocr_llm_extraction_pipeline(
    file_payloads: Sequence[Tuple[str, bytes]],
    max_workers: int = MAX_WORKERS,
) -> List[Dict[str, Any]]:
    """
    Process uploaded files by performing concurrent OCR and LLM-based structured data extraction.
    """
    if not file_payloads:
        logger.error("No files to process.")
        return []

    logger.info(
        "Starting to process %s file(s) with up to %s concurrent OCR worker(s).",
        len(file_payloads),
        max_workers,
    )

    semaphore = asyncio.Semaphore(max_workers)

    async def sem_task(payload: Tuple[str, bytes]) -> Optional[Tuple[str, str]]:
        filename, content = payload
        async with semaphore:
            return await _run_ocr_task(content, filename)

    ocr_results_raw = await asyncio.gather(
        *(sem_task(payload) for payload in file_payloads),
        return_exceptions=False,
    )
    ocr_results: List[Tuple[str, str]] = [
        result for result in ocr_results_raw if result is not None
    ]

    final_output: List[Dict[str, Any]] = []
    for filename, raw_text in ocr_results:
        logger.info("Processing LLM extraction for %s", filename)
        try:
            structured_data_raw = await extract_structured_data(raw_text)
            structured_data = align_structured_schema(structured_data_raw)
        except PipelineTimeoutError as exc:
            logger.error("LLM extraction timed out for %s: %s", filename, exc)
            record_file_status("llm_timeout")
            raise
        except Exception as exc:
            logger.exception("LLM extraction failed for %s: %s", filename, exc)
            record_file_status("llm_failed")
            raise

        logger.info("LLM extraction completed for %s", filename)

        if DOCUMENT_TYPE_KEY not in structured_data or not structured_data[DOCUMENT_TYPE_KEY]:
            # Log detailed error for diagnostics
            logger.error(
                "Missing '%s' key in structured_data for %s.",
                DOCUMENT_TYPE_KEY,
                filename,
            )
            record_file_status("llm_invalid_output")
            # Raise generic error (details logged separately, not exposed to users)
            raise KeyError("LLM processing failed")

        structured_fields = {
            key: value
            for key, value in structured_data.items()
            if key != DOCUMENT_TYPE_KEY
        }

        if not any(structured_fields.values()):
            # Log detailed error for diagnostics
            logger.error("LLM returned empty structured fields for %s.", filename)
            record_file_status("llm_empty_output")
            # Raise generic error (details logged separately, not exposed to users)
            raise ValueError("LLM processing failed")

        try:
            avg_confidence = calculate_average_confidence(
                structured_fields,
                structured_data[DOCUMENT_TYPE_KEY],
            )
        except ValueError as exc:
            logger.exception(
                "Confidence score calculation failed for %s: %s",
                filename,
                exc,
            )
            record_file_status("confidence_failed")
            raise

        record_file_status("llm_success")

        final_output.append(
            {
                "filename": filename,
                "extractedData": structured_data,
                "totalConfidenceScore": avg_confidence,
            }
        )

    logger.info("Processing completed for %s file(s).", len(final_output))
    return final_output


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.get("/")
async def root():
    """
    Root endpoint to confirm the API is running.
    """
    return {"message": "Passport OCR + Claude-3-Haiku API is live."}


@app.get("/healthz")
async def health_check():
    """
    Health check endpoint with runtime metrics.
    """
    uptime = time.monotonic() - APP_START_TIME
    return {
        "status": "ok",
        "uptime_seconds": round(uptime, 2),
        "textract_client_ready": textract_health(),
        "bedrock_client_ready": bedrock_health(),
        "elasticsearch": elasticsearch_health(),
        "active_requests": ACTIVE_PIPELINES._value.get(),  # pylint: disable=protected-access
    }


@app.post("/extract-passport-data")
@limiter.limit(f"{RATE_LIMIT_REQUESTS}/{RATE_LIMIT_PERIOD}")
async def process_passport_images(request: Request, files: List[UploadFile] = File(...)):
    """
    Upload passport image(s), perform AWS Textract OCR and Claude-3-Haiku extraction,
    then return structured JSON data.
    """
    logger.info(
        "Received files from %s: %s",
        getattr(request.client, "host", "unknown"),
        [file.filename for file in files],
    )
    if not files:
        record_request_outcome("validation_error")
        return error_response(request, 400, "No files uploaded.")

    if len(files) > MAX_UPLOAD_FILES:
        record_request_outcome("validation_error")
        return error_response(
            request,
            400,
            f"Too many files uploaded. Maximum allowed is {MAX_UPLOAD_FILES}.",
        )

    valid_files = [f for f in files if is_valid_file(f)]
    if not valid_files:
        record_request_outcome("validation_error")
        return error_response(
            request,
            400,
            f"No valid files uploaded. Allowed extensions: {ALLOWED_EXTENSIONS_DISPLAY}.",
        )

    invalid_count = len(files) - len(valid_files)
    for _ in range(invalid_count):
        record_file_status("invalid_extension")

    try:
        file_payloads: List[Tuple[str, bytes]] = []
        total_size = 0

        for upload in valid_files:
            # Read file into memory
            data = await read_file_with_limits(upload)
            
            # Get extension and expected MIME type
            normalized_ext = normalize_extension(upload.filename or "")
            expected_mime = ALLOWED_MIME_TYPES.get(normalized_ext)
            
            # Validate and sanitize file (magic bytes, MIME detection, image re-encoding)
            try:
                sanitized_data = await run_blocking_with_timeout(
                    validate_and_sanitize_file,
                    data,
                    upload.filename or "unknown",
                    normalized_ext,
                    expected_mime or "",
                    timeout=10.0,  # 10 second timeout for validation
                    operation=f"File validation for {upload.filename}",
                )
            except PipelineTimeoutError:
                logger.error("File validation timed out for %s", upload.filename)
                record_request_outcome("validation_error")
                return error_response(
                    request,
                    400,
                    f"File validation timed out for '{upload.filename}'. File may be corrupted or too large.",
                )
            except HTTPException as exc:
                raise exc  # handled after outer try
            except Exception as exc:
                logger.error("File validation failed for %s: %s", upload.filename, exc)
                record_request_outcome("validation_error")
                raise HTTPException(
                    status_code=400,
                    detail=f"File '{upload.filename}' failed security validation.",
                ) from exc
            
            # Use sanitized data for size calculation
            total_size += len(sanitized_data)
            if total_size > MAX_TOTAL_UPLOAD_BYTES:
                record_request_outcome("validation_error")
                return error_response(
                    request,
                    400,
                    f"Total upload size exceeds {MAX_TOTAL_UPLOAD_MB} MB.",
                )
            file_payloads.append((upload.filename, sanitized_data))
            await upload.close()

        with pipeline_timer():
            results = await ocr_llm_extraction_pipeline(file_payloads)

        record_request_outcome("success")
        return success_response(request, results)
    except PipelineTimeoutError as exc:
        logger.error("Pipeline timed out: %s", exc, exc_info=True)
        record_request_outcome("timeout")
        return error_response(
            request,
            504,
            "Processing timed out. Please try again with smaller files or fewer files.",
        )
    except HTTPException as exc:
        detail = exc.detail
        if isinstance(detail, str):
            message = detail
            response_payload = None
        else:
            message = "Request failed."
            response_payload = detail
        record_request_outcome("error")
        return error_response(
            request,
            exc.status_code,
            message,
            response_payload,
        )
    except (RuntimeError, ValueError, KeyError) as exc:
        # Log full error details for diagnostics (not exposed to users)
        logger.error("Pipeline failure: %s", exc, exc_info=True)
        record_request_outcome("error")
        # Return generic error message to users (diagnostics stored separately in logs)
        return error_response(
            request,
            500,
            "An internal error occurred while processing your request. Please try again later.",
        )
    except Exception as exc:
        # Log full error details for diagnostics (not exposed to users)
        logger.exception("Pipeline error: %s", exc)
        record_request_outcome("error")
        # Return generic error message to users (diagnostics stored separately in logs)
        return error_response(
            request,
            500,
            "An internal error occurred while processing your request. Please try again later.",
        )


# ----------------------------------------------------------------------
# Entrypoint
# ----------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
