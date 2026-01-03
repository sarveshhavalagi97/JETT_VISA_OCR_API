"""
AWS Textract OCR Module
=======================

This module converts PDF or image files into PNG bytes and performs Optical Character Recognition (OCR) using AWS Textract.
It supports multi-page PDFs and uses concurrent processing to speed up the OCR by handling multiple PDF pages in parallel with a configurable number of worker threads.

Features:
=========
- Converts single or multi-page PDFs to PNG image bytes suitable for OCR
- Extracts text from images or individual PDF pages using AWS Textract
- Concurrently processes PDF pages using ThreadPoolExecutor for faster throughput
- Detailed logging and error handling for file access, Textract API failures, and PDF processing errors
"""


import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, List, Optional, Tuple

import boto3
import fitz
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, EndpointConnectionError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential, before_sleep

from utils.log import logger
from utils.metrics import OCR_FAILURE_COUNTER, OCR_RETRY_COUNTER
from config.settings import TEXTRACT_TIMEOUT, GLOBAL_MAX_RETRIES, GLOBAL_BACKOFF_SECONDS, GLOBAL_BACKOFF_MAX_SECONDS

TextractClientFactory = Callable[[], boto3.client]
_textract_client_factory: Optional[TextractClientFactory] = None
_textract_client: Optional[boto3.client] = None



def _log_retry(retry_state) -> None:
    attempt_number = retry_state.attempt_number
    OCR_RETRY_COUNTER.inc()
    logger.warning(
        "Retrying Textract invocation (attempt %s/%s) due to %s",
        attempt_number,
        GLOBAL_MAX_RETRIES,
        retry_state.outcome.exception() if retry_state.outcome else "unknown error",
    )


def _default_textract_factory() -> boto3.client:
    return boto3.client(
        "textract",
        config=Config(
            read_timeout=TEXTRACT_TIMEOUT,
            connect_timeout=10,
        ),
    )


def configure_textract_client_factory(factory: TextractClientFactory) -> None:
    """
    Override the global Textract client factory (primarily for testing).
    """
    global _textract_client_factory, _textract_client
    _textract_client_factory = factory
    _textract_client = None
    logger.info("Textract client factory updated.")


def get_textract_client() -> boto3.client:
    global _textract_client
    if _textract_client is None:
        factory = _textract_client_factory or _default_textract_factory
        _textract_client = factory()
        logger.info("Textract client ready with timeout.")
    return _textract_client


def set_textract_client(client: boto3.client) -> None:
    """
    Directly inject a Textract client instance (useful for tests).
    """
    global _textract_client
    _textract_client = client

def file_to_png_bytes(file_path: str, page_idx: int = 0, dpi: int = 200) -> bytes:
    """
    Convert a PDF page or image file to PNG bytes for Textract OCR.

    Args:
        file_path (str): Path to the PDF or image file.
        page_idx (int): Zero-based PDF page index to convert (ignored for images).
        dpi (int): DPI resolution for rendering PDF pages (default 200).

    Returns:
        bytes: PNG image bytes for processing.
    """
    try:
        ext = file_path.lower().split(".")[-1]
        if ext in ("png", "jpg", "jpeg"):
            with open(file_path, "rb") as f:
                logger.debug(f"Reading image file directly: {file_path}")
                return f.read()

        doc = fitz.open(file_path)
        if page_idx >= len(doc):
            logger.warning(f"Page index {page_idx} out of range for {file_path}")
            doc.close()
            return b""

        page = doc.load_page(page_idx)
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        png_data = pix.tobytes("png")
        doc.close()
        logger.debug(f"Converted page {page_idx} to PNG bytes for {file_path}")
        return png_data

    except Exception as e:
        logger.error(f"Failed to convert file to PNG: {file_path} (page {page_idx}) - {e}")
        return b""


def extract_text_from_image_bytes(image_bytes: bytes, original_filename: str = None) -> List[str]:
    """
    Perform OCR on image bytes directly without writing to filesystem.

    Args:
        image_bytes (bytes): Image content as bytes (JPEG/PNG).
        original_filename (str, optional): Original filename for logging.

    Returns:
        List[str]: Extracted text lines from the image.
    """
    try:
        if not image_bytes:
            logger.warning(f"No image data for file {original_filename or 'unknown'}")
            return []

        response = _detect_document_text(Document={"Bytes": image_bytes})

        lines = [block["Text"] for block in response.get("Blocks", []) if block.get("BlockType") == "LINE"]

        logger.info(f"OCR success for file {original_filename or 'unknown'} with {len(lines)} lines")
        return lines

    except (BotoCoreError, ClientError, EndpointConnectionError) as aws_err:
        # Log full error details for diagnostics (not exposed to users)
        logger.error(
            "AWS Textract failed for file %s: %s",
            original_filename or "unknown",
            aws_err,
            exc_info=True,
        )
        OCR_FAILURE_COUNTER.inc()
        # Sanitize error message - don't expose AWS error details to users
        raise RuntimeError("OCR processing failed") from aws_err
    except Exception as e:
        # Log full error details for diagnostics (not exposed to users)
        logger.error(
            "OCR processing failed for file %s: %s",
            original_filename or "unknown",
            e,
            exc_info=True,
        )
        OCR_FAILURE_COUNTER.inc()
        # Sanitize error message - don't expose internal error details to users
        raise RuntimeError("OCR processing failed") from e


def extract_text_from_image_or_pdf_page(file_path: str, page_idx: int, original_filename: str = None) -> List[str]:

    """
        Perform OCR on a specific page or image file using AWS Textract.

        Args:
            file_path (str): Path to the input PDF or image file.
            page_idx (int): Zero-based page index for PDFs.
            original_filename (str, optional): Original filename for logging.

        Returns:
            List[str]: Extracted text lines from the page/image.
    """
    try:
        png_data = file_to_png_bytes(file_path, page_idx)
        if not png_data:
            logger.warning(f"No PNG data for file {original_filename or os.path.basename(file_path)}, page {page_idx}")
            return []

        response = _detect_document_text(Document={"Bytes": png_data})

        lines = [block["Text"] for block in response.get("Blocks", []) if block.get("BlockType") == "LINE"]

        logger.info(f"OCR success for file {original_filename or os.path.basename(file_path)}, page {page_idx} with {len(lines)} lines")
        return lines

    except (BotoCoreError, ClientError, EndpointConnectionError) as aws_err:
        # Log full error details for diagnostics (not exposed to users)
        logger.error(
            "AWS Textract failed for page %s of file %s: %s",
            page_idx,
            original_filename or os.path.basename(file_path),
            aws_err,
            exc_info=True,
        )
        OCR_FAILURE_COUNTER.inc()
        # Sanitize error message - don't expose AWS error details to users
        raise RuntimeError("OCR processing failed") from aws_err
    except Exception as e:
        # Log full error details for diagnostics (not exposed to users)
        logger.error(
            "OCR processing failed for file %s, page %s: %s",
            original_filename or os.path.basename(file_path),
            page_idx,
            e,
            exc_info=True,
        )
        OCR_FAILURE_COUNTER.inc()
        # Sanitize error message - don't expose internal error details to users
        raise RuntimeError("OCR processing failed") from e

def perform_ocr_on_file(file_path: str, max_page_workers: int = 6, original_filename: str = None) -> Tuple[str, float]:

    """
    Perform OCR on a file which can be a single image or multi-page PDF, extracting all text content.

    Args:
        file_path (str): Path to the input file (image or PDF).
        max_page_workers (int): Maximum number of concurrent threads to use for processing PDF pages.
        original_filename (str, optional): Original filename for logging purposes.

    Returns:
        Tuple[str, float]: Combined extracted text from the file and the elapsed processing time in seconds.

    Raises:
        Logs errors and returns appropriate messages if the file is not found or if OCR processing fails.
    """

    if not os.path.isfile(file_path):
        error_msg = f"File not found: {original_filename or os.path.basename(file_path)}"
        logger.error(error_msg)
        return error_msg, 0.0

    filename_to_log = original_filename or os.path.basename(file_path)
    logger.info(f"Starting OCR for file: {filename_to_log}")
    start_time = time.time()

    try:
        # Single-page image handling
        if file_path.lower().endswith((".png", ".jpg", ".jpeg")):
            lines = extract_text_from_image_or_pdf_page(file_path, 0, original_filename=filename_to_log)
            elapsed = time.time() - start_time
            logger.info(f"OCR completed in {elapsed:.2f}s for {filename_to_log}")
            return "\n".join(lines).strip(), elapsed

        doc = fitz.open(file_path)
        total_pages = len(doc)
        doc.close()

        all_lines: List[str] = []
        with ThreadPoolExecutor(max_workers=max_page_workers) as executor:
            future_tasks = [executor.submit(extract_text_from_image_or_pdf_page, file_path, i, filename_to_log) for i in range(total_pages)]
            for future in as_completed(future_tasks):
                try:
                    page_lines = future.result()
                    all_lines.extend(page_lines)
                except Exception as e:
                    logger.error(f"Page processing failed for {filename_to_log}: {e}")
                    raise

        elapsed = time.time() - start_time
        logger.info(f"OCR completed in {elapsed:.2f}s for {filename_to_log}")
        return "\n".join(all_lines).strip(), elapsed

    except Exception as e:
        logger.error(f"Unexpected OCR failure for {filename_to_log}: {e}")
        OCR_FAILURE_COUNTER.inc()
        raise

@retry(
    stop=stop_after_attempt(GLOBAL_MAX_RETRIES),
    wait=wait_exponential(multiplier=GLOBAL_BACKOFF_SECONDS, max=GLOBAL_BACKOFF_MAX_SECONDS),
    retry=retry_if_exception_type((BotoCoreError, ClientError, EndpointConnectionError)),
    reraise=True,
    before_sleep=_log_retry,
)
def _detect_document_text(Document: dict):
    return get_textract_client().detect_document_text(Document=Document)


def textract_health() -> bool:
    """
    Returns True if the Textract client can be instantiated.
    """
    try:
        return get_textract_client() is not None
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Textract health check failed: %s", exc)
        return False
