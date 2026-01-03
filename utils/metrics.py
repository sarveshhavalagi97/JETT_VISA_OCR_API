"""
Prometheus metrics helpers for the Passport OCR + LLM pipeline.

All metrics are registered in the default Prometheus registry so that the
`/metrics` endpoint and Instrumentator can scrape them.
"""

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator
from prometheus_client import Counter, Gauge, Histogram
from config.settings import METRIC_NAMESPACE


REQUEST_COUNTER = Counter(
    f"{METRIC_NAMESPACE}_requests_total",
    "Total number of requests processed by outcome.",
    labelnames=["outcome"],
)

FILES_PROCESSED_COUNTER = Counter(
    f"{METRIC_NAMESPACE}_files_total",
    "Number of files processed grouped by status.",
    labelnames=["status"],
)

FILE_SIZE_BYTES = Histogram(
    f"{METRIC_NAMESPACE}_file_size_bytes",
    "Distribution of uploaded file sizes in bytes.",
    buckets=(50_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000, 20_000_000, float("inf")),
)

PIPELINE_DURATION = Histogram(
    f"{METRIC_NAMESPACE}_pipeline_duration_seconds",
    "End-to-end processing time for a request in seconds.",
    buckets=(0.5, 1, 2, 5, 10, 30, 60, 120, float("inf")),
)

OCR_FAILURE_COUNTER = Counter(
    f"{METRIC_NAMESPACE}_ocr_failures_total",
    "Number of OCR failures observed.",
)

LLM_FAILURE_COUNTER = Counter(
    f"{METRIC_NAMESPACE}_llm_failures_total",
    "Number of LLM extraction failures observed.",
)

OCR_RETRY_COUNTER = Counter(
    f"{METRIC_NAMESPACE}_ocr_retries_total",
    "Number of OCR retry attempts made.",
)

LLM_RETRY_COUNTER = Counter(
    f"{METRIC_NAMESPACE}_llm_retries_total",
    "Number of LLM retry attempts made.",
)

ACTIVE_PIPELINES = Gauge(
    f"{METRIC_NAMESPACE}_active_requests",
    "Number of active pipeline executions.",
)


def record_request_outcome(outcome: str) -> None:
    REQUEST_COUNTER.labels(outcome=outcome).inc()


def record_file_status(status: str) -> None:
    FILES_PROCESSED_COUNTER.labels(status=status).inc()


@contextmanager
def pipeline_timer() -> Iterator[None]:
    start = perf_counter()
    ACTIVE_PIPELINES.inc()
    try:
        yield
    finally:
        duration = perf_counter() - start
        PIPELINE_DURATION.observe(duration)
        ACTIVE_PIPELINES.dec()


