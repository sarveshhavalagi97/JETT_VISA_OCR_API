"""
Static application settings.

All configuration values are declared directly in this module so the service
does not depend on any `.env` file or external environment variables.
Update the values below to match your deployment.
"""

# Timeout settings (seconds)
BEDROCK_TIMEOUT = 60
TEXTRACT_TIMEOUT = 60
OCR_TASK_TIMEOUT = 65
LLM_TASK_TIMEOUT = BEDROCK_TIMEOUT + 5

# Retry / backoff controls
GLOBAL_MAX_RETRIES = 3
GLOBAL_BACKOFF_SECONDS = 0.5
GLOBAL_BACKOFF_MAX_SECONDS = 8.0

# Upload safeguards
MAX_UPLOAD_FILES = 5
MAX_FILE_SIZE_MB = 10.0
MAX_TOTAL_UPLOAD_MB = 40.0
ALLOWED_EXTENSIONS = frozenset(
    {ext.lstrip(".").lower() for ext in ("jpg", "jpeg", "png", "pdf")}
)

# MIME type mapping for PCI data-entry protection
# Maps file extensions to their expected MIME types
ALLOWED_MIME_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "pdf": "application/pdf",
}

# Rate limiting
RATE_LIMIT_REQUESTS = 30
RATE_LIMIT_PERIOD = "minute"

# Metrics
METRIC_NAMESPACE = "passport_pipeline"

# Schema keys
DOCUMENT_TYPE_KEY = "documentType"
