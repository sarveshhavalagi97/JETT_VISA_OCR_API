# Passport OCR & Structured Data Extraction API

This service accepts passport images/PDFs, performs OCR with **AWS Textract**, and extracts structured fields with **Claude 3 (Bedrock)**. Enterprise safeguards (rate limiting, upload caps, retries, metrics, logging) keep the pipeline resilient. Built with **PCI compliance** and **security best practices** in mind.

---

## 🚀 Key Features

- **Async FastAPI pipeline** with concurrent OCR + LLM execution
- **Security & Compliance:**
  - File validation: extension whitelist (frozenset), MIME type verification, magic bytes validation
  - Per-file and aggregate size limits, max file count enforcement
  - Sanitized error messages (no information leakage to users)
  - Full diagnostic logging (stack traces stored separately from user responses)
  - Image sanitization (re-encoding to strip metadata and hidden payloads)
  - PDF validation to prevent corrupted file processing
- **Rate Limiting & Resource Controls:**
  - SlowAPI rate limiting (30 requests/minute configurable)
  - Timeout guards for OCR (65s) and LLM (70s) operations
  - Per-file size limit (10 MB) and aggregate limit (40 MB)
  - Maximum file count limit (5 files per request)
- **Observability:**
  - Prometheus metrics (`/metrics` endpoint)
  - Structured health reporting from `/healthz`
  - Centralized request/response logging with middleware-issued request IDs
  - ElasticSearch/APM integration for distributed tracing
- **Resilience:**
  - Exponential-backoff retries with timeout guards for Textract and Bedrock
  - Comprehensive error handling with sanitized user-facing messages
  - Retry logic for transient AWS service failures

---

## 📂 File Structure

```
├── main.py                       # FastAPI entry point + routes + error handling
├── config/
│   ├── settings.py               # Static configuration values (limits, timeouts, rate limits)
│   ├── passport_fields.py        # Ordered list of passport fields
│   └── jett_config.py            # Deployment secrets (Model IDs, Elastic credentials, etc.)
├── modules/
│   ├── aws_textract.py           # Textract helpers + retries/metrics + sanitized errors
│   ├── data_formating.py         # Bedrock payload + parsing + retries + sanitized errors
│   └── confident_score.py        # Confidence aggregation helpers
├── prompt/prompt.py              # System prompt for Claude
├── utils/
│   ├── log.py                    # ElasticSearch-backed logger singleton + APM integration
│   ├── middleware_log.py         # Request/response logging middleware + payload sanitization
│   ├── metrics.py                # Prometheus counters / histograms
│   └── file_validation.py        # File validation (magic bytes, MIME detection, image sanitization)
├── tests/                        # Comprehensive unit test suite
│   ├── test_main.py              # Main API endpoint tests
│   ├── test_aws_textract.py      # OCR module tests
│   ├── test_data_formating.py    # Bedrock/LLM module tests
│   ├── test_confident_score.py   # Confidence calculation tests
│   ├── test_security_controls.py # Security & compliance tests
│   ├── test_passport_fields.py   # Configuration tests
│   └── conftest.py               # Shared test fixtures
└── requirements.txt
```

---

## 🛠 Setup

Required python 3.12

```bash
python -m venv ocr
ocr\Scripts\activate            # Windows
source ocr/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

### Configure AWS + Bedrock
Open `config/settings.py` and update:

- `MODEL_ID` – Bedrock model identifier (e.g. `anthropic.claude-3-haiku-20240307-v1:0`)
- Any timeout, retry, upload, or rate-limit values needed for your environment

Set AWS credentials/region using standard SDK methods (environment variables, shared credentials file, IAM role, etc.). No `.env` file is required.

---

## ▶️ Running the API

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Endpoints:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Health: `http://localhost:8000/healthz`
- Metrics: `http://localhost:8000/metrics`

### Upload Example (cURL)
```bash
curl -X POST "http://localhost:8000/extract-passport-data" \
  -F "files=@passport_front.jpg" \
  -F "files=@passport_back.jpg"
```

Pipeline flow for `/extract-passport-data`:
1. **Validation Phase:**
   - Validate upload count (max 5 files)
   - Validate file extensions (whitelist: jpg, jpeg, png, pdf)
   - Validate MIME types match extensions
   - Check per-file size limit (10 MB)
   - Check aggregate size limit (40 MB)
2. **File Security Validation:**
   - Verify magic bytes (file signatures)
   - Detect actual MIME type from content
   - For images: validate with Pillow, check dimensions, re-encode to strip metadata
   - For PDFs: validate with PyMuPDF to ensure file integrity
3. **OCR Processing:**
   - Load each file into memory
   - Run OCR concurrently (async semaphore, max 3 workers)
   - AWS Textract with exponential-backoff retries and timeout guards (65s)
   - Errors are sanitized (generic "OCR processing failed" message)
4. **LLM Extraction:**
   - Feed OCR text into Bedrock (Claude 3 Haiku)
   - Exponential-backoff retries and timeout guards (70s)
   - Schema alignment with canonical field names
   - Errors are sanitized (generic "LLM processing failed" message)
5. **Response:**
   - Return structured JSON with:
     - Original filename
     - Normalized structured data (including `documentType`)
     - Average confidence score
   - All errors return generic messages (detailed diagnostics logged separately)

---

## 📊 Observability & Logging

### Metrics & Monitoring
- **Prometheus Metrics** (`/metrics` endpoint):
  - Request counters by outcome (success, error, timeout, rate_limited)
  - File processing counters by status
  - File size distribution histogram
  - Pipeline duration histogram
  - OCR/LLM failure and retry counters
  - Active pipeline gauge

- **Health Endpoint** (`/healthz`):
  - Service uptime
  - Textract client readiness
  - Bedrock client readiness
  - Elasticsearch/APM health
  - Active request count

### Logging
- **Request/Response Logging:**
  - `utils.middleware_log.LoggingMiddleware` attaches unique request IDs
  - Logs request metadata (method, path, client IP)
  - Captures and logs response payloads (truncated to 2000 chars)
  - Sensitive fields (passport numbers, dates, addresses) are sanitized in logs
  - Request IDs included in response headers (`X-Request-ID`)

- **Error Logging:**
  - Full stack traces logged with `exc_info=True` for diagnostics
  - Detailed error messages logged (not exposed to users)
  - Error correlation via request IDs
  - Separate diagnostic channel from user-facing error messages

- **ElasticSearch/APM Integration:**
  - `utils.log.ElasticSearchHandler` streams logs to Elastic cluster
  - Elastic APM integration for distributed tracing
  - Handler duplication prevented even on hot reloads
  - Structured logging with request context

---

### Test Coverage

The test suite includes **95+ unit tests** covering:

- **Main API Tests** (`test_main.py`):
  - Endpoint functionality (root, health, extract-passport-data)
  - File validation (extension normalization, schema alignment)
  - Error handling and response structure

- **OCR Module Tests** (`test_aws_textract.py`):
  - Textract client management
  - File to PNG conversion
  - OCR text extraction (images and PDFs)
  - Error handling with sanitized messages

- **LLM Module Tests** (`test_data_formating.py`):
  - Bedrock client management
  - Payload creation for different models
  - Response processing and parsing
  - Error handling with sanitized messages

- **Confidence Score Tests** (`test_confident_score.py`):
  - Average confidence calculation for different document types
  - Edge cases (empty fields, missing scores, zero scores)

- **Security Controls Tests** (`test_security_controls.py`):
  - File size limits (per-file and aggregate)
  - File count limits
  - Timeout enforcement
  - Rate limiting configuration
  - File extension and MIME type validation
  - PCI compliance requirements

- **Configuration Tests** (`test_passport_fields.py`):
  - Field list validation
  - Expected field presence

### Running Specific Tests

```bash
# Run all tests
pytest -v

# Run specific test file
pytest tests/test_main.py -v

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test class
pytest tests/test_security_controls.py::TestPerFileSizeLimit -v
```

---

## 🔒 Security Features

### PCI Compliance & Data Protection
- **File Validation:**
  - Extension whitelist (frozenset) prevents arbitrary file types
  - MIME type verification ensures Content-Type matches file content
  - Magic bytes validation detects file type from actual content
  - Image sanitization re-encodes images to strip metadata and hidden payloads
  - PDF validation ensures file integrity before processing

- **Error Handling:**
  - Generic error messages returned to users (no information leakage)
  - Full diagnostic details logged separately with stack traces
  - Sensitive data sanitized in logs (passport numbers, dates, addresses)
  - Request IDs enable error correlation without exposing details

- **Resource Controls:**
  - Rate limiting (30 requests/minute, configurable)
  - Per-file size limit (10 MB)
  - Aggregate upload limit (40 MB)
  - Maximum file count (5 files)
  - Timeout guards prevent resource exhaustion

### Security Best Practices
- No hardcoded credentials (use IAM roles or environment variables)
- Lazy client initialization for AWS services
- Retry logic with exponential backoff for transient failures
- Comprehensive input validation at multiple layers
- Defense in depth with file validation, size limits, and timeouts

---



