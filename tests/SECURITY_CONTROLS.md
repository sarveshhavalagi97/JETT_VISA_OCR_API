# Security Controls Verification

This document verifies that all required security controls for PCI compliance (availability and resource controls) are implemented and tested.

## ✅ Implemented Security Controls

### 1. Per-File Size Limits
**Status:** ✅ **IMPLEMENTED**

- **Location:** `main.py:187-199` - `read_file_with_limits()` function
- **Configuration:** `config/settings.py:22` - `MAX_FILE_SIZE_MB = 10.0`
- **Enforcement:** Files exceeding 10 MB are rejected with HTTP 400
- **Test Coverage:** `tests/test_security_controls.py:TestPerFileSizeLimit`

**Code:**
```python
MAX_FILE_SIZE_BYTES = int(MAX_FILE_SIZE_MB * 1024 * 1024)
data = await upload.read(MAX_FILE_SIZE_BYTES + 1)
if len(data) > MAX_FILE_SIZE_BYTES:
    raise HTTPException(status_code=400, detail=f"File exceeds maximum size...")
```

### 2. Aggregate Upload Size Limits
**Status:** ✅ **IMPLEMENTED**

- **Location:** `main.py:444-456` - `process_passport_images()` endpoint
- **Configuration:** `config/settings.py:23` - `MAX_TOTAL_UPLOAD_MB = 40.0`
- **Enforcement:** Total size of all files in a request exceeding 40 MB is rejected
- **Test Coverage:** `tests/test_security_controls.py:TestAggregateSizeLimit`

**Code:**
```python
total_size = 0
for upload in valid_files:
    data = await read_file_with_limits(upload)
    total_size += len(data)
    if total_size > MAX_TOTAL_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Total upload size exceeds...")
```

### 3. File Count Limits
**Status:** ✅ **IMPLEMENTED**

- **Location:** `main.py:425-430` - `process_passport_images()` endpoint
- **Configuration:** `config/settings.py:21` - `MAX_UPLOAD_FILES = 5`
- **Enforcement:** Requests with more than 5 files are rejected with HTTP 400
- **Test Coverage:** `tests/test_security_controls.py:TestFileCountLimit`

**Code:**
```python
if len(files) > MAX_UPLOAD_FILES:
    raise HTTPException(
        status_code=400,
        detail=f"Too many files uploaded. Maximum allowed is {MAX_UPLOAD_FILES}."
    )
```

### 4. Timeout Controls
**Status:** ✅ **IMPLEMENTED**

- **OCR Timeout:** `config/settings.py:12` - `OCR_TASK_TIMEOUT = 45` seconds
- **LLM Timeout:** `config/settings.py:13` - `LLM_TASK_TIMEOUT = 35` seconds
- **Enforcement:** `main.py:72-88` - `run_blocking_with_timeout()` function
- **Test Coverage:** `tests/test_security_controls.py:TestTimeoutControls`

**Code:**
```python
async def run_blocking_with_timeout(func, *args, timeout, operation):
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(None, func, *args),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        raise PipelineTimeoutError(f"{operation} timed out...")
```

### 5. Rate Limiting
**Status:** ✅ **IMPLEMENTED**

- **Location:** `main.py:90-93, 410` - SlowAPI Limiter configuration
- **Configuration:** `config/settings.py:29-30` - `RATE_LIMIT_REQUESTS = 30` per `RATE_LIMIT_PERIOD = "minute"`
- **Enforcement:** Middleware + decorator on endpoint
- **Test Coverage:** `tests/test_security_controls.py:TestRateLimiting`

**Code:**
```python
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[f"{RATE_LIMIT_REQUESTS}/{RATE_LIMIT_PERIOD}"],
)
app.add_middleware(SlowAPIMiddleware)

@app.post("/extract-passport-data")
@limiter.limit(f"{RATE_LIMIT_REQUESTS}/{RATE_LIMIT_PERIOD}")
async def process_passport_images(...):
    ...
```

### 6. File Extension and MIME Type Validation
**Status:** ✅ **IMPLEMENTED**

- **Location:** `main.py:163-210` - `is_valid_file()` function
- **Configuration:** 
  - `config/settings.py:24-26` - `ALLOWED_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "pdf"})`
  - `config/settings.py:29-34` - `ALLOWED_MIME_TYPES` mapping
- **Enforcement:** Both extension and MIME type must match whitelist (PCI data-entry protection)
- **Test Coverage:** 
  - `tests/test_security_controls.py:TestFileExtensionValidation`
  - `tests/test_security_controls.py:TestMimeTypeValidation`

**Code:**
```python
ALLOWED_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "pdf"})
ALLOWED_MIME_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "pdf": "application/pdf",
}

# Validate extension
if normalized_ext not in ALLOWED_EXTENSIONS:
    return False

# Validate MIME type matches expected type for extension
content_type_base = content_type.split(";")[0].strip()
if content_type_base != ALLOWED_MIME_TYPES.get(normalized_ext):
    return False
```

## Security Control Summary

| Control | Status | Limit | Location | Tests |
|---------|--------|-------|----------|--------|
| Per-file size | ✅ | 10 MB | `main.py:187-199` | ✅ |
| Aggregate size | ✅ | 40 MB | `main.py:444-456` | ✅ |
| File count | ✅ | 5 files | `main.py:425-430` | ✅ |
| OCR timeout | ✅ | 45 sec | `main.py:262-268` | ✅ |
| LLM timeout | ✅ | 35 sec | `main.py:238-243` | ✅ |
| Rate limiting | ✅ | 30/min | `main.py:90-93,410` | ✅ |
| Extension validation | ✅ | Whitelist set | `main.py:163-210` | ✅ |
| MIME type validation | ✅ | Extension→MIME map | `main.py:163-210` | ✅ |

## PCI Compliance Requirements Met

✅ **Availability Controls:**
- Rate limiting prevents DoS attacks
- Timeouts prevent resource exhaustion
- File size limits prevent memory exhaustion

✅ **Resource Controls:**
- Per-file limits prevent individual large file attacks
- Aggregate limits prevent multi-file attacks
- File count limits prevent batch attacks
- Extension validation prevents malicious file uploads
- MIME type validation enforces PCI data-entry protections (extension and content-type must match)

## Running Security Tests

```bash
# Run all security control tests
pytest tests/test_security_controls.py -v

# Run specific test class
pytest tests/test_security_controls.py::TestPerFileSizeLimit -v

# Run with coverage
pytest tests/test_security_controls.py --cov=main --cov=config
```

## Configuration

All limits can be adjusted in `config/settings.py`:

```python
MAX_UPLOAD_FILES = 5          # Maximum files per request
MAX_FILE_SIZE_MB = 10.0        # Maximum size per file (MB)
MAX_TOTAL_UPLOAD_MB = 40.0    # Maximum total size per request (MB)
ALLOWED_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "pdf"})  # Whitelist set
ALLOWED_MIME_TYPES = {        # Extension to MIME type mapping
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "pdf": "application/pdf",
}
RATE_LIMIT_REQUESTS = 30      # Requests per period
RATE_LIMIT_PERIOD = "minute"  # Rate limit period
OCR_TASK_TIMEOUT = 45         # OCR timeout (seconds)
LLM_TASK_TIMEOUT = 35         # LLM timeout (seconds)
```

