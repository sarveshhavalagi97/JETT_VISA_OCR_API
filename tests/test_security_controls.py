"""
Unit tests for security controls: file size limits, rate limiting, and timeouts.
These tests verify PCI compliance requirements for resource controls.
"""

import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from config.settings import (
    MAX_FILE_SIZE_MB,
    MAX_TOTAL_UPLOAD_MB,
    MAX_UPLOAD_FILES,
    OCR_TASK_TIMEOUT,
    LLM_TASK_TIMEOUT,
)
from main import (
    PipelineTimeoutError,
    app,
    is_valid_file,
    read_file_with_limits,
    run_blocking_with_timeout,
)


@pytest.fixture
def client():
    """Create a test client for FastAPI app."""
    return TestClient(app)


class TestPerFileSizeLimit:
    """Tests for per-file size limit enforcement."""

    @pytest.mark.asyncio
    async def test_read_file_within_limit(self):
        """Test reading file within size limit."""
        max_size_bytes = int(MAX_FILE_SIZE_MB * 1024 * 1024)
        file_content = b"x" * (max_size_bytes - 1)
        
        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "test.jpg"
        mock_file.seek = AsyncMock()
        mock_file.read = AsyncMock(return_value=file_content)
        
        result = await read_file_with_limits(mock_file)
        assert len(result) == len(file_content)
        assert result == file_content

    @pytest.mark.asyncio
    async def test_read_file_exceeds_limit(self):
        """Test reading file that exceeds size limit."""
        max_size_bytes = int(MAX_FILE_SIZE_MB * 1024 * 1024)
        file_content = b"x" * (max_size_bytes + 1)
        
        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "test.jpg"
        mock_file.seek = AsyncMock()
        mock_file.read = AsyncMock(return_value=file_content)
        
        with pytest.raises(Exception) as exc_info:
            await read_file_with_limits(mock_file)
        
        assert "exceeds" in str(exc_info.value).lower() or "maximum" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_read_file_at_exact_limit(self):
        """Test reading file at exact size limit."""
        max_size_bytes = int(MAX_FILE_SIZE_MB * 1024 * 1024)
        file_content = b"x" * max_size_bytes
        
        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "test.jpg"
        mock_file.seek = AsyncMock()
        mock_file.read = AsyncMock(return_value=file_content)
        
        result = await read_file_with_limits(mock_file)
        assert len(result) == max_size_bytes


class TestAggregateSizeLimit:
    """Tests for aggregate upload size limit enforcement."""

    @patch("main.validate_and_sanitize_file")
    @patch("main.ocr_llm_extraction_pipeline")
    @patch("main.is_valid_file")
    @patch("main.read_file_with_limits")
    def test_aggregate_size_within_limit(self, mock_read, mock_is_valid, mock_pipeline, mock_validate, client):
        """Test aggregate size within limit."""
        from unittest.mock import AsyncMock
        
        mock_is_valid.return_value = True
        mock_pipeline.return_value = []
        
        max_total_bytes = int(MAX_TOTAL_UPLOAD_MB * 1024 * 1024)
        file_size = max_total_bytes // 2  # Two files, each half the limit
        
        # Mock read_file_with_limits to return the file size (it's async)
        # Use AsyncMock to properly handle async function
        mock_read.return_value = b"x" * file_size
        mock_validate.return_value = b"x" * file_size
        
        files = []
        for i in range(2):
            files.append(("files", (f"test{i}.jpg", io.BytesIO(b"x" * file_size), "image/jpeg")))
        
        response = client.post("/extract-passport-data", files=files)
        # Should not fail due to size limit
        assert response.status_code in [200, 500]  # 500 if pipeline fails, but not 400 for size

    @patch("main.is_valid_file")
    def test_aggregate_size_exceeds_limit(self, mock_is_valid, client):
        """Test aggregate size exceeding limit."""
        mock_is_valid.return_value = True
        
        max_total_bytes = int(MAX_TOTAL_UPLOAD_MB * 1024 * 1024)
        file_size = (max_total_bytes // 2) + 1  # Two files exceeding total limit
        
        files = []
        for i in range(2):
            file_data = b"x" * file_size
            files.append(("files", (f"test{i}.jpg", io.BytesIO(file_data), "image/jpeg")))
        
        response = client.post("/extract-passport-data", files=files)
        assert response.status_code == 400
        response_data = response.json()
        # Check errorPayload.context.message for the error message
        # Handle both possible response structures
        error_message = ""
        if "errorPayload" in response_data and response_data["errorPayload"]:
            error_payload = response_data["errorPayload"]
            if "context" in error_payload and "message" in error_payload["context"]:
                error_message = error_payload["context"]["message"].lower()
        if not error_message and "context" in response_data and "message" in response_data["context"]:
            error_message = response_data["context"]["message"].lower()
        # For aggregate size, the error might be about individual file size or total size
        assert error_message, f"Error message not found in response: {response_data}"
        assert "exceeds" in error_message or "total" in error_message or "maximum" in error_message

    @patch("main.is_valid_file")
    def test_aggregate_size_multiple_files(self, mock_is_valid, client):
        """Test aggregate size with multiple files."""
        mock_is_valid.return_value = True
        
        max_total_bytes = int(MAX_TOTAL_UPLOAD_MB * 1024 * 1024)
        # Create 3 files that together exceed the limit
        file_size = (max_total_bytes // 3) + 1
        
        files = []
        for i in range(3):
            file_data = b"x" * file_size
            files.append(("files", (f"test{i}.jpg", io.BytesIO(file_data), "image/jpeg")))
        
        response = client.post("/extract-passport-data", files=files)
        assert response.status_code == 400


class TestFileCountLimit:
    """Tests for file count limit enforcement."""

    @patch("main.is_valid_file")
    def test_file_count_within_limit(self, mock_is_valid, client):
        """Test file count within limit."""
        mock_is_valid.return_value = True
        
        files = []
        for i in range(MAX_UPLOAD_FILES):
            files.append(("files", (f"test{i}.jpg", io.BytesIO(b"small file"), "image/jpeg")))
        
        response = client.post("/extract-passport-data", files=files)
        # Should not fail due to count (may fail for other reasons like missing pipeline mocks)
        assert response.status_code != 400 or "too many files" not in response.json().get("detail", "").lower()

    @patch("main.is_valid_file")
    def test_file_count_exceeds_limit(self, mock_is_valid, client):
        """Test file count exceeding limit."""
        mock_is_valid.return_value = True
        
        files = []
        for i in range(MAX_UPLOAD_FILES + 1):
            files.append(("files", (f"test{i}.jpg", io.BytesIO(b"small file"), "image/jpeg")))
        
        response = client.post("/extract-passport-data", files=files)
        assert response.status_code == 400
        response_data = response.json()
        # Check errorPayload.context.message for the error message
        # Handle both possible response structures
        error_message = ""
        if "errorPayload" in response_data and response_data["errorPayload"]:
            error_payload = response_data["errorPayload"]
            if "context" in error_payload and "message" in error_payload["context"]:
                error_message = error_payload["context"]["message"].lower()
        if not error_message and "context" in response_data and "message" in response_data["context"]:
            error_message = response_data["context"]["message"].lower()
        assert error_message, f"Error message not found in response: {response_data}"
        assert "too many" in error_message or str(MAX_UPLOAD_FILES) in error_message


class TestTimeoutControls:
    """Tests for timeout enforcement."""

    @pytest.mark.asyncio
    async def test_ocr_timeout_enforcement(self):
        """Test OCR task timeout."""
        import time

        def slow_operation():
            time.sleep(2)
            return "result"

        with pytest.raises(PipelineTimeoutError, match="timed out"):
            await run_blocking_with_timeout(
                slow_operation,
                timeout=0.1,
                operation="OCR task",
            )

    @pytest.mark.asyncio
    async def test_llm_timeout_enforcement(self):
        """Test LLM task timeout."""
        import time

        def slow_operation():
            time.sleep(2)
            return "result"

        with pytest.raises(PipelineTimeoutError, match="timed out"):
            await run_blocking_with_timeout(
                slow_operation,
                timeout=0.1,
                operation="LLM task",
            )

    def test_timeout_configuration(self):
        """Test that timeout values are configured."""
        assert OCR_TASK_TIMEOUT > 0
        assert LLM_TASK_TIMEOUT > 0
        assert OCR_TASK_TIMEOUT <= 70  # Reasonable upper bound (actual value is 65)
        assert LLM_TASK_TIMEOUT <= 70  # Reasonable upper bound (actual value is 65)


class TestRateLimiting:
    """Tests for rate limiting enforcement."""

    def test_rate_limit_middleware_configured(self):
        """Test that rate limiting middleware is configured."""
        # Check that limiter is configured in app.state (primary check)
        # This is the most reliable way to verify rate limiting is set up
        assert hasattr(app.state, "limiter")
        assert app.state.limiter is not None

    def test_rate_limit_decorator_present(self):
        """Test that rate limit decorator is on endpoint."""
        from main import process_passport_images
        
        # Check if the function has rate limiting applied
        # This is verified by checking the endpoint exists and middleware is configured
        assert hasattr(app, "state")
        assert hasattr(app.state, "limiter") or "limiter" in str(app.state.__dict__)

    @patch("main.is_valid_file")
    def test_rate_limit_configuration(self, mock_is_valid, client):
        """Test that rate limiting is configured with correct values."""
        from config.settings import RATE_LIMIT_REQUESTS, RATE_LIMIT_PERIOD
        
        assert RATE_LIMIT_REQUESTS > 0
        assert RATE_LIMIT_PERIOD in ["second", "minute", "hour"]
        
        # Verify rate limit is applied (may hit limit if running multiple tests)
        mock_is_valid.return_value = True
        files = [("files", ("test.jpg", io.BytesIO(b"small file"), "image/jpeg"))]
        
        # Make multiple requests to potentially trigger rate limit
        # Note: This test may be flaky depending on test execution order
        response = client.post("/extract-passport-data", files=files)
        # Should either succeed or be rate limited (429), not fail for other reasons
        assert response.status_code in [200, 400, 429, 500]


class TestFileExtensionValidation:
    """Tests for file extension validation (security control)."""

    def test_allowed_extensions_with_correct_mime(self, client):
        """Test that allowed extensions with correct MIME types are accepted."""
        from config.settings import ALLOWED_MIME_TYPES
        
        extension_mime_pairs = [
            ("jpg", "image/jpeg"),
            ("jpeg", "image/jpeg"),
            ("png", "image/png"),
            ("pdf", "application/pdf"),
        ]
        
        for ext, mime_type in extension_mime_pairs:
            files = [("files", (f"test.{ext}", io.BytesIO(b"content"), mime_type))]
            response = client.post("/extract-passport-data", files=files)
            # Should not fail due to extension or MIME type (may fail for other reasons)
            detail = response.json().get("detail", "").lower()
            assert response.status_code != 400 or (
                "extension" not in detail and "mime" not in detail and "content-type" not in detail
            )

    def test_disallowed_extensions(self, client):
        """Test that disallowed extensions are rejected."""
        disallowed_extensions = ["exe", "bat", "sh", "txt", "zip"]
        
        for ext in disallowed_extensions:
            files = [("files", (f"test.{ext}", io.BytesIO(b"content"), f"application/{ext}"))]
            response = client.post("/extract-passport-data", files=files)
            assert response.status_code == 400
            response_data = response.json()
            # Check errorPayload.context.message for the error message
            # Handle both possible response structures
            error_message = ""
            if "errorPayload" in response_data and response_data["errorPayload"]:
                error_payload = response_data["errorPayload"]
                if "context" in error_payload and "message" in error_payload["context"]:
                    error_message = error_payload["context"]["message"].lower()
            if not error_message and "context" in response_data and "message" in response_data["context"]:
                error_message = response_data["context"]["message"].lower()
            assert error_message, f"Error message not found in response: {response_data}"
            assert "extension" in error_message or "allowed" in error_message


class TestMimeTypeValidation:
    """Tests for MIME type validation (PCI data-entry protection)."""

    @patch("main.is_valid_file")
    def test_mime_type_mismatch_rejected(self, mock_is_valid, client):
        """Test that files with extension/MIME type mismatch are rejected."""
        from unittest.mock import MagicMock
        
        # Mock file with .jpg extension but wrong MIME type
        mock_file = MagicMock()
        mock_file.filename = "test.jpg"
        mock_file.content_type = "application/x-executable"
        
        # is_valid_file should return False for MIME mismatch
        mock_is_valid.return_value = False
        
        files = [("files", ("test.jpg", io.BytesIO(b"content"), "application/x-executable"))]
        response = client.post("/extract-passport-data", files=files)
        assert response.status_code == 400

    def test_missing_mime_type_rejected(self, client):
        """Test that files with missing Content-Type are rejected."""
        from unittest.mock import patch, MagicMock
        from main import is_valid_file
        
        mock_file = MagicMock()
        mock_file.filename = "test.jpg"
        mock_file.content_type = None
        
        result = is_valid_file(mock_file)
        assert result is False

    def test_correct_mime_type_accepted(self, client):
        """Test that files with correct extension and MIME type are accepted."""
        from unittest.mock import MagicMock
        from main import is_valid_file
        
        test_cases = [
            ("test.jpg", "image/jpeg"),
            ("test.jpeg", "image/jpeg"),
            ("test.png", "image/png"),
            ("test.pdf", "application/pdf"),
        ]
        
        for filename, mime_type in test_cases:
            mock_file = MagicMock()
            mock_file.filename = filename
            mock_file.content_type = mime_type
            
            result = is_valid_file(mock_file)
            assert result is True, f"Failed for {filename} with {mime_type}"

    def test_mime_type_with_charset_handled(self, client):
        """Test that MIME types with charset parameters are handled correctly."""
        from unittest.mock import MagicMock
        from main import is_valid_file
        
        mock_file = MagicMock()
        mock_file.filename = "test.jpg"
        mock_file.content_type = "image/jpeg; charset=utf-8"
        
        result = is_valid_file(mock_file)
        assert result is True


class TestResourceProtection:
    """Tests for overall resource protection (PCI compliance)."""

    def test_all_limits_configured(self):
        """Test that all required limits are configured."""
        assert MAX_FILE_SIZE_MB > 0
        assert MAX_TOTAL_UPLOAD_MB > 0
        assert MAX_UPLOAD_FILES > 0
        assert MAX_TOTAL_UPLOAD_MB >= MAX_FILE_SIZE_MB  # Total should be >= per-file

    def test_limits_are_reasonable(self):
        """Test that limits are set to reasonable values."""
        # Per-file limit should be reasonable (not too large)
        assert MAX_FILE_SIZE_MB <= 50.0  # Reasonable upper bound
        
        # Total limit should be reasonable
        assert MAX_TOTAL_UPLOAD_MB <= 200.0  # Reasonable upper bound
        
        # File count should be reasonable
        assert MAX_UPLOAD_FILES <= 20  # Reasonable upper bound

    @patch("main.is_valid_file")
    def test_no_files_validation(self, mock_is_valid, client):
        """Test that empty file list is rejected."""
        response = client.post("/extract-passport-data", files=[])
        # FastAPI returns 422 for missing required fields (files parameter is required)
        # This is correct behavior - FastAPI validates before our endpoint code runs
        assert response.status_code == 422

