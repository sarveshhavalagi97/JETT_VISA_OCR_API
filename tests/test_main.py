"""
Unit tests for main FastAPI application and helper functions.
"""

import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from main import (
    PipelineTimeoutError,
    align_structured_schema,
    app,
    is_valid_file,
    normalize_extension,
    normalize_schema_field,
    run_blocking_with_timeout,
)


@pytest.fixture
def client():
    """Create a test client for FastAPI app."""
    return TestClient(app)


class TestNormalizeExtension:
    """Tests for normalize_extension function."""

    def test_normalize_extension_jpg(self):
        """Test normalizing .jpg extension."""
        assert normalize_extension("test.jpg") == "jpg"

    def test_normalize_extension_png(self):
        """Test normalizing .png extension."""
        assert normalize_extension("test.PNG") == "png"

    def test_normalize_extension_pdf(self):
        """Test normalizing .pdf extension."""
        assert normalize_extension("test.PDF") == "pdf"

    def test_normalize_extension_empty_filename(self):
        """Test normalizing empty filename."""
        assert normalize_extension("") == ""

    def test_normalize_extension_no_extension(self):
        """Test normalizing filename without extension."""
        assert normalize_extension("test") == ""

    def test_normalize_extension_multiple_dots(self):
        """Test normalizing filename with multiple dots."""
        assert normalize_extension("test.file.jpg") == "jpg"


class TestNormalizeSchemaField:
    """Tests for normalize_schema_field function."""

    def test_normalize_schema_field_lowercase(self):
        """Test normalizing lowercase field name."""
        result = normalize_schema_field("surname")
        assert result == "surname"

    def test_normalize_schema_field_uppercase(self):
        """Test normalizing uppercase field name."""
        result = normalize_schema_field("SURNAME")
        assert result == "surname"

    def test_normalize_schema_field_mixed_case(self):
        """Test normalizing mixed case field name."""
        result = normalize_schema_field("SurName")
        assert result == "surname"

    def test_normalize_schema_field_with_spaces(self):
        """Test normalizing field name with spaces."""
        result = normalize_schema_field("given name")
        assert result == "givenName"

    def test_normalize_schema_field_empty(self):
        """Test normalizing empty field name."""
        assert normalize_schema_field("") == ""

    def test_normalize_schema_field_unknown(self):
        """Test normalizing unknown field name."""
        result = normalize_schema_field("unknownField")
        assert result == "unknownField"


class TestAlignStructuredSchema:
    """Tests for align_structured_schema function."""

    def test_align_structured_schema_preserves_document_type(self):
        """Test that documentType is preserved in the result."""
        data = {"documentType": "Front Page", "surname": "DOE"}
        result = align_structured_schema(data)
        assert result["documentType"] == "Front Page"
        assert "surname" in result

    def test_align_structured_schema_normalizes_fields(self):
        """Test that field names are normalized."""
        data = {"Surname": "DOE", "Given Name": "JOHN"}
        result = align_structured_schema(data)
        assert "surname" in result
        assert "givenName" in result

    def test_align_structured_schema_empty(self):
        """Test aligning empty schema."""
        result = align_structured_schema({})
        assert result == {}


class TestIsValidFile:
    """Tests for is_valid_file function."""

    def test_is_valid_file_jpg(self):
        """Test valid JPG file with correct MIME type."""
        mock_file = MagicMock()
        mock_file.filename = "test.jpg"
        mock_file.content_type = "image/jpeg"
        assert is_valid_file(mock_file) is True

    def test_is_valid_file_png(self):
        """Test valid PNG file with correct MIME type."""
        mock_file = MagicMock()
        mock_file.filename = "test.png"
        mock_file.content_type = "image/png"
        assert is_valid_file(mock_file) is True

    def test_is_valid_file_pdf(self):
        """Test valid PDF file with correct MIME type."""
        mock_file = MagicMock()
        mock_file.filename = "test.pdf"
        mock_file.content_type = "application/pdf"
        assert is_valid_file(mock_file) is True

    def test_is_valid_file_invalid_extension(self):
        """Test invalid file extension."""
        mock_file = MagicMock()
        mock_file.filename = "test.txt"
        assert is_valid_file(mock_file) is False

    def test_is_valid_file_no_filename(self):
        """Test file with no filename."""
        mock_file = MagicMock()
        mock_file.filename = None
        assert is_valid_file(mock_file) is False

    def test_is_valid_file_empty_filename(self):
        """Test file with empty filename."""
        mock_file = MagicMock()
        mock_file.filename = ""
        assert is_valid_file(mock_file) is False


class TestRunBlockingWithTimeout:
    """Tests for run_blocking_with_timeout function."""

    @pytest.mark.asyncio
    async def test_run_blocking_with_timeout_success(self):
        """Test successful execution within timeout."""
        def blocking_func(x, y):
            return x + y

        result = await run_blocking_with_timeout(
            blocking_func, 2, 3, timeout=1.0, operation="test"
        )
        assert result == 5

    @pytest.mark.asyncio
    async def test_run_blocking_with_timeout_timeout_error(self):
        """Test timeout error is raised."""
        import time

        def blocking_func():
            time.sleep(2)
            return "done"

        with pytest.raises(PipelineTimeoutError, match="timed out"):
            await run_blocking_with_timeout(
                blocking_func, timeout=0.1, operation="test"
            )


class TestRootEndpoint:
    """Tests for root endpoint."""

    def test_root_endpoint(self, client):
        """Test root endpoint returns correct message."""
        response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()
        assert "live" in response.json()["message"].lower()


class TestHealthEndpoint:
    """Tests for health check endpoint."""

    def test_health_endpoint(self, client):
        """Test health endpoint returns correct structure."""
        response = client.get("/healthz")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "uptime_seconds" in data
        assert "textract_client_ready" in data
        assert "bedrock_client_ready" in data
        assert "active_requests" in data


class TestExtractPassportDataEndpoint:
    """Tests for extract-passport-data endpoint."""

    def test_extract_passport_data_no_files(self, client):
        """Test endpoint with no files uploaded."""
        response = client.post("/extract-passport-data", files=[])
        # FastAPI returns 422 for missing required fields (files parameter is required)
        # This is correct behavior - FastAPI validates before our endpoint code runs
        assert response.status_code == 422
    
    @patch("main.validate_and_sanitize_file")
    @patch("main.ocr_llm_extraction_pipeline")
    @patch("main.read_file_with_limits")
    @patch("main.is_valid_file")
    def test_extract_passport_data_success(
        self, mock_is_valid, mock_read_file, mock_pipeline,mock_validate, client
    ):
        """Test successful passport data extraction."""
        # Create a temporary image file
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"fake image content")
            tmp_path = tmp.name

        try:
            mock_is_valid.return_value = True
            mock_read_file.return_value = b"fake content"
            mock_validate.return_value = b"fake content"
            mock_pipeline.return_value = [
                {
                    "filename": "test.jpg",
                    "extractedData": {
                        "documentType": "Front Page",
                        "surname": {"value": "DOE", "confidenceScore": 1.0},
                    },
                    "totalConfidenceScore": 1.0,
                }
            ]

            with open(tmp_path, "rb") as f:
                response = client.post(
                    "/extract-passport-data",
                    files=[("files", ("test.jpg", f, "image/jpeg"))],
                )

            assert response.status_code == 200
            data = response.json()
            # Response structure: {"context": {...}, "response": [...], "error": false}
            assert isinstance(data, dict)
            assert "response" in data
            assert isinstance(data["response"], list)
            assert len(data["response"]) > 0
        finally:
            os.unlink(tmp_path)

    def test_extract_passport_data_invalid_extension(self, client):
        """Test endpoint with invalid file extension."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"fake content")
            tmp_path = tmp.name

        try:
            with open(tmp_path, "rb") as f:
                response = client.post(
                    "/extract-passport-data",
                    files=[("files", ("test.txt", f, "text/plain"))],
                )

            assert response.status_code == 400
        finally:
            os.unlink(tmp_path)

    @patch("main.MAX_UPLOAD_FILES", 2)
    @patch("main.is_valid_file")
    def test_extract_passport_data_too_many_files(self, mock_is_valid, client):
        """Test endpoint with too many files."""
        mock_is_valid.return_value = True
        files = []
        temp_files = []
        try:
            for i in range(3):
                tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                tmp.write(b"fake content")
                tmp.close()
                temp_files.append(tmp.name)
                files.append(("files", (f"test{i}.jpg", open(tmp.name, "rb"), "image/jpeg")))

            response = client.post("/extract-passport-data", files=files)
            assert response.status_code == 400
        finally:
            for _, (_, f, _) in files:
                f.close()
            for tmp_path in temp_files:
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass

