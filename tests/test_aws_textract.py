"""
Unit tests for AWS Textract OCR module.
"""

import os
import tempfile
from unittest.mock import MagicMock, Mock, patch

import pytest
from botocore.exceptions import BotoCoreError, ClientError, EndpointConnectionError

from modules.aws_textract import (
    configure_textract_client_factory,
    extract_text_from_image_or_pdf_page,
    file_to_png_bytes,
    get_textract_client,
    perform_ocr_on_file,
    set_textract_client,
    textract_health,
)


class TestTextractClient:
    """Tests for Textract client management."""

    def test_get_textract_client(self):
        """Test getting Textract client."""
        client = get_textract_client()
        assert client is not None

    def test_set_textract_client(self):
        """Test setting Textract client."""
        mock_client = MagicMock()
        set_textract_client(mock_client)
        client = get_textract_client()
        assert client == mock_client

    def test_configure_textract_client_factory(self):
        """Test configuring Textract client factory."""
        mock_factory = Mock(return_value=MagicMock())
        configure_textract_client_factory(mock_factory)
        client = get_textract_client()
        assert client is not None

    def test_textract_health(self):
        """Test Textract health check."""
        result = textract_health()
        assert isinstance(result, bool)


class TestFileToPngBytes:
    """Tests for file_to_png_bytes function."""

    def test_file_to_png_bytes_image_file(self):
        """Test converting image file to PNG bytes."""
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"fake image content")
            tmp_path = tmp.name

        try:
            result = file_to_png_bytes(tmp_path)
            assert isinstance(result, bytes)
        finally:
            os.unlink(tmp_path)

    def test_file_to_png_bytes_nonexistent_file(self):
        """Test converting nonexistent file."""
        result = file_to_png_bytes("/nonexistent/file.jpg")
        assert result == b""

    @patch("modules.aws_textract.fitz")
    def test_file_to_png_bytes_pdf(self, mock_fitz):
        """Test converting PDF file to PNG bytes."""
        # Mock PyMuPDF
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_pix = MagicMock()
        mock_pix.tobytes.return_value = b"png_data"
        mock_page.get_pixmap.return_value = mock_pix
        mock_doc.load_page.return_value = mock_page
        mock_doc.__len__.return_value = 1
        mock_fitz.open.return_value = mock_doc

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(b"fake pdf content")
            tmp_path = tmp.name

        try:
            result = file_to_png_bytes(tmp_path, page_idx=0)
            assert isinstance(result, bytes)
        finally:
            os.unlink(tmp_path)
            mock_doc.close.assert_called_once()


class TestExtractTextFromImageOrPdfPage:
    """Tests for extract_text_from_image_or_pdf_page function."""

    @patch("modules.aws_textract._detect_document_text")
    @patch("modules.aws_textract.file_to_png_bytes")
    def test_extract_text_from_image_success(self, mock_file_to_png, mock_detect):
        """Test successful text extraction from image."""
        mock_file_to_png.return_value = b"png_data"
        mock_detect.return_value = {
            "Blocks": [
                {"BlockType": "LINE", "Text": "Line 1"},
                {"BlockType": "LINE", "Text": "Line 2"},
                {"BlockType": "WORD", "Text": "Word"},
            ]
        }

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"fake image")
            tmp_path = tmp.name

        try:
            result = extract_text_from_image_or_pdf_page(tmp_path, 0)
            assert isinstance(result, list)
            assert len(result) == 2
            assert "Line 1" in result
            assert "Line 2" in result
        finally:
            os.unlink(tmp_path)

    @patch("modules.aws_textract.file_to_png_bytes")
    def test_extract_text_from_image_no_png_data(self, mock_file_to_png):
        """Test extraction with no PNG data."""
        mock_file_to_png.return_value = b""

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"fake image")
            tmp_path = tmp.name

        try:
            result = extract_text_from_image_or_pdf_page(tmp_path, 0)
            assert result == []
        finally:
            os.unlink(tmp_path)

    @patch("modules.aws_textract._detect_document_text")
    @patch("modules.aws_textract.file_to_png_bytes")
    def test_extract_text_from_image_aws_error(self, mock_file_to_png, mock_detect):
        """Test extraction with AWS error."""
        mock_file_to_png.return_value = b"png_data"
        mock_detect.side_effect = ClientError(
            {"Error": {"Code": "ThrottlingException"}}, "detect_document_text"
        )

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"fake image")
            tmp_path = tmp.name

        try:
            # After sanitization, AWS errors are wrapped in RuntimeError
            with pytest.raises(RuntimeError, match="OCR processing failed"):
                extract_text_from_image_or_pdf_page(tmp_path, 0)
        finally:
            os.unlink(tmp_path)


class TestPerformOcrOnFile:
    """Tests for perform_ocr_on_file function."""

    def test_perform_ocr_on_file_nonexistent(self):
        """Test OCR on nonexistent file."""
        result, elapsed = perform_ocr_on_file("/nonexistent/file.jpg")
        assert isinstance(result, str)
        assert "not found" in result.lower()
        assert elapsed == 0.0

    @patch("modules.aws_textract.extract_text_from_image_or_pdf_page")
    def test_perform_ocr_on_file_image_success(self, mock_extract):
        """Test successful OCR on image file."""
        mock_extract.return_value = ["Line 1", "Line 2", "Line 3"]

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"fake image content")
            tmp_path = tmp.name

        try:
            text, elapsed = perform_ocr_on_file(tmp_path)
            assert isinstance(text, str)
            assert "Line 1" in text
            assert "Line 2" in text
            assert "Line 3" in text
            assert isinstance(elapsed, float)
            assert elapsed >= 0.0
        finally:
            os.unlink(tmp_path)

    @patch("modules.aws_textract.extract_text_from_image_or_pdf_page")
    @patch("modules.aws_textract.fitz")
    def test_perform_ocr_on_file_pdf_success(self, mock_fitz, mock_extract):
        """Test successful OCR on PDF file."""
        mock_extract.return_value = ["Page 1 Line 1", "Page 1 Line 2"]
        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 2
        mock_fitz.open.return_value = mock_doc

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(b"fake pdf content")
            tmp_path = tmp.name

        try:
            text, elapsed = perform_ocr_on_file(tmp_path)
            assert isinstance(text, str)
            assert isinstance(elapsed, float)
            assert elapsed >= 0.0
            # Should be called for each page
            assert mock_extract.call_count == 2
        finally:
            os.unlink(tmp_path)
            mock_doc.close.assert_called_once()

    @patch("modules.aws_textract.extract_text_from_image_or_pdf_page")
    def test_perform_ocr_on_file_exception(self, mock_extract):
        """Test OCR with exception."""
        mock_extract.side_effect = Exception("OCR failed")

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"fake image content")
            tmp_path = tmp.name

        try:
            with pytest.raises(Exception):
                perform_ocr_on_file(tmp_path)
        finally:
            os.unlink(tmp_path)

