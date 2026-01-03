"""
Unit tests for Bedrock data formatting module.
"""

from json import JSONDecodeError
from unittest.mock import MagicMock, Mock, patch

import pytest
from botocore.exceptions import BotoCoreError, ClientError, EndpointConnectionError

from modules.data_formating import (
    configure_bedrock_client_factory,
    create_bedrock_model_payload,
    get_bedrock_client,
    process_bedrock_claude_response,
    set_bedrock_client,
    bedrock_health,
)


class TestBedrockClient:
    """Tests for Bedrock client management."""

    def test_get_bedrock_client(self):
        """Test getting Bedrock client."""
        client = get_bedrock_client()
        assert client is not None

    def test_set_bedrock_client(self):
        """Test setting Bedrock client."""
        mock_client = MagicMock()
        set_bedrock_client(mock_client)
        client = get_bedrock_client()
        assert client == mock_client

    def test_configure_bedrock_client_factory(self):
        """Test configuring Bedrock client factory."""
        mock_factory = Mock(return_value=MagicMock())
        configure_bedrock_client_factory(mock_factory)
        client = get_bedrock_client()
        assert client is not None

    def test_bedrock_health(self):
        """Test Bedrock health check."""
        result = bedrock_health()
        assert isinstance(result, bool)


class TestCreateBedrockModelPayload:
    """Tests for create_bedrock_model_payload function."""

    @patch("modules.data_formating.MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0")
    @patch("modules.data_formating.construct_claude_prompt")
    def test_create_bedrock_model_payload_claude(self, mock_prompt):
        """Test creating payload for Claude model."""
        mock_prompt.return_value = "System prompt"
        raw_text = "OCR text from passport"

        payload = create_bedrock_model_payload(raw_text)

        assert "anthropic_version" in payload
        assert "system" in payload
        assert "messages" in payload
        assert "max_tokens" in payload
        assert "temperature" in payload
        assert payload["temperature"] == 0
        assert raw_text in str(payload)

    @patch("modules.data_formating.MODEL_ID", "meta.llama2-13b-chat-v1")
    def test_create_bedrock_model_payload_llama(self):
        """Test creating payload for Llama model."""
        raw_text = "OCR text from passport"

        payload = create_bedrock_model_payload(raw_text)

        assert "prompt" in payload
        assert "max_gen_len" in payload
        assert "temperature" in payload
        assert raw_text in payload["prompt"]

    @patch("modules.data_formating.MODEL_ID", "amazon.titan-text-v1")
    def test_create_bedrock_model_payload_other(self):
        """Test creating payload for other models."""
        raw_text = "OCR text from passport"

        payload = create_bedrock_model_payload(raw_text)

        assert "prompt" in payload
        assert "max_tokens" in payload
        assert "temperature" in payload
        assert raw_text in payload["prompt"]


class TestProcessBedrockClaudeResponse:
    """Tests for process_bedrock_claude_response function."""

    @patch("modules.data_formating._invoke_bedrock")
    def test_process_bedrock_claude_response_success(self, mock_invoke):
        """Test successful Bedrock response processing."""
        mock_response = {
            "documentType": "Front Page",
            "type": {"value": "P", "confidenceScore": 1.0},
            "surname": {"value": "DOE", "confidenceScore": 1.0},
            "givenName": {"value": "JOHN", "confidenceScore": 1.0},
            "countryCode": {"value": "USA", "confidenceScore": 1.0},
            "passportNumber": {"value": "P123456", "confidenceScore": 1.0},
            "nationality": {"value": "USA", "confidenceScore": 1.0},
            "placeOfBirth": {"value": "", "confidenceScore": 0.0},
            "placeOfIssue": {"value": "", "confidenceScore": 0.0},
            "dateOfBirth": {"value": "01/01/90", "confidenceScore": 1.0},
            "dateOfIssue": {"value": "", "confidenceScore": 0.0},
            "dateOfExpiry": {"value": "", "confidenceScore": 0.0},
            "sex": {"value": "M", "confidenceScore": 1.0},
            "fatherName": {"value": "", "confidenceScore": 0.0},
            "motherName": {"value": "", "confidenceScore": 0.0},
            "spouseName": {"value": "", "confidenceScore": 0.0},
            "address": {"value": "", "confidenceScore": 0.0},
            "fileNumber": {"value": "", "confidenceScore": 0.0},
            "personalIdNumber": {"value": "", "confidenceScore": 0.0},
        }
        mock_invoke.return_value = mock_response

        payload = {"test": "payload"}
        result = process_bedrock_claude_response(payload)

        assert isinstance(result, dict)
        assert "documentType" in result
        assert "type" in result
        assert "surname" in result

    @patch("modules.data_formating._invoke_bedrock")
    def test_process_bedrock_claude_response_missing_field(self, mock_invoke):
        """Test Bedrock response with missing required field."""
        mock_response = {
            "documentType": "Front Page",
            "type": {"value": "P", "confidenceScore": 1.0},
            # Missing other required fields
        }
        mock_invoke.return_value = mock_response

        payload = {"test": "payload"}
        # After sanitization, error messages are generic
        with pytest.raises(ValueError, match="LLM processing failed"):
            process_bedrock_claude_response(payload)

    @patch("modules.data_formating._invoke_bedrock")
    def test_process_bedrock_claude_response_api_error(self, mock_invoke):
        """Test Bedrock response with API error."""
        mock_invoke.side_effect = ClientError(
            {"Error": {"Code": "ThrottlingException"}}, "invoke_model"
        )

        payload = {"test": "payload"}
        with pytest.raises(RuntimeError, match="LLM processing failed"):
            process_bedrock_claude_response(payload)

    @patch("modules.data_formating._invoke_bedrock")
    def test_process_bedrock_claude_response_json_error(self, mock_invoke):
        """Test Bedrock response with JSON decode error."""
        mock_invoke.side_effect = JSONDecodeError("Invalid JSON", "", 0)

        payload = {"test": "payload"}
        # After sanitization, error messages are generic
        with pytest.raises(ValueError, match="LLM processing failed"):
            process_bedrock_claude_response(payload)

    @patch("modules.data_formating._invoke_bedrock")
    def test_process_bedrock_claude_response_key_error(self, mock_invoke):
        """Test Bedrock response with missing key."""
        mock_invoke.side_effect = KeyError("missing_key")

        payload = {"test": "payload"}
        # After sanitization, error messages are generic
        with pytest.raises(ValueError, match="LLM processing failed"):
            process_bedrock_claude_response(payload)

    @patch("modules.data_formating._invoke_bedrock")
    def test_process_bedrock_claude_response_unexpected_error(self, mock_invoke):
        """Test Bedrock response with unexpected error."""
        mock_invoke.side_effect = Exception("Unexpected error")

        payload = {"test": "payload"}
        with pytest.raises(Exception):
            process_bedrock_claude_response(payload)

