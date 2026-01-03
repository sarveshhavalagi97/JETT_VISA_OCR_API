"""
Shared pytest fixtures and configuration for all tests.
"""

import os
import asyncio
from typing import AsyncGenerator, Generator
from unittest.mock import MagicMock, Mock, patch
from botocore.exceptions import ClientError

import pytest
from fastapi.testclient import TestClient

# Set required environment variable for tests before importing main
if not os.getenv("ASPNETCORE_ENVIRONMENT"):
    os.environ["ASPNETCORE_ENVIRONMENT"] = "test"

# Mock Elasticsearch BEFORE any imports that use it
# Import elasticsearch module first, then replace the Elasticsearch class
import elasticsearch

# Create mock client with proper structure
mock_elasticsearch_client = MagicMock()
mock_elasticsearch_indices = MagicMock()
mock_elasticsearch_indices.exists.return_value = False
mock_elasticsearch_indices.create.return_value = None
mock_elasticsearch_client.indices = mock_elasticsearch_indices

# Create a mock class that returns our mock client when instantiated
class MockElasticsearch:
    def __new__(cls, *args, **kwargs):
        return mock_elasticsearch_client

# Replace Elasticsearch class in the module before utils.log imports it
elasticsearch.Elasticsearch = MockElasticsearch

# Mock SSM client to return None for missing parameters (handled gracefully)
def mock_get_ssm_client():
    mock_client = MagicMock()
    # Simulate ParameterNotFound error for missing parameters
    error_response = {"Error": {"Code": "ParameterNotFound"}}
    mock_client.get_parameter.side_effect = ClientError(error_response, "GetParameter")
    return mock_client

# Patch get_ssm_client before importing config.jett_config
import config.jett_config as jett_config_module
jett_config_module.get_ssm_client = mock_get_ssm_client
jett_config_module.set_ssm_client(mock_get_ssm_client())

# Set mock values for MODEL_ID and ELK_CONFIG_RAW before elastic_config is created
jett_config_module.MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
jett_config_module.ELK_CONFIG_RAW = '{"logs": {"url": "http://localhost:9200", "username": "test", "password": "test", "level": "INFO", "verify_certs": false, "timeout": 30}, "environment": "test"}'

# Set elastic_config directly to avoid calling get_elastic_config()
jett_config_module.elastic_config = {
    "logs": {
        "url": "http://localhost:9200",
        "username": "test",
        "password": "test",
        "level": "INFO",
        "verify_certs": False,
        "timeout": 30
    },
    "environment": "test"
}

# Now import main after mocking Elasticsearch
from main import app


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def client() -> TestClient:
    """Create a test client for FastAPI app."""
    return TestClient(app)


@pytest.fixture
def mock_textract_client() -> MagicMock:
    """Mock AWS Textract client."""
    mock_client = MagicMock()
    mock_response = {
        "Blocks": [
            {"BlockType": "LINE", "Text": "PASSPORT"},
            {"BlockType": "LINE", "Text": "SURNAME: DOE"},
            {"BlockType": "LINE", "Text": "GIVEN NAME: JOHN"},
            {"BlockType": "LINE", "Text": "PASSPORT NUMBER: P123456"},
        ]
    }
    mock_client.detect_document_text.return_value = mock_response
    return mock_client


@pytest.fixture
def mock_bedrock_client() -> MagicMock:
    """Mock AWS Bedrock client."""
    mock_client = MagicMock()
    mock_response_body = {
        "content": [
            {
                "text": '{"document_type": "Front Page", "type": {"value": "P", "confidenceScore": 1.0}, "surname": {"value": "DOE", "confidenceScore": 1.0}}'
            }
        ]
    }
    mock_response = MagicMock()
    mock_response.__getitem__.return_value.read.return_value = '{"content": [{"text": "{\\"document_type\\": \\"Front Page\\", \\"type\\": {\\"value\\": \\"P\\", \\"confidenceScore\\": 1.0}, \\"surname\\": {\\"value\\": \\"DOE\\", \\"confidenceScore\\": 1.0}}"}]}'
    mock_client.invoke_model.return_value = mock_response
    return mock_client


@pytest.fixture
def sample_ocr_text() -> str:
    """Sample OCR text for testing."""
    return """PASSPORT
SURNAME: DOE
GIVEN NAME: JOHN
PASSPORT NUMBER: P123456
NATIONALITY: USA
DATE OF BIRTH: 01/01/1990"""


@pytest.fixture
def sample_structured_data() -> dict:
    """Sample structured data from LLM."""
    return {
        "document_type": "Front Page",
        "type": {"value": "P", "confidenceScore": 1.0},
        "countryCode": {"value": "USA", "confidenceScore": 1.0},
        "passportNumber": {"value": "P123456", "confidenceScore": 1.0},
        "nationality": {"value": "USA", "confidenceScore": 1.0},
        "surname": {"value": "DOE", "confidenceScore": 1.0},
        "givenName": {"value": "JOHN", "confidenceScore": 1.0},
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
        "personalIDNumber": {"value": "", "confidenceScore": 0.0},
    }


@pytest.fixture
def sample_file_content() -> bytes:
    """Sample file content for testing."""
    return b"fake image content"


@pytest.fixture
def mock_upload_file() -> MagicMock:
    """Mock UploadFile for testing."""
    async def async_read():
        return b"fake file content"
    
    async def async_seek(position):
        pass
    
    async def async_close():
        pass
    
    mock_file = MagicMock()
    mock_file.filename = "test_passport.jpg"
    mock_file.read = async_read
    mock_file.seek = async_seek
    mock_file.close = async_close
    return mock_file

