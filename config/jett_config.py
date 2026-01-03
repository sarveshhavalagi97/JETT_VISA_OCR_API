"""
Module to retrieve application-specific configuration values from AWS SSM Parameter Store.
This configuration is environment-dependent and uses the 'ASPNETCORE_ENVIRONMENT'
variable to determine which environment (e.g., dev, qa, prod) to load values for.

It also bootstraps ELK (Elastic APM) configuration by parsing it from SSM.
"""

import os
import json
from typing import Callable, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import NoCredentialsError, BotoCoreError, ClientError
from dotenv import load_dotenv

load_dotenv()


# === 1. READ ENVIRONMENT ===
ENV = os.getenv("ASPNETCORE_ENVIRONMENT")
if not ENV:
    raise EnvironmentError("ASPNETCORE_ENVIRONMENT environment variable is not set.")

# === 2. DEFINE KEYS ===
class Jett:
    """
    Container for AWS SSM parameter keys used by the Jett Visa configuration.
    """
    MODEL_KEY = f"/v1/kv/data/{ENV}/jett/visa/llm/model"
    ELK_KEY = f"/v1/kv/data/{ENV}/jett/visa/apm/elk_config"

# === 3. SSM CLIENT LAZY INITIALIZATION ===
SSMClientFactory = Callable[[], boto3.client]
_ssm_client_factory: Optional[SSMClientFactory] = None
_ssm_client: Optional[boto3.client] = None

# SSM client timeout configuration (seconds)
SSM_CONNECT_TIMEOUT = 10
SSM_READ_TIMEOUT = 30


def _default_ssm_factory() -> boto3.client:
    """
    Create SSM client with timeout configuration.
    Uses boto3 default credential chain (IAM roles, env vars, credentials file).
    """
    return boto3.client(
        "ssm",
        config=Config(
            connect_timeout=SSM_CONNECT_TIMEOUT,
            read_timeout=SSM_READ_TIMEOUT,
        ),
    )


def configure_ssm_client_factory(factory: SSMClientFactory) -> None:
    """
    Override the global SSM client factory (primarily for testing).
    """
    global _ssm_client_factory, _ssm_client
    _ssm_client_factory = factory
    _ssm_client = None


def get_ssm_client() -> boto3.client:
    """
    Get SSM client with lazy initialization.
    Client is created on first use, not at module import time.
    """
    global _ssm_client
    if _ssm_client is None:
        factory = _ssm_client_factory or _default_ssm_factory
        try:
            _ssm_client = factory()
        except (NoCredentialsError, BotoCoreError) as e:
            raise RuntimeError(f"Failed to initialize AWS SSM client: {e}") from e
    return _ssm_client


def set_ssm_client(client: boto3.client) -> None:
    """
    Directly inject an SSM client instance (useful for tests).
    """
    global _ssm_client
    _ssm_client = client


# === 4. HELPER FUNCTION ===
def _get_value(key: str):
    """
    Retrieve a parameter value from AWS SSM Parameter Store.
    Uses lazy-initialized SSM client.
    """
    try:
        ssm = get_ssm_client()
        resp = ssm.get_parameter(Name=key, WithDecryption=True)
        return resp["Parameter"]["Value"]
    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code")
        if error_code == "ParameterNotFound":
            return None
        raise e
    except Exception as e:
        raise RuntimeError(f"Unexpected error fetching {key}: {e}") from e

# === 5. FETCH VALUES ===
MODEL_ID = _get_value(Jett.MODEL_KEY)
ELK_CONFIG_RAW = _get_value(Jett.ELK_KEY)

# === 6. ELASTIC CONFIG BOOTSTRAP ===
def get_elastic_config():
    """
    Retrieve and parse ELK (Elastic APM) configuration as a dictionary.
    """
    elk_config_raw = ELK_CONFIG_RAW or _get_value(Jett.ELK_KEY)
    if not elk_config_raw:
        raise ValueError("ELK config missing")

    try:
        return json.loads(elk_config_raw)
    except json.JSONDecodeError:
        raise ValueError("ELK config is not valid JSON")


# Initialize elastic_config lazily - only load if ELK_CONFIG_RAW is available
# This allows tests to set ELK_CONFIG_RAW before elastic_config is accessed
# If not available at import time, set to None and allow it to be set later
try:
    if ELK_CONFIG_RAW:
        elastic_config = get_elastic_config()
    else:
        # Not available yet - will be loaded on first access or set by tests
        elastic_config = None
except (ValueError, RuntimeError):
    elastic_config = None
