"""
Bedrock Claude-3-Haiku Integration Module
==========================================

- This module sends prepared payloads containing OCR-extracted text to the AWS Bedrock Claude-3-Haiku model.
- It parses the returned JSON response into structured data, handling errors from the API call and JSON parsing.

Features:
=========

- Constructs customized payloads with system and user prompts for the Bedrock model
- Calls the Bedrock runtime API and reads model responses
- Parses JSON output from the model into dictionaries with predefined fields
- Includes comprehensive error handling for API calls and parsing failures
- Logs detailed info and error messages to assist with debugging and monitoring
"""


import json
from json import JSONDecodeError
from typing import Callable, Dict, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, EndpointConnectionError
from tenacity import before_sleep, retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config.passport_fields import fields
from config.settings import (
    BEDROCK_TIMEOUT,
    GLOBAL_BACKOFF_MAX_SECONDS,
    GLOBAL_BACKOFF_SECONDS,
    GLOBAL_MAX_RETRIES,
)

from config.jett_config import MODEL_ID
from prompt.prompt import construct_claude_prompt
from utils.log import logger
from utils.metrics import LLM_FAILURE_COUNTER, LLM_RETRY_COUNTER

BedrockClientFactory = Callable[[], boto3.client]
_bedrock_client_factory: Optional[BedrockClientFactory] = None
_bedrock_client: Optional[boto3.client] = None

def _log_retry(retry_state) -> None:
    attempt_number = retry_state.attempt_number
    LLM_RETRY_COUNTER.inc()
    logger.warning(
        "Retrying Bedrock invocation (attempt %s/%s) due to %s",
        attempt_number,
        GLOBAL_MAX_RETRIES,
        retry_state.outcome.exception() if retry_state.outcome else "unknown error",
    )


def _default_bedrock_factory() -> boto3.client:
    return boto3.client(
        "bedrock-runtime",
        config=Config(
            read_timeout=BEDROCK_TIMEOUT,
            connect_timeout=10,
        ),
    )


def configure_bedrock_client_factory(factory: BedrockClientFactory) -> None:
    """
    Override the global Bedrock client factory (primarily for testing).
    """
    global _bedrock_client_factory, _bedrock_client
    _bedrock_client_factory = factory
    _bedrock_client = None
    logger.info("Bedrock client factory updated.")


def get_bedrock_client() -> boto3.client:
    global _bedrock_client
    if _bedrock_client is None:
        factory = _bedrock_client_factory or _default_bedrock_factory
        _bedrock_client = factory()
        logger.info("Bedrock client ready with timeout.")
    return _bedrock_client


def set_bedrock_client(client: boto3.client) -> None:
    """
    Directly inject a Bedrock client instance (useful for tests).
    """
    global _bedrock_client
    _bedrock_client = client

def create_bedrock_model_payload(raw_text: str) -> dict:
    field_list = ",\n".join([f'"{field}"' for field in fields])
    user_prompt = f"""
OCR TEXT FROM PASSPORT:
{raw_text}

Extract and return JSON with these EXACT keys:
{field_list}

Return ONLY the JSON object.
"""

    if MODEL_ID.startswith("anthropic."):
        # ONLY FOR CLAUDE
        return {
            "anthropic_version": "bedrock-2023-05-31",
            "system": construct_claude_prompt(),
            "messages": [{"role": "user", "content": [{"type": "text", "text": user_prompt}]}],
            "max_tokens": 1000,
            "temperature": 0
        }
    else:
        # FOR ALL OTHER MODELS provided by AWS bedrock
        payload = {
            "prompt": user_prompt,
            "temperature": 0
        }
        if "meta.llama" in MODEL_ID:
            payload["max_gen_len"] = 1000
        else:
            payload["max_tokens"] = 1000
        return payload

@retry(
    stop=stop_after_attempt(GLOBAL_MAX_RETRIES),
    wait=wait_exponential(multiplier=GLOBAL_BACKOFF_SECONDS, max=GLOBAL_BACKOFF_MAX_SECONDS),
    retry=retry_if_exception_type((BotoCoreError, ClientError, EndpointConnectionError)),
    reraise=True,
    before_sleep=_log_retry,
)
def _invoke_bedrock(payload: dict) -> Dict[str, str]:
    client = get_bedrock_client()
    response = client.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps(payload),
        accept="application/json",
        contentType="application/json"
    )
    body = json.loads(response["body"].read())
    output_text = body["content"][0]["text"]
    try:
        result = json.loads(output_text)
    except JSONDecodeError as exc:
        logger.error("Bedrock returned non-JSON response: %s", exc)
        raise

    logger.info("Successfully parsed JSON response from Bedrock Claude model.")
    return result

def process_bedrock_claude_response(payload: dict) -> Dict[str, str]:
    """
    Invoke the AWS Bedrock Claude-3-Haiku model with a given payload and parse the JSON response.

    Parameters:
        payload (dict): The JSON payload to send to the Bedrock model.

    Returns:
        Dict[str, str]: Extracted structured data with all required fields, defaulting to empty strings if errors occur.

    Handles:
        Logs and handles API call errors, response parsing errors, and any unexpected exceptions,
        ensuring the return value contains all expected fields.
    """

    try:
        result = _invoke_bedrock(payload)
    except (BotoCoreError, ClientError, EndpointConnectionError) as api_err:
        logger.error("Bedrock API call failed: %s", api_err, exc_info=True)
        LLM_FAILURE_COUNTER.inc()
        # Sanitize error message - don't expose AWS error details to users
        raise RuntimeError("LLM processing failed") from api_err
    except JSONDecodeError as exc:
        # Log full error details for diagnostics (not exposed to users)
        logger.error("Bedrock response parsing failed: %s", exc, exc_info=True)
        LLM_FAILURE_COUNTER.inc()
        # Sanitize error message - don't expose parsing details to users
        raise ValueError("LLM processing failed") from exc
    except KeyError as exc:
        # Log full error details for diagnostics (not exposed to users)
        logger.error("Bedrock response missing expected keys: %s", exc, exc_info=True)
        LLM_FAILURE_COUNTER.inc()
        # Sanitize error message - don't expose internal structure details to users
        raise ValueError("LLM processing failed") from exc
    except Exception as exc:
        # Log full error details for diagnostics (not exposed to users)
        logger.error("Unexpected error while invoking Bedrock: %s", exc, exc_info=True)
        LLM_FAILURE_COUNTER.inc()
        # Sanitize error message - don't expose internal error details to users
        raise RuntimeError("LLM processing failed") from exc

    for field in fields:
        if field not in result:
            # Log full error details for diagnostics (not exposed to users)
            logger.error("Bedrock output missing required field: %s", field)
            # Sanitize error message - don't expose field names to users
            raise ValueError("LLM processing failed")
    return result


def bedrock_health() -> bool:
    """
    Returns True if the Bedrock client can be instantiated.
    Avoids making an external call and only validates local setup.
    """
    try:
        return get_bedrock_client() is not None
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Bedrock health check failed: %s", exc)
        return False


