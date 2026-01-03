
"""
# Unified Elastic APM Logger + Shared Client
# One single APM client for logging AND tracing
# Everything is exported properly — no more NameError!
"""

import logging
import os
import sys
from contextvars import ContextVar
from typing import Optional

from elasticapm import Client
from elasticapm.handlers.logging import LoggingHandler
from config.jett_config import elastic_config

# ──────────────────────────────── CONTEXT & GLOBALS ────────────────────────────────
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

# Read from your actual config format
SERVICE_NAME = (
    elastic_config.get("serviceName", "").strip()
    or "JETT_VISA_OCR_API"
)
# Use ASPNETCORE_ENVIRONMENT directly to preserve the exact case (e.g., "qa" not "QA")
ENVIRONMENT = os.getenv("ASPNETCORE_ENVIRONMENT")

APM_SERVER_URL = (elastic_config.get("tracing") or "").strip()

try:
    LOGS_CFG = elastic_config["logs"]
    ES_USERNAME = LOGS_CFG.get("username", "elastic")
    ES_PASSWORD = LOGS_CFG.get("password")
except:
    ES_USERNAME = "elastic"
    ES_PASSWORD = None

_shared_apm_client: Optional[Client] = None


# ──────────────────────────────── REQUEST ID FILTER (adds id=... to logs) ────────────────
class RequestIDFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id_var.get("-")
        return True


# Maximum message size for APM (Elastic has a limit, typically 10KB)
MAX_APM_MESSAGE_SIZE = 8000  # Keep under 10KB limit

# ──────────────────────────────── APM MESSAGE FORMATTER FILTER ────────────────
class APMMessageFormatterFilter(logging.Filter):
    """Filter that formats the log message and truncates to prevent APM size limit errors"""
    def filter(self, record):
        import time
        from datetime import datetime
        
        # Format timestamp to match console format: 2025-11-27 21:20:16,378
        dt = datetime.fromtimestamp(record.created)
        msecs = int(record.msecs) if hasattr(record, "msecs") else int((record.created % 1) * 1000)
        asctime = dt.strftime("%Y-%m-%d %H:%M:%S") + f",{msecs:03d}"
        
        # Get formatted level name
        levelname = getattr(record, "levelname", "INFO")
        
        # Get request_id
        request_id = getattr(record, "request_id", "-")
        
        # Get the original message
        original_msg = record.getMessage()
        
        # Truncate message if too long to prevent APM size limit errors
        if len(original_msg) > MAX_APM_MESSAGE_SIZE:
            original_msg = original_msg[:MAX_APM_MESSAGE_SIZE] + "...(truncated)"
        
        # Create formatted message matching console format
        formatted_msg = f"{asctime} | {levelname:8s} | id={request_id} | {original_msg}"
        
        # Truncate formatted message if still too long
        if len(formatted_msg) > MAX_APM_MESSAGE_SIZE:
            formatted_msg = formatted_msg[:MAX_APM_MESSAGE_SIZE] + "...(truncated)"
        
        # Replace record.msg with the formatted message so APM captures it correctly
        record.msg = formatted_msg
        record.args = ()  # Clear args since we've formatted the message
        
        # Remove exc_info for APM to reduce size (full stack traces are too large)
        # Console handler will still show full stack traces
        if hasattr(record, 'exc_info') and record.exc_info:
            record.exc_info = None
            record.exc_text = None
        
        return True


# ──────────────────────────────── SHARED APM CLIENT ───────────────────────────────
def get_apm_client() -> Optional[Client]:
    """Singleton APM client used for both logging and tracing"""
    global _shared_apm_client
    if _shared_apm_client is not None:
        return _shared_apm_client

    try:
        
        _shared_apm_client = Client(
            service_name=SERVICE_NAME,
            environment=ENVIRONMENT,
            server_url=APM_SERVER_URL,
            username=ES_USERNAME,
            password=ES_PASSWORD,
            verify_certs=False,
        )

        # Set up transport error logging to catch any issues sending to APM
        transport_logger = logging.getLogger("elasticapm.transport")
        transport_logger.setLevel(logging.WARNING)
        
        # Test connection once
        test_result = _shared_apm_client.capture_message("Elastic APM shared client initialized successfully")
        print("Elastic APM shared client ready – logging + tracing active!", file=sys.stderr)
        print(f"[APM Debug] Test message sent: {test_result}", file=sys.stderr)
        
        # Force flush to ensure test message is sent immediately
        try:
            if hasattr(_shared_apm_client, '_transport') and _shared_apm_client._transport:
                _shared_apm_client._transport.flush()
                print(f"[APM Debug] Flushed transport to send test message", file=sys.stderr)
        except Exception as flush_err:
            print(f"[APM Debug] Could not flush transport (non-critical): {flush_err}", file=sys.stderr)
        
    except Exception as e:
        print(f"Failed to initialize APM client: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        _shared_apm_client = None

    return _shared_apm_client


# ──────────────────────────────── LOGGER SETUP ────────────────────────────────
def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("jett.visa.ocr.api")

    # Avoid duplicate handlers on hot reload
    if any(isinstance(h, LoggingHandler) for h in logger.handlers):
        return logger

    # Create shared formatter for both console and APM
    log_formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | id=%(request_id)s | %(message)s")

    # 1. Console handler – always active
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(log_formatter)
    console.addFilter(RequestIDFilter())
    logger.addHandler(console)

    # 2. APM structured logging - Same level as console (INFO and above)
    client = get_apm_client()
    if client:
        try:
            apm_handler = LoggingHandler(client)
            apm_handler.setLevel(logging.INFO)  # Same level as console - send INFO, WARNING, ERROR, CRITICAL
            # Format the record first to get asctime, levelname populated
            apm_handler.setFormatter(log_formatter)
            # Add filter to modify the message to include formatted details
            apm_handler.addFilter(RequestIDFilter())
            apm_handler.addFilter(APMMessageFormatterFilter())
            logger.addHandler(apm_handler)
            
            # Send a test log to verify it's working
            test_msg = f"APM structured logging enabled → Kibana → APM → Logs (all levels) | Service: {SERVICE_NAME} | Environment: {ENVIRONMENT}"
            logger.info(test_msg)
            
            # Force flush to ensure test log is sent immediately
            try:
                if hasattr(client, '_transport') and client._transport:
                    client._transport.flush()
                    print(f"[APM Debug] Flushed transport after sending test log", file=sys.stderr)
            except Exception as flush_err:
                print(f"[APM Debug] Could not flush transport (non-critical): {flush_err}", file=sys.stderr)
            
        except Exception as e:
            print(f"[APM Debug] Failed to add APM handler: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc(file=sys.stderr)
    else:
        logger.warning("APM Server unreachable → falling back to console only")
        print("[APM Debug] APM client is None - logs will NOT be sent to APM", file=sys.stderr)

    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


# ──────────────────────────────── PUBLIC EXPORTS ────────────────────────────────
logger = _configure_logger()


def apm_health() -> dict:
    client = get_apm_client()
    try:
        url = client.config.server_url if client else "unknown"
        masked = url.split("@")[-1] if "@" in url else url
    except:
        masked = "unknown"

    return {
        "apm_connected": bool(client),
        "service_name": SERVICE_NAME,
        "environment": ENVIRONMENT,
        "server_url": masked,
        "message": "Healthy – APM logging + tracing active" if client else "APM disabled",
    }

# Backward compatibility
elasticsearch_health = apm_health
