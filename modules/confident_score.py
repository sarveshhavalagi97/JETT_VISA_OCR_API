
"""
Confidence Score Calculation Module
===================================

Calculates the average confidence score for structured LLM output based on defined field groups.  
Includes logging and error handling for missing fields or unknown document types.
"""


from typing import Any, Dict

from utils.log import logger


def _normalize_field_name(field_name: str) -> str:
    return "".join(ch for ch in field_name.lower() if ch.isalnum())


def calculate_average_confidence(structured_fields: Dict[str, Any], document_type: str) -> float:
    """
    Calculate the average confidence score for a given document type based on defined field groups.

    Args:
        structured_fields (dict): Parsed LLM structured output (excluding document_type) where each
            field contains its 'confidence_score' value.
        document_type (str): Document type classification (Front Page, Back Page, Both Pages).

    Returns:
        float: Average confidence score across the relevant field group, rounded to 3 decimal places.
        Returns 0.0 if data is empty, missing, or the document type is unknown.
    """

    field_groups = {
        "Front Page": [
            "type",
            "countryCode",
            "passportNumber",
            "nationality",
            "surname",
            "givenName",
            "placeOfBirth",
            "placeOfIssue",
            "dateOfBirth",
            "dateOfIssue",
            "dateOfExpiry",
            "personalIdNumber",
            "sex",
        ],
        "Back Page": [
            "fatherName",
            "motherName",
            "spouseName",
            "address",
            "fileNumber",
        ],
        "Both Pages": [
            "type",
            "countryCode",
            "passportNumber",
            "nationality",
            "surname",
            "givenName",
            "placeOfBirth",
            "placeOfIssue",
            "dateOfBirth",
            "dateOfIssue",
            "dateOfExpiry",
            "personalIdNumber",
            "sex",
            "fatherName",
            "motherName",
            "spouseName",
            "address",
            "fileNumber",
        ],
    }

    if not structured_fields:
        logger.error("Structured fields are empty; cannot calculate confidence.")
        raise ValueError("Structured fields are empty.")

    if not document_type:
        logger.error("Document type missing for confidence calculation.")
        raise ValueError("Document type missing for confidence calculation.")

    valid_fields = field_groups.get(document_type)
    if not valid_fields:
        logger.error("Unknown document_type '%s'. No valid fields defined.", document_type)
        raise ValueError(f"Unknown document type '{document_type}'.")

    normalized_structured_fields = {
        _normalize_field_name(key): value for key, value in structured_fields.items()
    }
    total_confidence = 0.0
    count = 0

    for field in valid_fields:
        normalized_key = _normalize_field_name(field)
        field_data = normalized_structured_fields.get(normalized_key)
        if field_data and isinstance(field_data, dict):
            conf = field_data.get("confidenceScore", 0.0)
            if isinstance(conf, (int, float)):
                total_confidence += conf
                count += 1
            else:
                logger.debug("Invalid confidence type for %s: %s", field, type(conf))
        else:
            logger.debug("Missing or invalid structure for field: %s", field)

    if count == 0:
        logger.error("No valid confidence scores found for document_type '%s'.", document_type)
        raise ValueError(f"No confidence scores found for document type '{document_type}'.")

    avg_confidence = round(total_confidence / count, 3)
    logger.info("Calculated average confidence for '%s': %s", document_type, avg_confidence)
    return avg_confidence
