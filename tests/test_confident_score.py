"""
Unit tests for confidence score calculation module.
"""

import pytest
from modules.confident_score import calculate_average_confidence


def test_calculate_average_confidence_front_page():
    """Test confidence calculation for Front Page document type."""
    structured_fields = {
        "type": {"value": "P", "confidenceScore": 1.0},
        "countryCode": {"value": "USA", "confidenceScore": 0.9},
        "passportNumber": {"value": "P123456", "confidenceScore": 1.0},
        "nationality": {"value": "USA", "confidenceScore": 0.95},
        "surname": {"value": "DOE", "confidenceScore": 1.0},
        "givenName": {"value": "JOHN", "confidenceScore": 1.0},
        "placeOfBirth": {"value": "NYC", "confidenceScore": 0.8},
        "placeOfIssue": {"value": "NYC", "confidenceScore": 0.8},
        "dateOfBirth": {"value": "01/01/90", "confidenceScore": 1.0},
        "dateOfIssue": {"value": "01/01/20", "confidenceScore": 1.0},
        "dateOfExpiry": {"value": "01/01/30", "confidenceScore": 1.0},
        "personalIDNumber": {"value": "12345678", "confidenceScore": 0.9},
        "sex": {"value": "M", "confidenceScore": 1.0},
    }
    result = calculate_average_confidence(structured_fields, "Front Page")
    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0
    assert result > 0.0


def test_calculate_average_confidence_back_page():
    """Test confidence calculation for Back Page document type."""
    structured_fields = {
        "fatherName": {"value": "FATHER", "confidenceScore": 1.0},
        "motherName": {"value": "MOTHER", "confidenceScore": 0.9},
        "spouseName": {"value": "SPOUSE", "confidenceScore": 0.8},
        "address": {"value": "123 Main St", "confidenceScore": 1.0},
        "fileNumber": {"value": "F123456", "confidenceScore": 0.95},
    }
    result = calculate_average_confidence(structured_fields, "Back Page")
    assert isinstance(result, float)
    assert 0.0 <= result <= 1.0
    assert result > 0.0


def test_calculate_average_confidence_both_pages():
    """Test confidence calculation for Both Pages document type."""
    structured_fields = {
        "type": {"value": "P", "confidenceScore": 1.0},
        "countryCode": {"value": "USA", "confidenceScore": 1.0},
        "passportNumber": {"value": "P123456", "confidenceScore": 1.0},
        "nationality": {"value": "USA", "confidenceScore": 1.0},
        "surname": {"value": "DOE", "confidenceScore": 1.0},
        "givenName": {"value": "JOHN", "confidenceScore": 1.0},
        "placeOfBirth": {"value": "NYC", "confidenceScore": 1.0},
        "placeOfIssue": {"value": "NYC", "confidenceScore": 1.0},
        "dateOfBirth": {"value": "01/01/90", "confidenceScore": 1.0},
        "dateOfIssue": {"value": "01/01/20", "confidenceScore": 1.0},
        "dateOfExpiry": {"value": "01/01/30", "confidenceScore": 1.0},
        "personalIDNumber": {"value": "12345678", "confidenceScore": 1.0},
        "sex": {"value": "M", "confidenceScore": 1.0},
        "fatherName": {"value": "FATHER", "confidenceScore": 1.0},
        "motherName": {"value": "MOTHER", "confidenceScore": 1.0},
        "spouseName": {"value": "SPOUSE", "confidenceScore": 1.0},
        "address": {"value": "123 Main St", "confidenceScore": 1.0},
        "fileNumber": {"value": "F123456", "confidenceScore": 1.0},
    }
    result = calculate_average_confidence(structured_fields, "Both Pages")
    assert isinstance(result, float)
    assert result == 1.0


def test_calculate_average_confidence_empty_fields():
    """Test that empty structured fields raises ValueError."""
    with pytest.raises(ValueError, match="Structured fields are empty"):
        calculate_average_confidence({}, "Front Page")


def test_calculate_average_confidence_missing_document_type():
    """Test that missing document type raises ValueError."""
    structured_fields = {
        "type": {"value": "P", "confidenceScore": 1.0},
    }
    with pytest.raises(ValueError, match="Document type missing"):
        calculate_average_confidence(structured_fields, "")


def test_calculate_average_confidence_unknown_document_type():
    """Test that unknown document type raises ValueError."""
    structured_fields = {
        "type": {"value": "P", "confidenceScore": 1.0},
    }
    with pytest.raises(ValueError, match="Unknown document type"):
        calculate_average_confidence(structured_fields, "Unknown Type")


def test_calculate_average_confidence_missing_confidence_scores():
    """Test confidence calculation with missing confidence scores."""
    structured_fields = {
        "type": {"value": "P"},  # Missing confidenceScore
        "countryCode": {"value": "USA", "confidenceScore": 1.0},
    }
    result = calculate_average_confidence(structured_fields, "Front Page")
    assert isinstance(result, float)
    assert result >= 0.0


def test_calculate_average_confidence_zero_scores():
    """Test confidence calculation with zero confidence scores."""
    structured_fields = {
        "type": {"value": "P", "confidenceScore": 0.0},
        "countryCode": {"value": "USA", "confidenceScore": 0.0},
    }
    result = calculate_average_confidence(structured_fields, "Front Page")
    assert result == 0.0


def test_calculate_average_confidence_normalized_field_names():
    """Test that field name normalization works correctly."""
    structured_fields = {
        "Type": {"value": "P", "confidenceScore": 1.0},  # Different case
        "country_code": {"value": "USA", "confidenceScore": 1.0},  # Underscore
        "Passport Number": {"value": "P123", "confidenceScore": 1.0},  # Space
    }
    result = calculate_average_confidence(structured_fields, "Front Page")
    assert isinstance(result, float)
    assert result > 0.0


def test_calculate_average_confidence_no_valid_scores():
    """Test that no valid confidence scores raises ValueError."""
    # Use completely invalid field names that don't exist in any field group
    # This ensures no fields will match valid_fields, so count will be 0
    structured_fields = {
        "invalidField1": {"value": "TEST", "confidenceScore": 1.0},
        "invalidField2": {"value": "TEST", "confidenceScore": 1.0},
    }
    with pytest.raises(ValueError, match="No confidence scores found"):
        calculate_average_confidence(structured_fields, "Front Page")

