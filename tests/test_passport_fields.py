"""
Unit tests for passport_fields configuration module.
"""

from config.passport_fields import fields


def test_fields_is_list():
    """Test that fields is a list."""
    assert isinstance(fields, list)


def test_fields_not_empty():
    """Test that fields list is not empty."""
    assert len(fields) > 0


def test_fields_contains_expected_fields():
    """Test that fields contains expected passport field names."""
    expected_fields = [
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
        "sex",
        "fatherName",
        "motherName",
        "spouseName",
        "address",
        "fileNumber",
        "personalIdNumber",
    ]
    for field in expected_fields:
        assert field in fields, f"Field '{field}' not found in fields list"


def test_fields_all_strings():
    """Test that all fields are strings."""
    for field in fields:
        assert isinstance(field, str), f"Field '{field}' is not a string"


def test_fields_no_duplicates():
    """Test that there are no duplicate fields."""
    assert len(fields) == len(set(fields)), "Duplicate fields found in fields list"


def test_fields_count():
    """Test that fields contains exactly 18 fields."""
    assert len(fields) == 18, f"Expected 18 fields, found {len(fields)}"

