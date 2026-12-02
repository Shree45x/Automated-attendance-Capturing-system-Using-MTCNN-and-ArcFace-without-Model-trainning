"""Validation shared by management services.

Values shown to people (for example a college name) are treated differently
from values used as filesystem path segments.  A display name may contain
spaces and punctuation, but directory segments are always generated IDs or
strictly validated codes.
"""

from __future__ import annotations

import re
import unicodedata

from .errors import ValidationError


# This accepts generated IDs such as COL001 and future codes such as AIML.
SAFE_IDENTIFIER_RE = re.compile(r"^[A-Z][A-Z0-9_-]{0,31}$")
ACADEMIC_YEAR_RE = re.compile(r"^\d{4}-\d{2}$")


def validate_college_name(value: object) -> tuple[str, str]:
    """Return a safe display name and its case-insensitive uniqueness key.

    The name is never used to create a path.  Still, path separators are
    rejected to avoid misleading input and to keep future imports predictable.
    """
    if not isinstance(value, str):
        raise ValidationError("college name must be a string")

    name = unicodedata.normalize("NFKC", value).strip()
    if not 2 <= len(name) <= 120:
        raise ValidationError("college name must contain 2 to 120 characters")
    if any(ord(char) < 32 for char in name):
        raise ValidationError("college name cannot contain control characters")
    if "/" in name or "\\" in name:
        raise ValidationError("college name cannot contain path separators")

    return name, name.casefold()


def validate_path_identifier(value: object, label: str = "identifier") -> str:
    """Validate one path segment used by the application's data layout."""
    if not isinstance(value, str):
        raise ValidationError(f"{label} must be a string")
    identifier = value.strip()
    if not SAFE_IDENTIFIER_RE.fullmatch(identifier):
        raise ValidationError(
            f"{label} must use 1-32 uppercase letters, digits, '_' or '-', "
            "and start with a letter"
        )
    return identifier


def validate_academic_year(value: object) -> str:
    """Accept only a conventional, unambiguous academic-year label."""
    if not isinstance(value, str):
        raise ValidationError("academic year must be a string such as 2026-27")
    academic_year = value.strip()
    if not ACADEMIC_YEAR_RE.fullmatch(academic_year):
        raise ValidationError("academic year must use the format YYYY-YY, for example 2026-27")
    start_year = int(academic_year[:4])
    end_year = int(academic_year[5:])
    if end_year != (start_year + 1) % 100:
        raise ValidationError("academic year end must be the year after its start")
    return academic_year


def validate_semester_number(value: object) -> int:
    """Return a supported integer semester number."""
    if isinstance(value, bool):
        raise ValidationError("semester number must be an integer")
    try:
        semester_number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("semester number must be an integer") from exc
    if not 1 <= semester_number <= 12:
        raise ValidationError("semester number must be between 1 and 12")
    return semester_number


def validate_student_number(value: object) -> str:
    """Validate the division-scoped roll number supplied by an administrator."""
    if not isinstance(value, str):
        raise ValidationError("student number must be a string")
    student_number = unicodedata.normalize("NFKC", value).strip()
    if not 1 <= len(student_number) <= 64:
        raise ValidationError("student number must contain 1 to 64 characters")
    if any(ord(char) < 32 for char in student_number) or "/" in student_number or "\\" in student_number:
        raise ValidationError("student number contains unsafe characters")
    return student_number


def validate_person_name(value: object) -> str:
    """Validate a human display name without ever using it in a path."""
    if not isinstance(value, str):
        raise ValidationError("student name must be a string")
    name = unicodedata.normalize("NFKC", value).strip()
    if not 2 <= len(name) <= 120:
        raise ValidationError("student name must contain 2 to 120 characters")
    if any(ord(char) < 32 for char in name):
        raise ValidationError("student name cannot contain control characters")
    return name
