"""Validated filesystem locations for persistent attendance data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .errors import StorageError
from .validation import validate_academic_year, validate_path_identifier, validate_semester_number


@dataclass(frozen=True)
class DataPaths:
    """Own the on-disk layout below one configured ``data`` directory.

    No administrator-entered display name is ever used in a directory name.
    Every method resolves and verifies its result stays below ``root`` to
    prevent directory traversal and accidental writes elsewhere on disk.
    """

    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).expanduser().resolve())

    @property
    def colleges_root(self) -> Path:
        return self._safe_join("colleges")

    @property
    def database_path(self) -> Path:
        return self._safe_join("attendance.sqlite3")

    @property
    def backups_root(self) -> Path:
        return self._safe_join("backups")

    def ensure_base_directories(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.colleges_root.mkdir(parents=True, exist_ok=True)
        self.backups_root.mkdir(parents=True, exist_ok=True)

    def college_directory(self, college_id: str) -> Path:
        college_id = validate_path_identifier(college_id, "college ID")
        return self._safe_join("colleges", college_id)

    def create_college_directory(self, college_id: str) -> Path:
        """Create a new, empty college directory and never overwrite one."""
        directory = self.college_directory(college_id)
        if directory.exists():
            raise StorageError(f"storage directory already exists for {college_id}")
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise StorageError(f"could not create storage directory for {college_id}") from exc
        return directory

    def division_directory(
        self,
        college_id: str,
        department_code: str,
        academic_year: str,
        semester_number: int,
        division_code: str,
    ) -> Path:
        """Return the validated on-disk directory for one class division."""
        college_id = validate_path_identifier(college_id, "college ID")
        department_code = validate_path_identifier(department_code, "department code")
        academic_year = validate_academic_year(academic_year)
        semester_number = validate_semester_number(semester_number)
        division_code = validate_path_identifier(division_code, "division code")
        return self._safe_join(
            "colleges",
            college_id,
            department_code,
            academic_year,
            f"SEM{semester_number}",
            division_code,
        )

    def department_directory(self, college_id: str, department_code: str) -> Path:
        college_id = validate_path_identifier(college_id, "college ID")
        department_code = validate_path_identifier(department_code, "department code")
        return self._safe_join("colleges", college_id, department_code)

    def academic_year_directory(
        self, college_id: str, department_code: str, academic_year: str
    ) -> Path:
        college_id = validate_path_identifier(college_id, "college ID")
        department_code = validate_path_identifier(department_code, "department code")
        academic_year = validate_academic_year(academic_year)
        return self._safe_join("colleges", college_id, department_code, academic_year)

    def semester_directory(
        self, college_id: str, department_code: str, academic_year: str, semester_number: int
    ) -> Path:
        college_id = validate_path_identifier(college_id, "college ID")
        department_code = validate_path_identifier(department_code, "department code")
        academic_year = validate_academic_year(academic_year)
        semester_number = validate_semester_number(semester_number)
        return self._safe_join(
            "colleges", college_id, department_code, academic_year, f"SEM{semester_number}"
        )

    def student_directory(self, scope: object, student_uid: str) -> Path:
        """Return a student's directory from a ClassScope-like object."""
        student_uid = validate_path_identifier(student_uid, "student ID")
        college_id = validate_path_identifier(scope.college_id, "college ID")
        department_code = validate_path_identifier(scope.department_code, "department code")
        academic_year = validate_academic_year(scope.academic_year)
        semester_number = validate_semester_number(scope.semester_number)
        division_code = validate_path_identifier(scope.division_code, "division code")
        return self._safe_join(
            "colleges",
            college_id,
            department_code,
            academic_year,
            f"SEM{semester_number}",
            division_code,
            "students",
            student_uid,
        )

    def _safe_join(self, *parts: str) -> Path:
        candidate = self.root.joinpath(*parts).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise StorageError("resolved path escapes the configured data directory") from exc
        return candidate
