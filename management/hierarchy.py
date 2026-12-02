"""College-to-division management and class-scope resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3

from .database import Database
from .errors import DuplicateError, StorageError, ValidationError
from .storage import DataPaths
from .validation import (
    validate_academic_year,
    validate_college_name,
    validate_path_identifier,
    validate_semester_number,
)


@dataclass(frozen=True)
class ClassScope:
    """One fully validated class; ``division_pk`` is the database boundary."""

    division_pk: int
    college_id: str
    department_code: str
    academic_year: str
    semester_number: int
    division_code: str

    @property
    def label(self) -> str:
        return (
            f"{self.college_id}/{self.department_code}/{self.academic_year}/"
            f"SEM{self.semester_number}/{self.division_code}"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "college_id": self.college_id,
            "department_code": self.department_code,
            "academic_year": self.academic_year,
            "semester_number": self.semester_number,
            "division_code": self.division_code,
            "class_label": self.label,
        }


class HierarchyService:
    """Create hierarchy records and prove every selected parent relationship."""

    def __init__(self, database: Database, paths: DataPaths) -> None:
        self.database = database
        self.paths = paths

    def create_department(self, college_id: object, code: object, name: object) -> dict[str, str]:
        college_id = validate_path_identifier(college_id, "college ID")
        code = validate_path_identifier(code, "department code")
        clean_name, name_key = validate_college_name(name)
        created_directory: Path | None = None
        try:
            with self.database.transaction() as connection:
                college = self._college(connection, college_id)
                try:
                    cursor = connection.execute(
                        "INSERT INTO departments(college_pk, department_code, name, name_key) "
                        "VALUES (?, ?, ?, ?)",
                        (college["id"], code, clean_name, name_key),
                    )
                except sqlite3.IntegrityError as exc:
                    raise DuplicateError(f"department {code} already exists in {college_id}") from exc
                directory = self.paths.department_directory(college_id, code)
                self._create_directory(directory)
                created_directory = directory
                return {"department_code": code, "name": clean_name, "id": str(cursor.lastrowid)}
        except Exception:
            self._remove_empty_directory(created_directory)
            raise

    def create_academic_year(
        self, college_id: object, department_code: object, academic_year: object
    ) -> dict[str, str]:
        college_id, department_code, academic_year = self._validate_department_year(
            college_id, department_code, academic_year
        )
        created_directory: Path | None = None
        try:
            with self.database.transaction() as connection:
                department = self._department(connection, college_id, department_code)
                try:
                    cursor = connection.execute(
                        "INSERT INTO academic_years(department_pk, academic_year) VALUES (?, ?)",
                        (department["id"], academic_year),
                    )
                except sqlite3.IntegrityError as exc:
                    raise DuplicateError("academic year already exists for this department") from exc
                directory = self.paths.academic_year_directory(
                    college_id, department_code, academic_year
                )
                self._create_directory(directory)
                created_directory = directory
                return {"academic_year": academic_year, "id": str(cursor.lastrowid)}
        except Exception:
            self._remove_empty_directory(created_directory)
            raise

    def create_semester(
        self, college_id: object, department_code: object, academic_year: object, semester_number: object
    ) -> dict[str, object]:
        college_id, department_code, academic_year = self._validate_department_year(
            college_id, department_code, academic_year
        )
        semester_number = validate_semester_number(semester_number)
        created_directory: Path | None = None
        try:
            with self.database.transaction() as connection:
                year = self._academic_year(connection, college_id, department_code, academic_year)
                try:
                    cursor = connection.execute(
                        "INSERT INTO semesters(academic_year_pk, semester_number) VALUES (?, ?)",
                        (year["id"], semester_number),
                    )
                except sqlite3.IntegrityError as exc:
                    raise DuplicateError("semester already exists for this academic year") from exc
                directory = self.paths.semester_directory(
                    college_id, department_code, academic_year, semester_number
                )
                self._create_directory(directory)
                created_directory = directory
                return {"semester_number": semester_number, "id": str(cursor.lastrowid)}
        except Exception:
            self._remove_empty_directory(created_directory)
            raise

    def create_division(
        self,
        college_id: object,
        department_code: object,
        academic_year: object,
        semester_number: object,
        division_code: object,
    ) -> ClassScope:
        college_id, department_code, academic_year = self._validate_department_year(
            college_id, department_code, academic_year
        )
        semester_number = validate_semester_number(semester_number)
        division_code = validate_path_identifier(division_code, "division code")
        created_directory: Path | None = None
        try:
            with self.database.transaction() as connection:
                semester = self._semester(
                    connection, college_id, department_code, academic_year, semester_number
                )
                try:
                    cursor = connection.execute(
                        "INSERT INTO divisions(semester_pk, division_code) VALUES (?, ?)",
                        (semester["id"], division_code),
                    )
                except sqlite3.IntegrityError as exc:
                    raise DuplicateError("division already exists for this semester") from exc
                directory = self.paths.division_directory(
                    college_id, department_code, academic_year, semester_number, division_code
                )
                self._create_directory(directory)
                created_directory = directory
                (created_directory / "students").mkdir(exist_ok=False)
                return ClassScope(
                    division_pk=cursor.lastrowid,
                    college_id=college_id,
                    department_code=department_code,
                    academic_year=academic_year,
                    semester_number=semester_number,
                    division_code=division_code,
                )
        except Exception:
            self._remove_created_division(created_directory)
            raise

    def resolve_scope(
        self,
        college_id: object,
        department_code: object,
        academic_year: object,
        semester_number: object,
        division_code: object,
    ) -> ClassScope:
        college_id, department_code, academic_year = self._validate_department_year(
            college_id, department_code, academic_year
        )
        semester_number = validate_semester_number(semester_number)
        division_code = validate_path_identifier(division_code, "division code")
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT d.id AS division_pk, c.college_id, dp.department_code,
                       ay.academic_year, s.semester_number, d.division_code
                FROM divisions d
                JOIN semesters s ON s.id = d.semester_pk
                JOIN academic_years ay ON ay.id = s.academic_year_pk
                JOIN departments dp ON dp.id = ay.department_pk
                JOIN colleges c ON c.id = dp.college_pk
                WHERE c.college_id = ? AND dp.department_code = ?
                  AND ay.academic_year = ? AND s.semester_number = ?
                  AND d.division_code = ?
                """,
                (college_id, department_code, academic_year, semester_number, division_code),
            ).fetchone()
        if row is None:
            raise ValidationError("the selected division does not belong to the selected class hierarchy")
        return ClassScope(
            division_pk=row["division_pk"],
            college_id=row["college_id"],
            department_code=row["department_code"],
            academic_year=row["academic_year"],
            semester_number=row["semester_number"],
            division_code=row["division_code"],
        )

    def list_departments(self, college_id: object) -> list[dict[str, str]]:
        college_id = validate_path_identifier(college_id, "college ID")
        with self.database.connect() as connection:
            self._college(connection, college_id)
            rows = connection.execute(
                "SELECT department_code, name FROM departments dp JOIN colleges c ON c.id = dp.college_pk "
                "WHERE c.college_id = ? ORDER BY department_code",
                (college_id,),
            ).fetchall()
        return [{"department_code": row["department_code"], "name": row["name"]} for row in rows]

    def list_academic_years(self, college_id: object, department_code: object) -> list[str]:
        college_id = validate_path_identifier(college_id, "college ID")
        department_code = validate_path_identifier(department_code, "department code")
        with self.database.connect() as connection:
            department = self._department(connection, college_id, department_code)
            rows = connection.execute(
                "SELECT academic_year FROM academic_years WHERE department_pk = ? ORDER BY academic_year DESC",
                (department["id"],),
            ).fetchall()
        return [row["academic_year"] for row in rows]

    def list_semesters(self, college_id: object, department_code: object, academic_year: object) -> list[int]:
        college_id, department_code, academic_year = self._validate_department_year(
            college_id, department_code, academic_year
        )
        with self.database.connect() as connection:
            year = self._academic_year(connection, college_id, department_code, academic_year)
            rows = connection.execute(
                "SELECT semester_number FROM semesters WHERE academic_year_pk = ? ORDER BY semester_number",
                (year["id"],),
            ).fetchall()
        return [row["semester_number"] for row in rows]

    def list_divisions(
        self, college_id: object, department_code: object, academic_year: object, semester_number: object
    ) -> list[str]:
        college_id, department_code, academic_year = self._validate_department_year(
            college_id, department_code, academic_year
        )
        semester_number = validate_semester_number(semester_number)
        with self.database.connect() as connection:
            semester = self._semester(
                connection, college_id, department_code, academic_year, semester_number
            )
            rows = connection.execute(
                "SELECT division_code FROM divisions WHERE semester_pk = ? ORDER BY division_code",
                (semester["id"],),
            ).fetchall()
        return [row["division_code"] for row in rows]

    @staticmethod
    def _create_directory(directory: Path) -> None:
        if directory.exists():
            raise StorageError(f"storage directory already exists: {directory.name}")
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise StorageError("could not create class storage directory") from exc

    @staticmethod
    def _remove_empty_directory(directory: Path | None) -> None:
        if directory is None:
            return
        try:
            directory.rmdir()
        except OSError:
            pass

    @staticmethod
    def _remove_created_division(directory: Path | None) -> None:
        if directory is None:
            return
        try:
            students = directory / "students"
            if students.exists():
                students.rmdir()
            directory.rmdir()
        except OSError:
            pass

    @staticmethod
    def _college(connection: sqlite3.Connection, college_id: str) -> sqlite3.Row:
        row = connection.execute(
            "SELECT id FROM colleges WHERE college_id = ?", (college_id,)
        ).fetchone()
        if row is None:
            raise ValidationError("college does not exist")
        return row

    def _department(
        self, connection: sqlite3.Connection, college_id: str, department_code: str
    ) -> sqlite3.Row:
        row = connection.execute(
            """
            SELECT dp.id FROM departments dp
            JOIN colleges c ON c.id = dp.college_pk
            WHERE c.college_id = ? AND dp.department_code = ?
            """,
            (college_id, department_code),
        ).fetchone()
        if row is None:
            raise ValidationError("department does not belong to the selected college")
        return row

    def _academic_year(
        self, connection: sqlite3.Connection, college_id: str, department_code: str, academic_year: str
    ) -> sqlite3.Row:
        department = self._department(connection, college_id, department_code)
        row = connection.execute(
            "SELECT id FROM academic_years WHERE department_pk = ? AND academic_year = ?",
            (department["id"], academic_year),
        ).fetchone()
        if row is None:
            raise ValidationError("academic year does not belong to the selected department")
        return row

    def _semester(
        self,
        connection: sqlite3.Connection,
        college_id: str,
        department_code: str,
        academic_year: str,
        semester_number: int,
    ) -> sqlite3.Row:
        year = self._academic_year(connection, college_id, department_code, academic_year)
        row = connection.execute(
            "SELECT id FROM semesters WHERE academic_year_pk = ? AND semester_number = ?",
            (year["id"], semester_number),
        ).fetchone()
        if row is None:
            raise ValidationError("semester does not belong to the selected academic year")
        return row

    @staticmethod
    def _validate_department_year(
        college_id: object, department_code: object, academic_year: object
    ) -> tuple[str, str, str]:
        return (
            validate_path_identifier(college_id, "college ID"),
            validate_path_identifier(department_code, "department code"),
            validate_academic_year(academic_year),
        )
