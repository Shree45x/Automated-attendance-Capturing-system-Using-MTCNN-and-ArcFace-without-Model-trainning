"""Student records and their validated, division-scoped directories."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sqlite3
import uuid

from .database import Database
from .errors import DuplicateError, NotFoundError, StorageError
from .hierarchy import ClassScope, HierarchyService
from .storage import DataPaths
from .validation import validate_person_name, validate_student_number


@dataclass(frozen=True)
class Student:
    student_pk: int
    student_uid: str
    student_number: str
    full_name: str
    registration_status: str
    scope: ClassScope

    def to_dict(self) -> dict[str, object]:
        return {
            "student_id": self.student_uid,
            "student_number": self.student_number,
            "full_name": self.full_name,
            "registration_status": self.registration_status,
            **self.scope.to_dict(),
        }


class StudentService:
    """Create students without allowing IDs or files to cross a class boundary."""

    def __init__(self, database: Database, paths: DataPaths, hierarchy: HierarchyService) -> None:
        self.database = database
        self.paths = paths
        self.hierarchy = hierarchy

    def create(self, scope: ClassScope, student_number: object, full_name: object) -> Student:
        student_number = validate_student_number(student_number)
        full_name = validate_person_name(full_name)
        created_directory: Path | None = None
        try:
            with self.database.transaction() as connection:
                temporary_uid = f"PENDING-{uuid.uuid4().hex}"
                try:
                    cursor = connection.execute(
                        """
                        INSERT INTO students(student_uid, division_pk, student_number, full_name)
                        VALUES (?, ?, ?, ?)
                        """,
                        (temporary_uid, scope.division_pk, student_number, full_name),
                    )
                except sqlite3.IntegrityError as exc:
                    raise DuplicateError(
                        "student number already exists in the selected division"
                    ) from exc
                student_uid = f"STU{cursor.lastrowid:06d}"
                connection.execute(
                    "UPDATE students SET student_uid = ? WHERE id = ?",
                    (student_uid, cursor.lastrowid),
                )
                directory = self.paths.student_directory(scope, student_uid)
                self._create_student_directory(directory, student_uid, student_number, full_name, scope)
                created_directory = directory
                row = connection.execute(
                    """
                    SELECT id, student_uid, student_number, full_name, registration_status
                    FROM students WHERE id = ?
                    """,
                    (cursor.lastrowid,),
                ).fetchone()
            return self._student_from_row(row, scope)
        except Exception:
            self._remove_created_student_directory(created_directory)
            raise

    def get(self, student_uid: object) -> Student:
        if not isinstance(student_uid, str):
            raise NotFoundError("student does not exist")
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT st.id AS student_pk, st.student_uid, st.student_number, st.full_name,
                       st.registration_status, d.id AS division_pk, c.college_id,
                       dp.department_code, ay.academic_year, se.semester_number, d.division_code
                FROM students st
                JOIN divisions d ON d.id = st.division_pk
                JOIN semesters se ON se.id = d.semester_pk
                JOIN academic_years ay ON ay.id = se.academic_year_pk
                JOIN departments dp ON dp.id = ay.department_pk
                JOIN colleges c ON c.id = dp.college_pk
                WHERE st.student_uid = ?
                """,
                (student_uid.strip(),),
            ).fetchone()
        if row is None:
            raise NotFoundError("student does not exist")
        scope = ClassScope(
            division_pk=row["division_pk"],
            college_id=row["college_id"],
            department_code=row["department_code"],
            academic_year=row["academic_year"],
            semester_number=row["semester_number"],
            division_code=row["division_code"],
        )
        return self._student_from_row(row, scope)

    def list_for_scope(self, scope: ClassScope) -> list[Student]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id AS student_pk, student_uid, student_number, full_name, registration_status
                FROM students WHERE division_pk = ? ORDER BY student_number, student_uid
                """,
                (scope.division_pk,),
            ).fetchall()
        return [self._student_from_row(row, scope) for row in rows]

    def set_status(self, student_pk: int, status: str, failure_reason: str | None = None) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE students
                SET registration_status = ?, failure_reason = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (status, failure_reason, student_pk),
            )

    @staticmethod
    def _student_from_row(row: sqlite3.Row, scope: ClassScope) -> Student:
        return Student(
            student_pk=row["student_pk"] if "student_pk" in row.keys() else row["id"],
            student_uid=row["student_uid"],
            student_number=row["student_number"],
            full_name=row["full_name"],
            registration_status=row["registration_status"],
            scope=scope,
        )

    @staticmethod
    def _create_student_directory(
        directory: Path,
        student_uid: str,
        student_number: str,
        full_name: str,
        scope: ClassScope,
    ) -> None:
        if directory.exists():
            raise StorageError(f"storage directory already exists for {student_uid}")
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            # Another process won the race after the existence check.  It is
            # not our directory and must never be removed by this operation.
            raise StorageError(f"storage directory already exists for {student_uid}") from exc
        except OSError as exc:
            raise StorageError(f"could not create storage for {student_uid}") from exc
        try:
            (directory / "faces" / "original").mkdir(parents=True, exist_ok=False)
            (directory / "faces" / "approved").mkdir(parents=True, exist_ok=False)
            profile = {
                "student_id": student_uid,
                "student_number": student_number,
                "full_name": full_name,
                **scope.to_dict(),
            }
            temporary = directory / "profile.json.tmp"
            temporary.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
            temporary.replace(directory / "profile.json")
        except OSError as exc:
            # directory was generated from a new UID and this method created
            # it, so compensating cleanup cannot touch another student.
            shutil.rmtree(directory, ignore_errors=True)
            raise StorageError(f"could not create storage for {student_uid}") from exc

    @staticmethod
    def _remove_created_student_directory(directory: Path | None) -> None:
        if directory is None or not directory.exists():
            return
        # This path was just generated from a validated UID.  It is removed
        # only after a failed transaction, so it cannot contain another
        # student's files.
        shutil.rmtree(directory, ignore_errors=True)
