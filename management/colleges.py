"""College registration service for the first multi-college implementation step."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import uuid

from .database import Database
from .errors import DuplicateError
from .storage import DataPaths
from .validation import validate_college_name


@dataclass(frozen=True)
class College:
    """A college returned by the administrative service or API."""

    college_id: str
    name: str
    created_at: str
    storage_path: Path

    def to_dict(self, data_root: Path) -> dict[str, str]:
        """Return API-safe fields without exposing an absolute host path."""
        return {
            "college_id": self.college_id,
            "name": self.name,
            "created_at": self.created_at,
            "storage_path": self.storage_path.relative_to(data_root).as_posix(),
        }


class CollegeRegistry:
    """Create and list colleges while keeping SQLite and storage consistent."""

    def __init__(self, data_root: Path | str) -> None:
        self.paths = DataPaths(Path(data_root))
        self.paths.ensure_base_directories()
        self.database = Database(self.paths.database_path)
        self.database.initialize()

    def register(self, name: object) -> College:
        """Validate, persist, and provision one college atomically as practical.

        SQLite cannot roll back a filesystem operation.  The directory is
        therefore created while the database transaction is still open; if a
        later database failure occurs, the newly-created *empty* directory is
        removed as compensation.  A failed operation never leaves a college
        row that looks active without its storage folder.
        """
        clean_name, name_key = validate_college_name(name)
        created_directory: Path | None = None

        try:
            with self.database.transaction() as connection:
                existing = connection.execute(
                    "SELECT college_id FROM colleges WHERE name_key = ?", (name_key,)
                ).fetchone()
                if existing:
                    raise DuplicateError(
                        f"college '{clean_name}' already exists as {existing['college_id']}"
                    )

                # The temporary value keeps college_id NOT NULL while SQLite
                # allocates the integer row ID used for the stable COLnnn ID.
                temporary_id = f"PENDING-{uuid.uuid4().hex}"
                cursor = connection.execute(
                    "INSERT INTO colleges(college_id, name, name_key) VALUES (?, ?, ?)",
                    (temporary_id, clean_name, name_key),
                )
                college_id = f"COL{cursor.lastrowid:03d}"
                connection.execute(
                    "UPDATE colleges SET college_id = ? WHERE id = ?",
                    (college_id, cursor.lastrowid),
                )

                created_directory = self.paths.create_college_directory(college_id)
                row = connection.execute(
                    "SELECT college_id, name, created_at FROM colleges WHERE id = ?",
                    (cursor.lastrowid,),
                ).fetchone()

            return self._college_from_row(row)
        except sqlite3.IntegrityError as exc:
            self._remove_empty_directory(created_directory)
            raise DuplicateError(f"college '{clean_name}' already exists") from exc
        except Exception:
            self._remove_empty_directory(created_directory)
            raise

    def list_colleges(self) -> list[College]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT college_id, name, created_at FROM colleges ORDER BY id"
            ).fetchall()
        return [self._college_from_row(row) for row in rows]

    def _college_from_row(self, row: sqlite3.Row) -> College:
        return College(
            college_id=row["college_id"],
            name=row["name"],
            created_at=row["created_at"],
            storage_path=self.paths.college_directory(row["college_id"]),
        )

    @staticmethod
    def _remove_empty_directory(directory: Path | None) -> None:
        if directory is None:
            return
        try:
            directory.rmdir()
        except OSError:
            # The original exception is more useful.  This only removes the
            # directory we just created, and only when it is still empty.
            pass
