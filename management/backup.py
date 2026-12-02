"""SQLite backup, verification, and recovery preparation utilities."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sqlite3

from .database import Database
from .errors import SecurityConfigurationError, ValidationError
from .storage import DataPaths


class BackupService:
    """Create consistent SQLite backups without placing them in web-accessible paths."""

    def __init__(self, database: Database, paths: DataPaths) -> None:
        self.database = database
        self.paths = paths

    def create(self) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = self.paths.backups_root / f"attendance-{stamp}.sqlite3"
        # sqlite backup() takes a consistent snapshot even while attendance is
        # writing; do not copy the live file directly.
        source = self.database.connect()
        destination = sqlite3.connect(target)
        try:
            source.backup(destination)
        finally:
            destination.close()
            source.close()
        self.verify(target)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass  # Windows ACLs must be configured by the deployment account.
        return target

    def verify(self, backup_path: Path | str) -> None:
        path = Path(backup_path).resolve()
        try:
            path.relative_to(self.paths.backups_root)
        except ValueError as exc:
            raise ValidationError("backup path is outside the managed backup directory") from exc
        if not path.is_file():
            raise ValidationError("backup file does not exist")
        connection = sqlite3.connect(path)
        try:
            result = connection.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            connection.close()
        if result != "ok":
            raise SecurityConfigurationError("backup integrity check failed")

    def restore_in_maintenance_mode(self, backup_name: str) -> None:
        """Restore only after the web server has been stopped by an operator.

        This intentionally is not exposed as an HTTP endpoint.  Restoration
        overwrites the live database and therefore needs an approved, offline
        maintenance procedure plus a fresh backup of the current file.
        """
        if Path(backup_name).name != backup_name or not backup_name.endswith(".sqlite3"):
            raise ValidationError("invalid backup name")
        source = (self.paths.backups_root / backup_name).resolve()
        self.verify(source)
        live = self.paths.database_path
        safety_copy = self.paths.backups_root / f"pre-restore-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.sqlite3"
        shutil.copy2(live, safety_copy)
        shutil.copy2(source, live)
