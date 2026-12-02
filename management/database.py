"""SQLite bootstrap and transaction helpers for multi-college attendance."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator


SCHEMA_VERSION = 3


# Version 1 creates the complete relational foundation.  Only the colleges
# service is exposed in this first implementation step; later steps will add
# services for the child tables without needing a disruptive schema rewrite.
SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS colleges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    college_id TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS departments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    college_pk INTEGER NOT NULL REFERENCES colleges(id) ON DELETE RESTRICT,
    department_code TEXT NOT NULL,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(college_pk, department_code),
    UNIQUE(college_pk, name_key)
);

CREATE TABLE IF NOT EXISTS academic_years (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    department_pk INTEGER NOT NULL REFERENCES departments(id) ON DELETE RESTRICT,
    academic_year TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(department_pk, academic_year)
);

CREATE TABLE IF NOT EXISTS semesters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    academic_year_pk INTEGER NOT NULL REFERENCES academic_years(id) ON DELETE RESTRICT,
    semester_number INTEGER NOT NULL CHECK (semester_number BETWEEN 1 AND 12),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(academic_year_pk, semester_number)
);

CREATE TABLE IF NOT EXISTS divisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    semester_pk INTEGER NOT NULL REFERENCES semesters(id) ON DELETE RESTRICT,
    division_code TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(semester_pk, division_code)
);

CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_uid TEXT NOT NULL UNIQUE,
    division_pk INTEGER NOT NULL REFERENCES divisions(id) ON DELETE RESTRICT,
    student_number TEXT NOT NULL,
    full_name TEXT NOT NULL,
    registration_status TEXT NOT NULL DEFAULT 'PENDING_IMAGES'
        CHECK (registration_status IN (
            'PENDING_IMAGES', 'ENROLLING', 'READY', 'FAILED', 'CANCELLED'
        )),
    failure_reason TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(division_pk, student_number)
);

CREATE TABLE IF NOT EXISTS face_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_pk INTEGER NOT NULL REFERENCES students(id) ON DELETE RESTRICT,
    content_sha256 TEXT NOT NULL,
    original_path TEXT NOT NULL,
    approved_path TEXT,
    processing_status TEXT NOT NULL
        CHECK (processing_status IN ('PENDING', 'ACCEPTED', 'REJECTED', 'FAILED')),
    detector_confidence REAL,
    failure_reason TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(student_pk, content_sha256)
);

CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_pk INTEGER NOT NULL REFERENCES students(id) ON DELETE RESTRICT,
    face_image_pk INTEGER NOT NULL REFERENCES face_images(id) ON DELETE RESTRICT,
    model_name TEXT NOT NULL,
    embedding_dimension INTEGER NOT NULL CHECK (embedding_dimension = 512),
    is_l2_normalized INTEGER NOT NULL CHECK (is_l2_normalized IN (0, 1)),
    vector_blob BLOB NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(face_image_pk, model_name)
);

CREATE INDEX IF NOT EXISTS idx_departments_college ON departments(college_pk);
CREATE INDEX IF NOT EXISTS idx_academic_years_department ON academic_years(department_pk);
CREATE INDEX IF NOT EXISTS idx_semesters_academic_year ON semesters(academic_year_pk);
CREATE INDEX IF NOT EXISTS idx_divisions_semester ON divisions(semester_pk);
CREATE INDEX IF NOT EXISTS idx_students_division ON students(division_pk);
CREATE INDEX IF NOT EXISTS idx_face_images_student ON face_images(student_pk);
CREATE INDEX IF NOT EXISTS idx_embeddings_student ON embeddings(student_pk);
"""


# Version 2 adds calibration and attendance.  Embeddings stay associated with
# a student and a face image; sessions read only the records reachable from the
# selected division, never from the whole database.
SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS calibration_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    division_pk INTEGER NOT NULL REFERENCES divisions(id) ON DELETE RESTRICT,
    threshold REAL NOT NULL CHECK (threshold >= -1.0 AND threshold <= 1.0),
    minimum_margin REAL NOT NULL CHECK (minimum_margin >= 0.0 AND minimum_margin <= 2.0),
    false_acceptance_rate REAL NOT NULL CHECK (false_acceptance_rate >= 0.0 AND false_acceptance_rate <= 1.0),
    false_rejection_rate REAL NOT NULL CHECK (false_rejection_rate >= 0.0 AND false_rejection_rate <= 1.0),
    genuine_count INTEGER NOT NULL CHECK (genuine_count > 0),
    impostor_count INTEGER NOT NULL CHECK (impostor_count > 0),
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_calibration_per_division
    ON calibration_profiles(division_pk) WHERE active = 1;

CREATE TABLE IF NOT EXISTS attendance_sessions (
    session_id TEXT PRIMARY KEY,
    division_pk INTEGER NOT NULL REFERENCES divisions(id) ON DELETE RESTRICT,
    calibration_profile_pk INTEGER NOT NULL REFERENCES calibration_profiles(id) ON DELETE RESTRICT,
    camera_source TEXT NOT NULL,
    liveness_status TEXT NOT NULL DEFAULT 'NOT_IMPLEMENTED'
        CHECK (liveness_status IN ('NOT_IMPLEMENTED', 'PASSED', 'FAILED')),
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'STOPPED', 'INTERRUPTED', 'FAILED')),
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    stopped_at TEXT,
    failure_reason TEXT
);

CREATE TABLE IF NOT EXISTS attendance_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES attendance_sessions(session_id) ON DELETE RESTRICT,
    student_pk INTEGER NOT NULL REFERENCES students(id) ON DELETE RESTRICT,
    status TEXT NOT NULL CHECK (status IN ('PRESENT', 'ABSENT')),
    marked_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    similarity_score REAL,
    margin_score REAL,
    source TEXT NOT NULL CHECK (source IN ('RECOGNITION', 'MANUAL')),
    corrected_at TEXT,
    correction_note TEXT,
    UNIQUE(session_id, student_pk)
);

CREATE TABLE IF NOT EXISTS recognition_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES attendance_sessions(session_id) ON DELETE RESTRICT,
    student_pk INTEGER REFERENCES students(id) ON DELETE RESTRICT,
    outcome TEXT NOT NULL CHECK (outcome IN ('RECOGNIZED', 'UNKNOWN', 'AMBIGUOUS', 'ERROR')),
    detected_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    detector_confidence REAL,
    similarity_score REAL,
    margin_score REAL,
    detail TEXT
);

CREATE TABLE IF NOT EXISTS frame_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES attendance_sessions(session_id) ON DELETE RESTRICT,
    captured_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    faces_detected INTEGER NOT NULL CHECK (faces_detected >= 0),
    detection_ms REAL NOT NULL CHECK (detection_ms >= 0),
    embedding_ms REAL NOT NULL CHECK (embedding_ms >= 0),
    retrieval_ms REAL NOT NULL CHECK (retrieval_ms >= 0),
    total_ms REAL NOT NULL CHECK (total_ms >= 0)
);

CREATE INDEX IF NOT EXISTS idx_calibration_division ON calibration_profiles(division_pk);
CREATE INDEX IF NOT EXISTS idx_sessions_division ON attendance_sessions(division_pk);
CREATE INDEX IF NOT EXISTS idx_records_session ON attendance_records(session_id);
CREATE INDEX IF NOT EXISTS idx_events_session ON recognition_events(session_id);
CREATE INDEX IF NOT EXISTS idx_metrics_session ON frame_metrics(session_id);
"""


# Identity and audit records are deliberately separate from face vectors.  No
# password, session token, raw image, or embedding is ever written to audit_logs.
SCHEMA_V3 = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    username_key TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('SUPER_ADMIN', 'COLLEGE_ADMIN', 'FACULTY', 'VIEWER')),
    college_pk INTEGER REFERENCES colleges(id) ON DELETE RESTRICT,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    password_version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (
        (role = 'SUPER_ADMIN' AND college_pk IS NULL) OR
        (role <> 'SUPER_ADMIN' AND college_pk IS NOT NULL)
    )
);

CREATE TABLE IF NOT EXISTS faculty_divisions (
    user_pk INTEGER NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    division_pk INTEGER NOT NULL REFERENCES divisions(id) ON DELETE RESTRICT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(user_pk, division_pk)
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash TEXT NOT NULL UNIQUE,
    user_pk INTEGER NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    password_version INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    revoked_at TEXT,
    ip_address TEXT,
    user_agent_hash TEXT
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_user_pk INTEGER REFERENCES users(id) ON DELETE RESTRICT,
    college_pk INTEGER REFERENCES colleges(id) ON DELETE RESTRICT,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    ip_address TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS biometric_retention_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_pk INTEGER NOT NULL UNIQUE REFERENCES students(id) ON DELETE RESTRICT,
    requested_by_user_pk INTEGER REFERENCES users(id) ON DELETE RESTRICT,
    reason TEXT NOT NULL,
    purge_after TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'COMPLETED', 'CANCELLED')),
    completed_at TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_users_college ON users(college_pk);
CREATE INDEX IF NOT EXISTS idx_faculty_divisions_division ON faculty_divisions(division_pk);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_token ON auth_sessions(token_hash);
CREATE INDEX IF NOT EXISTS idx_audit_logs_college_created ON audit_logs(college_pk, created_at);
"""


MIGRATIONS = {
    1: SCHEMA_V1,
    2: SCHEMA_V2,
    3: SCHEMA_V3,
}


class Database:
    """Open the application's SQLite database with safe, short transactions."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            applied = {
                row["version"]
                for row in connection.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for version, migration in MIGRATIONS.items():
                if version in applied:
                    continue
                connection.executescript(migration)
                connection.execute(
                    "INSERT INTO schema_migrations(version) VALUES (?)", (version,)
                )

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield one write transaction that commits or rolls back as a unit."""
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
        except Exception:
            connection.rollback()
            raise
        else:
            connection.commit()
        finally:
            connection.close()
