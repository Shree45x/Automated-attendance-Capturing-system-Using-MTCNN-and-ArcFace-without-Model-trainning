"""Class-scoped real-time recognition, attendance persistence, and reports."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date
from io import BytesIO, StringIO
import threading
import time
import uuid
from typing import Any, Callable

import cv2
import numpy as np

from .calibration import CalibrationProfile, CalibrationService
from .database import Database
from .errors import NotFoundError, StateError, ValidationError
from .hierarchy import ClassScope


@dataclass(frozen=True)
class GalleryStudent:
    student_pk: int
    student_uid: str
    full_name: str


@dataclass(frozen=True)
class Match:
    student: GalleryStudent
    score: float
    runner_up_score: float | None

    @property
    def margin(self) -> float:
        return self.score - self.runner_up_score if self.runner_up_score is not None else 1.0


class ClassGallery:
    """A flat in-memory matrix containing only one selected division's vectors."""

    def __init__(self, vectors: np.ndarray, students: list[GalleryStudent]) -> None:
        if vectors.ndim != 2 or vectors.shape[1] != 512 or len(vectors) != len(students):
            raise ValueError("gallery must align 512-value vectors with students")
        self.vectors = vectors.astype(np.float32, copy=False)
        self.students = students

    def match(self, probe: np.ndarray) -> Match:
        probe = self._normalise_probe(probe)
        scores = self.vectors @ probe  # one fast vectorized cosine search for the class
        best_by_student: dict[int, tuple[float, GalleryStudent]] = {}
        for score, student in zip(scores, self.students):
            prior = best_by_student.get(student.student_pk)
            if prior is None or float(score) > prior[0]:
                best_by_student[student.student_pk] = (float(score), student)
        ranked = sorted(best_by_student.values(), key=lambda item: item[0], reverse=True)
        best_score, best_student = ranked[0]
        runner_score = ranked[1][0] if len(ranked) > 1 else None
        return Match(best_student, best_score, runner_score)

    @staticmethod
    def _normalise_probe(probe: object) -> np.ndarray:
        vector = np.asarray(probe, dtype=np.float32).reshape(-1)
        if vector.size != 512 or not np.all(np.isfinite(vector)):
            raise ValueError("pipeline returned an invalid embedding")
        magnitude = float(np.linalg.norm(vector))
        if magnitude <= 1e-12:
            raise ValueError("pipeline returned a zero embedding")
        return vector / magnitude


@dataclass
class RecognitionObservation:
    outcome: str
    student: GalleryStudent | None
    detector_confidence: float | None
    similarity_score: float | None
    margin_score: float | None
    detail: str
    attendance_marked: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "student_id": self.student.student_uid if self.student else None,
            "student_name": self.student.full_name if self.student else None,
            "detector_confidence": self.detector_confidence,
            "similarity_score": self.similarity_score,
            "margin_score": self.margin_score,
            "detail": self.detail,
            "attendance_marked": self.attendance_marked,
        }


@dataclass(frozen=True)
class FrameResult:
    faces_detected: int
    detection_ms: float
    embedding_ms: float
    retrieval_ms: float
    total_ms: float
    observations: list[RecognitionObservation]

    def to_dict(self) -> dict[str, object]:
        return {
            "faces_detected": self.faces_detected,
            "timing_ms": {
                "detection": round(self.detection_ms, 2),
                "embedding": round(self.embedding_ms, 2),
                "retrieval": round(self.retrieval_ms, 2),
                "total": round(self.total_ms, 2),
            },
            "recognitions": [item.to_dict() for item in self.observations],
        }


class AttendanceRepository:
    """Database queries that enforce class membership at every boundary."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def recover_interrupted_sessions(self) -> None:
        """A server restart cannot leave a previous camera session 'RUNNING'."""
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE attendance_sessions
                SET status = 'INTERRUPTED', stopped_at = CURRENT_TIMESTAMP,
                    failure_reason = 'server restarted before session was stopped'
                WHERE status = 'RUNNING'
                """
            )

    def scope_for_session(self, session_id: str) -> ClassScope:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT d.id AS division_pk, c.college_id, dp.department_code, ay.academic_year,
                       se.semester_number, d.division_code
                FROM attendance_sessions ats
                JOIN divisions d ON d.id = ats.division_pk
                JOIN semesters se ON se.id = d.semester_pk
                JOIN academic_years ay ON ay.id = se.academic_year_pk
                JOIN departments dp ON dp.id = ay.department_pk
                JOIN colleges c ON c.id = dp.college_pk
                WHERE ats.session_id = ?
                """, (session_id,)
            ).fetchone()
        if row is None:
            raise NotFoundError("attendance session does not exist")
        return ClassScope(row["division_pk"], row["college_id"], row["department_code"], row["academic_year"], row["semester_number"], row["division_code"])

    def load_gallery(self, scope: ClassScope) -> ClassGallery:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT st.id AS student_pk, st.student_uid, st.full_name,
                       e.embedding_dimension, e.vector_blob
                FROM students st
                JOIN embeddings e ON e.student_pk = st.id
                WHERE st.division_pk = ? AND st.registration_status = 'READY'
                  AND e.model_name = 'ArcFace' AND e.is_l2_normalized = 1
                ORDER BY st.id, e.id
                """,
                (scope.division_pk,),
            ).fetchall()
        vectors: list[np.ndarray] = []
        students: list[GalleryStudent] = []
        for row in rows:
            vector = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
            if row["embedding_dimension"] != 512 or vector.size != 512:
                continue  # corrupted records are never loaded for recognition
            if not np.all(np.isfinite(vector)):
                continue
            magnitude = float(np.linalg.norm(vector))
            if magnitude <= 1e-12:
                continue
            vectors.append(vector / magnitude)
            students.append(GalleryStudent(row["student_pk"], row["student_uid"], row["full_name"]))
        if not vectors:
            raise StateError("the selected class has no READY students with valid ArcFace embeddings")
        return ClassGallery(np.vstack(vectors), students)

    def create_session(
        self, scope: ClassScope, calibration: CalibrationProfile, camera_source: str
    ) -> str:
        session_id = uuid.uuid4().hex
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO attendance_sessions(
                    session_id, division_pk, calibration_profile_pk, camera_source, status
                ) VALUES (?, ?, ?, ?, 'RUNNING')
                """,
                (session_id, scope.division_pk, calibration.profile_id, camera_source),
            )
        return session_id

    def store_frame(self, session_id: str, frame: FrameResult) -> None:
        """Persist timings/events and atomically mark newly recognized students."""
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO frame_metrics(
                    session_id, faces_detected, detection_ms, embedding_ms, retrieval_ms, total_ms
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    frame.faces_detected,
                    frame.detection_ms,
                    frame.embedding_ms,
                    frame.retrieval_ms,
                    frame.total_ms,
                ),
            )
            for observation in frame.observations:
                connection.execute(
                    """
                    INSERT INTO recognition_events(
                        session_id, student_pk, outcome, detector_confidence,
                        similarity_score, margin_score, detail
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        observation.student.student_pk if observation.student else None,
                        observation.outcome,
                        observation.detector_confidence,
                        observation.similarity_score,
                        observation.margin_score,
                        observation.detail[:500],
                    ),
                )
                if observation.outcome != "RECOGNIZED" or observation.student is None:
                    continue
                cursor = connection.execute(
                    """
                    INSERT INTO attendance_records(
                        session_id, student_pk, status, similarity_score, margin_score, source
                    ) VALUES (?, ?, 'PRESENT', ?, ?, 'RECOGNITION')
                    ON CONFLICT(session_id, student_pk) DO NOTHING
                    """,
                    (
                        session_id,
                        observation.student.student_pk,
                        observation.similarity_score,
                        observation.margin_score,
                    ),
                )
                if cursor.rowcount:
                    observation.attendance_marked = True

    def finish_session(self, session_id: str, status: str, failure_reason: str | None = None) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                """
                UPDATE attendance_sessions
                SET status = ?, stopped_at = CURRENT_TIMESTAMP, failure_reason = ?
                WHERE session_id = ? AND status = 'RUNNING'
                """,
                (status, failure_reason, session_id),
            )

    def correct_attendance(
        self, session_id: str, student_uid: object, status: object, note: object = None
    ) -> None:
        if status not in {"PRESENT", "ABSENT"}:
            raise ValidationError("correction status must be PRESENT or ABSENT")
        if not isinstance(student_uid, str) or not student_uid.strip():
            raise ValidationError("student_id is required")
        if note is not None and (not isinstance(note, str) or len(note) > 500):
            raise ValidationError("correction note must be at most 500 characters")
        with self.database.transaction() as connection:
            student = connection.execute(
                """
                SELECT st.id FROM attendance_sessions ses
                JOIN students st ON st.division_pk = ses.division_pk
                WHERE ses.session_id = ? AND st.student_uid = ?
                """,
                (session_id, student_uid.strip()),
            ).fetchone()
            if student is None:
                raise NotFoundError("student is not in this attendance session's class")
            connection.execute(
                """
                INSERT INTO attendance_records(
                    session_id, student_pk, status, source, corrected_at, correction_note
                ) VALUES (?, ?, ?, 'MANUAL', CURRENT_TIMESTAMP, ?)
                ON CONFLICT(session_id, student_pk) DO UPDATE SET
                    status = excluded.status,
                    source = 'MANUAL',
                    corrected_at = CURRENT_TIMESTAMP,
                    correction_note = excluded.correction_note
                """,
                (session_id, student["id"], status, note.strip() if isinstance(note, str) else None),
            )

    def session_summary(self, session_id: str) -> dict[str, object]:
        with self.database.connect() as connection:
            session = connection.execute(
                """
                SELECT ses.session_id, ses.status, ses.started_at, ses.stopped_at, ses.failure_reason,
                       ses.liveness_status, cp.threshold, cp.minimum_margin,
                       cp.false_acceptance_rate, cp.false_rejection_rate
                FROM attendance_sessions ses
                JOIN calibration_profiles cp ON cp.id = ses.calibration_profile_pk
                WHERE ses.session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if session is None:
                raise NotFoundError("attendance session does not exist")
            present = connection.execute(
                "SELECT COUNT(*) AS count FROM attendance_records WHERE session_id = ? AND status = 'PRESENT'",
                (session_id,),
            ).fetchone()["count"]
            metrics = connection.execute(
                """
                SELECT detection_ms, embedding_ms, retrieval_ms, total_ms, faces_detected, captured_at
                FROM frame_metrics WHERE session_id = ? ORDER BY id DESC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            events = connection.execute(
                """
                SELECT e.outcome, e.detected_at, e.detector_confidence, e.similarity_score,
                       e.margin_score, e.detail, st.student_uid, st.full_name
                FROM recognition_events e LEFT JOIN students st ON st.id = e.student_pk
                WHERE e.session_id = ? ORDER BY e.id DESC LIMIT 20
                """,
                (session_id,),
            ).fetchall()
        return {
            "session_id": session["session_id"],
            "status": session["status"],
            "started_at": session["started_at"],
            "stopped_at": session["stopped_at"],
            "failure_reason": session["failure_reason"],
            "liveness_status": session["liveness_status"],
            "calibration": {
                "threshold": session["threshold"],
                "minimum_margin": session["minimum_margin"],
                "false_acceptance_rate": session["false_acceptance_rate"],
                "false_rejection_rate": session["false_rejection_rate"],
            },
            "present_count": present,
            "latest_frame": dict(metrics) if metrics else None,
            "recent_events": [
                {
                    "outcome": event["outcome"],
                    "detected_at": event["detected_at"],
                    "student_id": event["student_uid"],
                    "student_name": event["full_name"],
                    "detector_confidence": event["detector_confidence"],
                    "similarity_score": event["similarity_score"],
                    "margin_score": event["margin_score"],
                    "detail": event["detail"],
                }
                for event in events
            ],
        }

    def report_rows(self, session_id: str) -> list[dict[str, object]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT DATE(ses.started_at) AS attendance_date, ses.session_id,
                       st.student_uid AS student_id, st.student_number, st.full_name,
                       COALESCE(ar.status, 'ABSENT') AS status, ar.marked_at,
                       ar.similarity_score, ar.margin_score, ar.source, ar.corrected_at,
                       ar.correction_note
                FROM attendance_sessions ses
                JOIN students st ON st.division_pk = ses.division_pk
                LEFT JOIN attendance_records ar ON ar.session_id = ses.session_id AND ar.student_pk = st.id
                WHERE ses.session_id = ?
                ORDER BY st.student_number, st.student_uid
                """,
                (session_id,),
            ).fetchall()
        if not rows:
            raise NotFoundError("attendance session does not exist or its class has no students")
        return [dict(row) for row in rows]


class AttendanceProcessor:
    """Measure and apply a calibrated decision to every valid face in one frame."""

    def __init__(self, pipeline: Any, gallery: ClassGallery, calibration: CalibrationProfile) -> None:
        self.pipeline = pipeline
        self.gallery = gallery
        self.calibration = calibration

    def process(self, frame: np.ndarray) -> FrameResult:
        total_started = time.perf_counter()
        detection_started = time.perf_counter()
        faces = self.pipeline.extract_faces(frame)
        detection_ms = (time.perf_counter() - detection_started) * 1000
        embedding_ms = 0.0
        retrieval_ms = 0.0
        observations: list[RecognitionObservation] = []
        for face in faces:
            try:
                embedding_started = time.perf_counter()
                embedding = self.pipeline.embed(face["crop_bgr"])
                embedding_ms += (time.perf_counter() - embedding_started) * 1000
                retrieval_started = time.perf_counter()
                match = self.gallery.match(embedding)
                retrieval_ms += (time.perf_counter() - retrieval_started) * 1000
                observations.append(self._decide(match, float(face["confidence"])))
            except Exception as exc:
                observations.append(
                    RecognitionObservation(
                        "ERROR", None, float(face.get("confidence", 0.0)), None, None,
                        f"face skipped: {type(exc).__name__}",
                    )
                )
        return FrameResult(
            faces_detected=len(faces),
            detection_ms=detection_ms,
            embedding_ms=embedding_ms,
            retrieval_ms=retrieval_ms,
            total_ms=(time.perf_counter() - total_started) * 1000,
            observations=observations,
        )

    def _decide(self, match: Match, confidence: float) -> RecognitionObservation:
        if match.score < self.calibration.threshold:
            return RecognitionObservation(
                "UNKNOWN", None, confidence, match.score, match.margin,
                "best class candidate did not meet this class's calibrated similarity threshold",
            )
        if match.margin < self.calibration.minimum_margin:
            return RecognitionObservation(
                "AMBIGUOUS", None, confidence, match.score, match.margin,
                "best candidate is too close to the next class candidate",
            )
        return RecognitionObservation(
            "RECOGNIZED", match.student, confidence, match.score, match.margin,
            "accepted by the class-specific calibrated rule",
        )


class CameraAttendanceRunner:
    """One camera thread.  It never reloads models or queries all colleges."""

    def __init__(
        self,
        session_id: str,
        processor: AttendanceProcessor,
        repository: AttendanceRepository,
        camera_source: int,
        frame_interval_seconds: float,
        camera_factory: Callable[[int], Any],
    ) -> None:
        self.session_id = session_id
        self.processor = processor
        self.repository = repository
        self.camera_source = camera_source
        self.frame_interval_seconds = frame_interval_seconds
        self.camera_factory = camera_factory
        self.stop_requested = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"attendance-{session_id[:8]}", daemon=True)
        self.last_frame: FrameResult | None = None

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_requested.set()
        self.thread.join(timeout=5)

    def _run(self) -> None:
        camera = None
        try:
            camera = self.camera_factory(self.camera_source)
            if not camera.isOpened():
                raise RuntimeError("could not open the selected webcam")
            while not self.stop_requested.is_set():
                cycle_started = time.perf_counter()
                ok, frame = camera.read()
                if not ok:
                    time.sleep(0.1)
                    continue
                result = self.processor.process(frame)
                self.repository.store_frame(self.session_id, result)
                self.last_frame = result
                remaining = self.frame_interval_seconds - (time.perf_counter() - cycle_started)
                if remaining > 0:
                    self.stop_requested.wait(remaining)
            self.repository.finish_session(self.session_id, "STOPPED")
        except Exception as exc:
            self.repository.finish_session(self.session_id, "FAILED", f"{type(exc).__name__}: {exc}")
        finally:
            if camera is not None:
                camera.release()


class AttendanceManager:
    """Coordinates the one active local webcam attendance session."""

    def __init__(
        self,
        repository: AttendanceRepository,
        calibrations: CalibrationService,
        pipeline: Any,
        camera_factory: Callable[[int], Any] = cv2.VideoCapture,
    ) -> None:
        self.repository = repository
        self.calibrations = calibrations
        self.pipeline = pipeline
        self.camera_factory = camera_factory
        self._lock = threading.Lock()
        self._runners: dict[str, CameraAttendanceRunner] = {}
        self.repository.recover_interrupted_sessions()

    def start(
        self, scope: ClassScope, camera_source: object = 0, frame_interval_seconds: object = 0.35
    ) -> dict[str, object]:
        source = self._camera_source(camera_source)
        try:
            interval = float(frame_interval_seconds)
        except (TypeError, ValueError) as exc:
            raise ValidationError("frame interval must be a number") from exc
        if not 0.05 <= interval <= 10.0:
            raise ValidationError("frame interval must be between 0.05 and 10 seconds")
        with self._lock:
            if any(runner.thread.is_alive() for runner in self._runners.values()):
                raise StateError("another attendance session is already using the local webcam")
            calibration = self.calibrations.active_for_scope(scope)
            gallery = self.repository.load_gallery(scope)
            session_id = self.repository.create_session(scope, calibration, str(source))
            runner = CameraAttendanceRunner(
                session_id,
                AttendanceProcessor(self.pipeline, gallery, calibration),
                self.repository,
                source,
                interval,
                self.camera_factory,
            )
            self._runners[session_id] = runner
            runner.start()
        return {
            "session_id": session_id,
            "scope": scope.to_dict(),
            "loaded_embeddings": len(gallery.vectors),
            "loaded_students": len({student.student_pk for student in gallery.students}),
            "calibration": calibration.to_dict(),
            "liveness_status": "NOT_IMPLEMENTED",
        }

    def stop(self, session_id: str) -> dict[str, object]:
        with self._lock:
            runner = self._runners.get(session_id)
        if runner is None:
            summary = self.repository.session_summary(session_id)
            if summary["status"] == "RUNNING":
                raise StateError("this running session is not controlled by this server process")
            return summary
        runner.stop()
        return self.repository.session_summary(session_id)

    def status(self, session_id: str) -> dict[str, object]:
        summary = self.repository.session_summary(session_id)
        with self._lock:
            runner = self._runners.get(session_id)
        if runner and runner.last_frame:
            summary["live_frame"] = runner.last_frame.to_dict()
        return summary

    @staticmethod
    def _camera_source(value: object) -> int:
        if isinstance(value, bool):
            raise ValidationError("camera_source must be a webcam index")
        try:
            source = int(value)
        except (TypeError, ValueError) as exc:
            raise ValidationError("camera_source must be a local webcam index") from exc
        if not 0 <= source <= 9:
            raise ValidationError("camera_source must be between 0 and 9")
        return source


def rows_to_csv(rows: list[dict[str, object]]) -> str:
    output = StringIO()
    columns = list(rows[0].keys()) if rows else []
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def rows_to_excel(rows: list[dict[str, object]]) -> bytes:
    """Create a real .xlsx report; openpyxl is declared in requirements.txt."""
    import pandas as pd

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="Attendance", index=False)
    return output.getvalue()
