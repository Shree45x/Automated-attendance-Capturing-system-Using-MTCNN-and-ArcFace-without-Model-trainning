"""Tests for calibrated, division-scoped live attendance behavior."""

from __future__ import annotations

from pathlib import Path
from io import BytesIO
import base64
import tempfile
import time
import unittest

import numpy as np
from flask import Flask

from management.attendance import (
    AttendanceManager,
    AttendanceProcessor,
    AttendanceRepository,
    rows_to_csv,
    rows_to_excel,
)
from management.calibration import CalibrationProfile, CalibrationService
from management.colleges import CollegeRegistry
from management.errors import NotFoundError
from management.enrollment import EnrollmentService
from management.attendance_api import create_attendance_blueprint
from management.hierarchy import HierarchyService
from management.students import StudentService


def vector(index: int) -> np.ndarray:
    result = np.zeros(512, dtype=np.float32)
    result[index] = 1.0
    return result


class FakePipeline:
    def __init__(self, crops: list[np.ndarray]) -> None:
        self.crops = crops

    def extract_faces(self, frame):
        return [
            {"crop_bgr": crop, "confidence": 0.99, "box": [0, 0, 10, 10]}
            for crop in self.crops
        ]

    @staticmethod
    def embed(crop):
        return crop


class FakeCamera:
    def isOpened(self):
        return True

    def read(self):
        return True, np.zeros((8, 8, 3), dtype=np.uint8)

    def release(self):
        pass


class FakeEnrollmentPipeline:
    @staticmethod
    def decode_data_url(data_url):
        return np.zeros((12, 12, 3), dtype=np.uint8)

    @staticmethod
    def extract_faces(image):
        return [{"crop_bgr": np.zeros((8, 8, 3), dtype=np.uint8), "confidence": 0.98}]

    @staticmethod
    def embed(crop):
        return vector(4)


class AttendanceTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.registry = CollegeRegistry(Path(self.temporary_directory.name) / "data")
        self.registry.register("Northstar Institute")
        self.hierarchy = HierarchyService(self.registry.database, self.registry.paths)
        self.hierarchy.create_department("COL001", "AIML", "AI and Machine Learning")
        self.hierarchy.create_academic_year("COL001", "AIML", "2026-27")
        self.hierarchy.create_semester("COL001", "AIML", "2026-27", 1)
        self.scope = self.hierarchy.create_division("COL001", "AIML", "2026-27", 1, "A")
        self.other_scope = self.hierarchy.create_division("COL001", "AIML", "2026-27", 1, "B")
        self.students = StudentService(self.registry.database, self.registry.paths, self.hierarchy)
        self.alice = self.students.create(self.scope, "01", "Alice Example")
        self.bob = self.students.create(self.scope, "02", "Bob Example")
        self.charlie = self.students.create(self.other_scope, "01", "Charlie Other Class")
        self._seed_embedding(self.alice.student_pk, vector(0), "a")
        self._seed_embedding(self.bob.student_pk, vector(1), "b")
        self._seed_embedding(self.charlie.student_pk, vector(2), "c")
        for student in (self.alice, self.bob, self.charlie):
            self.students.set_status(student.student_pk, "READY")
        self.repository = AttendanceRepository(self.registry.database)
        self.calibrations = CalibrationService(self.registry.database)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _seed_embedding(self, student_pk: int, embedding: np.ndarray, suffix: str) -> None:
        with self.registry.database.transaction() as connection:
            face = connection.execute(
                """
                INSERT INTO face_images(student_pk, content_sha256, original_path, processing_status)
                VALUES (?, ?, '', 'ACCEPTED')
                """,
                (student_pk, f"seed-{suffix}"),
            )
            connection.execute(
                """
                INSERT INTO embeddings(
                    student_pk, face_image_pk, model_name, embedding_dimension,
                    is_l2_normalized, vector_blob
                ) VALUES (?, ?, 'ArcFace', 512, 1, ?)
                """,
                (student_pk, face.lastrowid, embedding.tobytes()),
            )

    def _calibration(self):
        return self.calibrations.calibrate(
            self.scope,
            genuine=[
                {"score": 0.95, "margin": 0.35},
                {"score": 0.94, "margin": 0.30},
                {"score": 0.93, "margin": 0.25},
                {"score": 0.92, "margin": 0.28},
                {"score": 0.91, "margin": 0.22},
            ],
            impostor=[
                {"score": 0.40, "margin": 0.10},
                {"score": 0.35, "margin": 0.15},
                {"score": 0.25, "margin": 0.05},
                {"score": 0.45, "margin": 0.10},
                {"score": 0.50, "margin": 0.12},
            ],
        )

    def test_gallery_only_loads_ready_students_in_selected_division(self) -> None:
        gallery = self.repository.load_gallery(self.scope)

        self.assertEqual(len(gallery.vectors), 2)
        self.assertEqual({student.student_uid for student in gallery.students}, {
            self.alice.student_uid, self.bob.student_uid,
        })
        self.assertNotIn(self.charlie.student_uid, {student.student_uid for student in gallery.students})

    def test_calibration_uses_held_out_genuine_and_impostor_metrics(self) -> None:
        profile = self._calibration()

        self.assertEqual(profile.genuine_count, 5)
        self.assertEqual(profile.impostor_count, 5)
        self.assertEqual(profile.false_acceptance_rate, 0.0)
        self.assertEqual(profile.false_rejection_rate, 0.0)
        self.assertEqual(self.calibrations.active_for_scope(self.scope).profile_id, profile.profile_id)

    def test_processor_marks_once_and_rejects_unknown_faces(self) -> None:
        calibration = self._calibration()
        gallery = self.repository.load_gallery(self.scope)
        processor = AttendanceProcessor(FakePipeline([vector(0), vector(3)]), gallery, calibration)
        session_id = self.repository.create_session(self.scope, calibration, "0")

        result = processor.process(np.zeros((1, 1, 3), dtype=np.uint8))
        self.repository.store_frame(session_id, result)
        self.repository.store_frame(session_id, result)

        self.assertEqual(result.observations[0].outcome, "RECOGNIZED")
        self.assertTrue(result.observations[0].attendance_marked)
        self.assertEqual(result.observations[1].outcome, "UNKNOWN")
        summary = self.repository.session_summary(session_id)
        self.assertEqual(summary["present_count"], 1)
        self.assertGreaterEqual(summary["latest_frame"]["total_ms"], 0.0)

    def test_ambiguous_faces_are_not_marked(self) -> None:
        gallery = self.repository.load_gallery(self.scope)
        strict = CalibrationProfile(99, self.scope.division_pk, 0.6, 0.15, 0.0, 0.0, 5, 5)
        probe = vector(0) + vector(1)
        processor = AttendanceProcessor(FakePipeline([probe]), gallery, strict)

        result = processor.process(np.zeros((1, 1, 3), dtype=np.uint8))
        self.assertEqual(result.observations[0].outcome, "AMBIGUOUS")

    def test_manual_correction_enforces_session_class_and_exports_csv(self) -> None:
        calibration = self._calibration()
        session_id = self.repository.create_session(self.scope, calibration, "0")
        self.repository.correct_attendance(session_id, self.bob.student_uid, "PRESENT", "verified by faculty")
        rows = self.repository.report_rows(session_id)
        csv_report = rows_to_csv(rows)

        self.assertEqual(len(rows), 2)
        self.assertIn(self.bob.student_uid, csv_report)
        self.assertIn("PRESENT", csv_report)
        with self.assertRaises(NotFoundError):
            self.repository.correct_attendance(session_id, self.charlie.student_uid, "PRESENT")

    def test_excel_export_and_start_stop_runner(self) -> None:
        calibration = self._calibration()
        session_id = self.repository.create_session(self.scope, calibration, "0")
        self.repository.correct_attendance(session_id, self.alice.student_uid, "PRESENT")
        xlsx = rows_to_excel(self.repository.report_rows(session_id))

        from openpyxl import load_workbook
        worksheet = load_workbook(BytesIO(xlsx)).active
        self.assertEqual(worksheet.title, "Attendance")
        self.assertEqual(worksheet.max_row, 3)  # header plus Alice and Bob

        runner_calibration = self.calibrations.active_for_scope(self.scope)
        manager = AttendanceManager(
            self.repository,
            self.calibrations,
            FakePipeline([vector(0)]),
            camera_factory=lambda _: FakeCamera(),
        )
        started = manager.start(self.scope, camera_source=0, frame_interval_seconds=0.05)
        time.sleep(0.12)
        stopped = manager.stop(started["session_id"])

        self.assertEqual(runner_calibration.profile_id, started["calibration"]["profile_id"])
        self.assertEqual(stopped["status"], "STOPPED")
        self.assertGreaterEqual(stopped["present_count"], 1)

    def test_persistent_enrollment_reuses_pipeline_and_rejects_duplicates(self) -> None:
        student = self.students.create(self.scope, "03", "Dana Enrollment")
        enrollment = EnrollmentService(
            self.registry.database, self.registry.paths, self.students, FakeEnrollmentPipeline()
        )
        images = [
            "data:image/jpeg;base64," + base64.b64encode(f"image-{number}".encode()).decode()
            for number in range(10)
        ]

        result = enrollment.enroll_data_urls(student.student_uid, images)
        duplicate = enrollment.enroll_data_urls(student.student_uid, [images[0]])

        self.assertEqual(result["registration_status"], "READY")
        self.assertTrue(all(item["ok"] for item in result["results"]))
        self.assertFalse(duplicate["results"][0]["ok"])
        self.assertIn("duplicate", duplicate["results"][0]["reason"])
        gallery = self.repository.load_gallery(self.scope)
        self.assertIn(student.student_uid, {entry.student_uid for entry in gallery.students})

    def test_attendance_http_start_stop_correction_and_csv(self) -> None:
        self._calibration()
        manager = AttendanceManager(
            self.repository,
            self.calibrations,
            FakePipeline([vector(0)]),
            camera_factory=lambda _: FakeCamera(),
        )
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.register_blueprint(
            create_attendance_blueprint(
                self.hierarchy, manager, self.repository, is_model_ready=lambda: True
            )
        )
        client = app.test_client()
        selection = {
            "college_id": "COL001", "department_code": "AIML", "academic_year": "2026-27",
            "semester_number": 1, "division_code": "A", "camera_source": 0,
            "frame_interval_seconds": 0.05,
        }
        started = client.post("/api/attendance/start", json=selection)
        self.assertEqual(started.status_code, 201)
        session_id = started.get_json()["session_id"]
        corrected = client.post(
            f"/api/attendance/sessions/{session_id}/corrections",
            json={"student_id": self.bob.student_uid, "status": "PRESENT", "note": "seen by faculty"},
        )
        self.assertEqual(corrected.status_code, 200)
        stopped = client.post(f"/api/attendance/sessions/{session_id}/stop")
        self.assertEqual(stopped.status_code, 200)
        report = client.get(f"/api/attendance/sessions/{session_id}/report.csv")
        self.assertEqual(report.status_code, 200)
        self.assertIn(self.bob.student_uid, report.get_data(as_text=True))
