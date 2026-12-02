"""Persistent, image-by-image face enrollment using the existing RAR pipeline."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sqlite3
from typing import Any

import cv2
import numpy as np

from .database import Database
from .errors import NotFoundError, ValidationError
from .storage import DataPaths
from .students import StudentService


MIN_READY_EMBEDDINGS = 10
MODEL_NAME = "ArcFace"


@dataclass(frozen=True)
class EnrollmentImageResult:
    index: int
    ok: bool
    reason: str | None = None
    confidence: float | None = None

    def to_dict(self) -> dict[str, object]:
        output: dict[str, object] = {"index": self.index, "ok": self.ok}
        if self.reason is not None:
            output["reason"] = self.reason
        if self.confidence is not None:
            output["confidence"] = round(self.confidence, 4)
        return output


class EnrollmentService:
    """Enroll one face per image without creating invalid embedding records.

    ``pipeline`` is `demo.pipeline` in the running app.  It is injected so the
    database behavior can be unit-tested with a tiny fake instead of loading
    TensorFlow.
    """

    def __init__(self, database: Database, paths: DataPaths, students: StudentService, pipeline: Any) -> None:
        self.database = database
        self.paths = paths
        self.students = students
        self.pipeline = pipeline

    def enroll_data_urls(self, student_uid: object, images: object) -> dict[str, object]:
        student = self.students.get(student_uid)
        if not isinstance(images, list) or not images:
            raise ValidationError("images must be a non-empty list")
        if len(images) > 30:
            raise ValidationError("send at most 30 images at a time")

        results: list[EnrollmentImageResult] = []
        for index, data_url in enumerate(images):
            results.append(self._enroll_one(student, index, data_url))

        accepted = self._accepted_count(student.student_pk)
        status = "READY" if accepted >= MIN_READY_EMBEDDINGS else "ENROLLING"
        self.students.set_status(student.student_pk, status)
        return {
            "student_id": student.student_uid,
            "accepted_images": accepted,
            "minimum_images_required": MIN_READY_EMBEDDINGS,
            "registration_status": status,
            "results": [result.to_dict() for result in results],
        }

    def _enroll_one(self, student: Any, index: int, data_url: object) -> EnrollmentImageResult:
        try:
            raw = self._data_url_bytes(data_url)
        except ValidationError as exc:
            return EnrollmentImageResult(index, False, str(exc))
        digest = hashlib.sha256(raw).hexdigest()
        if self._already_processed(student.student_pk, digest):
            return EnrollmentImageResult(index, False, "duplicate image already processed")

        try:
            bgr = self.pipeline.decode_data_url(data_url)
            faces = self.pipeline.extract_faces(bgr)
        except Exception as exc:
            self._record_rejection(student.student_pk, digest, f"could not process image: {exc}")
            return EnrollmentImageResult(index, False, "could not decode or detect a face")
        if len(faces) != 1:
            reason = "no face detected" if not faces else "multiple faces detected; submit one student only"
            self._record_rejection(student.student_pk, digest, reason)
            return EnrollmentImageResult(index, False, reason)

        face = faces[0]
        try:
            embedding = self._validate_embedding(self.pipeline.embed(face["crop_bgr"]))
            original_jpeg = self._jpeg_bytes(bgr)
            approved_jpeg = self._jpeg_bytes(face["crop_bgr"])
        except Exception as exc:
            self._record_rejection(student.student_pk, digest, f"embedding failed: {exc}")
            return EnrollmentImageResult(index, False, "could not create a valid 512-value embedding")

        try:
            self._store_accepted(student, digest, original_jpeg, approved_jpeg, embedding, face)
        except sqlite3.IntegrityError:
            return EnrollmentImageResult(index, False, "duplicate image already processed")
        except OSError:
            return EnrollmentImageResult(index, False, "could not save approved face image")
        return EnrollmentImageResult(index, True, confidence=float(face["confidence"]))

    def _store_accepted(
        self,
        student: Any,
        digest: str,
        original_jpeg: bytes,
        approved_jpeg: bytes,
        embedding: np.ndarray,
        face: dict[str, Any],
    ) -> None:
        directory = self.paths.student_directory(student.scope, student.student_uid)
        original = directory / "faces" / "original" / f"{digest}.jpg"
        approved = directory / "faces" / "approved" / f"{digest}.jpg"
        created_files: list[Path] = []
        try:
            with self.database.transaction() as connection:
                exists = connection.execute(
                    "SELECT 1 FROM face_images WHERE student_pk = ? AND content_sha256 = ?",
                    (student.student_pk, digest),
                ).fetchone()
                if exists:
                    raise sqlite3.IntegrityError("duplicate image")
                self._write_new_file(original, original_jpeg)
                created_files.append(original)
                self._write_new_file(approved, approved_jpeg)
                created_files.append(approved)
                cursor = connection.execute(
                    """
                    INSERT INTO face_images(
                        student_pk, content_sha256, original_path, approved_path,
                        processing_status, detector_confidence
                    ) VALUES (?, ?, ?, ?, 'ACCEPTED', ?)
                    """,
                    (
                        student.student_pk,
                        digest,
                        self._relative_path(original),
                        self._relative_path(approved),
                        float(face["confidence"]),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO embeddings(
                        student_pk, face_image_pk, model_name, embedding_dimension,
                        is_l2_normalized, vector_blob
                    ) VALUES (?, ?, ?, 512, 1, ?)
                    """,
                    (student.student_pk, cursor.lastrowid, MODEL_NAME, embedding.astype(np.float32).tobytes()),
                )
        except Exception:
            for path in reversed(created_files):
                path.unlink(missing_ok=True)
            raise

    def _record_rejection(self, student_pk: int, digest: str, reason: str) -> None:
        try:
            with self.database.transaction() as connection:
                connection.execute(
                    """
                    INSERT INTO face_images(
                        student_pk, content_sha256, original_path, processing_status, failure_reason
                    ) VALUES (?, ?, '', 'REJECTED', ?)
                    """,
                    (student_pk, digest, reason[:500]),
                )
        except sqlite3.IntegrityError:
            # A rejected image is already recorded, which is exactly how the
            # service avoids wasting detector/embedding time on it again.
            pass

    def _accepted_count(self, student_pk: int) -> int:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM embeddings WHERE student_pk = ? AND model_name = ?",
                (student_pk, MODEL_NAME),
            ).fetchone()
        return int(row["count"])

    @staticmethod
    def _data_url_bytes(value: object) -> bytes:
        if not isinstance(value, str) or not value.strip():
            raise ValidationError("each image must be a base64 data URL")
        if not value.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
            raise ValidationError("only JPEG and PNG image data URLs are allowed")
        payload = value.split(",", 1)[1]
        try:
            raw = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise ValidationError("image is not valid base64") from exc
        if not raw or len(raw) > 16 * 1024 * 1024:
            raise ValidationError("image must be between 1 byte and 16 MB")
        return raw

    @staticmethod
    def _validate_embedding(value: object) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
        if vector.size != 512 or not np.all(np.isfinite(vector)):
            raise ValidationError("ArcFace embedding must contain 512 finite values")
        magnitude = float(np.linalg.norm(vector))
        if magnitude <= 1e-12:
            raise ValidationError("ArcFace embedding cannot be zero")
        return vector / magnitude

    @staticmethod
    def _jpeg_bytes(image: np.ndarray) -> bytes:
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise OSError("OpenCV could not encode image")
        return encoded.tobytes()

    def _already_processed(self, student_pk: int, digest: str) -> bool:
        with self.database.connect() as connection:
            return connection.execute(
                "SELECT 1 FROM face_images WHERE student_pk = ? AND content_sha256 = ?",
                (student_pk, digest),
            ).fetchone() is not None

    def _relative_path(self, path: Path) -> str:
        return path.relative_to(self.paths.root).as_posix()

    @staticmethod
    def _write_new_file(path: Path, content: bytes) -> None:
        if path.exists():
            raise sqlite3.IntegrityError("face image path already exists")
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
