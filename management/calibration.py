"""Class-specific threshold and ambiguity-margin calibration."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .database import Database
from .errors import NotFoundError, ValidationError
from .hierarchy import ClassScope


MIN_CALIBRATION_SAMPLES = 5


@dataclass(frozen=True)
class DecisionSample:
    """A held-out recognition result, never data used to enroll the gallery."""

    score: float
    margin: float


@dataclass(frozen=True)
class CalibrationProfile:
    profile_id: int
    division_pk: int
    threshold: float
    minimum_margin: float
    false_acceptance_rate: float
    false_rejection_rate: float
    genuine_count: int
    impostor_count: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "profile_id": self.profile_id,
            "threshold": round(self.threshold, 6),
            "minimum_margin": round(self.minimum_margin, 6),
            "false_acceptance_rate": round(self.false_acceptance_rate, 6),
            "false_rejection_rate": round(self.false_rejection_rate, 6),
            "genuine_count": self.genuine_count,
            "impostor_count": self.impostor_count,
        }


class CalibrationService:
    """Select and persist a decision rule from separate held-out samples."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def calibrate(
        self, scope: ClassScope, genuine: object, impostor: object
    ) -> CalibrationProfile:
        genuine_samples = self.parse_samples(genuine, "genuine")
        impostor_samples = self.parse_samples(impostor, "impostor")
        if len(genuine_samples) < MIN_CALIBRATION_SAMPLES:
            raise ValidationError(f"supply at least {MIN_CALIBRATION_SAMPLES} genuine held-out samples")
        if len(impostor_samples) < MIN_CALIBRATION_SAMPLES:
            raise ValidationError(f"supply at least {MIN_CALIBRATION_SAMPLES} impostor held-out samples")

        threshold, minimum_margin, far, frr = self.select_rule(genuine_samples, impostor_samples)
        with self.database.transaction() as connection:
            connection.execute(
                "UPDATE calibration_profiles SET active = 0 WHERE division_pk = ? AND active = 1",
                (scope.division_pk,),
            )
            cursor = connection.execute(
                """
                INSERT INTO calibration_profiles(
                    division_pk, threshold, minimum_margin, false_acceptance_rate,
                    false_rejection_rate, genuine_count, impostor_count, active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    scope.division_pk,
                    threshold,
                    minimum_margin,
                    far,
                    frr,
                    len(genuine_samples),
                    len(impostor_samples),
                ),
            )
        return CalibrationProfile(
            profile_id=cursor.lastrowid,
            division_pk=scope.division_pk,
            threshold=threshold,
            minimum_margin=minimum_margin,
            false_acceptance_rate=far,
            false_rejection_rate=frr,
            genuine_count=len(genuine_samples),
            impostor_count=len(impostor_samples),
        )

    def active_for_scope(self, scope: ClassScope) -> CalibrationProfile:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id, division_pk, threshold, minimum_margin, false_acceptance_rate,
                       false_rejection_rate, genuine_count, impostor_count
                FROM calibration_profiles WHERE division_pk = ? AND active = 1
                """,
                (scope.division_pk,),
            ).fetchone()
        if row is None:
            raise NotFoundError("this division has no active calibration; do not start attendance yet")
        return CalibrationProfile(
            profile_id=row["id"],
            division_pk=row["division_pk"],
            threshold=row["threshold"],
            minimum_margin=row["minimum_margin"],
            false_acceptance_rate=row["false_acceptance_rate"],
            false_rejection_rate=row["false_rejection_rate"],
            genuine_count=row["genuine_count"],
            impostor_count=row["impostor_count"],
        )

    @staticmethod
    def parse_samples(value: object, label: str) -> list[DecisionSample]:
        if not isinstance(value, list):
            raise ValidationError(f"{label} samples must be a list")
        samples: list[DecisionSample] = []
        for item in value:
            if isinstance(item, dict):
                score = item.get("score")
                margin = item.get("margin", 1.0)
            else:
                score, margin = item, 1.0
            try:
                score = float(score)
                margin = float(margin)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"every {label} sample needs numeric score and margin") from exc
            if not math.isfinite(score) or not -1.0 <= score <= 1.0:
                raise ValidationError(f"{label} score must be a finite cosine value between -1 and 1")
            if not math.isfinite(margin) or not 0.0 <= margin <= 2.0:
                raise ValidationError(f"{label} margin must be a finite value between 0 and 2")
            samples.append(DecisionSample(score, margin))
        return samples

    @staticmethod
    def select_rule(
        genuine: Iterable[DecisionSample], impostor: Iterable[DecisionSample]
    ) -> tuple[float, float, float, float]:
        """Search observed score/margin boundaries for the lowest balanced error.

        FAR is the proportion of separate impostor probes accepted as students.
        FRR is the proportion of separate genuine probes rejected.  The caller
        must use held-out data; using the same photos that enrolled a student
        would produce falsely optimistic metrics.
        """
        genuine = list(genuine)
        impostor = list(impostor)
        thresholds = sorted({sample.score for sample in genuine + impostor})
        margins = sorted({0.0, *(sample.margin for sample in genuine + impostor)})
        best: tuple[tuple[float, float, float, float, float], tuple[float, float, float, float]] | None = None
        for threshold in thresholds:
            for minimum_margin in margins:
                accepted_genuine = sum(
                    sample.score >= threshold and sample.margin >= minimum_margin
                    for sample in genuine
                )
                accepted_impostor = sum(
                    sample.score >= threshold and sample.margin >= minimum_margin
                    for sample in impostor
                )
                far = accepted_impostor / len(impostor)
                frr = 1.0 - (accepted_genuine / len(genuine))
                # Prefer safety on ties, then avoid needlessly high FRR.
                rank = ((far + frr) / 2.0, far, frr, -threshold, -minimum_margin)
                result = (threshold, minimum_margin, far, frr)
                if best is None or rank < best[0]:
                    best = (rank, result)
        assert best is not None
        return best[1]
