"""Flask controls for class-wise live attendance and downloadable reports."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from .attendance import AttendanceManager, AttendanceRepository, rows_to_csv, rows_to_excel
from .errors import NotFoundError, StateError, ValidationError
from .hierarchy import HierarchyService
from .security import SecurityService


def create_attendance_blueprint(
    hierarchy: HierarchyService,
    manager: AttendanceManager,
    repository: AttendanceRepository,
    is_model_ready,
    security: SecurityService | None = None,
) -> Blueprint:
    """Create camera controls without coupling them to demo browser sessions."""
    blueprint = Blueprint("attendance", __name__, url_prefix="/api/attendance")

    def request_body() -> dict:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValidationError("JSON object required")
        return body

    def resolve(body: dict):
        return hierarchy.resolve_scope(
            body.get("college_id"), body.get("department_code"), body.get("academic_year"),
            body.get("semester_number"), body.get("division_code"),
        )

    def authorize_scope(scope, capability: str):
        if security:
            actor = security.require_current()
            security.authorize_scope(actor, scope, capability)
            return actor
        return None

    def authorize_session(session_id: str, capability: str):
        scope = repository.scope_for_session(session_id)
        return authorize_scope(scope, capability)

    def error_response(exc: Exception):
        if isinstance(exc, (ValidationError, StateError)):
            return jsonify({"error": str(exc)}), 400
        if isinstance(exc, NotFoundError):
            return jsonify({"error": str(exc)}), 404
        raise exc

    @blueprint.post("/start")
    def start_attendance():
        if not is_model_ready():
            return jsonify({"error": "MTCNN and ArcFace models are still loading"}), 503
        try:
            body = request_body()
            scope = resolve(body)
            actor = authorize_scope(scope, "attendance")
            started = manager.start(
                scope,
                camera_source=body.get("camera_source", 0),
                frame_interval_seconds=body.get("frame_interval_seconds", 0.35),
            )
            if security and actor:
                security.audit(actor, "ATTENDANCE_SESSION_STARTED", "attendance_session", started["session_id"], {"division_pk": scope.division_pk})
            return jsonify(started), 201
        except Exception as exc:
            return error_response(exc)

    @blueprint.post("/sessions/<session_id>/stop")
    def stop_attendance(session_id: str):
        try:
            actor = authorize_session(session_id, "attendance")
            result = manager.stop(session_id)
            if security and actor:
                security.audit(actor, "ATTENDANCE_SESSION_STOPPED", "attendance_session", session_id, {})
            return jsonify(result)
        except Exception as exc:
            return error_response(exc)

    @blueprint.get("/sessions/<session_id>")
    def attendance_status(session_id: str):
        try:
            authorize_session(session_id, "read")
            return jsonify(manager.status(session_id))
        except Exception as exc:
            return error_response(exc)

    @blueprint.post("/sessions/<session_id>/corrections")
    def correct_attendance(session_id: str):
        try:
            body = request_body()
            actor = authorize_session(session_id, "attendance")
            repository.correct_attendance(
                session_id, body.get("student_id"), body.get("status"), body.get("note")
            )
            if security and actor:
                security.audit(actor, "ATTENDANCE_CORRECTED", "attendance_session", session_id, {"student_id": body.get("student_id"), "status": body.get("status")})
            return jsonify(repository.session_summary(session_id))
        except Exception as exc:
            return error_response(exc)

    @blueprint.get("/sessions/<session_id>/report.csv")
    def export_csv(session_id: str):
        try:
            authorize_session(session_id, "read")
            report = rows_to_csv(repository.report_rows(session_id))
        except Exception as exc:
            return error_response(exc)
        return Response(
            report,
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename=attendance_{session_id}.csv"},
        )

    @blueprint.get("/sessions/<session_id>/report.xlsx")
    def export_excel(session_id: str):
        try:
            authorize_session(session_id, "read")
            report = rows_to_excel(repository.report_rows(session_id))
        except ImportError:
            return jsonify({"error": "Excel export dependency is not installed"}), 501
        except Exception as exc:
            return error_response(exc)
        return Response(
            report,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename=attendance_{session_id}.xlsx"},
        )

    return blueprint
