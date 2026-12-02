"""Flask routes for hierarchy, student, enrollment, and calibration management."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from .calibration import CalibrationService
from .colleges import CollegeRegistry
from .enrollment import EnrollmentService
from .errors import AuthorizationError, DuplicateError, NotFoundError, StorageError, ValidationError
from .hierarchy import HierarchyService
from .students import StudentService
from .security import SecurityService


def create_management_blueprint(
    registry: CollegeRegistry,
    hierarchy: HierarchyService | None = None,
    students: StudentService | None = None,
    enrollment: EnrollmentService | None = None,
    calibrations: CalibrationService | None = None,
    security: SecurityService | None = None,
) -> Blueprint:
    """Create routes bound to one registry, which makes Flask tests isolated."""
    blueprint = Blueprint("management", __name__, url_prefix="/api/admin")

    def principal():
        return security.require_current() if security else None

    def authorize_college(college_id, capability: str):
        actor = principal()
        if security and actor:
            security.authorize_college(actor, college_id, capability)
        return actor

    def authorize_scope(scope, capability: str):
        actor = principal()
        if security and actor:
            security.authorize_scope(actor, scope, capability)
        return actor

    @blueprint.post("/colleges")
    def register_college():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "JSON object with a college name is required"}), 400
        try:
            actor = principal()
            if security and actor:
                security.require_roles(actor, "SUPER_ADMIN")
            college = registry.register(body.get("name"))
            if security and actor:
                security.audit(actor, "COLLEGE_CREATED", "college", college.college_id, {})
        except ValidationError as exc:
            return jsonify({"error": str(exc)}), 400
        except DuplicateError as exc:
            return jsonify({"error": str(exc)}), 409
        except StorageError:
            return jsonify({"error": "college storage could not be created"}), 500

        return jsonify({"college": college.to_dict(registry.paths.root)}), 201

    @blueprint.get("/colleges")
    def list_colleges():
        colleges = [college.to_dict(registry.paths.root) for college in registry.list_colleges()]
        actor = principal()
        if security and actor and actor.role != "SUPER_ADMIN":
            college_id = security.college_id_for_principal(actor)
            colleges = [college for college in colleges if college["college_id"] == college_id]
        return jsonify({"colleges": colleges})

    if hierarchy is None:
        return blueprint

    def body() -> dict:
        value = request.get_json(silent=True)
        if not isinstance(value, dict):
            raise ValidationError("JSON object required")
        return value

    def hierarchy_error(exc: Exception):
        if isinstance(exc, AuthorizationError):
            return jsonify({"error": str(exc)}), 403
        if isinstance(exc, DuplicateError):
            return jsonify({"error": str(exc)}), 409
        if isinstance(exc, (ValidationError, NotFoundError)):
            return jsonify({"error": str(exc)}), 400
        if isinstance(exc, StorageError):
            return jsonify({"error": "validated class storage could not be created"}), 500
        raise exc

    @blueprint.get("/colleges/<college_id>/departments")
    def list_departments(college_id: str):
        try:
            authorize_college(college_id, "read")
            return jsonify({"departments": hierarchy.list_departments(college_id)})
        except Exception as exc:
            return hierarchy_error(exc)

    @blueprint.get("/academic-years")
    def list_academic_years():
        try:
            authorize_college(request.args.get("college_id"), "read")
            return jsonify({"academic_years": hierarchy.list_academic_years(
                request.args.get("college_id"), request.args.get("department_code")
            )})
        except Exception as exc:
            return hierarchy_error(exc)

    @blueprint.get("/semesters")
    def list_semesters():
        try:
            authorize_college(request.args.get("college_id"), "read")
            return jsonify({"semesters": hierarchy.list_semesters(
                request.args.get("college_id"), request.args.get("department_code"),
                request.args.get("academic_year")
            )})
        except Exception as exc:
            return hierarchy_error(exc)

    @blueprint.get("/divisions")
    def list_divisions():
        try:
            authorize_college(request.args.get("college_id"), "read")
            return jsonify({"divisions": hierarchy.list_divisions(
                request.args.get("college_id"), request.args.get("department_code"),
                request.args.get("academic_year"), request.args.get("semester_number")
            )})
        except Exception as exc:
            return hierarchy_error(exc)

    @blueprint.post("/departments")
    def create_department():
        try:
            value = body()
            actor = authorize_college(value.get("college_id"), "manage")
            department = hierarchy.create_department(
                value.get("college_id"), value.get("department_code"), value.get("name")
            )
            if security and actor:
                security.audit(actor, "DEPARTMENT_CREATED", "department", department["id"], {"college_id": value.get("college_id")})
            return jsonify({"department": department}), 201
        except Exception as exc:
            return hierarchy_error(exc)

    @blueprint.post("/academic-years")
    def create_academic_year():
        try:
            value = body()
            actor = authorize_college(value.get("college_id"), "manage")
            academic_year = hierarchy.create_academic_year(
                value.get("college_id"), value.get("department_code"), value.get("academic_year")
            )
            if security and actor:
                security.audit(actor, "ACADEMIC_YEAR_CREATED", "academic_year", academic_year["id"], {})
            return jsonify({"academic_year": academic_year}), 201
        except Exception as exc:
            return hierarchy_error(exc)

    @blueprint.post("/semesters")
    def create_semester():
        try:
            value = body()
            actor = authorize_college(value.get("college_id"), "manage")
            semester = hierarchy.create_semester(
                value.get("college_id"), value.get("department_code"), value.get("academic_year"),
                value.get("semester_number")
            )
            if security and actor:
                security.audit(actor, "SEMESTER_CREATED", "semester", semester["id"], {})
            return jsonify({"semester": semester}), 201
        except Exception as exc:
            return hierarchy_error(exc)

    @blueprint.post("/divisions")
    def create_division():
        try:
            value = body()
            actor = authorize_college(value.get("college_id"), "manage")
            division = hierarchy.create_division(
                value.get("college_id"), value.get("department_code"), value.get("academic_year"),
                value.get("semester_number"), value.get("division_code")
            )
            if security and actor:
                security.audit(actor, "DIVISION_CREATED", "division", str(division.division_pk), {})
            return jsonify({"division": division.to_dict()}), 201
        except Exception as exc:
            return hierarchy_error(exc)

    if students is not None:
        @blueprint.get("/students")
        def list_students():
            try:
                scope = hierarchy.resolve_scope(
                    request.args.get("college_id"), request.args.get("department_code"),
                    request.args.get("academic_year"), request.args.get("semester_number"),
                    request.args.get("division_code"),
                )
                authorize_scope(scope, "read")
                return jsonify({"students": [student.to_dict() for student in students.list_for_scope(scope)]})
            except Exception as exc:
                return hierarchy_error(exc)

        @blueprint.post("/students")
        def create_student():
            try:
                value = body()
                scope = hierarchy.resolve_scope(
                    value.get("college_id"), value.get("department_code"), value.get("academic_year"),
                    value.get("semester_number"), value.get("division_code"),
                )
                actor = authorize_scope(scope, "manage")
                student = students.create(scope, value.get("student_number"), value.get("full_name"))
                if security and actor:
                    security.audit(actor, "STUDENT_CREATED", "student", student.student_uid, {"division_pk": scope.division_pk})
                return jsonify({"student": student.to_dict()}), 201
            except Exception as exc:
                return hierarchy_error(exc)

    if enrollment is not None:
        @blueprint.post("/students/<student_uid>/enroll")
        def enroll_student(student_uid: str):
            try:
                value = body()
                student = students.get(student_uid) if students else None
                actor = authorize_scope(student.scope, "manage") if student else None
                result = enrollment.enroll_data_urls(student_uid, value.get("images"))
                if security and actor:
                    security.audit(actor, "STUDENT_ENROLLMENT_CHANGED", "student", student_uid, {"status": result["registration_status"], "accepted_images": result["accepted_images"]})
                return jsonify(result)
            except Exception as exc:
                return hierarchy_error(exc)

    if calibrations is not None:
        @blueprint.post("/calibrations")
        def calibrate_class():
            try:
                value = body()
                scope = hierarchy.resolve_scope(
                    value.get("college_id"), value.get("department_code"), value.get("academic_year"),
                    value.get("semester_number"), value.get("division_code"),
                )
                actor = authorize_scope(scope, "manage")
                profile = calibrations.calibrate(scope, value.get("genuine"), value.get("impostor"))
                if security and actor:
                    security.audit(actor, "CALIBRATION_CREATED", "division", str(scope.division_pk), {"profile_id": profile.profile_id})
                return jsonify({"calibration": profile.to_dict(), "scope": scope.to_dict()}), 201
            except Exception as exc:
                return hierarchy_error(exc)

    return blueprint
