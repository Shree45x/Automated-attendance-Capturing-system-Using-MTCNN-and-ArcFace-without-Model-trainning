"""Authentication and account-administration routes."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from .errors import AuthenticationError, AuthorizationError, ValidationError
from .hierarchy import HierarchyService
from .security import SecurityService


def create_auth_blueprint(security: SecurityService, hierarchy: HierarchyService) -> Blueprint:
    blueprint = Blueprint("auth", __name__, url_prefix="/api/auth")

    def body():
        value = request.get_json(silent=True)
        if not isinstance(value, dict):
            raise ValidationError("JSON object required")
        return value

    def respond_error(exc):
        if isinstance(exc, AuthenticationError):
            return jsonify({"error": str(exc)}), 401
        if isinstance(exc, AuthorizationError):
            return jsonify({"error": str(exc)}), 403
        if isinstance(exc, ValidationError):
            return jsonify({"error": str(exc)}), 400
        raise exc

    @blueprint.get("/csrf")
    def csrf():
        return jsonify({"csrf_token": security.csrf_token()})

    @blueprint.post("/bootstrap")
    def bootstrap():
        try:
            value = body()
            created = security.bootstrap_super_admin(value.get("bootstrap_token"), value.get("username"), value.get("password"))
            return jsonify({"user_id": created.user_pk, "role": created.role}), 201
        except Exception as exc:
            return respond_error(exc)

    @blueprint.post("/login")
    def login():
        try:
            value = body()
            user = security.login(value.get("username"), value.get("password"))
            return jsonify({"username": user.username, "role": user.role, "college_scoped": user.college_pk is not None, "csrf_token": security.csrf_token()})
        except Exception as exc:
            return respond_error(exc)

    @blueprint.post("/logout")
    def logout():
        try:
            security.logout(security.require_current())
            return jsonify({"ok": True})
        except Exception as exc:
            return respond_error(exc)

    @blueprint.post("/users")
    def create_user():
        try:
            value = body()
            user = security.create_user(security.require_current(), value.get("username"), value.get("password"), value.get("role"), value.get("college_id"))
            return jsonify({"user_id": user.user_pk, "username": user.username, "role": user.role}), 201
        except Exception as exc:
            return respond_error(exc)

    @blueprint.post("/faculty-assignments")
    def assign_faculty():
        try:
            value = body()
            scope = hierarchy.resolve_scope(value.get("college_id"), value.get("department_code"), value.get("academic_year"), value.get("semester_number"), value.get("division_code"))
            security.assign_faculty_division(security.require_current(), value.get("faculty_user_id"), scope)
            return jsonify({"ok": True})
        except Exception as exc:
            return respond_error(exc)

    return blueprint
