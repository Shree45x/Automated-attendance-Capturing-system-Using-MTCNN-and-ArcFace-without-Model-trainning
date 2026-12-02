"""Authentication, scoped authorization, CSRF, and privacy-safe audit logs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import secrets
from typing import Any

from flask import Flask, g, has_request_context, jsonify, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from .database import Database
from .errors import AuthenticationError, AuthorizationError, ValidationError
from .hierarchy import ClassScope


ROLES = {"SUPER_ADMIN", "COLLEGE_ADMIN", "FACULTY", "VIEWER"}
SESSION_HOURS = 8


@dataclass(frozen=True)
class Principal:
    user_pk: int
    username: str
    role: str
    college_pk: int | None
    password_version: int


class SecurityService:
    """Server-side authority checks; clients never decide their own scope."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def install(self, app: Flask) -> None:
        secret = app.config.get("SECRET_KEY") or os.environ.get("RAR_SECRET_KEY")
        # An ephemeral key is safe for local development but logs everyone out
        # on restart. Production must set RAR_SECRET_KEY to a long random value.
        app.config["SECRET_KEY"] = secret or secrets.token_urlsafe(48)
        app.config.setdefault("SESSION_COOKIE_HTTPONLY", True)
        app.config.setdefault("SESSION_COOKIE_SAMESITE", "Lax")
        app.config.setdefault("SESSION_COOKIE_SECURE", os.environ.get("RAR_COOKIE_SECURE") == "1")
        app.config.setdefault("PERMANENT_SESSION_LIFETIME", timedelta(hours=SESSION_HOURS))

        @app.before_request
        def _load_authenticated_principal():
            g.principal = self.principal_from_cookie(session.get("sid"))
            if "csrf" not in session:
                session["csrf"] = secrets.token_urlsafe(32)
            public = {"auth.csrf", "auth.login", "auth.bootstrap"}
            if request.endpoint in public:
                if request.method not in {"GET", "HEAD", "OPTIONS"} and not self.csrf_valid():
                    return jsonify({"error": "CSRF token missing or invalid"}), 400
                return None
            if request.path.startswith("/api/") and request.endpoint != "status":
                if g.principal is None:
                    return jsonify({"error": "authentication required"}), 401
                if request.method not in {"GET", "HEAD", "OPTIONS"} and not self.csrf_valid():
                    return jsonify({"error": "CSRF token missing or invalid"}), 400
            return None

    def csrf_token(self) -> str:
        return session["csrf"]

    def csrf_valid(self) -> bool:
        supplied = request.headers.get("X-CSRF-Token", "")
        expected = session.get("csrf", "")
        return bool(expected) and hmac.compare_digest(supplied, expected)

    def principal_from_cookie(self, raw_token: object) -> Principal | None:
        if not isinstance(raw_token, str) or not raw_token:
            return None
        token_hash = self._hash_token(raw_token)
        now = self._timestamp()
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT u.id, u.username, u.role, u.college_pk, u.password_version
                FROM auth_sessions s JOIN users u ON u.id = s.user_pk
                WHERE s.token_hash = ? AND s.revoked_at IS NULL AND s.expires_at > ?
                  AND s.password_version = u.password_version AND u.active = 1
                """,
                (token_hash, now),
            ).fetchone()
        if row is None:
            return None
        return Principal(row["id"], row["username"], row["role"], row["college_pk"], row["password_version"])

    def login(self, username: object, password: object) -> Principal:
        username_key = self._username_key(username)
        if not isinstance(password, str) or not password:
            raise AuthenticationError("invalid username or password")
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT id, username, password_hash, role, college_pk, password_version, active "
                "FROM users WHERE username_key = ?",
                (username_key,),
            ).fetchone()
        if row is None or not row["active"] or not check_password_hash(row["password_hash"], password):
            raise AuthenticationError("invalid username or password")
        principal = Principal(row["id"], row["username"], row["role"], row["college_pk"], row["password_version"])
        raw_token = secrets.token_urlsafe(48)
        with self.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO auth_sessions(token_hash, user_pk, password_version, expires_at, ip_address, user_agent_hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (self._hash_token(raw_token), principal.user_pk, principal.password_version,
                 self._expires_timestamp(), self._remote_address(), self._user_agent_hash()),
            )
        session.clear()
        session["sid"] = raw_token
        session["csrf"] = secrets.token_urlsafe(32)
        session.permanent = True
        self.audit(principal, "AUTH_LOGIN", "user", str(principal.user_pk), {})
        return principal

    def logout(self, principal: Principal) -> None:
        raw_token = session.get("sid")
        if isinstance(raw_token, str):
            with self.database.transaction() as connection:
                connection.execute(
                    "UPDATE auth_sessions SET revoked_at = CURRENT_TIMESTAMP WHERE token_hash = ?",
                    (self._hash_token(raw_token),),
                )
        self.audit(principal, "AUTH_LOGOUT", "user", str(principal.user_pk), {})
        session.clear()

    def create_user(
        self, actor: Principal | None, username: object, password: object, role: object, college_id: object = None
    ) -> Principal:
        if actor is not None:
            self.require_roles(actor, "SUPER_ADMIN", "COLLEGE_ADMIN")
        clean_username = self._username(username)
        clean_role = self._role(role)
        password_hash = self._password_hash(password)
        college_pk = self._college_pk(college_id) if clean_role != "SUPER_ADMIN" else None
        if clean_role == "SUPER_ADMIN" and college_id not in (None, ""):
            raise ValidationError("super admin must not be assigned to a college")
        if actor and actor.role == "COLLEGE_ADMIN":
            if clean_role == "SUPER_ADMIN" or college_pk != actor.college_pk:
                raise AuthorizationError("college admins may create users only for their own college")
        with self.database.transaction() as connection:
            try:
                cursor = connection.execute(
                    "INSERT INTO users(username, username_key, password_hash, role, college_pk) VALUES (?, ?, ?, ?, ?)",
                    (clean_username, clean_username.casefold(), password_hash, clean_role, college_pk),
                )
            except Exception as exc:
                raise ValidationError("username is already in use") from exc
        principal = Principal(cursor.lastrowid, clean_username, clean_role, college_pk, 1)
        if actor:
            self.audit(actor, "USER_CREATED", "user", str(principal.user_pk), {"role": clean_role})
        return principal

    def bootstrap_super_admin(self, token: object, username: object, password: object) -> Principal:
        expected = os.environ.get("RAR_BOOTSTRAP_TOKEN")
        if not expected or not isinstance(token, str) or not hmac.compare_digest(expected, token):
            raise AuthorizationError("bootstrap token is invalid or bootstrap is disabled")
        with self.database.connect() as connection:
            exists = connection.execute("SELECT 1 FROM users LIMIT 1").fetchone()
        if exists:
            raise AuthorizationError("bootstrap is allowed only before the first user exists")
        return self.create_user(None, username, password, "SUPER_ADMIN")

    def assign_faculty_division(self, actor: Principal, faculty_user_pk: object, scope: ClassScope) -> None:
        self.require_roles(actor, "SUPER_ADMIN", "COLLEGE_ADMIN")
        try:
            faculty_user_pk = int(faculty_user_pk)
        except (TypeError, ValueError) as exc:
            raise ValidationError("faculty user ID must be an integer") from exc
        with self.database.transaction() as connection:
            faculty = connection.execute(
                "SELECT id, role, college_pk FROM users WHERE id = ? AND active = 1", (faculty_user_pk,)
            ).fetchone()
            if faculty is None or faculty["role"] != "FACULTY":
                raise ValidationError("selected user is not an active faculty member")
            if faculty["college_pk"] != self.college_pk_for_scope(scope):
                raise AuthorizationError("faculty and class must belong to the same college")
            self.authorize_scope(actor, scope, "manage")
            connection.execute(
                "INSERT OR IGNORE INTO faculty_divisions(user_pk, division_pk) VALUES (?, ?)",
                (faculty_user_pk, scope.division_pk),
            )
        self.audit(actor, "FACULTY_ASSIGNED", "division", str(scope.division_pk), {"faculty_user_pk": faculty_user_pk})

    def require_current(self) -> Principal:
        principal = getattr(g, "principal", None)
        if principal is None:
            raise AuthenticationError("authentication required")
        return principal

    @staticmethod
    def require_roles(principal: Principal, *roles: str) -> None:
        if principal.role not in roles:
            raise AuthorizationError("your role is not allowed to perform this action")

    def authorize_college(self, principal: Principal, college_id: object, capability: str) -> int:
        college_pk = self._college_pk(college_id)
        if principal.role == "SUPER_ADMIN":
            return college_pk
        if principal.college_pk != college_pk:
            raise AuthorizationError("requested college is outside your authorization scope")
        if capability == "manage" and principal.role != "COLLEGE_ADMIN":
            raise AuthorizationError("only a college admin may manage college data")
        if capability == "attendance" and principal.role not in {"COLLEGE_ADMIN", "FACULTY"}:
            raise AuthorizationError("only faculty or a college admin may manage attendance")
        return college_pk

    def authorize_scope(self, principal: Principal, scope: ClassScope, capability: str) -> None:
        college_pk = self.college_pk_for_scope(scope)
        if principal.role == "SUPER_ADMIN":
            return
        if principal.college_pk != college_pk:
            raise AuthorizationError("requested class is outside your authorization scope")
        if principal.role == "COLLEGE_ADMIN":
            return
        if principal.role == "VIEWER" and capability == "read":
            return
        if principal.role == "FACULTY" and capability in {"attendance", "read"}:
            with self.database.connect() as connection:
                assigned = connection.execute(
                    "SELECT 1 FROM faculty_divisions WHERE user_pk = ? AND division_pk = ?",
                    (principal.user_pk, scope.division_pk),
                ).fetchone()
            if assigned:
                return
        raise AuthorizationError("you are not authorized for this class")

    def college_pk_for_scope(self, scope: ClassScope) -> int:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT dp.college_pk FROM divisions d JOIN semesters s ON s.id = d.semester_pk
                JOIN academic_years ay ON ay.id = s.academic_year_pk
                JOIN departments dp ON dp.id = ay.department_pk WHERE d.id = ?
                """,
                (scope.division_pk,),
            ).fetchone()
        if row is None:
            raise AuthorizationError("class no longer exists")
        return row["college_pk"]

    def college_id_for_principal(self, principal: Principal) -> str | None:
        if principal.college_pk is None:
            return None
        with self.database.connect() as connection:
            row = connection.execute("SELECT college_id FROM colleges WHERE id = ?", (principal.college_pk,)).fetchone()
        return row["college_id"] if row else None

    def audit(self, actor: Principal | None, action: str, target_type: str, target_id: str, details: dict[str, Any]) -> None:
        safe_details = {key: value for key, value in details.items() if key not in {"password", "token", "embedding", "image"}}
        college_pk = actor.college_pk if actor else None
        with self.database.transaction() as connection:
            connection.execute(
                "INSERT INTO audit_logs(actor_user_pk, college_pk, action, target_type, target_id, details_json, ip_address) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (actor.user_pk if actor else None, college_pk, action, target_type, target_id,
                 json.dumps(safe_details, separators=(",", ":")), self._remote_address()),
            )

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @staticmethod
    def _username(value: object) -> str:
        if not isinstance(value, str):
            raise ValidationError("username must be a string")
        username = value.strip()
        if not 3 <= len(username) <= 64 or not username.replace("_", "").replace(".", "").isalnum():
            raise ValidationError("username must use 3-64 letters, digits, dots, or underscores")
        return username

    def _username_key(self, value: object) -> str:
        return self._username(value).casefold()

    @staticmethod
    def _password_hash(value: object) -> str:
        if not isinstance(value, str) or len(value) < 12 or len(value) > 256:
            raise ValidationError("password must contain 12 to 256 characters")
        return generate_password_hash(value, method="scrypt")

    @staticmethod
    def _role(value: object) -> str:
        if not isinstance(value, str) or value not in ROLES:
            raise ValidationError("role must be SUPER_ADMIN, COLLEGE_ADMIN, FACULTY, or VIEWER")
        return value

    def _college_pk(self, college_id: object) -> int:
        if not isinstance(college_id, str) or not college_id.strip():
            raise ValidationError("college_id is required")
        with self.database.connect() as connection:
            row = connection.execute("SELECT id FROM colleges WHERE college_id = ?", (college_id.strip(),)).fetchone()
        if row is None:
            raise ValidationError("college does not exist")
        return row["id"]

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def _expires_timestamp(self) -> str:
        return (datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @staticmethod
    def _remote_address() -> str | None:
        return request.remote_addr if has_request_context() else None

    @staticmethod
    def _user_agent_hash() -> str | None:
        agent = request.headers.get("User-Agent", "") if has_request_context() else ""
        return hashlib.sha256(agent.encode()).hexdigest() if agent else None
