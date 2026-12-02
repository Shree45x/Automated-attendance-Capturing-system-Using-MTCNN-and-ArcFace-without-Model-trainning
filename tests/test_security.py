"""Security-focused tests: authentication, CSRF, role scope, and audit trails."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from flask import Flask

from management.api import create_management_blueprint
from management.auth_api import create_auth_blueprint
from management.colleges import CollegeRegistry
from management.hierarchy import HierarchyService
from management.security import SecurityService


class SecurityApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.registry = CollegeRegistry(Path(self.temporary_directory.name) / "data")
        self.registry.register("Alpha College")
        self.registry.register("Beta College")
        self.hierarchy = HierarchyService(self.registry.database, self.registry.paths)
        self.security = SecurityService(self.registry.database)
        self.app = Flask(__name__)
        self.app.config.update(TESTING=True, SECRET_KEY="test-secret-key")
        self.security.install(self.app)
        self.app.register_blueprint(create_auth_blueprint(self.security, self.hierarchy))
        self.app.register_blueprint(create_management_blueprint(self.registry, self.hierarchy, security=self.security))
        self.client = self.app.test_client()
        self.previous_bootstrap = os.environ.get("RAR_BOOTSTRAP_TOKEN")
        os.environ["RAR_BOOTSTRAP_TOKEN"] = "bootstrap-test-token"

    def tearDown(self) -> None:
        if self.previous_bootstrap is None:
            os.environ.pop("RAR_BOOTSTRAP_TOKEN", None)
        else:
            os.environ["RAR_BOOTSTRAP_TOKEN"] = self.previous_bootstrap
        self.temporary_directory.cleanup()

    def csrf(self) -> str:
        response = self.client.get("/api/auth/csrf")
        self.assertEqual(response.status_code, 200)
        return response.get_json()["csrf_token"]

    def bootstrap_and_login(self, username="rootadmin", password="a secure password 123") -> str:
        token = self.csrf()
        bootstrapped = self.client.post(
            "/api/auth/bootstrap",
            json={"bootstrap_token": "bootstrap-test-token", "username": username, "password": password},
            headers={"X-CSRF-Token": token},
        )
        self.assertEqual(bootstrapped.status_code, 201)
        login = self.client.post(
            "/api/auth/login",
            json={"username": username, "password": password},
            headers={"X-CSRF-Token": self.csrf()},
        )
        self.assertEqual(login.status_code, 200)
        return login.get_json()["csrf_token"]

    def test_unauthenticated_api_and_missing_csrf_are_rejected(self) -> None:
        self.assertEqual(self.client.get("/api/admin/colleges").status_code, 401)
        self.assertEqual(
            self.client.post("/api/auth/bootstrap", json={"username": "x"}).status_code,
            400,
        )

    def test_password_is_hashed_session_revokes_and_audit_is_written(self) -> None:
        csrf = self.bootstrap_and_login()
        connection = self.registry.database.connect()
        try:
            stored = connection.execute("SELECT password_hash FROM users WHERE username = 'rootadmin'").fetchone()["password_hash"]
        finally:
            connection.close()
        self.assertNotEqual(stored, "a secure password 123")
        self.assertTrue(stored.startswith("scrypt:"))

        created = self.client.post(
            "/api/admin/colleges", json={"name": "Gamma College"}, headers={"X-CSRF-Token": csrf}
        )
        self.assertEqual(created.status_code, 201)
        logout = self.client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
        self.assertEqual(logout.status_code, 200)
        self.assertEqual(self.client.get("/api/admin/colleges").status_code, 401)
        connection = self.registry.database.connect()
        try:
            actions = {row["action"] for row in connection.execute("SELECT action FROM audit_logs").fetchall()}
        finally:
            connection.close()
        self.assertIn("COLLEGE_CREATED", actions)
        self.assertIn("AUTH_LOGOUT", actions)

    def test_college_admin_cannot_submit_another_college_id(self) -> None:
        csrf = self.bootstrap_and_login()
        created = self.client.post(
            "/api/auth/users",
            json={"username": "alphaadmin", "password": "another secure password 123", "role": "COLLEGE_ADMIN", "college_id": "COL001"},
            headers={"X-CSRF-Token": csrf},
        )
        self.assertEqual(created.status_code, 201)
        self.client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
        login = self.client.post(
            "/api/auth/login",
            json={"username": "alphaadmin", "password": "another secure password 123"},
            headers={"X-CSRF-Token": self.csrf()},
        )
        alpha_csrf = login.get_json()["csrf_token"]
        denied = self.client.post(
            "/api/admin/departments",
            json={"college_id": "COL002", "department_code": "AIML", "name": "AI and ML"},
            headers={"X-CSRF-Token": alpha_csrf},
        )
        self.assertEqual(denied.status_code, 403)
