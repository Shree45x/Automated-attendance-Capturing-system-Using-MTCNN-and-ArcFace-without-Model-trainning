"""Unit and Flask integration tests for college registration."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from flask import Flask

from management import CollegeRegistry, create_management_blueprint
from management.errors import DuplicateError, StorageError, ValidationError


class CollegeRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.data_root = Path(self.temporary_directory.name) / "data"
        self.registry = CollegeRegistry(self.data_root)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_register_creates_unique_id_database_row_and_directory(self) -> None:
        college = self.registry.register("Northstar Institute of Technology")

        self.assertEqual(college.college_id, "COL001")
        self.assertEqual(college.name, "Northstar Institute of Technology")
        self.assertTrue((self.data_root / "colleges" / "COL001").is_dir())
        self.assertEqual(
            [item.college_id for item in self.registry.list_colleges()], ["COL001"]
        )

    def test_college_ids_keep_increasing(self) -> None:
        first = self.registry.register("Northstar Institute")
        second = self.registry.register("Harbor Engineering College")

        self.assertEqual((first.college_id, second.college_id), ("COL001", "COL002"))

    def test_duplicate_name_is_rejected_without_extra_directory(self) -> None:
        self.registry.register("Northstar Institute")

        with self.assertRaises(DuplicateError):
            self.registry.register("  northstar institute  ")

        directories = sorted(path.name for path in (self.data_root / "colleges").iterdir())
        self.assertEqual(directories, ["COL001"])

    def test_invalid_name_and_path_traversal_are_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            self.registry.register("../outside")
        with self.assertRaises(ValidationError):
            self.registry.paths.college_directory("../COL001")

        self.assertEqual(self.registry.list_colleges(), [])

    def test_existing_storage_directory_rolls_back_database_insert(self) -> None:
        # Simulates a manually-created/conflicting folder before the first ID.
        conflicting_path = self.registry.paths.college_directory("COL001")
        conflicting_path.mkdir()

        with self.assertRaises(StorageError):
            self.registry.register("Northstar Institute")

        self.assertEqual(self.registry.list_colleges(), [])

    def test_schema_contains_the_full_hierarchy_foundation(self) -> None:
        expected_tables = {
            "colleges",
            "departments",
            "academic_years",
            "semesters",
            "divisions",
            "students",
            "face_images",
            "embeddings",
        }
        connection = self.registry.database.connect()
        try:
            rows = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            version = connection.execute(
                "SELECT MAX(version) AS version FROM schema_migrations"
            ).fetchone()["version"]
        finally:
            connection.close()

        self.assertTrue(expected_tables.issubset({row["name"] for row in rows}))
        self.assertEqual(version, 3)


class CollegeApiIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        registry = CollegeRegistry(Path(self.temporary_directory.name) / "data")
        self.app = Flask(__name__)
        self.app.config["TESTING"] = True
        self.app.register_blueprint(create_management_blueprint(registry))
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_post_then_get_college(self) -> None:
        created = self.client.post("/api/admin/colleges", json={"name": "Northstar Institute"})
        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.get_json()["college"]["college_id"], "COL001")
        self.assertEqual(
            created.get_json()["college"]["storage_path"], "colleges/COL001"
        )

        listed = self.client.get("/api/admin/colleges")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(len(listed.get_json()["colleges"]), 1)

    def test_api_reports_validation_and_duplicate_errors(self) -> None:
        self.assertEqual(
            self.client.post("/api/admin/colleges", json={"name": "x"}).status_code, 400
        )
        self.assertEqual(
            self.client.post("/api/admin/colleges", json={"name": "Northstar Institute"}).status_code,
            201,
        )
        self.assertEqual(
            self.client.post("/api/admin/colleges", json={"name": "northstar institute"}).status_code,
            409,
        )
