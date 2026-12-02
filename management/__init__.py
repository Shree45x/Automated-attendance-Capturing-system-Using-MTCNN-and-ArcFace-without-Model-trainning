"""Persistent administration building blocks for the attendance project.

This package is deliberately independent from the MTCNN/ArcFace pipeline.
Keeping administrative data separate lets the existing demo and legacy scripts
continue to run while the multi-college workflow is introduced in small,
testable steps.
"""

from .api import create_management_blueprint
from .attendance import AttendanceManager, AttendanceRepository
from .attendance_api import create_attendance_blueprint
from .auth_api import create_auth_blueprint
from .calibration import CalibrationService
from .colleges import College, CollegeRegistry
from .database import Database
from .enrollment import EnrollmentService
from .hierarchy import ClassScope, HierarchyService
from .storage import DataPaths
from .students import Student, StudentService
from .security import Principal, SecurityService

__all__ = [
    "AttendanceManager",
    "AttendanceRepository",
    "CalibrationService",
    "ClassScope",
    "College",
    "CollegeRegistry",
    "DataPaths",
    "Database",
    "EnrollmentService",
    "HierarchyService",
    "Principal",
    "SecurityService",
    "Student",
    "StudentService",
    "create_attendance_blueprint",
    "create_auth_blueprint",
    "create_management_blueprint",
]
