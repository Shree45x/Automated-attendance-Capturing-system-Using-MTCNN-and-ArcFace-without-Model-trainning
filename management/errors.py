"""Small, explicit exception types used by the management layer."""


class ManagementError(Exception):
    """Base class for expected administration errors."""


class ValidationError(ManagementError):
    """Raised when a submitted value is missing, malformed, or unsafe."""


class DuplicateError(ManagementError):
    """Raised when a value that must be unique already exists."""


class StorageError(ManagementError):
    """Raised when a validated data directory cannot be safely created."""


class NotFoundError(ManagementError):
    """Raised when a requested record does not exist in its required scope."""


class StateError(ManagementError):
    """Raised when an action is not valid for the resource's current state."""


class AuthenticationError(ManagementError):
    """Raised when a request has no valid authenticated session."""


class AuthorizationError(ManagementError):
    """Raised when an authenticated user is outside the requested scope."""


class SecurityConfigurationError(ManagementError):
    """Raised when a secure deployment secret is absent or invalid."""
