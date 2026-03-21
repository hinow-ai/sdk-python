"""HINOW SDK Exceptions"""

from typing import Optional


class HinowError(Exception):
    """Base exception for HINOW SDK"""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        error_code: Optional[str] = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code

    def __str__(self) -> str:
        if self.status_code:
            return f"[{self.status_code}] {self.message}"
        return self.message


class AuthenticationError(HinowError):
    """Raised when authentication fails (invalid or missing API key)"""

    pass


class RateLimitError(HinowError):
    """Raised when rate limit is exceeded"""

    pass


class InsufficientBalanceError(HinowError):
    """Raised when account has insufficient balance"""

    pass


class InvalidRequestError(HinowError):
    """Raised when the request is invalid"""

    pass


class APIError(HinowError):
    """Raised when the API returns an error"""

    pass


class TimeoutError(HinowError):
    """Raised when a request times out"""

    pass


class ModelNotFoundError(HinowError):
    """Raised when the specified model is not found"""

    pass
