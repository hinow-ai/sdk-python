"""Internal utilities"""

import httpx

from .exceptions import (
    APIError,
    AuthenticationError,
    InsufficientBalanceError,
    InvalidRequestError,
    RateLimitError,
    TimeoutError,
)


def parse_response(response: httpx.Response) -> dict:
    """Parse JSON response or raise appropriate error"""
    if response.status_code == 200:
        return response.json()

    handle_error(response)


def handle_error(response: httpx.Response):
    """Handle error responses and raise appropriate exceptions"""
    try:
        error_data = response.json()
        message = error_data.get("error", {}).get("message", str(error_data))
        error_code = error_data.get("error", {}).get("code")
    except:
        message = response.text or f"HTTP {response.status_code}"
        error_code = None

    status = response.status_code

    if status == 401:
        raise AuthenticationError(message, status, error_code)
    elif status == 402:
        raise InsufficientBalanceError(message, status, error_code)
    elif status == 429:
        raise RateLimitError(message, status, error_code)
    elif status == 400:
        raise InvalidRequestError(message, status, error_code)
    elif status == 408:
        raise TimeoutError(message, status, error_code)
    else:
        raise APIError(message, status, error_code)
