"""
HINOW SDK for Python

Official Python client for the HINOW AI Inference API.

Usage:
    from hinow_ai import Hinow

    client = Hinow(api_key="hi_xxx")
    response = client.chat.completions.create(
        model="google/gemma-3-27b-it",
        messages=[{"role": "user", "content": "Hello!"}]
    )
"""

from .client import Hinow
from .exceptions import (
    HinowError,
    AuthenticationError,
    RateLimitError,
    InsufficientBalanceError,
    InvalidRequestError,
    APIError,
)

__version__ = "0.1.0"
__all__ = [
    "Hinow",
    "HinowError",
    "AuthenticationError",
    "RateLimitError",
    "InsufficientBalanceError",
    "InvalidRequestError",
    "APIError",
]
