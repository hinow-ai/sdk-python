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
from .tools import Tools, Jobs
from .knowledge import Files, VectorStores, Rag
from .assistants import Assistants, Threads, Runs, Beta
from .exceptions import (
    HinowError,
    AuthenticationError,
    RateLimitError,
    InsufficientBalanceError,
    InvalidRequestError,
    APIError,
)

__version__ = "2.0.0"
__all__ = [
    "Tools",
    "Files",
    "VectorStores",
    "Rag",
    "Assistants",
    "Threads",
    "Beta",
    "Hinow",
    "HinowError",
    "AuthenticationError",
    "RateLimitError",
    "InsufficientBalanceError",
    "InvalidRequestError",
    "APIError",
]
