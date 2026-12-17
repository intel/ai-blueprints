# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Rate limiting — SlowAPI limiter instance and the rate-limit-exceeded error handler.
"""

from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from ..config import get_settings

settings = get_settings()


def rate_limit_key(request: Request) -> str:
    """
    One bucket per signed-in user. Requests reach this service through the
    gateway, so the peer address is shared by all users. The gateway sets
    `X-Forwarded-User` and replaces any value a client sent; requests without
    it fall back to the peer address.
    """
    user = (request.headers.get("x-forwarded-user") or "").strip()
    if user:
        return f"user:{user}"
    return get_remote_address(request)


# Rate limiter instance with configurable default
limiter = Limiter(
    key_func=rate_limit_key,
    default_limits=[f"{settings.rate_limit.default}/minute"],
    enabled=settings.rate_limit.enabled,
)


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Custom handler for rate limit exceeded errors (OpenAI-compatible)"""
    return JSONResponse(
        status_code=429,
        content={
            "error": {
                "message": "Rate limit exceeded. Please try again later.",
                "type": "rate_limit_error",
                "code": "rate_limit_exceeded"
            }
        }
    )
