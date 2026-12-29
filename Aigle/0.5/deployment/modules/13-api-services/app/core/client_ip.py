"""The address a request came from, as the nearest proxy reports it."""
from fastapi import Request


def client_ip(request: Request) -> str | None:
    """Last X-Forwarded-For value (the proxy's), else the peer. Forgeable only by direct callers."""
    values = [v.strip() for line in request.headers.getlist("x-forwarded-for") for v in line.split(",")]
    values = [v for v in values if v]
    if values:
        return values[-1]
    return request.client.host if request.client else None
