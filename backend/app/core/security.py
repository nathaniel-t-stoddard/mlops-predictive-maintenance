"""Demo personas, roles, bearer tokens, and the telemetry service token.

Roles come from the directory (PERSONAS), never from the token. Telemetry (the simulator, or an engine
data feed in a real deployment) authenticates with a separate static token that can only ingest.
"""

from __future__ import annotations

import hmac
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

import jwt
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.core.config import Settings, get_settings

Role = Literal["planner", "reliability", "ml_engineer", "admin"]


class User(BaseModel):
    username: str
    display_name: str
    title: str
    roles: list[Role]

    def has(self, *roles: str) -> bool:
        return "admin" in self.roles or any(r in self.roles for r in roles)


PERSONAS: dict[str, User] = {
    "dwhitfield": User(
        username="dwhitfield", display_name="Dana Whitfield", title="Maintenance planner", roles=["planner"]
    ),
    "praman": User(username="praman", display_name="Priya Raman", title="Reliability engineer", roles=["reliability"]),
    "tortega": User(username="tortega", display_name="Tomás Ortega", title="ML engineer", roles=["ml_engineer"]),
    "kmorgan": User(username="kmorgan", display_name="Kai Morgan", title="Platform admin", roles=["admin"]),
}

_bearer = HTTPBearer(auto_error=False)
ALGORITHM = "HS256"
ISSUER = "mlops-predictive-maintenance"


def issue_token(user: User, settings: Settings) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": user.username,
        "name": user.display_name,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_ttl_minutes)).timestamp()),
        "iss": ISSUER,
    }
    return jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM)


def decode_token(token: str, settings: Settings) -> User:
    try:
        claims = jwt.decode(token, settings.jwt_secret.get_secret_value(), algorithms=[ALGORITHM], issuer=ISSUER)
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token") from exc
    persona = PERSONAS.get(str(claims.get("sub")))
    if persona is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Unknown principal")
    return persona


async def current_user(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> User:
    if creds is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Missing bearer token", headers={"WWW-Authenticate": "Bearer"}
        )
    return decode_token(creds.credentials, settings)


async def telemetry_client(
    x_telemetry_token: Annotated[str | None, Header()] = None, settings: Settings = Depends(get_settings)
) -> str:
    expected = settings.telemetry_token.get_secret_value()
    if not x_telemetry_token or not hmac.compare_digest(x_telemetry_token.encode(), expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid telemetry token")
    return "telemetry"


CurrentUser = Annotated[User, Depends(current_user)]
Telemetry = Annotated[str, Depends(telemetry_client)]


def require(user: User, *roles: str) -> None:
    if not user.has(*roles):
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"Requires one of: {', '.join(roles)}")
