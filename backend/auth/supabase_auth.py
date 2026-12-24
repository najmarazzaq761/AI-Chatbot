import os

import httpx
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user_id(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> str:
    """Verify the Supabase Bearer JWT and return the authenticated user's UUID."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    supabase_url = (os.getenv("SUPABASE_URL") or "").rstrip("/")
    supabase_anon_key = os.getenv("SUPABASE_ANON_KEY") or ""
    if not supabase_url or not supabase_anon_key:
        raise HTTPException(
            status_code=500,
            detail="Supabase authentication is not configured on the server.",
        )

    try:
        response = httpx.get(
            f"{supabase_url}/auth/v1/user",
            headers={
                "apikey": supabase_anon_key,
                "Authorization": f"Bearer {credentials.credentials}",
            },
            timeout=10.0,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="Unable to verify authentication token.",
        ) from exc

    if response.status_code != 200:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session. Please sign in again.",
        )

    user_data = response.json()
    user_id = user_data.get("id")
    if not user_id or not isinstance(user_id, str):
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token payload.",
        )
    return user_id


def scope_session(user_id: str, session_id: str) -> str:
    """Isolate Pinecone session namespaces per authenticated Supabase user."""
    return f"{user_id}:{session_id}"
