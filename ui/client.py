"""Thin HTTP client for the API. The UI never touches the database or models directly."""

import os

import httpx

API_URL = os.environ.get("HELIOS_API_URL", "http://127.0.0.1:8765")
_TIMEOUT = httpx.Timeout(60.0, connect=5.0)


def call(method: str, path: str, user: str, **kwargs) -> httpx.Response:
    return httpx.request(method, f"{API_URL}{path}", headers={"X-User": user}, timeout=_TIMEOUT, **kwargs)


def error_text(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail")
    except ValueError:
        detail = resp.text
    return f"{resp.status_code}: {detail}"
