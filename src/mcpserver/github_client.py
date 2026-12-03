"""Centralized asynchronous GitHub REST API access."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

import httpx

JSONValue = Any
GITHUB_API_URL = "https://api.github.com"
REPOSITORY_SLUG = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def validate_repository_slug(repo_full_name: str) -> str | dict[str, Any]:
    """Validate and normalize an owner/repository slug."""
    normalized = repo_full_name.strip()
    parts = normalized.split("/", maxsplit=1)
    if (
        not REPOSITORY_SLUG.fullmatch(normalized)
        or len(parts) != 2
        or any(part in {".", ".."} for part in parts)
    ):
        return {
            "error_code": "invalid_repository",
            "reason": "Repository must be a GitHub owner/repository slug.",
            "remediation_hint": "Call list_user_repositories and copy the exact full_name.",
        }
    return normalized


class GitHubAPIWrapper:
    """Async GitHub client with pagination and structured errors."""

    def __init__(
        self,
        token: str,
        *,
        base_url: str = GITHUB_API_URL,
        timeout: float = 20.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not token.strip():
            raise ValueError("GITHUB_PERSONAL_ACCESS_TOKEN is required.")
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=httpx.Timeout(timeout),
        )
        self._owns_client = client is None

    @classmethod
    def from_env(cls) -> GitHubAPIWrapper:
        token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "").strip()
        if not token:
            raise RuntimeError(
                "GITHUB_PERSONAL_ACCESS_TOKEN is missing. Add it to the project .env file."
            )
        return cls(token)

    async def __aenter__(self) -> GitHubAPIWrapper:
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str | int] | None = None,
        json_body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[JSONValue, httpx.Headers]:
        """Return JSON plus response headers, normalizing HTTP and network errors."""
        try:
            response = await self._client.request(
                method, path, params=params, json=json_body, headers=headers
            )
            if (
                response.status_code == 403
                and response.headers.get("X-RateLimit-Remaining") == "0"
            ):
                reset = response.headers.get("X-RateLimit-Reset", "unknown")
                return (
                    self._error(
                        "github_rate_limited",
                        "GitHub API rate limit is exhausted.",
                        f"Wait until the rate limit resets at {reset}, then retry.",
                    ),
                    response.headers,
                )
            response.raise_for_status()
            if response.status_code == 204 or not response.content:
                return {}, response.headers
            try:
                return response.json(), response.headers
            except ValueError:
                return (
                    self._error(
                        "invalid_github_response",
                        "GitHub returned a response that was not valid JSON.",
                        "Retry the request; if it persists, check GitHub API status.",
                    ),
                    response.headers,
                )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            message = {
                401: "GitHub rejected the token.",
                403: "GitHub denied this request.",
                404: f"GitHub could not find {path}.",
                422: "GitHub rejected the request parameters or payload.",
            }.get(status, f"GitHub returned HTTP {status}.")
            hint = (
                "Check the token and its repository permissions."
                if status in (401, 403)
                else "Call list_user_repositories first to verify the exact repository slug."
                if status == 404
                else "Correct the request fields and retry."
                if status == 422
                else "Retry later or check GitHub API status."
            )
            return self._error(f"github_http_{status}", message, hint), exc.response.headers
        except httpx.RequestError as exc:
            return (
                self._error(
                    "github_request_failed",
                    f"GitHub could not be reached ({type(exc).__name__}).",
                    "Check network connectivity and retry.",
                ),
                httpx.Headers(),
            )

    async def get_paginated(
        self,
        path: str,
        *,
        params: Mapping[str, str | int] | None = None,
        per_page: int = 100,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Fetch all pages, stopping only after GitHub returns a short page."""
        if not 1 <= per_page <= 100:
            return self._error(
                "invalid_pagination",
                "per_page must be between 1 and 100.",
                "Use a per_page value from 1 to 100.",
            )
        results: list[dict[str, Any]] = []
        page = 1
        while True:
            page_params: dict[str, str | int] = dict(params or {})
            page_params.update({"per_page": per_page, "page": page})
            payload, _ = await self.request("GET", path, params=page_params)
            if self.is_error(payload):
                return payload
            if not isinstance(payload, list):
                return self._error(
                    "invalid_github_response",
                    f"Expected a list from GitHub endpoint {path}.",
                    "Retry the request; if it persists, check GitHub API status.",
                )
            if any(not isinstance(item, dict) for item in payload):
                return self._error(
                    "invalid_github_response",
                    f"GitHub returned a malformed list from endpoint {path}.",
                    "Retry the request; if it persists, check GitHub API status.",
                )
            results.extend(payload)
            if len(payload) < per_page:
                return results
            page += 1

    async def validate_credentials(self) -> dict[str, Any]:
        """Verify the configured token against the authenticated-user endpoint."""
        payload, _ = await self.request("GET", "/user")
        if self.is_error(payload):
            return payload
        if not isinstance(payload, dict) or not payload.get("login"):
            return self._error(
                "invalid_github_response",
                "GitHub did not return an authenticated user.",
                "Check GITHUB_PERSONAL_ACCESS_TOKEN and retry.",
            )
        return {"ok": True, "login": payload["login"]}

    @staticmethod
    def is_error(payload: JSONValue) -> bool:
        return isinstance(payload, dict) and "error_code" in payload

    @staticmethod
    def _error(error_code: str, reason: str, hint: str) -> dict[str, str]:
        return {
            "error_code": error_code,
            "reason": reason,
            "remediation_hint": hint,
        }

    @staticmethod
    def repository_path(repo_full_name: str, suffix: str = "") -> str:
        owner, repository = repo_full_name.split("/", maxsplit=1)
        path = f"/repos/{quote(owner, safe='')}/{quote(repository, safe='')}"
        return f"{path}/{suffix.lstrip('/')}" if suffix else path
