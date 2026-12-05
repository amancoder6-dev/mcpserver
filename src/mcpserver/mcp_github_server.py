"""GitHub MCP tools separated into read-only and confirmation-gated tiers."""

from __future__ import annotations

import asyncio
import base64
import difflib
import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from mcp.server.fastmcp import FastMCP
from pydantic import Field
from qdrant_client.http.exceptions import ApiException

from mcpserver.config import load_environment
from mcpserver.github_client import GitHubAPIWrapper, validate_repository_slug

load_environment()
mcp = FastMCP("github")
READ_ONLY_TOOLS = frozenset(
    {
        "list_user_repositories",
        "get_repository_issues",
        "list_github_files",
        "get_github_file",
        "search_github_content",
        "get_recent_commits",
        "search_repository_discussions",
        "semantic_search_github_context",
    }
)
MUTATING_TOOLS = frozenset(
    {"create_github_issue", "add_issue_labels", "write_github_file"}
)
APPROVAL_TTL_SECONDS = 300
MAX_GITHUB_FILE_CHARS = 100_000
MAX_GITHUB_FILE_BYTES = 150_000
Visibility = Literal["all", "public", "private"]
IssueState = Literal["open", "closed", "all"]
SearchScope = Literal["all", "code", "discussions"]
SEARCH_REPOSITORY_BATCH_SIZE = 6
TEXT_MATCH_ACCEPT = "application/vnd.github.text-match+json"
_REPOSITORY_SECRET_PATTERN = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"gsk_[A-Za-z0-9]{20,})\b|"
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"\bBearer\s+[A-Za-z0-9._~-]{20,}",
    re.IGNORECASE,
)


def _error(
    error_code: str, reason: str, remediation_hint: str
) -> dict[str, str]:
    return {
        "error_code": error_code,
        "reason": reason,
        "remediation_hint": remediation_hint,
    }


def _is_error(value: Any) -> bool:
    return isinstance(value, dict) and "error_code" in value


def _is_sensitive_repository_path(path: str) -> bool:
    safe_env_examples = {".env.example", ".env.sample", ".env.template"}
    sensitive_names = {
        ".env",
        "id_rsa",
        "id_ed25519",
        "credentials.json",
        "service-account.json",
    }
    sensitive_extensions = {".pem", ".key", ".p12", ".pfx", ".jks"}
    return any(
        component.casefold() == "secrets"
        or component.casefold() in sensitive_names
        or (
            component.casefold().startswith(".env")
            and component.casefold() not in safe_env_examples
        )
        or Path(component.casefold()).suffix in sensitive_extensions
        for component in path.split("/")
    )


def _validate_repository_file_path(path: str) -> str | dict[str, str]:
    normalized = path.strip()
    parts = normalized.split("/")
    if (
        not normalized
        or len(normalized) > 1024
        or normalized.startswith("/")
        or re.match(r"^[A-Za-z]:", normalized)
        or "\\" in normalized
        or "\x00" in normalized
        or any(part in {"", ".", ".."} for part in parts)
        or any(part.casefold() == ".git" for part in parts)
    ):
        return _error(
            "invalid_file_path",
            "File path must be a repository-relative path without traversal segments.",
            "Use a path such as src/app.py; do not include '..', an absolute path, or .git.",
        )
    if _is_sensitive_repository_path(normalized):
        return _error(
            "sensitive_file_path",
            "This assistant will not read or write a path commonly used for credentials.",
            "Keep secrets out of the repository; use an environment variable or an approved secret manager.",
        )
    return normalized


def _repository_contents_path(
    github: GitHubAPIWrapper, repo_full_name: str, file_path: str
) -> str:
    return (
        github.repository_path(repo_full_name)
        + "/contents/"
        + quote(file_path, safe="/")
    )


async def _resolve_repository_branch(
    github: GitHubAPIWrapper, repo_full_name: str, branch: str | None
) -> tuple[str | None, dict[str, Any] | None]:
    repository, _ = await github.request(
        "GET", github.repository_path(repo_full_name)
    )
    if _is_error(repository):
        return None, repository
    if not isinstance(repository, dict):
        return None, _error(
            "invalid_github_response",
            "GitHub returned malformed repository metadata.",
            "Retry the request; if it persists, check GitHub API status.",
        )
    default_branch = repository.get("default_branch")
    branch_name = branch.strip() if branch is not None else default_branch
    if not isinstance(branch_name, str) or not branch_name:
        return None, _error(
            "invalid_github_response",
            "GitHub did not return a default branch for this repository.",
            "Specify an existing branch name and retry.",
        )
    if len(branch_name) > 255:
        return None, _error(
            "invalid_branch",
            "Branch name exceeds 255 characters.",
            "Use an existing branch name of 255 characters or fewer.",
        )
    branch_result, _ = await github.request(
        "GET",
        github.repository_path(
            repo_full_name, f"branches/{quote(branch_name, safe='')}"
        ),
    )
    if _is_error(branch_result):
        return None, branch_result
    if not isinstance(branch_result, dict) or branch_result.get("name") != branch_name:
        return None, _error(
            "invalid_github_response",
            "GitHub did not confirm the requested branch.",
            "Provide the exact name of an existing branch and retry.",
        )
    return branch_name, None


def _decode_repository_file(
    payload: Any,
    repo_full_name: str,
    file_path: str,
    branch: str,
) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("type") != "file":
        return _error(
            "unsupported_repository_path",
            "The requested path is not a regular GitHub file.",
            "Use the path of a text file, not a directory, symlink, or submodule.",
        )
    encoded_content = payload.get("content")
    if payload.get("encoding") != "base64" or not isinstance(encoded_content, str):
        return _error(
            "unsupported_file_encoding",
            "GitHub did not return this file as base64 text.",
            "Use a smaller UTF-8 text file; binary and oversized files are not supported.",
        )
    try:
        raw_content = base64.b64decode(
            "".join(encoded_content.split()), validate=True
        )
        content = raw_content.decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return _error(
            "unsupported_file_encoding",
            "The requested file is not valid UTF-8 text.",
            "Use a UTF-8 text file; binary files are not supported.",
        )
    if len(raw_content) > MAX_GITHUB_FILE_BYTES or len(content) > MAX_GITHUB_FILE_CHARS:
        return _error(
            "file_too_large",
            f"File exceeds the {MAX_GITHUB_FILE_CHARS:,}-character editing limit.",
            "Use a smaller file or make the change through a dedicated patch workflow.",
        )
    if _REPOSITORY_SECRET_PATTERN.search(content):
        return _error(
            "sensitive_file_content",
            "The file appears to contain a credential or private key and was not returned.",
            "Remove committed secrets and use environment variables or a secret manager.",
        )
    return {
        "repository": repo_full_name,
        "path": file_path,
        "branch": branch,
        "sha": payload.get("sha"),
        "content": content,
        "html_url": payload.get("html_url"),
        "size": len(raw_content),
    }


async def _resolve_repository_name(
    github: GitHubAPIWrapper, repository_name: str
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve a visible repository by full slug, exact name, or unique partial name."""
    if "/" in repository_name:
        valid_slug = validate_repository_slug(repository_name)
        if isinstance(valid_slug, dict):
            return None, valid_slug
        return valid_slug, None
    if not repository_name.strip():
        return None, _error(
            "invalid_repository_name",
            "Repository name cannot be blank.",
            "Provide a repository name or exact owner/repository slug.",
        )

    repositories = await github.get_paginated(
        "/user/repos", params={"sort": "pushed", "direction": "desc"}
    )
    if _is_error(repositories):
        return None, repositories
    search_name = repository_name.strip().casefold()
    matches = [
        repository
        for repository in repositories
        if str(repository.get("name", "")).casefold() == search_name
    ]
    if not matches:
        matches = [
            repository
            for repository in repositories
            if search_name in str(repository.get("name", "")).casefold()
        ]
    if len(matches) == 1:
        full_name = str(matches[0].get("full_name", ""))
        if full_name:
            return full_name, None
        return None, _error(
            "invalid_github_response",
            "GitHub returned a repository without its full_name.",
            "Retry the request; if it persists, check GitHub API status.",
        )
    if len(matches) > 1:
        return None, _error(
            "ambiguous_repository_name",
            f"Repository name '{repository_name}' matches multiple visible repositories.",
            "Specify the exact owner/repository slug. Matches: "
            + ", ".join(str(item.get("full_name", "")) for item in matches[:10]),
        )
    return None, _error(
        "repository_not_found",
        f"Repository '{repository_name}' is not visible to this token.",
        "Call list_user_repositories and copy the exact full_name.",
    )


def _approval_fingerprint(action: str, arguments: dict[str, Any]) -> str:
    serialized = json.dumps(
        {"action": action, "arguments": arguments},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _approval_database() -> Path:
    return Path(os.getenv("APPROVAL_DB_PATH", "data/approvals.sqlite3"))


def _connect_approval_database() -> sqlite3.Connection:
    database = _approval_database()
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database, timeout=10)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS approvals (
            approval_id TEXT PRIMARY KEY,
            action TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            expires_at REAL NOT NULL
        )
        """
    )
    connection.commit()
    return connection


async def _create_approval(action: str, arguments: dict[str, Any]) -> str:
    approval_id = secrets.token_urlsafe(32)
    approval_hash = hashlib.sha256(approval_id.encode("utf-8")).hexdigest()
    fingerprint = _approval_fingerprint(action, arguments)
    expires_at = time.time() + APPROVAL_TTL_SECONDS
    with closing(_connect_approval_database()) as connection, connection:
        connection.execute("DELETE FROM approvals WHERE expires_at <= ?", (time.time(),))
        connection.execute(
            "INSERT INTO approvals (approval_id, action, fingerprint, expires_at) "
            "VALUES (?, ?, ?, ?)",
            (approval_hash, action, fingerprint, expires_at),
        )
    return approval_id


async def _consume_approval(
    approval_id: str | None, action: str, arguments: dict[str, Any]
) -> bool:
    if not approval_id:
        return False
    approval_hash = hashlib.sha256(approval_id.encode("utf-8")).hexdigest()
    with closing(_connect_approval_database()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT action, fingerprint, expires_at FROM approvals WHERE approval_id = ?",
            (approval_hash,),
        ).fetchone()
        connection.execute(
            "DELETE FROM approvals WHERE approval_id = ?", (approval_hash,)
        )
        connection.commit()
    if row is None:
        return False
    stored_action, fingerprint, expires = row
    return (
        expires > time.time()
        and stored_action == action
        and fingerprint == _approval_fingerprint(action, arguments)
    )


async def _get_open_issue_count(
    github: GitHubAPIWrapper, full_name: str
) -> int | dict[str, Any]:
    issues = await github.get_paginated(
        github.repository_path(full_name, "issues"), params={"state": "open"}
    )
    if _is_error(issues):
        return issues
    return sum(1 for issue in issues if "pull_request" not in issue)


@mcp.tool()
async def list_user_repositories(
    visibility: Annotated[
        Visibility,
        Field(description="Repository visibility filter: all, public, or private."),
    ] = "all",
    repository_name: Annotated[
        str | None,
        Field(
            description=(
                "Optional repository name or partial name to narrow the inventory "
                "when the user identifies one repository without its owner."
            )
        ),
    ] = None,
    include_open_issue_counts: Annotated[
        bool,
        Field(
            description=(
                "Count open issues excluding pull requests for every matching "
                "repository. Set true only when the user asks for repository issue "
                "counts or an aggregate; leave false for repository lookup."
            )
        ),
    ] = False,
) -> dict[str, Any]:
    """List visible repositories, optionally narrowed by name and counted.

    USE THIS WHEN a request needs repository inventory or counts aggregated across
    multiple repositories. If the user names one repository without its owner, use
    repository_name to find its exact full_name; do not request issue counts unless
    the user asks for counts.
    DO NOT USE THIS WHEN a request asks for issue details from one known repository
    (use get_repository_issues) or for conceptual text search (use
    semantic_search_github_context).
    """
    if repository_name is not None and not repository_name.strip():
        return _error(
            "invalid_repository_name",
            "Repository name cannot be blank.",
            "Omit repository_name or provide a repository name.",
        )
    async with GitHubAPIWrapper.from_env() as github:
        repositories = await github.get_paginated(
            "/user/repos",
            params={
                "visibility": visibility,
                "affiliation": "owner,collaborator,organization_member",
                "sort": "full_name",
            },
        )
        if _is_error(repositories):
            return repositories

        if repository_name:
            search_name = repository_name.strip().casefold()
            exact_matches = [
                repository
                for repository in repositories
                if str(repository.get("name", "")).casefold() == search_name
            ]
            repositories = exact_matches or [
                repository
                for repository in repositories
                if search_name in str(repository.get("name", "")).casefold()
            ]

        results: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        total_open_issues = 0
        semaphore = asyncio.Semaphore(5)

        async def summarize_repository(
            repository: dict[str, Any],
        ) -> tuple[dict[str, Any], dict[str, Any] | None]:
            full_name = str(repository.get("full_name", ""))
            issue_count: int | None = None
            if include_open_issue_counts:
                async with semaphore:
                    count = await _get_open_issue_count(github, full_name)
                if _is_error(count):
                    error = {"repository": full_name, **count}
                else:
                    issue_count = count
                    error = None
            else:
                error = None
            return (
                {
                    "full_name": full_name,
                    "visibility": "private"
                    if repository.get("private")
                    else "public",
                    "default_branch": repository.get("default_branch"),
                    "open_issues_count": issue_count,
                    "html_url": repository.get("html_url"),
                },
                error,
            )

        summaries = await asyncio.gather(
            *(summarize_repository(repository) for repository in repositories)
        )
        for summary, error in summaries:
            results.append(summary)
            if error is not None:
                errors.append(error)
            elif summary["open_issues_count"] is not None:
                total_open_issues += summary["open_issues_count"]
        return {
            "repositories": results,
            "repository_count": len(results),
            "total_open_issues": total_open_issues
            if include_open_issue_counts
            else None,
            "counts_complete": include_open_issue_counts and not errors,
            "errors": errors,
        }


@mcp.tool()
async def get_repository_issues(
    repo_full_name: Annotated[
        str, Field(description="Exact GitHub repository slug in owner/repository form.")
    ],
    state: Annotated[
        IssueState, Field(description="Issue state to include: open, closed, or all.")
    ] = "open",
    labels: Annotated[
        list[str] | None,
        Field(description="Optional label names; GitHub requires all listed labels."),
    ] = None,
) -> dict[str, Any]:
    """List real issues for one repository, excluding pull requests.

    USE THIS WHEN a request asks for issue details, state, or labels in one known repo.
    DO NOT USE THIS WHEN a request needs cross-repository totals (use
    list_user_repositories) or semantic/conceptual search (use
    semantic_search_github_context).
    """
    valid_slug = validate_repository_slug(repo_full_name)
    if isinstance(valid_slug, dict):
        return valid_slug
    if labels and any(not label.strip() for label in labels):
        return _error(
            "invalid_labels",
            "Labels cannot be blank.",
            "Provide nonblank label names or omit the labels filter.",
        )
    params: dict[str, str] = {"state": state}
    if labels:
        params["labels"] = ",".join(labels)
    async with GitHubAPIWrapper.from_env() as github:
        issues = await github.get_paginated(
            github.repository_path(valid_slug, "issues"), params=params
        )
    if _is_error(issues):
        return issues
    filtered = [issue for issue in issues if "pull_request" not in issue]
    return {
        "repository": valid_slug,
        "state": state,
        "issue_count": len(filtered),
        "issues": [
            {
                "number": issue.get("number"),
                "title": issue.get("title"),
                "state": issue.get("state"),
                "body": issue.get("body"),
                "labels": [
                    label.get("name")
                    for label in issue.get("labels", [])
                    if isinstance(label, dict)
                ],
                "html_url": issue.get("html_url"),
                "created_at": issue.get("created_at"),
                "updated_at": issue.get("updated_at"),
            }
            for issue in filtered
        ],
    }


@mcp.tool()
async def search_github_content(
    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description=(
                "Exact keyword or phrase to find in files, issues, and pull requests."
            ),
        ),
    ],
    repository_name: Annotated[
        str | None,
        Field(
            min_length=1,
            max_length=200,
            description=(
                "Optional repository name or exact owner/repository slug. Omit to "
                "search every repository visible to the connected GitHub token."
            ),
        ),
    ] = None,
    search_in: Annotated[
        SearchScope,
        Field(
            description=(
                "Search all searchable files and issue/PR discussions, or limit to "
                "code files or discussions."
            )
        ),
    ] = "all",
    limit: Annotated[
        int, Field(ge=1, le=50, description="Maximum combined matches to return.")
    ] = 20,
) -> dict[str, Any]:
    """Find exact keywords across visible repositories without building a RAG index.

    USE THIS WHEN a user asks to find, search for, or locate an exact word or phrase
    across repositories, source files, READMEs, issues, or pull requests. Omit
    repository_name to search all repositories visible to the connected GitHub token.
    DO NOT USE THIS WHEN the user describes a concept or symptom without known search
    terms; use semantic_search_github_context for that conceptual RAG query.
    """
    if not query.strip():
        return _error(
            "invalid_search_query",
            "Search query cannot be blank.",
            "Provide a keyword or short phrase to search for.",
        )

    async with GitHubAPIWrapper.from_env() as github:
        if repository_name is None:
            authenticated_user, _ = await github.request("GET", "/user")
            if _is_error(authenticated_user):
                return authenticated_user
            if not isinstance(authenticated_user, dict) or not authenticated_user.get(
                "login"
            ):
                return _error(
                    "invalid_github_response",
                    "GitHub did not return the authenticated user's login.",
                    "Check the GitHub token and retry.",
                )
            current_login = str(authenticated_user["login"]).casefold()
            repositories = await github.get_paginated(
                "/user/repos",
                params={
                    "visibility": "all",
                    "affiliation": "owner,collaborator,organization_member",
                    "sort": "full_name",
                },
            )
            if _is_error(repositories):
                return repositories
            scopes: set[str] = set()
            for repository in repositories:
                full_name = str(repository.get("full_name", "")).strip()
                owner = repository.get("owner")
                owner = owner if isinstance(owner, dict) else {}
                owner_login = str(owner.get("login", "")).strip()
                owner_type = str(owner.get("type", ""))
                if owner_type.casefold() == "organization" and owner_login:
                    scopes.add(f"org:{owner_login}")
                elif owner_login and owner_login.casefold() == current_login:
                    scopes.add(f"user:{owner_login}")
                elif full_name:
                    scopes.add(f"repo:{full_name}")
        else:
            resolved_repository, error = await _resolve_repository_name(
                github, repository_name
            )
            if error:
                return error
            if resolved_repository is None:
                return _error(
                    "repository_not_found",
                    f"Repository '{repository_name}' could not be resolved.",
                    "Call list_user_repositories and copy the exact full_name.",
                )
            repositories = [{"full_name": resolved_repository}]
            scopes = {f"repo:{resolved_repository}"}

        repository_names = sorted(
            {
                str(repository.get("full_name", "")).strip()
                for repository in repositories
                if str(repository.get("full_name", "")).strip()
            },
            key=str.casefold,
        )
        if not repository_names or not scopes:
            return {
                "query": query.strip(),
                "scope": search_in,
                "repositories_searched": 0,
                "matches": [],
                "total_code_matches": 0,
                "total_discussion_matches": 0,
                "total_readme_matches": 0,
                "incomplete_results": False,
                "completeness": "complete",
                "warnings": [],
                "errors": [],
            }

        search_jobs: list[tuple[str, str, list[str]]] = []
        if search_in in {"all", "code"}:
            search_jobs.extend(
                ("code", "/search/code", [scope])
                for scope in sorted(scopes, key=str.casefold)
            )
        if search_in in {"all", "discussions"}:
            discussion_scopes = sorted(scopes, key=str.casefold)
            for index in range(
                0, len(discussion_scopes), SEARCH_REPOSITORY_BATCH_SIZE
            ):
                search_jobs.append(
                    (
                        "discussions",
                        "/search/issues",
                        discussion_scopes[
                            index : index + SEARCH_REPOSITORY_BATCH_SIZE
                        ],
                    )
                )

        semaphore = asyncio.Semaphore(3)

        async def search_readme(
            repository: dict[str, Any],
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            full_name = str(repository.get("full_name", ""))
            async with semaphore:
                payload, _ = await github.request(
                    "GET", github.repository_path(full_name, "readme")
                )
            if _is_error(payload):
                if payload["error_code"] == "github_http_404":
                    return None, None
                return None, {"repository": full_name, **payload}
            if not isinstance(payload, dict) or not isinstance(
                payload.get("content"), str
            ):
                return None, {
                    "repository": full_name,
                    **_error(
                        "invalid_readme_response",
                        "GitHub returned malformed README content.",
                        "Retry the request; if it persists, check GitHub API status.",
                    ),
                }
            try:
                encoded_content = "".join(payload["content"].split())
                content = base64.b64decode(
                    encoded_content, validate=True
                ).decode("utf-8", errors="replace")
            except (ValueError, TypeError):
                return None, {
                    "repository": full_name,
                    **_error(
                        "invalid_readme_response",
                        "GitHub returned invalid base64 README content.",
                        "Retry the request; if it persists, check GitHub API status.",
                    ),
                }
            normalized_content = content.casefold()
            normalized_query = query.strip().casefold()
            snippets: list[str] = []
            offset = 0
            while len(snippets) < 3:
                position = normalized_content.find(normalized_query, offset)
                if position < 0:
                    break
                start = max(0, position - 100)
                end = min(len(content), position + len(query) + 100)
                snippets.append(" ".join(content[start:end].split()))
                offset = position + len(normalized_query)
            if not snippets:
                return None, None
            return (
                {
                    "type": "readme",
                    "repository": full_name,
                    "path": payload.get("path", "README"),
                    "html_url": payload.get("html_url"),
                    "snippets": snippets,
                },
                None,
            )

        async def search_batch(
            kind: str, endpoint: str, repository_batch: list[str]
        ) -> tuple[str, list[str], dict[str, Any] | None]:
            repository_scope = " OR ".join(repository_batch)
            scope_query = (
                f"({repository_scope})"
                if len(repository_batch) > 1
                else repository_scope
            )
            search_query = (
                f'{json.dumps(query.strip(), ensure_ascii=True)} {scope_query}'
            )
            params: dict[str, str | int] = {"q": search_query, "per_page": limit}
            if kind == "discussions":
                params.update({"sort": "updated", "order": "desc"})
            async with semaphore:
                payload, _ = await github.request(
                    "GET",
                    endpoint,
                    params=params,
                    headers={"Accept": TEXT_MATCH_ACCEPT},
                )
            if _is_error(payload):
                return kind, repository_batch, payload
            if not isinstance(payload, dict) or not isinstance(
                payload.get("items"), list
            ):
                return (
                    kind,
                    repository_batch,
                    _error(
                        "invalid_github_response",
                        f"GitHub returned malformed {kind} search results.",
                        "Retry the request; if it persists, check GitHub API status.",
                    ),
                )
            return kind, repository_batch, payload

        search_task = asyncio.gather(
            *(
                search_batch(kind, endpoint, scope_batch)
                for kind, endpoint, scope_batch in search_jobs
            )
        )
        readme_task = (
            asyncio.gather(*(search_readme(repository) for repository in repositories))
            if search_in in {"all", "code"}
            else asyncio.sleep(0, result=[])
        )
        responses, readme_responses = await asyncio.gather(search_task, readme_task)

    errors: list[dict[str, Any]] = []
    matches: list[dict[str, Any]] = []
    total_code_matches = 0
    total_discussion_matches = 0
    total_readme_matches = 0
    incomplete_results = False
    for kind, repository_batch, payload in responses:
        if _is_error(payload):
            errors.append(
                {
                    "search_type": kind,
                    "repositories": repository_batch,
                    **payload,
                }
            )
            continue
        if payload is None:
            continue
        if kind == "code":
            total_code_matches += int(payload.get("total_count", 0))
        else:
            total_discussion_matches += int(payload.get("total_count", 0))
        incomplete_results = incomplete_results or bool(
            payload.get("incomplete_results", False)
        )
        for item in payload["items"]:
            if not isinstance(item, dict):
                continue
            repository = item.get("repository")
            repository = repository if isinstance(repository, dict) else {}
            text_matches = item.get("text_matches")
            snippets = [
                str(text_match.get("fragment", ""))[:1200]
                for text_match in (text_matches or [])
                if isinstance(text_match, dict) and text_match.get("fragment")
            ]
            if kind == "code":
                matches.append(
                    {
                        "type": "file",
                        "repository": repository.get("full_name"),
                        "path": item.get("path"),
                        "html_url": item.get("html_url"),
                        "snippets": snippets[:3],
                    }
                )
            else:
                matches.append(
                    {
                        "type": "pull_request"
                        if "pull_request" in item
                        else "issue",
                        "repository": repository.get("full_name"),
                        "number": item.get("number"),
                        "title": item.get("title"),
                        "state": item.get("state"),
                        "updated_at": item.get("updated_at"),
                        "html_url": item.get("html_url"),
                        "snippets": snippets[:3],
                        "body_excerpt": str(item.get("body") or "")[:1200],
                    }
                )
    for readme_match, error in readme_responses:
        if error is not None:
            errors.append({"search_type": "readme", **error})
        elif readme_match is not None:
            matches.append(readme_match)
            total_readme_matches += 1
    matches.sort(
        key=lambda item: (
            0 if item["type"] == "file" else 1,
            str(item.get("repository") or "").casefold(),
            str(item.get("path") or item.get("title") or "").casefold(),
        )
    )
    return {
        "query": query.strip(),
        "scope": search_in,
        "repositories_searched": len(repository_names),
        "total_code_matches": total_code_matches,
        "total_discussion_matches": total_discussion_matches,
        "total_readme_matches": total_readme_matches,
        "matches": matches[:limit],
        "incomplete_results": incomplete_results,
        "completeness": "incomplete" if incomplete_results else "complete",
        "warnings": (
            [
                "GitHub marked one or more search results incomplete; zero results "
                "cannot be treated as proof that no matches exist."
            ]
            if incomplete_results
            else []
        ),
        "errors": errors,
    }


@mcp.tool()
async def get_recent_commits(
    repository_name: Annotated[
        str | None,
        Field(
            min_length=1,
            max_length=200,
            description=(
                "Optional repository name or exact owner/repository slug. Omit to "
                "search the most recently pushed visible repositories."
            ),
        ),
    ] = None,
    limit: Annotated[
        int, Field(ge=1, le=20, description="Maximum number of commits to return.")
    ] = 10,
    repository_limit: Annotated[
        int,
        Field(
            ge=1,
            le=20,
            description=(
                "Maximum number of recently pushed repositories to scan when no "
                "repository_name is specified."
            ),
        ),
    ] = 10,
) -> dict[str, Any]:
    """Return recent commit messages and metadata from one or several visible repos.

    USE THIS WHEN a user asks about recent commits, commit history, or recent code
    changes. Pass a bare repository name directly; this tool resolves it without
    a separate repository-list call.
    Without a repository name, scan up to repository_limit repositories ordered by
    most recently pushed and return the newest commits across that bounded set.
    DO NOT USE THIS WHEN the user asks for issue or pull-request discussion text
    (use search_repository_discussions) or a conceptual explanation from repository
    documentation (use semantic_search_github_context).
    """
    async with GitHubAPIWrapper.from_env() as github:
        if repository_name is not None:
            repository, error = await _resolve_repository_name(
                github, repository_name
            )
            if error:
                return error
            if repository is None:
                return _error(
                    "repository_not_found",
                    f"Repository '{repository_name}' could not be resolved.",
                    "Call list_user_repositories and copy the exact full_name.",
                )
            repositories = [{"full_name": repository}]
            omitted_repositories = 0
        else:
            repositories = await github.get_paginated(
                "/user/repos",
                params={"sort": "pushed", "direction": "desc"},
            )
            if _is_error(repositories):
                return repositories
            omitted_repositories = max(0, len(repositories) - repository_limit)
            repositories = repositories[:repository_limit]

        semaphore = asyncio.Semaphore(5)

        async def fetch_commits(
            repository: dict[str, Any],
        ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
            full_name = str(repository.get("full_name", ""))
            async with semaphore:
                payload, _ = await github.request(
                    "GET",
                    github.repository_path(full_name, "commits"),
                    params={"per_page": limit},
                )
            if _is_error(payload):
                return [], {"repository": full_name, **payload}
            if not isinstance(payload, list) or any(
                not isinstance(item, dict) for item in payload
            ):
                return [], {
                    "repository": full_name,
                    **_error(
                        "invalid_github_response",
                        "GitHub returned malformed commit data.",
                        "Retry the request; if it persists, check GitHub API status.",
                    ),
                }

            commits: list[dict[str, Any]] = []
            for item in payload:
                commit = item.get("commit")
                if not isinstance(commit, dict):
                    continue
                author = commit.get("author")
                committer = commit.get("committer")
                author = author if isinstance(author, dict) else {}
                committer = committer if isinstance(committer, dict) else {}
                commits.append(
                    {
                        "repository": full_name,
                        "sha": item.get("sha"),
                        "message": str(commit.get("message", ""))[:1000],
                        "author": author.get("name"),
                        "date": committer.get("date") or author.get("date"),
                        "html_url": item.get("html_url"),
                    }
                )
            return commits, None

        responses = await asyncio.gather(
            *(fetch_commits(repository) for repository in repositories)
        )

    commits = [commit for items, _ in responses for commit in items]
    commits.sort(key=lambda commit: str(commit.get("date") or ""), reverse=True)
    errors = [error for _, error in responses if error is not None]
    return {
        "scope": (
            "one_repository"
            if repository_name is not None
            else "most_recently_pushed_visible_repositories"
        ),
        "repositories_checked": len(repositories),
        "repositories_omitted": omitted_repositories,
        "commits": commits[:limit],
        "errors": errors,
    }


@mcp.tool()
async def search_repository_discussions(
    repository_name: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description="Repository name or exact owner/repository slug.",
        ),
    ],
    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=200,
            description=(
                "Keyword or short phrase to find in issue and pull-request titles, "
                "bodies, or comments."
            ),
        ),
    ],
    limit: Annotated[
        int, Field(ge=1, le=50, description="Maximum number of updated matches.")
    ] = 10,
) -> dict[str, Any]:
    """Find recent issue and pull-request discussions matching text in one repo.

    USE THIS WHEN a user asks to find keywords or recent activity in issue or
    pull-request discussions, including mentions of commits. Search is ordered by
    most recently updated and matches title, body, and comments. A bare repository
    name is resolved internally; do not list repositories first.
    DO NOT USE THIS WHEN the user asks for commit history (use get_recent_commits),
    exact issue-state or label filtering (use get_repository_issues), or a conceptual
    repository-document search (use semantic_search_github_context).
    """
    if not query.strip():
        return _error(
            "invalid_search_query",
            "Discussion search query cannot be blank.",
            "Provide a keyword or short phrase to search for.",
        )
    async with GitHubAPIWrapper.from_env() as github:
        repository, error = await _resolve_repository_name(github, repository_name)
        if error:
            return error
        search_phrase = json.dumps(query.strip(), ensure_ascii=True)
        payload, _ = await github.request(
            "GET",
            "/search/issues",
            params={
                "q": (
                    f"{search_phrase} repo:{repository} "
                    "in:title,body,comments"
                ),
                "sort": "updated",
                "order": "desc",
                "per_page": limit,
            },
        )
    if _is_error(payload):
        return payload
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return _error(
            "invalid_github_response",
            "GitHub returned malformed discussion search results.",
            "Retry the request; if it persists, check GitHub API status.",
        )
    matches = []
    for item in payload["items"]:
        if not isinstance(item, dict):
            continue
        body = str(item.get("body") or "")
        matches.append(
            {
                "number": item.get("number"),
                "title": item.get("title"),
                "state": item.get("state"),
                "is_pull_request": "pull_request" in item,
                "updated_at": item.get("updated_at"),
                "html_url": item.get("html_url"),
                "body_excerpt": body[:2000],
            }
        )
    return {
        "repository": repository,
        "query": query.strip(),
        "total_count": payload.get("total_count", len(matches)),
        "incomplete_results": payload.get("incomplete_results", False),
        "discussions": matches,
    }


@mcp.tool()
async def semantic_search_github_context(
    query: Annotated[
        str, Field(min_length=3, max_length=1000, description="Concept or phrase to search.")
    ],
    repo_filter: Annotated[
        str | None,
        Field(
            description=(
                "Optional exact owner/repository slug. Omit to search all visible repos."
            )
        ),
    ] = None,
    top_k: Annotated[
        int, Field(ge=1, le=20, description="Number of matching context chunks (1-20).")
    ] = 5,
) -> dict[str, Any]:
    """Search issue, pull-request, and README text by concepts and symptoms.

    USE THIS WHEN a question describes a bug, behavior, or concept in repository text.
    DO NOT USE THIS WHEN an exact keyword or phrase across repositories is requested;
    use search_github_content. Do not use this for issue state filters or commit
    history. This tool refreshes repository text and builds embeddings on demand, so
    do not call it repeatedly within one request.
    """
    if repo_filter:
        valid_slug = validate_repository_slug(repo_filter)
        if isinstance(valid_slug, dict):
            return valid_slug
        repo_filter = valid_slug

    try:
        from mcpserver.rag_indexer import GitHubRAGIndexer

        async with GitHubAPIWrapper.from_env() as github:
            repositories = await github.get_paginated("/user/repos")
            if _is_error(repositories):
                return repositories
            selected = [
                repository
                for repository in repositories
                if not repo_filter
                or str(repository.get("full_name", "")).casefold()
                == repo_filter.casefold()
            ]
            if repo_filter and not selected:
                return _error(
                    "repository_not_found",
                    f"Repository '{repo_filter}' is not visible to this token.",
                    "Call list_user_repositories and copy the exact full_name.",
                )
            documents: list[dict[str, Any]] = []
            index_errors: list[dict[str, str]] = []
            for repository in selected:
                full_name = str(repository["full_name"])
                readme, _ = await github.request(
                    "GET", github.repository_path(full_name, "readme")
                )
                if isinstance(readme, dict) and "content" in readme:
                    try:
                        content = base64.b64decode(readme["content"]).decode(
                            "utf-8", errors="replace"
                        )
                        documents.append(
                            {
                                "repo": full_name,
                                "kind": "readme",
                                "source": readme.get("html_url", full_name + "/README"),
                                "content": content,
                            }
                        )
                    except (ValueError, TypeError):
                        index_errors.append(
                            {"repository": full_name, "reason": "README decode failed"}
                        )
                elif _is_error(readme) and readme["error_code"] != "github_http_404":
                    index_errors.append(
                        {"repository": full_name, "reason": readme["reason"]}
                    )

                issues = await github.get_paginated(
                    github.repository_path(full_name, "issues"),
                    params={"state": "all"},
                )
                if _is_error(issues):
                    index_errors.append(
                        {"repository": full_name, "reason": issues["reason"]}
                    )
                else:
                    for issue in issues:
                        if "pull_request" in issue and issue.get("body"):
                            documents.append(
                                {
                                    "repo": full_name,
                                    "kind": "pull_request",
                                    "source": issue.get("html_url", ""),
                                    "content": (
                                        f"{issue.get('title', '')}\n{issue.get('body', '')}"
                                    ),
                                }
                            )
                        elif issue.get("body"):
                            documents.append(
                                {
                                    "repo": full_name,
                                    "kind": "issue",
                                    "source": issue.get("html_url", ""),
                                    "content": (
                                        f"{issue.get('title', '')}\n{issue.get('body', '')}"
                                    ),
                                }
                            )

        indexer = await asyncio.to_thread(GitHubRAGIndexer)
        indexed_chunks = await asyncio.to_thread(indexer.index_documents, documents)
        matches = await asyncio.to_thread(
            indexer.search, query, repo_filter=repo_filter, top_k=top_k
        )
        return {
            "query": query,
            "indexed_documents": len(documents),
            "indexed_chunks": indexed_chunks,
            "matches": matches,
            "index_errors": index_errors,
        }
    except (ApiException, ImportError, RuntimeError, ValueError, OSError) as exc:
        return _error(
            "semantic_search_unavailable",
            str(exc),
            "Check RAG dependencies and Qdrant configuration, then retry.",
        )


@mcp.tool()
async def list_github_files(
    repo_full_name: Annotated[
        str, Field(description="Exact visible GitHub repository slug: owner/repository.")
    ],
    path: Annotated[
        str | None,
        Field(
            max_length=1024,
            description="Optional repository-relative directory; omit to list the repository root.",
        ),
    ] = None,
    branch: Annotated[
        str | None,
        Field(
            min_length=1,
            max_length=255,
            description="Optional existing branch; defaults to the repository's default branch.",
        ),
    ] = None,
) -> dict[str, Any]:
    """List a bounded directory of file and folder names without reading contents.

    USE THIS WHEN a user asks to change repository files but has not named the target
    path, or asks to inspect the directory structure. Use get_github_file to read a
    selected text file. DO NOT USE THIS WHEN a cross-repository search is requested.
    Credential paths are omitted from the listing.
    """
    valid_slug = validate_repository_slug(repo_full_name)
    if isinstance(valid_slug, dict):
        return valid_slug
    directory = ""
    if path is not None:
        valid_path = _validate_repository_file_path(path)
        if isinstance(valid_path, dict):
            return valid_path
        directory = valid_path

    async with GitHubAPIWrapper.from_env() as github:
        branch_name, error = await _resolve_repository_branch(
            github, valid_slug, branch
        )
        if error:
            return error
        if branch_name is None:
            return _error(
                "invalid_branch",
                "The repository branch could not be resolved.",
                "Specify an existing branch name and retry.",
            )
        contents_path = github.repository_path(valid_slug, "contents")
        if directory:
            contents_path += "/" + quote(directory, safe="/")
        payload, _ = await github.request(
            "GET", contents_path, params={"ref": branch_name}
        )
    if _is_error(payload):
        return payload
    if not isinstance(payload, list):
        return _error(
            "not_a_directory",
            "GitHub did not return a directory listing for the requested path.",
            "Choose a directory from list_github_files or read a file with get_github_file.",
        )
    files = [
        {
            "name": item.get("name"),
            "path": item.get("path"),
            "type": item.get("type"),
            "size": item.get("size"),
            "html_url": item.get("html_url"),
        }
        for item in payload
        if isinstance(item, dict)
        and isinstance(item.get("path"), str)
        and not _is_sensitive_repository_path(item["path"])
    ]
    return {
        "repository": valid_slug,
        "branch": branch_name,
        "directory": directory or ".",
        "files": files[:200],
        "returned": min(len(files), 200),
        "truncated": len(files) > 200,
    }


@mcp.tool()
async def get_github_file(
    repo_full_name: Annotated[
        str, Field(description="Exact visible GitHub repository slug: owner/repository.")
    ],
    path: Annotated[
        str,
        Field(
            min_length=1,
            max_length=1024,
            description="Repository-relative path to one UTF-8 text file.",
        ),
    ],
    branch: Annotated[
        str | None,
        Field(
            min_length=1,
            max_length=255,
            description="Optional existing branch; defaults to the repository's default branch.",
        ),
    ] = None,
) -> dict[str, Any]:
    """Read one bounded UTF-8 text file from a visible GitHub repository.

    USE THIS WHEN a user asks to inspect a specific file or before preparing an edit.
    DO NOT USE THIS WHEN the user asks to search for a term across files; use
    search_github_content for discovery, then read the selected path.
    Credential paths, binary files, and files over the editing limit are not returned.
    """
    valid_slug = validate_repository_slug(repo_full_name)
    if isinstance(valid_slug, dict):
        return valid_slug
    valid_path = _validate_repository_file_path(path)
    if isinstance(valid_path, dict):
        return valid_path
    async with GitHubAPIWrapper.from_env() as github:
        branch_name, error = await _resolve_repository_branch(
            github, valid_slug, branch
        )
        if error:
            return error
        if branch_name is None:
            return _error(
                "invalid_branch",
                "The repository branch could not be resolved.",
                "Specify an existing branch name and retry.",
            )
        payload, _ = await github.request(
            "GET",
            _repository_contents_path(github, valid_slug, valid_path),
            params={"ref": branch_name},
        )
    if _is_error(payload):
        return payload
    return _decode_repository_file(payload, valid_slug, valid_path, branch_name)


@mcp.tool()
async def create_github_issue(
    repo_full_name: Annotated[
        str, Field(description="Exact GitHub repository slug in owner/repository form.")
    ],
    title: Annotated[str, Field(min_length=1, max_length=256)],
    body: Annotated[str, Field(max_length=65536)],
    labels: Annotated[list[str] | None, Field(description="Optional issue labels.")] = None,
    dry_run: Annotated[
        bool,
        Field(
            description=(
                "Keep true to preview. Set false only after the user explicitly approves "
                "the exact preview and provide its approval_id."
            )
        ),
    ] = True,
    approval_id: Annotated[
        str | None,
        Field(description="One-time approval_id returned by the preview."),
    ] = None,
) -> dict[str, Any]:
    """Create one GitHub issue only after explicit user approval of its preview.

    USE THIS WHEN the user explicitly asks to create an issue in a known repository.
    DO NOT USE THIS WHEN the user only asks for a draft, summary, search, or issue lookup.
    A preview is non-mutating; commit requires explicit user approval and its one-time
    approval_id. Never infer approval from the original creation request alone.
    """
    valid_slug = validate_repository_slug(repo_full_name)
    if isinstance(valid_slug, dict):
        return valid_slug
    if not title.strip():
        return _error("invalid_title", "Issue title cannot be blank.", "Provide a title.")
    issue_labels = labels or []
    if any(not label.strip() for label in issue_labels):
        return _error(
            "invalid_labels", "Labels cannot be blank.", "Provide nonblank labels."
        )
    bound_arguments = {
        "repo_full_name": valid_slug,
        "title": title,
        "body": body,
        "labels": issue_labels,
    }
    if dry_run:
        async with GitHubAPIWrapper.from_env() as github:
            repository, _ = await github.request(
                "GET", github.repository_path(valid_slug)
            )
        if _is_error(repository):
            return repository
        token = await _create_approval("create_github_issue", bound_arguments)
        return {
            "preview": True,
            "repository": valid_slug,
            "title": title,
            "body": body,
            "labels": issue_labels,
            "approval_id": token,
            "expires_in_seconds": APPROVAL_TTL_SECONDS,
            "requires_explicit_user_approval": True,
        }
    if not await _consume_approval(
        approval_id, "create_github_issue", bound_arguments
    ):
        return _error(
            "approval_required",
            "No valid, matching, unexpired issue-creation approval was provided.",
            "Show the user a fresh dry-run preview and continue only after explicit approval.",
        )
    payload: dict[str, Any] = {"title": title, "body": body}
    if issue_labels:
        payload["labels"] = issue_labels
    async with GitHubAPIWrapper.from_env() as github:
        result, _ = await github.request(
            "POST",
            github.repository_path(valid_slug, "issues"),
            json_body=payload,
        )
    return result if _is_error(result) else {"created": True, "issue": result}


@mcp.tool()
async def add_issue_labels(
    repo_full_name: Annotated[
        str, Field(description="Exact GitHub repository slug in owner/repository form.")
    ],
    issue_number: Annotated[int, Field(gt=0, description="Positive GitHub issue number.")],
    labels: Annotated[
        list[str], Field(min_length=1, description="Labels to append to the issue.")
    ],
    dry_run: Annotated[
        bool,
        Field(
            description=(
                "Keep true to preview. Set false only after the user explicitly approves "
                "the exact preview and provide its approval_id."
            )
        ),
    ] = True,
    approval_id: Annotated[
        str | None,
        Field(description="One-time approval_id returned by the preview."),
    ] = None,
) -> dict[str, Any]:
    """Append labels to one issue only after explicit user approval of its preview.

    USE THIS WHEN the user explicitly asks to add labels to one known issue.
    DO NOT USE THIS WHEN the user asks to list, search, create, or remove labels/issues.
    A preview is non-mutating; commit requires explicit user approval and its one-time
    approval_id. Never infer approval from the original request alone.
    """
    valid_slug = validate_repository_slug(repo_full_name)
    if isinstance(valid_slug, dict):
        return valid_slug
    if any(not label.strip() for label in labels):
        return _error("invalid_labels", "Labels cannot be blank.", "Provide nonblank labels.")
    bound_arguments = {
        "repo_full_name": valid_slug,
        "issue_number": issue_number,
        "labels": labels,
    }
    issue_path = GitHubAPIWrapper.repository_path(
        valid_slug, f"issues/{issue_number}"
    )
    if dry_run:
        async with GitHubAPIWrapper.from_env() as github:
            issue, _ = await github.request("GET", issue_path)
        if _is_error(issue):
            return issue
        if "pull_request" in issue:
            return _error(
                "not_an_issue",
                f"#{issue_number} is a pull request, not an issue.",
                "Choose a regular issue number from get_repository_issues.",
            )
        token = await _create_approval("add_issue_labels", bound_arguments)
        return {
            "preview": True,
            "repository": valid_slug,
            "issue_number": issue_number,
            "current_labels": [
                item.get("name") for item in issue.get("labels", [])
                if isinstance(item, dict)
            ],
            "labels_to_add": labels,
            "approval_id": token,
            "expires_in_seconds": APPROVAL_TTL_SECONDS,
            "requires_explicit_user_approval": True,
        }
    if not await _consume_approval(approval_id, "add_issue_labels", bound_arguments):
        return _error(
            "approval_required",
            "No valid, matching, unexpired label-change approval was provided.",
            "Show the user a fresh dry-run preview and continue only after explicit approval.",
        )
    async with GitHubAPIWrapper.from_env() as github:
        result, _ = await github.request(
            "POST", issue_path + "/labels", json_body={"labels": labels}
        )
    return result if _is_error(result) else {"updated": True, "labels": result}


@mcp.tool()
async def write_github_file(
    repo_full_name: Annotated[
        str, Field(description="Exact visible GitHub repository slug: owner/repository.")
    ],
    path: Annotated[
        str,
        Field(
            min_length=1,
            max_length=1024,
            description="Repository-relative path of the text file to create or replace.",
        ),
    ],
    content: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_GITHUB_FILE_CHARS,
            description="Complete UTF-8 text that should be in the file after the change.",
        ),
    ],
    commit_message: Annotated[
        str, Field(min_length=1, max_length=200, description="Git commit message.")
    ],
    branch: Annotated[
        str | None,
        Field(
            min_length=1,
            max_length=255,
            description="Optional existing branch; defaults to the repository's default branch.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        Field(
            description=(
                "Keep true to preview the complete diff. Set false only after the user "
                "explicitly approves that exact preview and provide its approval_id."
            )
        ),
    ] = True,
    approval_id: Annotated[
        str | None,
        Field(description="One-time approval_id returned by the exact file preview."),
    ] = None,
) -> dict[str, Any]:
    """Create or replace one UTF-8 text file after explicit preview approval.

    USE THIS WHEN the user explicitly asks to add or edit a file in a known repository.
    For edits, read the current file first with get_github_file and submit its complete
    updated contents. DO NOT USE THIS WHEN the user asks only for a patch suggestion,
    explanation, or local-workspace edit. One call changes one file.
    A preview is non-mutating; commit requires explicit approval and its one-use token.
    """
    valid_slug = validate_repository_slug(repo_full_name)
    if isinstance(valid_slug, dict):
        return valid_slug
    valid_path = _validate_repository_file_path(path)
    if isinstance(valid_path, dict):
        return valid_path
    if not content.strip():
        return _error(
            "empty_file_content",
            "File content cannot be blank.",
            "Provide the complete nonblank UTF-8 file contents.",
        )
    try:
        encoded_file_content = content.encode("utf-8")
    except UnicodeEncodeError:
        return _error(
            "invalid_file_encoding",
            "File content must be valid UTF-8 text.",
            "Replace invalid Unicode surrogates and retry.",
        )
    if len(encoded_file_content) > MAX_GITHUB_FILE_BYTES:
        return _error(
            "file_too_large",
            f"File exceeds the {MAX_GITHUB_FILE_CHARS:,}-character editing limit.",
            "Use a smaller file or make the change through a dedicated patch workflow.",
        )
    if _REPOSITORY_SECRET_PATTERN.search(content):
        return _error(
            "sensitive_file_content",
            "The proposed content appears to contain a credential or private key.",
            "Keep secrets out of the repository; use an environment variable or an approved secret manager.",
        )
    if not commit_message.strip():
        return _error(
            "invalid_commit_message",
            "Commit message cannot be blank.",
            "Provide a concise commit message describing the file change.",
        )

    async with GitHubAPIWrapper.from_env() as github:
        branch_name, error = await _resolve_repository_branch(
            github, valid_slug, branch
        )
        if error:
            return error
        if branch_name is None:
            return _error(
                "invalid_branch",
                "The repository branch could not be resolved.",
                "Specify an existing branch name and retry.",
            )
        file_path = _repository_contents_path(github, valid_slug, valid_path)
        current_payload, _ = await github.request(
            "GET", file_path, params={"ref": branch_name}
        )
        current_file: dict[str, Any] | None = None
        if _is_error(current_payload):
            if current_payload["error_code"] != "github_http_404":
                return current_payload
        else:
            current_file = _decode_repository_file(
                current_payload, valid_slug, valid_path, branch_name
            )
            if _is_error(current_file):
                return current_file
            if not isinstance(current_file.get("sha"), str):
                return _error(
                    "invalid_github_response",
                    "GitHub did not return the file's current SHA.",
                    "Retry the request; if it persists, check GitHub API status.",
                )

        old_content = current_file["content"] if current_file else ""
        if current_file and old_content == content:
            return _error(
                "no_file_changes",
                "The proposed content is identical to the current file.",
                "Make a meaningful change or ask for an explanation instead.",
            )
        bound_arguments = {
            "repo_full_name": valid_slug,
            "path": valid_path,
            "content": content,
            "commit_message": commit_message,
            "branch": branch_name,
            "expected_sha": current_file.get("sha") if current_file else None,
        }
        if dry_run:
            diff = "\n".join(
                difflib.unified_diff(
                    old_content.splitlines(),
                    content.splitlines(),
                    fromfile=f"a/{valid_path}" if current_file else "/dev/null",
                    tofile=f"b/{valid_path}",
                    n=max(
                        len(old_content.splitlines()),
                        len(content.splitlines()),
                    ),
                    lineterm="",
                )
            )
            token = await _create_approval("write_github_file", bound_arguments)
            return {
                "preview": True,
                "operation": "update" if current_file else "create",
                "repository": valid_slug,
                "path": valid_path,
                "branch": branch_name,
                "commit_message": commit_message,
                "diff": diff,
                "content": content,
                "approval_id": token,
                "expires_in_seconds": APPROVAL_TTL_SECONDS,
                "requires_explicit_user_approval": True,
            }

        if not await _consume_approval(
            approval_id, "write_github_file", bound_arguments
        ):
            return _error(
                "approval_required",
                "No valid, matching, unexpired file-change approval was provided.",
                "Show the user a fresh complete diff and continue only after explicit approval.",
            )
        request_body: dict[str, Any] = {
            "message": commit_message,
            "content": base64.b64encode(encoded_file_content).decode("ascii"),
            "branch": branch_name,
        }
        if current_file:
            request_body["sha"] = current_file["sha"]
        result, _ = await github.request(
            "PUT", file_path, json_body=request_body
        )
    if _is_error(result):
        return result
    if not isinstance(result, dict):
        return _error(
            "invalid_github_response",
            "GitHub returned malformed file-commit details.",
            "Check the repository and branch, then retry.",
        )
    commit = result.get("commit")
    file = result.get("content")
    commit = commit if isinstance(commit, dict) else {}
    file = file if isinstance(file, dict) else {}
    return {
        "created": current_file is None,
        "updated": current_file is not None,
        "repository": valid_slug,
        "path": valid_path,
        "branch": branch_name,
        "html_url": file.get("html_url"),
        "commit_url": commit.get("html_url"),
    }


def main() -> None:
    """Validate GitHub credentials before serving MCP requests over stdio."""
    load_environment()
    token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "GITHUB_PERSONAL_ACCESS_TOKEN is missing. Add it to the project .env file."
        )

    async def validate() -> None:
        async with GitHubAPIWrapper(token) as github:
            result = await github.validate_credentials()
        if result.get("ok") is not True:
            raise RuntimeError(
                f"GitHub credential validation failed: {result.get('reason')}. "
                f"{result.get('remediation_hint', '')}"
            )

    asyncio.run(validate())
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
