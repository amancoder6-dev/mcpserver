"""GitHub MCP tools separated into read-only and confirmation-gated tiers."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import secrets
import sqlite3
import time
from contextlib import closing
from typing import Annotated, Any, Literal
from pathlib import Path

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
        "semantic_search_github_context",
    }
)
MUTATING_TOOLS = frozenset({"create_github_issue", "add_issue_labels"})
APPROVAL_TTL_SECONDS = 300
Visibility = Literal["all", "public", "private"]
IssueState = Literal["open", "closed", "all"]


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


def _approval_fingerprint(action: str, arguments: dict[str, Any]) -> str:
    return json.dumps(
        {"action": action, "arguments": arguments},
        sort_keys=True,
        separators=(",", ":"),
    )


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
    include_open_issue_counts: Annotated[
        bool,
        Field(
            description=(
                "Count open issues excluding pull requests for each repository. "
                "Set false only when repository inventory without counts is needed."
            )
        ),
    ] = True,
) -> dict[str, Any]:
    """List repositories visible to the authenticated user and optional exact issue counts.

    USE THIS WHEN a request needs repository inventory or counts aggregated across
    multiple repositories. Open issue counts exclude pull requests.
    DO NOT USE THIS WHEN a request asks for issue details from one known repository
    (use get_repository_issues) or for conceptual text search (use
    semantic_search_github_context).
    """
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

        results: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        total_open_issues = 0
        for repository in repositories:
            full_name = str(repository.get("full_name", ""))
            issue_count: int | None = None
            if include_open_issue_counts:
                count = await _get_open_issue_count(github, full_name)
                if _is_error(count):
                    errors.append({"repository": full_name, **count})
                else:
                    issue_count = count
                    total_open_issues += count
            results.append(
                {
                    "full_name": full_name,
                    "visibility": "private"
                    if repository.get("private")
                    else "public",
                    "default_branch": repository.get("default_branch"),
                    "open_issues_count": issue_count,
                    "html_url": repository.get("html_url"),
                }
            )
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
    """Search issue, pull-request, and README text by meaning, not exact labels.

    USE THIS WHEN a question describes a bug, behavior, or concept in repository text.
    DO NOT USE THIS WHEN an exact issue count, state filter, or known issue list is
    requested; use list_user_repositories or get_repository_issues instead.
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
