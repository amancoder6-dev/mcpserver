"""Local web interface and HTTP API for the GitHub assistant."""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mcpserver.agent_graph import GitHubAgent
from mcpserver.github_client import GitHubAPIWrapper

logger = logging.getLogger(__name__)
STATIC_DIRECTORY = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    thread_id: str | None = None
    request_id: str | None = Field(default=None, min_length=1, max_length=128)


class ApprovalRequest(BaseModel):
    approved: bool


class GitHubAccountRequest(BaseModel):
    token: str = Field(min_length=1, max_length=512)


class ModelConfigurationRequest(BaseModel):
    provider: Literal["groq", "openai_compatible"]
    model: str = Field(min_length=1, max_length=200)
    api_key: str | None = Field(default=None, max_length=512)
    base_url: str | None = Field(default=None, max_length=2000)
    input_cost_per_million: float = Field(default=0, ge=0, le=100_000)
    output_cost_per_million: float = Field(default=0, ge=0, le=100_000)


async def _github_login(token: str) -> dict[str, Any]:
    async with GitHubAPIWrapper(token) as github:
        return await github.validate_credentials()


def _build_agent(github_token: str, config: dict[str, Any]) -> GitHubAgent:
    return GitHubAgent(
        github_token=github_token,
        model_provider=config["provider"],
        model_name=config["model"],
        model_api_key=config["api_key"],
        model_base_url=config["base_url"] or None,
        input_cost_per_million=config["input_cost_per_million"],
        output_cost_per_million=config["output_cost_per_million"],
    )


def _is_valid_model_base_url(base_url: str) -> bool:
    try:
        parsed_url = urlsplit(base_url)
        hostname = parsed_url.hostname
    except ValueError:
        return False
    return bool(
        parsed_url.scheme in {"https", "http"}
        and hostname
        and not parsed_url.username
        and not parsed_url.password
        and not parsed_url.query
        and not parsed_url.fragment
        and not (
            parsed_url.scheme == "http"
            and hostname not in {"localhost", "127.0.0.1", "::1"}
        )
    )


def _safe_preview(previews: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep internal approval credentials out of API responses."""
    safe_previews = []
    for item in previews:
        preview = item.get("preview")
        if isinstance(preview, dict):
            preview = {
                key: value
                for key, value in preview.items()
                if key != "approval_id"
            }
        safe_previews.append({"tool": item.get("tool"), "preview": preview})
    return safe_previews


def _response_payload(result: dict[str, Any]) -> dict[str, Any]:
    trace = result["trace"]
    return {
        "trace_id": result["trace_id"],
        "thread_id": result["thread_id"],
        "answer": result["answer"],
        "pending_approval": result["pending_approval"],
        "previews": _safe_preview(result["previews"]),
        "activity": [
            {
                "name": item["name"],
                "latency_ms": item["latency_ms"],
                "failed": item["failed"],
            }
            for item in trace["tool_calls"]
        ],
        "metrics": {
            "llm_calls": len(trace["llm_calls"]),
            "tool_calls": len(trace["tool_calls"]),
            "estimated_cost_usd": trace["total_cost_usd"],
            "latency_ms": trace["total_latency_ms"],
        },
    }


def create_app(agent: GitHubAgent | None = None) -> FastAPI:
    """Create the local UI app; an injected agent is useful for API tests."""
    owns_agent = agent is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.agent is None:
            app.state.agent = _build_agent(
                app.state.github_token, app.state.model_config
            )
        try:
            yield
        finally:
            if owns_agent and app.state.agent is not None:
                await app.state.agent.aclose()

    app = FastAPI(
        title="GitHub Assistant",
        description="A guarded MCP and LangGraph interface for GitHub workflows.",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.agent = agent
    app.state.github_token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "").strip()
    app.state.model_config = {
        "provider": os.getenv("LLM_PROVIDER", "groq"),
        "model": os.getenv(
            "LLM_MODEL", os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        ),
        "api_key": os.getenv(
            "GROQ_API_KEY"
            if os.getenv("LLM_PROVIDER", "groq") == "groq"
            else "OPENAI_API_KEY",
            "",
        ),
        "base_url": os.getenv("LLM_BASE_URL", ""),
        "input_cost_per_million": float(
            os.getenv("GROQ_INPUT_USD_PER_MILLION", "0.15")
            if os.getenv("LLM_PROVIDER", "groq") == "groq"
            else os.getenv("LLM_INPUT_USD_PER_MILLION", "0")
        ),
        "output_cost_per_million": float(
            os.getenv("GROQ_OUTPUT_USD_PER_MILLION", "0.60")
            if os.getenv("LLM_PROVIDER", "groq") == "groq"
            else os.getenv("LLM_OUTPUT_USD_PER_MILLION", "0")
        ),
    }
    app.state.sessions = set()
    app.state.pending_approvals = set()
    app.state.active_requests = {}
    app.state.evaluations = {}
    app.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIRECTORY / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        current_agent = app.state.agent
        return {
            "status": "ok",
            "model": current_agent.model_name if current_agent else "starting",
        }

    @app.get("/api/model")
    async def get_model_configuration() -> dict[str, Any]:
        config = app.state.model_config
        key_available = bool(config.get("api_key")) or bool(
            os.getenv("GROQ_API_KEY")
            if config["provider"] == "groq"
            else os.getenv("OPENAI_API_KEY")
        )
        return {
            "provider": config["provider"],
            "model": config["model"],
            "base_url": config["base_url"],
            "has_api_key": key_available,
            "input_cost_per_million": config["input_cost_per_million"],
            "output_cost_per_million": config["output_cost_per_million"],
        }

    @app.post("/api/model")
    async def set_model_configuration(
        request: ModelConfigurationRequest,
    ) -> dict[str, Any]:
        if app.state.active_requests or app.state.pending_approvals:
            raise HTTPException(
                status_code=409,
                detail="Stop the current response and resolve pending approvals before changing models.",
            )
        if any(
            item.get("status") == "running"
            for item in app.state.evaluations.values()
        ):
            raise HTTPException(
                status_code=409,
                detail="Wait for the evaluation to finish before changing models.",
            )
        api_key = (request.api_key or "").strip()
        model_name = request.model.strip()
        if not model_name:
            raise HTTPException(status_code=422, detail="Enter a model name.")
        if not api_key and app.state.model_config["provider"] == request.provider:
            api_key = app.state.model_config["api_key"]
        base_url = (request.base_url or "").strip()
        if request.provider == "groq":
            api_key = api_key or os.getenv("GROQ_API_KEY", "")
            if not api_key:
                raise HTTPException(
                    status_code=422,
                    detail="Enter a Groq API key or configure GROQ_API_KEY in .env.",
                )
            base_url = ""
        else:
            api_key = api_key or os.getenv("OPENAI_API_KEY", "")
            if not api_key:
                raise HTTPException(
                    status_code=422,
                    detail="Enter an API key for your OpenAI-compatible provider.",
                )
            if not _is_valid_model_base_url(base_url):
                raise HTTPException(
                    status_code=422,
                    detail="Use an HTTPS API base URL, or HTTP only for localhost (for example, http://localhost:11434/v1).",
                )
        if not owns_agent:
            raise HTTPException(
                status_code=503,
                detail="Model configuration is unavailable for an injected test agent.",
            )

        config = {
            "provider": request.provider,
            "model": model_name,
            "api_key": api_key,
            "base_url": base_url,
            "input_cost_per_million": request.input_cost_per_million,
            "output_cost_per_million": request.output_cost_per_million,
        }
        try:
            new_agent = _build_agent(app.state.github_token, config)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        old_agent = app.state.agent
        if old_agent is not None:
            await old_agent.aclose()
        app.state.agent = new_agent
        app.state.model_config = config
        app.state.sessions.clear()
        app.state.pending_approvals.clear()
        return {
            "provider": config["provider"],
            "model": config["model"],
            "base_url": config["base_url"],
            "has_api_key": True,
            "input_cost_per_million": config["input_cost_per_million"],
            "output_cost_per_million": config["output_cost_per_million"],
        }

    @app.get("/api/github/account")
    async def github_account() -> dict[str, Any]:
        token = app.state.github_token
        if not token:
            return {"connected": False, "login": None}
        try:
            result = await _github_login(token)
        except Exception as exc:
            logger.exception("GitHub account verification failed")
            raise HTTPException(
                status_code=502,
                detail=f"Could not verify the GitHub account ({type(exc).__name__}).",
            ) from exc
        if result.get("ok"):
            return {"connected": True, "login": result["login"]}
        return {
            "connected": False,
            "login": None,
            "error": result.get("reason", "GitHub rejected the configured token."),
        }

    @app.post("/api/github/account")
    async def connect_github_account(
        request: GitHubAccountRequest,
    ) -> dict[str, Any]:
        token = request.token.strip()
        if not token:
            raise HTTPException(status_code=422, detail="Enter a GitHub token.")
        if app.state.active_requests or app.state.pending_approvals or any(
            item.get("status") == "running"
            for item in app.state.evaluations.values()
        ):
            raise HTTPException(
                status_code=409,
                detail="Stop chat and wait for evaluations and approvals before changing accounts.",
            )
        try:
            result = await _github_login(token)
        except Exception as exc:
            logger.exception("GitHub account verification failed")
            raise HTTPException(
                status_code=502,
                detail=f"Could not verify the GitHub account ({type(exc).__name__}).",
            ) from exc
        if not result.get("ok"):
            status_code = (
                401
                if result.get("error_code") == "github_http_401"
                else 502
                if result.get("error_code") == "github_request_failed"
                else 403
            )
            raise HTTPException(
                status_code=status_code,
                detail=result.get("reason", "GitHub rejected this token."),
            )
        if not owns_agent:
            raise HTTPException(
                status_code=503,
                detail="Account linking is unavailable for an injected test agent.",
            )

        old_agent = app.state.agent
        new_agent = _build_agent(token, app.state.model_config)
        try:
            if old_agent is not None:
                await old_agent.aclose()
        except Exception:
            await new_agent.aclose()
            logger.exception("Could not replace the GitHub assistant session")
            raise HTTPException(
                status_code=500,
                detail="Could not switch GitHub accounts. Check the server console.",
            )
        app.state.agent = new_agent
        app.state.github_token = token
        app.state.sessions.clear()
        app.state.pending_approvals.clear()
        return {"connected": True, "login": result["login"]}

    @app.post("/api/evaluations")
    async def start_evaluation() -> dict[str, Any]:
        if not app.state.github_token:
            raise HTTPException(
                status_code=409,
                detail="Connect a GitHub account before running the evaluation.",
            )
        if not app.state.model_config.get("api_key"):
            raise HTTPException(
                status_code=409,
                detail="Configure a model API key before running the evaluation.",
            )
        if app.state.active_requests or app.state.pending_approvals:
            raise HTTPException(
                status_code=409,
                detail="Stop chat and resolve any pending approval before running the evaluation.",
            )
        if not owns_agent:
            raise HTTPException(
                status_code=503,
                detail="Evaluation is unavailable for an injected test agent.",
            )
        if any(
            item.get("status") == "running"
            for item in app.state.evaluations.values()
        ):
            raise HTTPException(
                status_code=409, detail="An evaluation is already running."
            )

        evaluation_id = str(uuid.uuid4())
        evaluation = {
            "id": evaluation_id,
            "status": "running",
            "completed": 0,
            "total": 50,
            "summary": None,
            "report": None,
            "error": None,
        }
        app.state.evaluations[evaluation_id] = evaluation

        async def run_evaluation() -> None:
            from mcpserver.eval_benchmark import (
                BenchmarkRunner,
                render_report,
                summarize_report,
            )

            runner = BenchmarkRunner(agent=app.state.agent)

            async def update_progress(completed: int, total: int) -> None:
                evaluation["completed"] = completed
                evaluation["total"] = total

            try:
                results = await runner.run(progress_callback=update_progress)
                evaluation["summary"] = summarize_report(results)
                evaluation["report"] = render_report(results)
                evaluation["status"] = "completed"
            except asyncio.CancelledError:
                evaluation["status"] = "cancelled"
                raise
            except Exception as exc:
                logger.exception("GitHub evaluation failed")
                evaluation["status"] = "failed"
                evaluation["error"] = (
                    f"Evaluation failed ({type(exc).__name__}). Check the server console."
                )
            finally:
                await runner.aclose()

        evaluation["task"] = asyncio.create_task(run_evaluation())
        return {
            "evaluation_id": evaluation_id,
            "status": evaluation["status"],
            "total": evaluation["total"],
        }

    @app.get("/api/evaluations/{evaluation_id}")
    async def get_evaluation(evaluation_id: str) -> dict[str, Any]:
        evaluation = app.state.evaluations.get(evaluation_id)
        if evaluation is None:
            raise HTTPException(status_code=404, detail="Evaluation not found.")
        return {
            "evaluation_id": evaluation["id"],
            "status": evaluation["status"],
            "completed": evaluation["completed"],
            "total": evaluation["total"],
            "summary": evaluation["summary"],
            "error": evaluation["error"],
        }

    @app.get("/api/evaluations/{evaluation_id}/report")
    async def download_evaluation_report(evaluation_id: str) -> PlainTextResponse:
        evaluation = app.state.evaluations.get(evaluation_id)
        if evaluation is None:
            raise HTTPException(status_code=404, detail="Evaluation not found.")
        if evaluation["status"] != "completed" or not evaluation["report"]:
            raise HTTPException(status_code=409, detail="The evaluation is not complete.")
        return PlainTextResponse(
            evaluation["report"],
            media_type="text/markdown",
            headers={
                "Content-Disposition": 'attachment; filename="github-evaluation.md"'
            },
        )

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> dict[str, Any]:
        message = request.message.strip()
        if not message:
            raise HTTPException(status_code=422, detail="Enter a message.")
        request_id = request.request_id or str(uuid.uuid4())
        if request_id in app.state.active_requests:
            raise HTTPException(status_code=409, detail="This request is already running.")

        current_agent: GitHubAgent = app.state.agent
        if request.thread_id:
            if request.thread_id not in app.state.sessions:
                raise HTTPException(
                    status_code=404, detail="This conversation is no longer available."
                )
            if request.thread_id in app.state.pending_approvals:
                raise HTTPException(
                    status_code=409,
                    detail="Approve or reject the pending change before continuing.",
                )

        async def run_request() -> dict[str, Any]:
            if request.thread_id:
                return await current_agent.continue_request(
                    request.thread_id, message
                )
            return await current_agent.process_request(message)

        task = asyncio.create_task(run_request())
        app.state.active_requests[request_id] = task
        try:
            result = await task
        except HTTPException:
            raise
        except asyncio.CancelledError as exc:
            raise HTTPException(
                status_code=409, detail="Response stopped by the user."
            ) from exc
        except Exception as exc:
            logger.exception("GitHub assistant request failed")
            raise HTTPException(
                status_code=502,
                detail=(
                    f"The assistant request failed ({type(exc).__name__}). "
                    "Check the server console and try again."
                ),
            ) from exc
        finally:
            if app.state.active_requests.get(request_id) is task:
                app.state.active_requests.pop(request_id, None)

        thread_id = result["thread_id"]
        app.state.sessions.add(thread_id)
        if result["pending_approval"]:
            app.state.pending_approvals.add(thread_id)
        response = _response_payload(result)
        response["request_id"] = request_id
        return response

    @app.post("/api/chat/{request_id}/cancel")
    async def cancel_chat(request_id: str) -> dict[str, bool]:
        task = app.state.active_requests.get(request_id)
        if task is None or task.done():
            raise HTTPException(status_code=409, detail="This response is no longer running.")
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        app.state.active_requests.pop(request_id, None)
        return {"stopped": True}

    @app.get("/api/threads/{thread_id}/status")
    async def thread_status(thread_id: str) -> dict[str, Any]:
        if thread_id not in app.state.sessions:
            raise HTTPException(
                status_code=404, detail="This conversation is no longer available."
            )
        return {
            "thread_id": thread_id,
            "pending_approval": thread_id in app.state.pending_approvals,
        }

    @app.post("/api/threads/{thread_id}/approval")
    async def approval(
        thread_id: str, request: ApprovalRequest
    ) -> dict[str, Any]:
        if thread_id not in app.state.sessions:
            raise HTTPException(
                status_code=404, detail="This conversation is no longer available."
            )
        if thread_id not in app.state.pending_approvals:
            raise HTTPException(
                status_code=409, detail="There is no pending change to review."
            )

        try:
            result = await app.state.agent.resume_request(
                thread_id, approved=request.approved
            )
        except ValueError as exc:
            app.state.pending_approvals.discard(thread_id)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("GitHub approval request failed")
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Could not finish the approval request ({type(exc).__name__}). "
                    "Check the server console."
                ),
            ) from exc

        if not result["pending_approval"]:
            app.state.pending_approvals.discard(thread_id)
        return _response_payload(result)

    return app


app = create_app()


def main() -> None:
    """Serve the web UI on localhost by default."""
    host = os.getenv("WEB_HOST", "127.0.0.1")
    port = int(os.getenv("WEB_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
