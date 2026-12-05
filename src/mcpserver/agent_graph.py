"""LangGraph GitHub agent with an explicit human approval interrupt for writes."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import traceback
import uuid
from typing import Annotated, Any, TypedDict

import httpx
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StdioConnection
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

from mcpserver.config import load_environment
from mcpserver.guardrails import SYSTEM_POLICY, screen_user_input
from mcpserver.observability import RequestTrace

load_environment()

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
MAX_AGENT_GRAPH_STEPS = 16
AGENT_REQUEST_TIMEOUT_SECONDS = 120
TOOL_EXECUTION_TIMEOUT_SECONDS = 45
MODEL_REQUEST_TIMEOUT_SECONDS = 60
MCP_ENVIRONMENT_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "QDRANT_LOCAL_PATH",
    "EMBEDDING_MODEL",
    "APPROVAL_DB_PATH",
    "OBSERVABILITY_LOG_PATH",
    "HF_HOME",
    "HF_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "TORCH_HOME",
)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    pending_writes: list[dict[str, Any]]
    approved: bool
    finish_after_search_repeat: bool


class AgentResult(TypedDict):
    trace_id: str
    thread_id: str
    answer: str
    pending_approval: bool
    previews: list[dict[str, Any]]
    trace: dict[str, Any]


class GitHubAgent:
    """Run one user request through the MCP-backed, write-gated LangGraph."""

    def __init__(
        self,
        github_token: str | None = None,
        *,
        model_provider: str | None = None,
        model_name: str | None = None,
        model_api_key: str | None = None,
        model_base_url: str | None = None,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
    ) -> None:
        self.model_provider = model_provider or os.getenv("LLM_PROVIDER", "groq")
        self.model_name = model_name or os.getenv(
            "LLM_MODEL", os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        )
        self.model_base_url = model_base_url
        self.input_cost_per_million = (
            input_cost_per_million
            if input_cost_per_million is not None
            else float(os.getenv("GROQ_INPUT_USD_PER_MILLION", "0.15"))
            if self.model_provider == "groq"
            else 0.0
        )
        self.output_cost_per_million = (
            output_cost_per_million
            if output_cost_per_million is not None
            else float(os.getenv("GROQ_OUTPUT_USD_PER_MILLION", "0.60"))
            if self.model_provider == "groq"
            else 0.0
        )
        if self.model_provider not in {"groq", "openai_compatible"}:
            raise ValueError(f"Unsupported LLM provider: {self.model_provider}")
        self._http_async_client = httpx.AsyncClient(
            timeout=httpx.Timeout(MODEL_REQUEST_TIMEOUT_SECONDS, connect=10.0)
        )
        if self.model_provider == "groq":
            api_key = model_api_key or os.getenv("GROQ_API_KEY") or "not-configured"
            self.llm = ChatGroq(
                model=self.model_name,
                temperature=0,
                groq_api_key=api_key,
                http_async_client=self._http_async_client,
            )
        elif self.model_provider == "openai_compatible":
            api_key = model_api_key or os.getenv("OPENAI_API_KEY") or "not-configured"
            base_url = (
                model_base_url
                or os.getenv("LLM_BASE_URL")
                or "https://api.openai.com/v1"
            )
            self.llm = ChatOpenAI(
                model=self.model_name,
                temperature=0,
                api_key=api_key,
                base_url=base_url,
                http_async_client=self._http_async_client,
            )
        github_connection: StdioConnection = {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "mcpserver.mcp_github_server"],
        }
        if github_token is not None:
            child_environment = {
                key: value
                for key, value in os.environ.items()
                if key in MCP_ENVIRONMENT_KEYS
            }
            child_environment["GITHUB_PERSONAL_ACCESS_TOKEN"] = github_token
            github_connection["env"] = child_environment
        self.mcp_client = MultiServerMCPClient({"github": github_connection})
        self._tools: dict[str, Any] = {}
        self._graph: Any = None
        self._traces: dict[str, RequestTrace] = {}

    async def aclose(self) -> None:
        """Close the HTTP resources used by the asynchronous Groq client."""
        await self._http_async_client.aclose()

    async def initialize(self) -> None:
        if self._graph is not None:
            return
        tools = await self.mcp_client.get_tools()
        self._tools = {tool.name: tool for tool in tools}
        bound_llm = self.llm.bind_tools(tools)
        builder = StateGraph(AgentState)

        async def call_model(
            state: AgentState, config: RunnableConfig
        ) -> dict[str, list[AnyMessage]]:
            trace = self._trace_for(config)
            input_messages = [SystemMessage(content=SYSTEM_POLICY), *state["messages"]]
            started = time.perf_counter()
            response = await bound_llm.ainvoke(input_messages)
            latency = (time.perf_counter() - started) * 1000
            usage = getattr(response, "usage_metadata", None) or {}
            input_tokens = int(usage.get("input_tokens", 0))
            output_tokens = int(usage.get("output_tokens", 0))
            cost = (
                input_tokens
                * self.input_cost_per_million
                + output_tokens
                * self.output_cost_per_million
            ) / 1_000_000
            trace.record_llm(
                model=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency,
                input_data=[
                    {"role": message.type, "content": message.content}
                    for message in input_messages
                ],
                output_data={
                    "content": response.content,
                    "tool_calls": getattr(response, "tool_calls", []),
                },
                cost_usd=cost,
            )
            return {"messages": [response]}

        def route_after_model(state: AgentState) -> str:
            message = state["messages"][-1]
            calls = getattr(message, "tool_calls", [])
            if not calls:
                return END
            if any(
                call["name"] in MUTATING_TOOLS
                or call["name"] not in READ_ONLY_TOOLS
                for call in calls
            ):
                return "prepare_writes"
            return "execute_reads"

        def route_after_previews(state: AgentState) -> str:
            return "commit_writes" if state.get("pending_writes") else "assistant"

        def route_after_reads(state: AgentState) -> str:
            return END if state.get("finish_after_search_repeat") else "assistant"

        async def execute_reads(
            state: AgentState, config: RunnableConfig
        ) -> dict[str, Any]:
            calls = getattr(state["messages"][-1], "tool_calls", [])
            results: list[ToolMessage] = []
            repeated_search_result: Any = None
            repeated_search_name: str | None = None
            for call in calls:
                if call["name"] not in READ_ONLY_TOOLS:
                    results.append(
                        ToolMessage(
                            content=(
                                f"Tool '{call['name']}' is not in the read-only allowlist; "
                                "it was not executed."
                            ),
                            tool_call_id=call["id"],
                        )
                    )
                    continue
                trace = self._trace_for(config)
                if call["name"] in {
                    "search_github_content",
                    "search_repository_discussions",
                }:
                    previous_search = next(
                        (
                            event
                            for event in trace.tool_calls
                            if event["name"] == call["name"]
                        ),
                        None,
                    )
                    if previous_search is not None:
                        trace.record_tool(
                            name=call["name"],
                            arguments=call["args"],
                            result={
                                "suppressed": True,
                                "reason": "Only one search of this type is run per request.",
                            },
                            latency_ms=0,
                            failed=False,
                        )
                        results.append(
                            ToolMessage(
                                content=(
                                    "This search already ran for the request. Do not "
                                    "search synonyms or issue another search."
                                ),
                                tool_call_id=call["id"],
                            )
                        )
                        repeated_search_result = previous_search.get("result")
                        repeated_search_name = call["name"]
                        continue
                result = await self._invoke_tool(
                    call["name"], call["args"], trace
                )
                results.append(
                    ToolMessage(
                        content=self._as_tool_message(result),
                        tool_call_id=call["id"],
                    )
                )
            if repeated_search_name is not None:
                results.append(
                    AIMessage(
                        content=self._search_summary(
                            repeated_search_name,
                            repeated_search_result,
                        )
                    )
                )
                return {
                    "messages": results,
                    "finish_after_search_repeat": True,
                }
            return {"messages": results}

        async def prepare_writes(
            state: AgentState, config: RunnableConfig
        ) -> dict[str, Any]:
            calls = getattr(state["messages"][-1], "tool_calls", [])
            pending: list[dict[str, Any]] = []
            results: list[ToolMessage] = []
            for call in calls:
                if call["name"] in MUTATING_TOOLS:
                    arguments = dict(call["args"])
                    arguments["dry_run"] = True
                    arguments.pop("approval_id", None)
                    preview = await self._invoke_tool(
                        call["name"], arguments, self._trace_for(config)
                    )
                    if not isinstance(preview, dict) or not preview.get("approval_id"):
                        results.append(
                            ToolMessage(
                                content=self._as_tool_message(preview),
                                tool_call_id=call["id"],
                            )
                        )
                        continue
                    pending.append(
                        {
                            "tool_call_id": call["id"],
                            "name": call["name"],
                            "arguments": call["args"],
                            "preview": preview,
                        }
                    )
                elif call["name"] not in READ_ONLY_TOOLS:
                    results.append(
                        ToolMessage(
                            content=(
                                f"Tool '{call['name']}' is not in an approved tool tier; "
                                "it was not executed."
                            ),
                            tool_call_id=call["id"],
                        )
                    )
                else:
                    result = await self._invoke_tool(
                        call["name"], call["args"], self._trace_for(config)
                    )
                    results.append(
                        ToolMessage(
                            content=self._as_tool_message(result),
                            tool_call_id=call["id"],
                        )
                    )
            return {"pending_writes": pending, "messages": results}

        async def commit_writes(
            state: AgentState, config: RunnableConfig
        ) -> dict[str, list[ToolMessage]]:
            results: list[ToolMessage] = []
            if not state.get("approved", False):
                for item in state.get("pending_writes", []):
                    results.append(
                        ToolMessage(
                            content=(
                                "The user did not approve this write; no change was made."
                            ),
                            tool_call_id=item["tool_call_id"],
                        )
                    )
                return {"messages": results, "pending_writes": []}
            for item in state.get("pending_writes", []):
                preview = item["preview"]
                approval_id = (
                    preview.get("approval_id") if isinstance(preview, dict) else None
                )
                arguments = dict(item["arguments"])
                arguments["dry_run"] = False
                arguments["approval_id"] = approval_id
                result = await self._invoke_tool(
                    item["name"], arguments, self._trace_for(config)
                )
                results.append(
                    ToolMessage(
                        content=self._as_tool_message(result),
                        tool_call_id=item["tool_call_id"],
                    )
                )
            return {"messages": results, "pending_writes": []}

        builder.add_node("assistant", call_model)
        builder.add_node("execute_reads", execute_reads)
        builder.add_node("prepare_writes", prepare_writes)
        builder.add_node("commit_writes", commit_writes)
        builder.add_edge(START, "assistant")
        builder.add_conditional_edges("assistant", route_after_model)
        builder.add_conditional_edges("execute_reads", route_after_reads)
        builder.add_conditional_edges("prepare_writes", route_after_previews)
        builder.add_edge("commit_writes", "assistant")
        self._graph = builder.compile(
            checkpointer=MemorySaver(),
            interrupt_before=["commit_writes"],
        )

    async def process_request(self, user_input: str) -> AgentResult:
        """Screen and execute a new user request, pausing if approval is needed."""
        decision = screen_user_input(user_input)
        trace = RequestTrace(user_input)
        thread_id = str(uuid.uuid4())
        self._traces[thread_id] = trace
        if not decision.allowed:
            answer = decision.message or "This request cannot be completed."
            trace.finish(answer)
            trace.persist()
            return self._result(trace, thread_id, answer, False, [])

        async def run_graph() -> dict[str, Any]:
            await self.initialize()
            return await self._graph.ainvoke(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "finish_after_search_repeat": False,
                },
                config=self._graph_config(thread_id),
            )

        try:
            result = await asyncio.wait_for(
                run_graph(),
                timeout=AGENT_REQUEST_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            trace.finish("Request cancelled.")
            trace.persist()
            self._traces.pop(thread_id, None)
            raise
        except GraphRecursionError:
            return self._recursion_limit_result(trace, thread_id)
        except asyncio.TimeoutError:
            return self._request_timeout_result(trace, thread_id)
        except Exception as exc:
            trace.finish(f"Request failed ({type(exc).__name__}).")
            trace.persist()
            self._traces.pop(thread_id, None)
            raise
        return self._format_result(result, trace, thread_id)

    async def continue_request(
        self, thread_id: str, user_input: str
    ) -> AgentResult:
        """Append a user turn to an existing conversation thread."""
        decision = screen_user_input(user_input)
        trace = RequestTrace(user_input)
        if not decision.allowed:
            answer = decision.message or "This request cannot be completed."
            trace.finish(answer)
            trace.persist()
            return self._result(trace, thread_id, answer, False, [])
        if self._graph is None:
            raise ValueError("The conversation is not initialized.")
        self._traces[thread_id] = trace
        try:
            result = await asyncio.wait_for(
                self._graph.ainvoke(
                    {
                        "messages": [HumanMessage(content=user_input)],
                        "finish_after_search_repeat": False,
                    },
                    config=self._graph_config(thread_id),
                ),
                timeout=AGENT_REQUEST_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            trace.finish("Request cancelled.")
            trace.persist()
            self._traces.pop(thread_id, None)
            raise
        except GraphRecursionError:
            return self._recursion_limit_result(trace, thread_id)
        except asyncio.TimeoutError:
            return self._request_timeout_result(trace, thread_id)
        except Exception as exc:
            trace.finish(f"Request failed ({type(exc).__name__}).")
            trace.persist()
            self._traces.pop(thread_id, None)
            raise
        return self._format_result(result, trace, thread_id)

    async def resume_request(self, thread_id: str, approved: bool) -> AgentResult:
        """Resume a pending graph interrupt with the user's explicit decision."""
        trace = self._traces.get(thread_id)
        if trace is None or self._graph is None:
            raise ValueError("No pending request exists for this thread_id.")
        config = {"configurable": {"thread_id": thread_id}}
        if "commit_writes" not in self._graph.get_state(config).next:
            raise ValueError("This request is not waiting for write approval.")
        try:
            result = await self._graph.ainvoke(
                Command(update={"approved": approved}),
                config={**config, "recursion_limit": MAX_AGENT_GRAPH_STEPS},
            )
        except asyncio.CancelledError:
            trace.finish("Request cancelled.")
            trace.persist()
            self._traces.pop(thread_id, None)
            raise
        except GraphRecursionError:
            return self._recursion_limit_result(trace, thread_id)
        except Exception as exc:
            trace.finish(f"Request failed ({type(exc).__name__}).")
            trace.persist()
            self._traces.pop(thread_id, None)
            raise
        return self._format_result(result, trace, thread_id)

    def _graph_config(self, thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": MAX_AGENT_GRAPH_STEPS,
        }

    def _recursion_limit_result(
        self, trace: RequestTrace, thread_id: str
    ) -> AgentResult:
        message = (
            "I couldn't complete that request within the allowed number of steps. "
            "Try narrowing the request or specifying the repository owner."
        )
        self._graph.checkpointer.delete_thread(thread_id)
        trace.finish(message)
        trace.persist()
        self._traces.pop(thread_id, None)
        return self._result(trace, thread_id, message, False, [])

    def _request_timeout_result(
        self, trace: RequestTrace, thread_id: str
    ) -> AgentResult:
        message = (
            f"I couldn't finish that request within "
            f"{AGENT_REQUEST_TIMEOUT_SECONDS} seconds. Try again with a narrower "
            "repository scope."
        )
        if self._graph is not None:
            self._graph.checkpointer.delete_thread(thread_id)
        trace.finish(message)
        trace.persist()
        self._traces.pop(thread_id, None)
        return self._result(trace, thread_id, message, False, [])

    async def _invoke_tool(
        self, name: str, arguments: dict[str, Any], trace: RequestTrace
    ) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            result = {
                "error_code": "unknown_tool",
                "reason": f"MCP tool '{name}' is not available.",
                "remediation_hint": "Use only tools discovered from the GitHub MCP server.",
            }
            trace.record_tool(
                name=name,
                arguments=arguments,
                result=result,
                latency_ms=0,
                failed=True,
            )
            return result
        started = time.perf_counter()
        failed = False
        diagnostic_traceback = None
        try:
            result = await asyncio.wait_for(
                tool.ainvoke(arguments),
                timeout=TOOL_EXECUTION_TIMEOUT_SECONDS,
            )
            result = self._decode_tool_result(result)
            failed = isinstance(result, dict) and "error_code" in result
        except asyncio.TimeoutError:
            failed = True
            result = {
                "error_code": "tool_execution_timeout",
                "reason": (
                    f"{name} timed out after "
                    f"{TOOL_EXECUTION_TIMEOUT_SECONDS} seconds."
                ),
                "remediation_hint": (
                    "Retry the request. If the timeout persists, narrow the repository "
                    "scope or check GitHub and embedding-service availability."
                ),
            }
        except Exception as exc:
            failed = True
            diagnostic_traceback = traceback.format_exc()
            result = {
                "error_code": "tool_execution_failed",
                "reason": f"{name} failed ({type(exc).__name__}).",
                "remediation_hint": "Check the GitHub MCP server logs and retry safely.",
            }
        trace.record_tool(
            name=name,
            arguments=arguments,
            result=result,
            latency_ms=(time.perf_counter() - started) * 1000,
            failed=failed,
            diagnostic_traceback=diagnostic_traceback,
        )
        return result

    def _trace_for(self, config: RunnableConfig) -> RequestTrace:
        thread_id = config.get("configurable", {}).get("thread_id")
        if not thread_id or thread_id not in self._traces:
            raise RuntimeError("The LangGraph request trace is unavailable.")
        return self._traces[thread_id]

    @staticmethod
    def _decode_tool_result(result: Any) -> Any:
        if isinstance(result, str):
            try:
                return json.loads(result)
            except json.JSONDecodeError:
                return result
        if isinstance(result, list):
            text_blocks = [
                block["text"]
                for block in result
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ]
            if len(text_blocks) == 1:
                try:
                    return json.loads(text_blocks[0])
                except json.JSONDecodeError:
                    return text_blocks[0]
            if text_blocks:
                return "\n".join(text_blocks)
        return result

    @staticmethod
    def _as_tool_message(result: Any) -> str:
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)

    def _format_result(
        self, result: dict[str, Any], trace: RequestTrace, thread_id: str
    ) -> AgentResult:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self._graph.get_state(config)
        if "commit_writes" in snapshot.next:
            previews = [
                {"tool": item["name"], "preview": item["preview"]}
                for item in result.get("pending_writes", [])
            ]
            answer = "Explicit approval is required before any GitHub change."
            trace.finish(answer)
            trace.persist()
            return self._result(trace, thread_id, answer, True, previews)

        messages = result.get("messages", [])
        final_message = next(
            (
                message
                for message in reversed(messages)
                if isinstance(message, AIMessage)
                and not getattr(message, "tool_calls", [])
            ),
            None,
        )
        answer = str(final_message.content) if final_message else "Request completed."
        trace.finish(answer)
        trace.persist()
        self._traces.pop(thread_id, None)
        return self._result(trace, thread_id, answer, False, [])

    @staticmethod
    def _search_summary(tool_name: str, result: Any) -> str:
        if tool_name == "search_repository_discussions":
            return GitHubAgent._discussion_search_summary(result)
        if not isinstance(result, dict):
            return "The repository search completed, but returned no usable result."
        if result.get("error_code"):
            return (
                f"The repository search failed: {result.get('reason', 'unknown error')} "
                f"{result.get('remediation_hint', '')}"
            ).strip()
        matches = result.get("matches")
        if not isinstance(matches, list):
            return "The repository search completed, but returned no usable result."
        query = result.get("query", "the requested terms")
        if not matches:
            if result.get("incomplete_results"):
                return (
                    f"No exact matches for {query!r} were returned, but GitHub marked "
                    "the search incomplete, so this does not confirm that no matches exist."
                )
            return f"No exact matches for {query!r} were found in the searched repositories."
        lines = [
            f"Returned {len(matches)} exact match(es) for {query!r} "
            f"across {result.get('repositories_searched', 0)} repositories:"
        ]
        for match in matches[:10]:
            if not isinstance(match, dict):
                continue
            location = match.get("path") or match.get("title") or "README"
            details = [
                f"{match.get('repository', 'unknown repository')}: {location}"
            ]
            if match.get("html_url"):
                details.append(str(match["html_url"]))
            lines.append("- " + " - ".join(details))
        if result.get("incomplete_results"):
            lines.append(
                "GitHub marked code-search results incomplete; missing matches cannot "
                "be ruled out."
            )
        if result.get("errors"):
            lines.append(
                f"{len(result['errors'])} part(s) of the repository search returned errors."
            )
        return "\n".join(lines)

    @staticmethod
    def _discussion_search_summary(result: Any) -> str:
        if not isinstance(result, dict):
            return "The discussion search completed, but returned no usable result."
        if result.get("error_code"):
            return (
                f"The discussion search failed: {result.get('reason', 'unknown error')} "
                f"{result.get('remediation_hint', '')}"
            ).strip()
        discussions = result.get("discussions")
        if not isinstance(discussions, list):
            return "The discussion search completed, but returned no usable result."
        repository = result.get("repository", "the requested repository")
        query = result.get("query", "the requested terms")
        if not discussions:
            return (
                f"No issue or pull-request discussions matching {query!r} were found "
                f"in {repository}."
            )
        total = result.get("total_count", len(discussions))
        lines = [
            f"Found {total} matching issue or pull-request discussion(s) in {repository}, "
            "ordered by recent activity:"
        ]
        for discussion in discussions[:10]:
            if not isinstance(discussion, dict):
                continue
            kind = "pull request" if discussion.get("is_pull_request") else "issue"
            title = discussion.get("title") or "(untitled)"
            url = discussion.get("html_url")
            updated = discussion.get("updated_at")
            details = [f"#{discussion.get('number')} {kind}: {title}"]
            if updated:
                details.append(f"updated {updated}")
            if url:
                details.append(str(url))
            lines.append("- " + " - ".join(details))
        if result.get("incomplete_results"):
            lines.append("GitHub marked these search results as incomplete.")
        return "\n".join(lines)

    @staticmethod
    def _result(
        trace: RequestTrace,
        thread_id: str,
        answer: str,
        pending_approval: bool,
        previews: list[dict[str, Any]],
    ) -> AgentResult:
        return {
            "trace_id": trace.trace_id,
            "thread_id": thread_id,
            "answer": answer,
            "pending_approval": pending_approval,
            "previews": previews,
            "trace": trace.as_dict(),
        }


def _configure_console_encoding() -> None:
    """Keep model output printable in Windows terminals with legacy code pages."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")


async def interactive_main() -> None:
    """Run a conversational terminal client with explicit write approval."""
    _configure_console_encoding()
    agent = GitHubAgent()
    thread_id: str | None = None
    try:
        while True:
            request = input("You (or 'quit' to exit): ").strip()
            if request.casefold() in {"quit", "exit"}:
                break
            if not request:
                print("Please enter a request.")
                continue
            if thread_id is None:
                result = await agent.process_request(request)
            else:
                result = await agent.continue_request(thread_id, request)
            thread_id = result["thread_id"]
            while result["pending_approval"]:
                print(json.dumps(result["previews"], indent=2, ensure_ascii=True))
                answer = input(
                    "Approve these exact changes? [y/N] "
                ).strip().casefold()
                result = await agent.resume_request(
                    result["thread_id"], approved=answer in {"y", "yes"}
                )
            print(result["answer"], flush=True)
    finally:
        await agent.aclose()


if __name__ == "__main__":
    import asyncio

    asyncio.run(interactive_main())
