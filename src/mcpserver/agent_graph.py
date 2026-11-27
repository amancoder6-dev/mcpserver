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

from mcpserver.config import load_environment
from mcpserver.guardrails import SYSTEM_POLICY, screen_user_input
from mcpserver.observability import RequestTrace

load_environment()

READ_ONLY_TOOLS = frozenset(
    {
        "list_user_repositories",
        "get_repository_issues",
        "semantic_search_github_context",
    }
)
MUTATING_TOOLS = frozenset({"create_github_issue", "add_issue_labels"})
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
        self._http_async_client = httpx.AsyncClient()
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

        async def execute_reads(
            state: AgentState, config: RunnableConfig
        ) -> dict[str, list[ToolMessage]]:
            calls = getattr(state["messages"][-1], "tool_calls", [])
            results: list[ToolMessage] = []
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
                result = await self._invoke_tool(
                    call["name"], call["args"], self._trace_for(config)
                )
                results.append(
                    ToolMessage(
                        content=self._as_tool_message(result),
                        tool_call_id=call["id"],
                    )
                )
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
        builder.add_edge("execute_reads", "assistant")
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

        await self.initialize()
        try:
            result = await self._graph.ainvoke(
                {"messages": [HumanMessage(content=user_input)]},
                config={"configurable": {"thread_id": thread_id}},
            )
        except asyncio.CancelledError:
            trace.finish("Request cancelled.")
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
            result = await self._graph.ainvoke(
                {"messages": [HumanMessage(content=user_input)]},
                config={"configurable": {"thread_id": thread_id}},
            )
        except asyncio.CancelledError:
            trace.finish("Request cancelled.")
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
        result = await self._graph.ainvoke(
            Command(update={"approved": approved}),
            config=config,
        )
        return self._format_result(result, trace, thread_id)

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
            result = await tool.ainvoke(arguments)
            result = self._decode_tool_result(result)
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
