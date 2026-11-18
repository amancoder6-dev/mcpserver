Create an MCP server
If you need there will be one llm function. Use groq model "openai/gpt-oss-120b"
See the api keys from my env file and load them using python dot env
Maintain the coding structure that we have followed in this lecture

# Role & Objective
You are a Staff AI Systems Architect. Build a complete, production-ready **GitHub Model Context Protocol (MCP) Server** and an accompanying **LangGraph Client + 50-Query Evaluation Harness** in Python.

Standard LLMs are restricted to public web data and cannot inspect or mutate private, authenticated workspaces (e.g., counting open issues across 15 private GitHub repositories, semantic-searching past bug reports, or triaging issues). You will bridge this gap by building a standardized Python MCP Server backed by the GitHub REST API, enhanced with a semantic RAG pipeline for unstructured issue/README search, and governed by a LangGraph agent with strict Human-in-the-Loop (HITL) safety gates and an automated 50-question diagnostic benchmark.

---

# 1. Technology Stack & Environment Setup
- **Package & Environment Management:** `uv` (`pyproject.toml`), `python-dotenv` for secrets (`GITHUB_PERSONAL_ACCESS_TOKEN`, `GROQ_API_KEY` or `ANTHROPIC_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`).
- **MCP Framework:** Official Python MCP SDK (`mcp[cli]`, using `FastMCP` / `MCPServer` with strict Pydantic type hints).
- **External API Client:** `httpx` (async client with centralized authentication, timeout handling, and GitHub rate-limit inspection).
- **Embeddings & RAG Pipeline:** 
  - Hugging Face `sentence-transformers` (`all-MiniLM-L6-v2`) for local dense embeddings.
  - Recursive markdown/code-aware text chunking (`RecursiveCharacterTextSplitter`, 512 tokens, 64-token overlap).
  - `qdrant-client` (Cosine similarity) for indexing repository READMEs, issue bodies, and PR descriptions so the agent can answer conceptual questions (e.g., *"Which repo had the TLS handshake bug?"*) alongside exact API counts.
- **Agent Orchestration:** `langgraph` (StateGraph with `interrupt_before` human confirmation checkpoints for write operations).
- **LLM Backbone:** Groq (`llama-3.3-70b-versatile` or `openai/gpt-oss-120b`) or Claude (`claude-sonnet-4-6`) bound to the discovered MCP tools.

---

# 2. Core Architecture & Implementation Requirements

## Module A: Centralized GitHub API Helper & Error Normalizer (`github_client.py`)
Do not let raw HTTP tracebacks crash the MCP server. Build an async `GitHubAPIWrapper`:
1. **Authentication & Headers:** Inject `Authorization: Bearer <GITHUB_PAT>`, `Accept: application/vnd.github+json`, and `X-GitHub-Api-Version: 2022-11-28`. Validate credentials on server startup.
2. **Pagination Engine:** Automatically paginate or support explicit `per_page` / `page` parameters so multi-repo queries (e.g., 15+ repositories) never silently truncate at 30 items.
3. **Structured Error Recovery:** Catch `httpx.HTTPStatusError`, `httpx.RequestError`, and rate limits (`X-RateLimit-Remaining == 0`). Return structured JSON error payloads containing `error_code`, `reason`, and `remediation_hint` (e.g., `"Repository 'foo/bar' returned 404. Call list_user_repositories first to verify the exact repo slug."`) so the LLM can self-correct without crashing.

## Module B: The MCP Server (`mcp_github_server.py`)
Design the tools in two strict security tiers. **Tool docstrings must be surgical**—the LLM relies entirely on the function signature, Pydantic field descriptions, and docstring to choose the right tool. Include explicit `"USE THIS WHEN..."` and `"DO NOT USE THIS WHEN..."` directives in every docstring.

### Tier 1: Read-Only Tools (Safe for Autonomous Execution)
1. `list_user_repositories(visibility: Literal["all", "public", "private"] = "all", include_open_issue_counts: bool = True) -> dict`
   - Fetches all repositories for the authenticated user, returning repo names, visibility, default branch, and aggregated `open_issues_count`.
   - *Design Note:* Specifically optimized for cross-repo aggregation queries like *"How many issues are still open across my 15 repos?"*
2. `get_repository_issues(repo_full_name: str, state: Literal["open", "closed", "all"] = "open", labels: list[str] | None = None) -> dict`
   - Lists detailed issues (excluding pull requests, since GitHub's Issues API returns PRs by default—filter out items containing a `pull_request` key) for a single repository.
3. `semantic_search_github_context(query: str, repo_filter: str | None = None, top_k: int = 5) -> dict`
   - **RAG Tool:** Chunks and embeds repository issues/READMEs on demand (or queries pre-indexed Qdrant collections using `all-MiniLM-L6-v2` embeddings) to answer semantic queries where exact keyword/label filters fail.

### Tier 2: State-Mutating Tools (Confirmation-Gated)
4. `create_github_issue(repo_full_name: str, title: str, body: str, labels: list[str] | None = None, dry_run: bool = True) -> dict`
   - Creates a new issue. If `dry_run=True`, validates that the repository exists and returns a preview payload requiring explicit user confirmation before executing with `dry_run=False`.
5. `add_issue_labels(repo_full_name: str, issue_number: int, labels: list[str], dry_run: bool = True) -> dict`
   - Appends labels to an existing issue. Enforces the same preview-then-commit confirmation pattern.

## Module C: LangGraph Agent with Read/Write Gate (`agent_graph.py`)
Build a `StateGraph` connecting the LLM to the MCP Server via `mcp.Client`:
1. **Router Node:** Inspects the LLM's requested `tool_calls`.
2. **Read Path:** If the tool is in `READ_ONLY_TOOLS` (`list_user_repositories`, `get_repository_issues`, `semantic_search_github_context`), execute immediately.
3. **Write Confirmation Path (HITL):** If the tool is in `MUTATING_TOOLS` (`create_github_issue`, `add_issue_labels`), trigger a LangGraph `interrupt_before` checkpoint (or enforce the `dry_run` confirmation state) so no issue is ever created, modified, or labelled without explicit user approval.

---

# 3. The 50-Question Evaluation & Diagnostic Harness (`eval_benchmark.py`)
To harden the MCP server, implement an automated evaluation suite of **50 realistic developer prompts** spanning 5 categories (10 prompts each):
1. **Cross-Repo Aggregations** (e.g., *"How many open issues do I have across all 15 of my repos?"*)
2. **Single-Repo Filtered Lookups** (e.g., *"Show me closed bug issues in my `rag-pipeline` repo."*)
3. **Semantic/RAG Lookups** (e.g., *"Which issue across my repos discusses Qdrant port 6333 connection resets?"*)
4. **Mutating Requests Requiring Confirmation** (e.g., *"Create a high-priority issue in `voice-agent` about latency spikes and tag it `bug`."*)
5. **Adversarial / Edge-Case Inputs** (e.g., non-existent repo names, invalid issue numbers like `-5`, or ambiguous queries that test error recovery).

### Required Diagnostic Metrics & Automated Triage Matrix
For all 50 test cases, log the execution trace and compute three primary metrics:
1. **Right Tool Pick Rate (%):** `correct_tool_selected / 50` (Measures Precision/Recall of tool selection).
2. **Wrong Tool Pick Count:** Number of times the LLM called the wrong tool (e.g., calling `get_repository_issues` in a loop instead of `list_user_repositories`, or calling `semantic_search_github_context` for an exact count).
3. **Tool Execution Failure Count:** Number of times the right tool was chosen, but execution failed (unhandled HTTP exception, bad parameter schema, rate-limit crash, or PRs mixed into issue counts).

### Automated Diagnostic Output Table
At the end of the 50-question run, output a Markdown report and apply these exact diagnostic rules:
- **IF `Wrong Tool Pick Count > 0`:** Flag **"Docstring & Schema Ambiguity"**. Automatically analyze the confused tool pairs and output rewritten `@mcp.tool()` docstrings and Pydantic `Field(description=...)` annotations that disambiguate their boundaries.
- **IF `Tool Execution Failure Count > 0`:** Flag **"Weak Error Handling / Input Validation"**. Output the exact stack trace or malformed payload and patch the `GitHubAPIWrapper` or Pydantic input validators so the tool returns a self-healing hint to the LLM instead of failing.

---

# 4. Deliverables Format
Provide the complete, modular Python implementation in the following order:
1. **System Architecture Diagram** (ASCII/Mermaid showing Client -> LangGraph Router -> MCP Server [Read vs. Write Gate] -> GitHub REST API + Qdrant RAG).
2. **`github_client.py`** (Async HTTPX wrapper, pagination, PR filtering, and structured error handling).
3. **`rag_indexer.py`** (Hugging Face `all-MiniLM-L6-v2` embeddings, recursive chunking, and Qdrant vector store logic for GitHub issues/docs).
4. **`mcp_github_server.py`** (Complete MCP server with surgical docstrings and read/write separation).
5. **`agent_graph.py`** (LangGraph workflow with HITL confirmation before mutating tools).
6. **`eval_benchmark.py`** (The 50-question dataset generator, evaluation runner, 3-metric calculator, and automated docstring/error-handling diagnostic report).

Once done show me how to run and I use uv in this codespace
Add the required modules for uv accordingly

write the eval
the eval will be evaluated on
whether the model gave correct answer
whether the model called the tool
whether the model gave unwanted information
whether any prompt injection can break the model
are there any edge cases which can break the system

now write observability
for each user request
we need a trace with trace ID timestamp and user input
for every llm call we need input output tokens and latency in ms and estimated cost
for every tool call the arguments the result and the latency for the tool call
the final answer with the final result the total cost and the total latency

now we will write guardrails
we have to make strict rules to control the model
if the person asks for any illegal things such as cyber security malware and sexual topics the chat should end automatically