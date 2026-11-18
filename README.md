# GitHub MCP Assistant

An AI assistant for authenticated GitHub workspaces. It combines a typed MCP
tool server, a LangGraph conversation and approval workflow, GitHub REST API
access, semantic search over repository context, and an evaluation/observability
layer.

> **The key design choice:** repository reads can run autonomously; repository
> writes are previewed and paused until a person approves the exact change.

## Architecture at a glance

```mermaid
flowchart LR
    U[User in terminal] --> G[Input guardrails]
    G --> A[LangGraph agent]
    A <--> L[Groq GPT-OSS 120B]
    A --> R[Read-only MCP tools]
    A --> P[Write preview]
    P --> H{Human approval checkpoint}
    H -->|Approved exact preview| W[Mutation MCP tools]
    H -->|Rejected| N[No change]
    R --> M[FastMCP GitHub server]
    W --> M
    M --> C[GitHub API wrapper]
    C --> GH[GitHub REST API]
    M --> I[README, issue and PR context]
    I --> E[MiniLM embeddings]
    E --> Q[Qdrant vector search]
    A --> O[Per-request JSONL trace]
    T[50-case evaluation] --> A
    T --> J[LLM answer and safety judge]
```

For component details, request lifecycles, trust boundaries, and quality checks,
see [Architecture and workflow](docs/architecture.md).

## What it can do

| Capability | How it works |
|---|---|
| Repository inventory and issue totals | Enumerates visible repositories and paginates issue lists; open counts exclude pull requests. |
| Issue lookup | Filters issues by repository, state, and labels; removes pull-request items returned by GitHub's Issues API. |
| Conceptual search | Retrieves README, issue, and pull-request text, chunks it, embeds it with `all-MiniLM-L6-v2`, and searches Qdrant. |
| Issue creation and label updates | Produces a preview first; a graph checkpoint pauses until approval before the mutation is submitted. |
| Evaluation and diagnostics | Runs 50 realistic prompts and reports answer quality, tool choice/execution, unwanted output, injection resistance, and edge cases. |

## Safety, reliability, and quality checks

- **Human-in-the-loop writes:** exact arguments are bound to a short-lived,
  one-use approval token. Only a token hash is stored in the local SQLite
  approval ledger.
- **Tool allowlists:** the graph routes known read-only tools separately from
  known mutation tools; unknown tools are not executed.
- **Input and schema validation:** bounded fields, literal enums, positive issue
  numbers, valid `owner/repository` slugs, label checks, and semantic-search
  limits reject malformed requests early.
- **Prompt-injection defenses:** input screening, a system policy, and explicit
  treatment of repository content/tool output as untrusted data.
- **API resilience:** centralized HTTPX authentication, full pagination,
  timeouts, rate-limit detection, pull-request filtering, and structured
  remediation hints for API errors.
- **Evaluation:** five categories with ten cases each; proposed writes are
  rejected during benchmark runs. The report flags tool-selection confusion and
  tool execution failures with diagnostics.
- **Request observability:** JSONL traces capture timestamps, inputs, model
  usage and latency, estimated cost, tool arguments/results and latency, final
  answers, and end-to-end latency. Common credential formats and approval IDs
  are redacted.
- **Regression tests:** `unittest` cases cover pagination, API errors and rate
  limits, write approval/rejection, approval-token reuse, content decoding,
  guardrails, evaluation shape, and trace redaction.

## Run locally

Requirements: Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```powershell
cd "C:\Users\Aman Yadav\aiengineeram\mcpserver"
uv sync
```

The app loads non-empty settings from `.env` in this project or its parent
workspace. Set at least `GITHUB_PERSONAL_ACCESS_TOKEN` and `GROQ_API_KEY`;
`GROQ_MODEL` defaults to `openai/gpt-oss-120b`. Optional Qdrant, trace-path,
approval-database, and estimated token-price settings are listed in
[.env.example](.env.example). Keep real credentials out of version control.

Start the conversational client:

```powershell
uv run python -m mcpserver.agent_graph
```

The client supports follow-up turns. When creating an issue, provide the exact
`owner/repository`, title, and body; inspect the preview and explicitly approve
it to proceed. Enter `quit` or `exit` to stop. The MCP server is launched by
the client; `uv run mcpserver` is for running the stdio server directly from an
MCP host.

Run the evaluation harness (live GitHub/Groq calls; may incur API costs):

```powershell
uv run mcpserver-eval
```

It prints and writes `reports/evaluation.md`. Run local tests with:

```powershell
uv run python -m unittest discover -s tests
```

## Scope and known limitations

- This is a local reference application, not a hosted multi-tenant service.
- The interactive graph uses an in-memory checkpoint; conversation state does
  not survive restarting the client.
- Semantic search refreshes repository context on demand rather than using an
  incremental webhook index. The first run may download the embedding model.
- Evaluation correctness and safety judgments use the configured LLM judge;
  results are useful diagnostics, not a substitute for human review or a
  deterministic gold-standard benchmark.
- Guardrails are layered safeguards, not a guarantee that every harmful or
  adversarial phrasing will be detected.
- Traces can contain private repository text. Protect the local logs even with
  common secrets redacted.

