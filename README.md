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
    A <--> L[Selected LLM provider]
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
    T[Web or CLI 50-case evaluation] --> A
    T --> J[Selected LLM answer and safety judge]
```

For component details, request lifecycles, trust boundaries, and quality checks,
see [Architecture and workflow](docs/architecture.md) and
[Technical decisions](decisions.md).
For the implementation walkthrough, troubleshooting history, test evidence,
and limitations, see the [project implementation report](docs/project_implementation_report.md).
For a recruiter-friendly overview, interview preparation, and a line-numbered
code guide, see the [recruiter project guide](docs/recruiter_project_guide.md).

## What it can do

| Capability | How it works |
|---|---|
| Repository inventory and issue totals | Enumerates visible repositories and paginates issue lists; open counts exclude pull requests. |
| Issue lookup | Filters issues by repository, state, and labels; removes pull-request items returned by GitHub's Issues API. |
| Repository file changes | Reads UTF-8 text files and creates or updates one file per approved change; the complete diff is shown before a commit is written to the selected existing branch. |
| Exact cross-repository search | Searches indexed files, default-branch READMEs, and issue/PR discussions across repositories visible to the token; returns paths, links, and available matching snippets. |
| Recent commits | Retrieves commit messages and metadata from a named repository or the most recently pushed visible repositories, with a bounded scan. |
| Issue/PR discussion search | Searches GitHub issue and pull-request titles, bodies, and comments directly, ordered by recent activity. |
| Conceptual search | Retrieves README, issue, and pull-request text, chunks it, embeds it with `all-MiniLM-L6-v2`, and searches Qdrant. |
| Issue creation, label updates, and file changes | Produces a preview first; a graph checkpoint pauses until approval before the mutation is submitted. File edits show the complete diff and are rejected if the file changed after preview. |
| Evaluation and diagnostics | Runs 50 realistic prompts and reports answer quality, tool choice/execution, unwanted output, injection resistance, and edge cases. |
| Conversation outcomes | Lets users mark assistant replies helpful or not helpful, then view or download a report with rated outcomes and unrated replies separated. |
| Conversation history | Saves transcripts and feedback in the current browser, with options to reopen or delete individual conversations or clear all history. |

## Safety, reliability, and quality checks

- **Human-in-the-loop writes:** exact arguments are bound to a short-lived,
  one-use approval token. Only a token hash is stored in the local SQLite
  approval ledger. File changes show a complete diff and verify the original
  file SHA again before commit.
- **Tool allowlists:** the graph routes known read-only tools separately from
  known mutation tools; unknown tools are not executed.
- **Input and schema validation:** bounded fields, literal enums, positive issue
  numbers, valid `owner/repository` slugs, label checks, and semantic-search
  limits reject malformed requests early.
- **Prompt-injection defenses:** input screening, a system policy, and explicit
  treatment of repository content/tool output as untrusted data.
- **API resilience:** centralized HTTPX authentication, full pagination,
  timeouts, bounded concurrent repository counts and commit lookups, search rate-limit detection,
  pull-request filtering, and structured remediation hints for API errors.
- **Bounded agent runs:** model calls and tools have timeouts, and each graph run
  has an overall deadline and step limit so a stalled provider or repeated tool
  selection returns a clear error instead of buffering indefinitely.
- **Bounded discussion search:** keyword searches go directly to GitHub and run
  once per request; repeated synonym searches are suppressed and the first result
  is reported, including a clear no-matches response.
- **Evaluation:** five categories with ten cases each; proposed writes are
  rejected during benchmark runs. The report flags tool-selection confusion and
  tool execution failures with diagnostics.
- **Request observability:** JSONL traces capture timestamps, inputs, model
  usage and latency, estimated cost, tool arguments/results and latency, final
  answers, and end-to-end latency. Common credential formats and approval IDs
  are redacted.
- **User-rated outcomes:** the home screen's **My activity & feedback** card
  reports helpful/not-helpful ratings the user explicitly gives to assistant
  replies. Unrated replies and tool errors are reported separately; tool success
  is not treated as proof that an answer was correct.
- **Regression tests:** `unittest` cases cover pagination, commit history and discussion search, API errors and rate
  limits, write approval/rejection, approval-token reuse, content decoding,
  guardrails, evaluation shape, and trace redaction.

## Run locally

Requirements: Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```powershell
cd "C:\Users\Aman Yadav\aiengineeram\mcpserver"
uv sync
```

The app loads non-empty settings from `.env` in this project or its parent
workspace. The default provider is Groq; set `GROQ_API_KEY` and optionally
`GROQ_MODEL` (defaults to `openai/gpt-oss-120b`). Use the model badge to choose
a Groq model or configure any provider compatible with the OpenAI Chat
Completions API (including a custom endpoint and model). API keys entered in
the UI stay in server memory; provider rates can be entered for cost estimates.
GitHub can be configured with
`GITHUB_PERSONAL_ACCESS_TOKEN` or linked from the web UI with a fine-grained
personal access token. Grant repository metadata read access, Contents read/write
for file inspection and changes, and Issues read/write for issue tools only on
repositories you want to use. UI-linked tokens stay
in server memory and are not written to disk; restarting the server returns to
the `.env` token, if configured. Optional Qdrant, trace-path, approval-database,
and estimated token-price settings are listed in [.env.example](.env.example).
Keep real credentials out of version control.

Start the web app:

```powershell
uv run mcpserver-web
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Ask questions in the chat
or use one of the starter prompts. Use **Connect GitHub** to verify and link an
account, the model badge to select your LLM provider/model, and **Stop** to
cancel an in-progress response. Choose **Generate evaluation report** to run
the 50-case benchmark and download its full Markdown report; this makes live
GitHub/model calls and may incur costs. For issue creation, provide the exact
`owner/repository`, title, and body; inspect the preview and explicitly approve
it to proceed. The browser never receives the internal approval token.
Use **My activity & feedback** on the home screen to view or download your
conversation outcome report. Rate assistant responses as helpful or not helpful
to build the counts; the report does not guess whether unrated responses were
right. Conversation transcripts and ratings are saved only in this browser.
Delete a conversation from the **Recent chats** list or clear the full history
there. Avoid saving sensitive conversation content in a shared browser profile.

The CLI remains available with `uv run python -m mcpserver.agent_graph`.
`uv run mcpserver` starts the stdio server directly for an MCP host.

Run the evaluation harness from the command line (live GitHub/model calls; may incur API costs):

```powershell
uv run mcpserver-eval
```

It prints and writes `reports/evaluation.md`. Run local tests with:

```powershell
uv run python -m unittest discover -s tests
```

## Scope and known limitations

- This is a local reference application, not a hosted multi-tenant service.
- The interactive graph uses an in-memory checkpoint. Browser history survives
  reloads, but saved conversations become read-only after the server restarts;
  start a new conversation to continue.
- Semantic search refreshes repository context on demand rather than using an
  incremental webhook index. The first run may download the embedding model.
- Exact file search uses GitHub's code index: only default branches and indexed
  files are searchable, and GitHub excludes some archived, very large, or inactive
  repositories. Search responses may be incomplete or rate-limited; those conditions
  are surfaced in the result rather than represented as "no matches."
- Evaluation correctness and safety judgments use the configured LLM judge;
  results are useful diagnostics, not a substitute for human review or a
  deterministic gold-standard benchmark.
- Guardrails are layered safeguards, not a guarantee that every harmful or
  adversarial phrasing will be detected.
- Traces can contain private repository text. Protect the local logs even with
  common secrets redacted.

