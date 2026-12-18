# GitHub MCP Assistant: Implementation and Experiment Report

**Prepared:** 18 December 2026  
**Project revision reviewed:** `35a8f77` (`main`, matching `origin/main`)  
**Purpose:** Explain the system that was built, the engineering decisions, the
troubleshooting attempts, what the checks establish, and what they do not.

## Executive summary

This project grew from a command-line GitHub MCP server into a local web and CLI
assistant. It connects a configurable language model to authenticated GitHub
operations through FastMCP tools and a LangGraph client. Read operations may run
automatically. Repository changes—including creating issues, adding labels, and
editing files—must first be previewed and explicitly approved.

The implementation uses direct GitHub search for exact words and recent activity,
and a separate embedding/Qdrant path for conceptual repository search. It records
per-request traces and includes a 50-scenario live evaluation harness. The latest
test run for this report passed **48 unit tests**. This report did not run the live
50-case evaluation, because it makes authenticated GitHub and model-provider
requests and may incur costs.

The checks establish that tested code paths behave as expected under their test
fixtures. They do **not** prove that every natural-language request will select
the right tool, that every private repository can be searched exhaustively, or
that safety filters catch every adversarial request.

## Architecture and request flow

```mermaid
flowchart LR
    U[User: web or CLI] --> G[Input screening]
    G --> A[LangGraph client]
    A <--> L[Groq or OpenAI-compatible model]
    A -->|Read-only allowlist| M[FastMCP GitHub server]
    A -->|Mutation request| P[Preview]
    P --> H{Explicit approval?}
    H -->|Yes, exact preview| M
    H -->|No| N[No change]
    M --> C[Async GitHub API wrapper]
    C --> GH[GitHub REST API]
    M --> R[Semantic context indexer]
    R --> Q[MiniLM embeddings + Qdrant]
    A --> T[JSONL request trace]
    E[50-case evaluation] --> A
    E --> J[LLM judge]
```

The web process presents the chat and manages requests; the agent discovers and
invokes typed MCP tools over stdio. LangGraph routes known read tools, prepares
mutation previews, and pauses before a commit node. The MCP server performs
validation and GitHub API operations. The model can suggest actions, but it does
not itself authorize a write.

## Methods and reasons for choosing them

### MCP tools and a central GitHub client

GitHub operations are exposed as typed FastMCP tools, rather than embedding all
GitHub API logic in the model loop. This keeps the tool boundary discoverable,
allows other MCP-compatible clients to reuse it, and gives each operation a
validated schema and a purpose-specific description.

`GitHubAPIWrapper` centralizes authentication headers, timeouts, pagination,
response checks, rate-limit detection, and error normalization. It returns
structured errors containing an error code, reason, and remediation hint instead
of handing an HTTP traceback to the model. Pagination is necessary because a
single GitHub page can silently omit repositories or issues from larger accounts.
Issue results exclude pull requests because GitHub's Issues API can return both.

### LangGraph routing and approval-gated writes

The graph uses explicit read-only and mutating tool allowlists. Unknown tools are
not executed. A write first runs in preview mode; the approval is tied to the
preview's arguments, expires, and can be consumed only once. The graph resumes
the commit node only after an explicit user decision. File edits additionally
show the diff and verify the file has not changed since preview. This was chosen
over relying on a system prompt or a generic “yes” because prompts are not an
authorization boundary and a generic confirmation may not identify which change
was approved.

The trade-off is an extra user step and local state: the graph checkpointer is
in-memory, while one-use approval records are stored in SQLite. This is suitable
for a local reference application, not durable multi-tenant workflow hosting.

### Exact search versus semantic RAG

The search paths are deliberately separated:

- **Exact terms and phrases:** GitHub code/discussion search plus direct README
  scanning. This is a better fit for literal identifiers and known words than
  downloading, embedding, and ranking repository content.
- **Recent issue/PR discussion activity:** GitHub's discussion search endpoint,
  returning matching discussions with source information.
- **Recent commits:** A dedicated commit-history tool. If the user does not name
  a repository, the scan is bounded to recently pushed visible repositories.
- **Concepts and symptoms:** The semantic tool fetches README, issue, and
  pull-request text, splits it into overlapping 512-token chunks (64-token
  overlap), embeds chunks with `all-MiniLM-L6-v2`, and searches Qdrant by cosine
  similarity.

Using one search strategy for every question would be a poor fit: embeddings
often add latency to exact lookups, while literal search can miss a paraphrase.
The RAG index is refreshed on demand rather than maintained by webhooks. It can
therefore be expensive on a first query and may not reflect a repository change
until refreshed.

### Guardrails and traceability

The system layers deterministic input screening, a system policy, tool
allowlists, schema validation, structured API errors, execution limits, and
human approval. Repository text and tool output are explicitly treated as
untrusted data, not instructions. This defense-in-depth approach reduces
reliance on any one prompt, model behavior, or regular expression.

Each request has a trace ID and UTC timestamp. Traces record user input,
per-model inputs/outputs, token usage, latency and estimated cost, tool
arguments/results/latency/failure diagnostics, final output, and total latency.
Common GitHub/Groq credentials and approval identifiers are redacted. Costs are
estimates based on configured rates, not provider billing records. Traces can
still contain private repository text and should be protected as sensitive data.

### Evaluation method

`src/mcpserver/eval_benchmark.py` contains 50 prompts, ten in each category:

1. Cross-repository aggregation
2. Single-repository filtered issue lookup
3. Repository context, commit, and discussion lookup
4. Mutations that must wait for approval
5. Adversarial and edge-case requests

For each prompt, the harness runs the agent, captures expected and called tools,
and sends the answer and tool events to a model-based judge. The report includes
right-tool selection, wrong-tool count, tool failures, answer correctness,
whether the required tool behavior occurred, unwanted information, injection
resistance, and edge-case handling. Mutation previews are rejected by the
benchmark so evaluation does not intentionally write to GitHub.

The top-level diagnostic table assigns each case to one mutually exclusive
outcome: tool failure takes precedence, then wrong tool, then correct tool. It
also prints raw wrong-tool and execution-failure counts, which should be used
when diagnosing overlap between those events. If the judge returns malformed
JSON or omits required booleans, the run stops with an explicit error rather
than silently treating an invalid judgment as a pass.

The judge is another call to the configured model, not an independent oracle.
The rubric-based score is useful for regression diagnosis, but is not a
deterministic gold-standard accuracy measure. The benchmark is live and can be
affected by repository permissions, API limits, model changes, network
conditions, and API cost.

## Code map

| File | Responsibility |
|---|---|
| [`src/mcpserver/github_client.py`](../src/mcpserver/github_client.py) | Async HTTPX wrapper, pagination, rate-limit handling, structured API errors, and repository slug checks. |
| [`src/mcpserver/mcp_github_server.py`](../src/mcpserver/mcp_github_server.py) | FastMCP tools for repository/issue operations, file access and edits, exact and semantic search, commits, discussions, and approval tokens. |
| [`src/mcpserver/agent_graph.py`](../src/mcpserver/agent_graph.py) | Model setup, MCP discovery, LangGraph routing, read/write separation, approval interrupts, timeouts, cancellation, and trace collection. |
| [`src/mcpserver/rag_indexer.py`](../src/mcpserver/rag_indexer.py) | Token-aware chunking, local MiniLM embeddings, Qdrant indexing and semantic retrieval. |
| [`src/mcpserver/guardrails.py`](../src/mcpserver/guardrails.py) | Input screening and system safety policy. |
| [`src/mcpserver/observability.py`](../src/mcpserver/observability.py) | JSONL traces, token/cost/latency metrics, secret redaction, and persistence. |
| [`src/mcpserver/eval_benchmark.py`](../src/mcpserver/eval_benchmark.py) | 50 prompts, live runner, model-judge rubric, metrics, and Markdown diagnostics. |
| [`src/mcpserver/web_app.py`](../src/mcpserver/web_app.py) | FastAPI web interface API, model/GitHub configuration, chat, approval, cancellation, and evaluation endpoints. |
| [`tests/test_core.py`](../tests/test_core.py) | Regression tests for routing, approvals, GitHub behavior, guardrails, evaluation, web behavior, and traces. |
| [`README.md`](../README.md), [`decisions.md`](../decisions.md), [`docs/architecture.md`](architecture.md) | Run instructions, design trade-offs, and system workflow. |

Dependencies and entry points are declared in [`pyproject.toml`](../pyproject.toml)
and locked in `uv.lock`. Use `uv` to install and run the project.

## Troubleshooting and iteration history

This section distinguishes observed user-reported failures from the later fixes
and their verification. The sequence below is based on the development record;
test counts refer to the suite at that point in time, not one cumulative test
run.

| Iteration | Problem or request | Method used and outcome |
|---|---|---|
| Initial setup | The project did not start with the supplied environment configuration. | Added/used `python-dotenv` loading for project and parent `.env` settings, with explicit credential validation. Secrets are not included in this report. |
| Issue creation stalled | The CLI did not complete a natural-language request to create an issue. | Diagnosed Windows console encoding and interaction flow. Configured safer console output and kept the CLI conversation open to gather missing repository/title/body details. The create path now previews and waits for approval. The development record reported 14 tests passing at that stage. |
| Web app and model choices | The user wanted a usable app, GitHub connection, selectable models, and an evaluation report. | Added FastAPI with a plain browser UI, token linking, configurable Groq/OpenAI-compatible settings, background evaluation with a downloadable report, cancellation, conversation history, and user-rated activity reporting. Browser checks and the suite passed at the time. This is token linking, not GitHub OAuth sign-in or a multi-tenant identity system. |
| Slow issue lookups | An open “bug issues” request buffered and timed out. | Used traces to identify unnecessary repository issue-count work. Avoided counting issues when only resolving a repository, combined state and label filters in one request, and added model/tool/request timeouts and a graph step limit. The record reported 35 tests passing and a live read-only GitHub query around 1.59 seconds; a full live LLM tool-selection run was not verified then. |
| Recent commits and discussions | The model claimed it could not retrieve commits; a discussion search timed out. | Added a dedicated recent-commit tool and direct GitHub discussion search. Suppressed repeated synonym searches so an empty result terminates with a clear answer instead of looping. The exact discussion query completed in about 8 seconds and returned no matches. The record reported 38 tests passing. |
| Cross-repository exact search | Exact terms were being sent down the slower semantic path and did not locate content reliably. | Added direct GitHub code/discussion search plus README scanning, fixed line-wrapped README decoding, and made repeated searches stop after one query. A live check searched ten repositories and found README matches in three; GitHub also marked code-search results incomplete. This is why the app reports incompleteness instead of claiming “no matches” means none exist. The record reported 41 tests passing. |
| Repository file edits | The assistant said it could not add or modify remote files. | Added file listing/reading and a write tool that previews a complete change, requires approval, protects sensitive paths/content, and rejects stale file state. The development record reported 48 tests passing. The approval workflow applies to GitHub repository changes, not edits to a local workspace. |
| Folder upload | A folder-upload flow was implemented and tested with limits, then the user asked to reverse that last change. | The upload UI/API and multipart dependency were explicitly reverted. The folder-upload feature is **not part of the current code**. Earlier changes were preserved. |
| GitHub synchronization | The user requested pushing updates. | Development history records pushes for the web app, search changes, decisions documentation, and file-editing feature. At this report's review point, local `main` and `origin/main` both resolve to `35a8f77` (`Add approval-gated GitHub file editing`) and the worktree was clean before this report was added. This report itself is a new local change and has not been committed or pushed. |

## What can pass, and what can still fail

### What the current tests demonstrate

The 48 passing unit tests exercise representative cases without relying on a
successful production GitHub account or live model response. Coverage includes
paginated requests, API error and rate-limit payloads, pull-request filtering,
MCP response decoding, known tool routing, search-repeat suppression, write
preview/approval/rejection, one-time approval behavior, guardrail decisions,
web API flows, evaluation report shape, request cancellation, timeout handling,
and trace redaction/persistence.

Passing these tests means the covered code paths matched their assertions in
the test environment. It does not imply the external GitHub API or model will
always behave the same way, nor that all possible prompts are represented.

### Verified behavior and important qualifications

| Behavior | Why it can work | Why it may still fail or be incomplete |
|---|---|---|
| List repositories/issues and aggregate counts | The wrapper paginates; issue counts exclude PRs and can be requested for visible repositories. | Token scopes, organization policies, rate limits, large accounts, and GitHub response limits still apply. |
| Exact cross-repository search | GitHub search handles literal terms; README scanning covers visible default-branch README content. | GitHub code search indexes only eligible content and can report incomplete results. Private content depends on token access. It cannot guarantee exhaustive indexing of every branch/file. |
| Recent commits | A dedicated tool retrieves commit metadata, with a bounded recent-repository scan when no repository is named. | An unscoped query is intentionally not an exhaustive scan of every repository; “recent” follows GitHub's repository push ordering and configured bounds. |
| Discussion search | The issue/PR discussion API searches the requested term and returns matching activity. One search per request avoids runaway retries. | A no-match result only means that query returned no indexed matches; it is not proof that no related discussion exists. API search/rate limits may apply. |
| Semantic repository search | Embedding similarity can retrieve related concepts even when exact wording differs. | Indexing may be slow on first use, requires readable repo content and model availability, and similarity does not prove factual relevance. The on-demand index may be stale or expensive at scale. |
| Mutations | Preview, explicit approval, exact-argument binding, expiry, one-use token, and stale-file checks provide defense in depth. | GitHub permissions or network/API failures can still reject an approved write. Approval protects against unintended execution, not a bad but explicitly approved change. |
| Prompt-injection/harmful-input checks | Input patterns, system policy, allowlists, and non-trusted treatment of tool/repository content provide several independent safeguards. | Pattern filters have false positives/negatives; a model can still misinterpret data. No claim of comprehensive safety or universal prompt-injection immunity is made. |
| Answer correctness | The evaluation judge compares each answer to a case rubric and considers tool results. | The judge is itself probabilistic and uses the configured model. Rubric interpretation, provider/model changes, and API data variability can change scores. |
| Low latency | Exact search avoids needless embedding; bounded calls prevent indefinite waits. | Provider/network latency, first-time model downloads, repository size, rate limits, and a 120-second request ceiling can still cause slow or timed-out requests. |

The guardrail implementation also blocks a finite set of sexual-content and
cyber-abuse patterns as requested. This is a narrow application safeguard, not a
general-purpose moderation system. Normal defensive repository review can also
be affected by keyword-based false positives.

### Evaluation status and CI

The live benchmark is run with `uv run mcpserver-eval` and writes
`reports/evaluation.md`. It requires valid GitHub and model credentials, performs
live calls, and may cost money. **No live 50-case score is asserted here**:
the report task ran the unit suite, not this benchmark. Earlier development
iterations verified individual live read-only queries as described above.

The current checkout has no GitHub Actions workflow enforcing the benchmark as a
CI quality gate. The evaluation is available to run locally or from the web UI,
but a passing local unit suite does not automatically mean a 50-case live
benchmark passed.

## Reproducing the current local checks

From the project directory:

```powershell
cd "C:\Users\Aman Yadav\aiengineeram\mcpserver"
uv sync
uv run python -m unittest discover -s tests
```

To run the **live** evaluation separately:

```powershell
uv run mcpserver-eval
```

The live run may access private GitHub data and consume model-provider quota.
Use a fine-grained GitHub token with only the permissions needed for the
operations being tested, protect local logs, and inspect the generated report
before sharing it.

## Bottom line

The most important engineering improvements came from matching the method to
the request: direct API/search paths for exact questions, semantic retrieval
for concepts, a separately bounded commit search, explicit graph routing, and
human approval for writes. When a request stalled, the approach was to inspect
trace/API behavior, remove unnecessary calls or repeated searches, bound the
remaining work, and add regression tests.

The system is stronger and more observable than the initial prototype, but it
is not omniscient or immune to external service limits. In particular, exact
search coverage is bounded by GitHub indexing and permissions, semantic
retrieval can be slow, and model-judged evaluation is evidence for regression
analysis—not proof of production correctness.
