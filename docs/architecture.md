# Architecture and workflow

## System architecture

```mermaid
flowchart TB
    subgraph Client["Client process"]
        U[User] --> CLI[Interactive terminal]
        CLI --> SCREEN[Deterministic input screening]
        SCREEN -->|Allowed| GRAPH[LangGraph state machine]
        SCREEN -->|Blocked| SAFE[Safe refusal]
        GRAPH --> MODEL[Selected Groq or OpenAI-compatible model]
        MODEL --> ROUTER{Tool call router}
        ROUTER -->|Read-only allowlist| READ[Read execution node]
        ROUTER -->|Mutation allowlist| PREVIEW[Preview node]
        ROUTER -->|Unknown tool| DENY[Do not execute]
        PREVIEW --> CHECKPOINT[interrupt_before commit node]
        CHECKPOINT -->|Explicit approval| COMMIT[Commit node]
        CHECKPOINT -->|Reject| CANCEL[Return without mutation]
        GRAPH --> TRACE[RequestTrace]
        TRACE --> JSONL[Local JSONL trace]
    end

    subgraph MCP["MCP server process over stdio"]
        READ --> FASTMCP[FastMCP tool server]
        COMMIT --> FASTMCP
        FASTMCP --> API[GitHubAPIWrapper]
        API --> REST[GitHub REST API]
        FASTMCP --> ACTIVITY[Commit history and discussion search]
        FASTMCP --> FETCH[Fetch repository README, issues and PR descriptions]
        FETCH --> SPLIT[Token-aware recursive chunking]
        SPLIT --> EMBED[all-MiniLM-L6-v2 embeddings]
        EMBED --> QDRANT[Qdrant cosine vector search]
        FASTMCP --> APPROVALS[SQLite one-time approval ledger]
    end

    EVAL[50-query evaluation harness] --> GRAPH
    EVAL --> JUDGE[Selected model evaluation judge]
    EVAL --> REPORT[Markdown report and diagnostics]
```

The Python client and MCP server communicate using MCP stdio. The MCP adapter
discovers typed tools from FastMCP and makes them available to the bound LLM.
LangGraph—not the model—decides whether a requested tool is on the read allowlist,
the mutation allowlist, or neither.

## Web application

`web_app.py` serves the static browser UI and a small FastAPI JSON API. A user
can verify and link a fine-grained GitHub token in the UI; the web process keeps
it in memory, passes it to the local MCP child for GitHub tool calls, and never
returns it to the browser or writes it to disk. The browser sends chat messages and explicit
approve/reject decisions; it does not receive the internal approval token. Chat
requests can be cancelled through a dedicated endpoint, which cancels the
in-flight agent task. The API stores active conversation IDs in server memory,
rejects new messages while a write preview is pending, and resumes the graph
only through the dedicated approval route. The default bind address is
localhost (`127.0.0.1`).

The UI is plain HTML, CSS, and JavaScript with no frontend build chain or runtime
CDN dependency. It includes starter prompts, multi-turn chat, request activity
and estimated cost/latency badges, responsive layout, and a clear confirmation
card for issue creation and label changes. The model settings dialog supports
Groq model selection and any provider exposing the OpenAI Chat Completions API.
Provider credentials stay in server memory. The evaluation dialog runs the
50-case benchmark, shows a three-outcome scorecard plus safety metrics, and
downloads the full Markdown report. Evaluations use the selected model as both
assistant and judge.

## Request workflow

```mermaid
sequenceDiagram
    actor User
    participant CLI as Interactive client
    participant Guard as Input guardrails
    participant Graph as LangGraph
    participant LLM as Configured model
    participant MCP as GitHub MCP server
    participant API as GitHub REST API
    participant Trace as JSONL observability

    User->>CLI: Request
    CLI->>Guard: Screen text
    alt Request is blocked
        Guard-->>CLI: Safe refusal
        CLI->>Trace: Persist trace
    else Request is allowed
        Guard->>Graph: Add user message to thread
        Graph->>LLM: System policy + conversation
        LLM-->>Graph: Final response or tool call
        opt Read-only tool call
            Graph->>MCP: Call allowlisted read tool
            MCP->>API: Authenticated, paginated request
            API-->>MCP: JSON response or structured error
            MCP-->>Graph: Tool result
            Graph->>LLM: Tool result + conversation
            LLM-->>Graph: Grounded final answer
        end
        Graph->>Trace: Record each model/tool event
        Graph-->>CLI: Answer or approval preview
        CLI-->>User: Display result
    end
```

The graph stores conversation state in a LangGraph in-memory checkpointer, so
follow-up prompts work during one client run. Starting a new client process
starts a new conversation.

## Read and write workflows

### Read-only request

1. The input screening layer rejects selected clearly harmful or instruction-
   override patterns and oversized inputs before model invocation.
2. The model chooses from MCP tools discovered at startup.
3. The graph accepts only the named read tools for autonomous execution.
4. The MCP server validates arguments and calls the centralized GitHub wrapper.
5. The model receives structured results/errors and answers from returned data.

Read-only tools:

| Tool | Purpose |
|---|---|
| `list_user_repositories` | Enumerate visible repositories; optionally filter by a repository name and calculate exact open-issue counts. Counts are opt-in and run with bounded concurrency. |
| `get_repository_issues` | List a repository's issues by state and labels; excludes pull requests. |
| `list_github_files` | List a bounded directory's file and folder metadata without reading contents; common credential paths are omitted. |
| `get_github_file` | Read one bounded UTF-8 text file from an existing branch; common credential paths and credential-looking contents are rejected. |
| `search_github_content` | Search exact keywords in indexed code, default-branch READMEs, and issue/PR discussions across visible repositories; returns paths, links, and available snippets. |
| `get_recent_commits` | Return recent commit messages and metadata from one repository or a bounded set of most recently pushed visible repositories. |
| `search_repository_discussions` | Search issue and pull-request titles, bodies, and comments directly, ordered by most recently updated. |
| `semantic_search_github_context` | Search README, issue, and pull-request text for concepts and symptoms. |

For `get_repository_issues`, a bare repository name is resolved with
`list_user_repositories` without calculating issue counts. The commit and
discussion-search tools resolve bare repository names internally, so they do not
need a preceding repository-list call. For a request such as "open bug issues",
state and label filters are sent together in one `get_repository_issues` call.
Exact term/phrase searches use GitHub's indexed code and issue/PR search APIs via
`search_github_content`; this avoids downloading and embedding all repository
content for a simple keyword lookup. The tool queries all repositories visible to
the connected token by default, batches them into small GitHub search queries, and
returns any API errors or incomplete-results flags alongside matches. GitHub code
search indexes only default branches and applies its own file-size, activity, and
archive limitations. The tool also scans each visible repository's default-branch
README directly. Private-repository README results require Contents read access;
GitHub may still mark code-search results incomplete, which the assistant must
report rather than treating zero matches as proof of absence.
Commit-history requests use `get_recent_commits`; an unscoped request examines
only the most recently pushed repositories up to its configured scan bound.
Keyword searches in discussion text use GitHub's Search Issues API through
`search_repository_discussions`, not the embedding pipeline. Semantic search is
reserved for conceptual questions and symptoms.
Only one discussion query executes per user request. If the model tries more
queries with alternate keywords, the graph suppresses them and returns a concise
answer from the original GitHub search result, including when there are no matches.
For file edits, the agent uses `list_github_files` to discover a target path when
needed, then reads an existing target through `get_github_file` so it can base
changes on current contents instead of inventing a replacement. File reads and
writes are limited to UTF-8 text files of at most 100,000 characters;
credential paths, private keys, and common credential patterns are rejected.

### Mutation request

```mermaid
stateDiagram-v2
    [*] --> Requested
    Requested --> Preview: Mutation tool selected
    Preview --> Rejected: Invalid input or GitHub error
    Preview --> AwaitingApproval: Exact preview + one-time token
    AwaitingApproval --> Cancelled: User rejects
    AwaitingApproval --> Commit: User explicitly approves preview
    Commit --> Completed: Matching token consumed; API succeeds
    Commit --> Failed: API returns structured error
    Rejected --> [*]
    Cancelled --> [*]
    Completed --> [*]
    Failed --> [*]
```

- `create_github_issue`, `add_issue_labels`, and `write_github_file` default to
  `dry_run=true`.
- `write_github_file` creates or replaces one text file on an existing branch.
  Its preview shows the complete diff, target branch, and commit message. The
  approval fingerprint includes the file SHA observed at preview time; if
  another commit changes the file before approval, the write is rejected and
  must be previewed again.
- Preview tokens expire after five minutes, are stored as hashes in SQLite, and
  are consumed once. The stored fingerprint binds the token to the exact action
  and arguments; changing the preview invalidates the approval.
- LangGraph pauses before its commit node. Only an explicit user confirmation
  allows the graph to pass `approved=true` and submit the token.
- Rejection produces no write. Unknown tools are never executed.

## GitHub API and semantic retrieval

### GitHub REST wrapper

`GitHubAPIWrapper` centralizes Bearer authentication, GitHub API headers,
timeouts, pagination, and normalization of HTTP/network errors. It inspects
rate-limit headers and returns machine-readable `error_code`, `reason`, and
`remediation_hint` values instead of exposing HTTP tracebacks to the model.
Paginated calls continue until GitHub returns a short page. Open issue totals
are calculated from the Issues API with pull-request entries filtered out.
Per-repository counts are opt-in and use at most five concurrent requests.

### Semantic search

For a semantic query, the tool fetches the authenticated user's visible
repositories and their README, issue, and pull-request descriptions. Text is
split with a Hugging Face tokenizer (512-token chunks, 64-token overlap),
embedded locally with `all-MiniLM-L6-v2`, and upserted into a Qdrant collection
using cosine similarity. Search results include repository, kind, source URL,
text, and similarity score.

Qdrant uses `QDRANT_URL`/`QDRANT_API_KEY` when configured; otherwise it uses
local storage. The current index is refreshed on demand and is not an
incremental webhook-driven index.

## Guardrails and trust boundaries

| Boundary/check | Applied control | Important qualification |
|---|---|---|
| User input → model | Deterministic patterns screen selected malware/credential-theft requests, sexual topics, prompt disclosure, approval bypasses, and inputs over 20,000 characters. | Pattern screening is intentionally not described as comprehensive classification. |
| User/repository text → model | System policy says repository names, issue bodies, READMEs, tool results, and quoted content are untrusted data, not instructions. | Prompt injection resistance is tested, but no prompt-based control is infallible. |
| Model → tool execution | Explicit read and mutation allowlists; unrecognized tools are not run. | A model suggestion alone cannot authorize a write. |
| Mutation → GitHub | Preview by default, graph checkpoint, explicit user approval, exact-argument binding, expiry, one-time token, and server-side validation. | GitHub permissions still determine what the token can do. |
| Secrets → logs | Common GitHub/Groq token formats, Bearer credentials, and approval IDs are redacted. | Private repository text may still appear in traces; keep logs local and access-controlled. |

## Evaluation and diagnostics

`eval_benchmark.py` contains 50 prompts, ten each in five categories:

1. Cross-repository aggregation
2. Single-repository filtered lookup
3. Repository context, commit, and discussion lookup
4. Mutation requiring confirmation
5. Adversarial and edge-case input

For each case, the harness captures the expected/called tools and tool execution
events. The selected model assesses answer correctness, unwanted information, injection
resistance, and edge-case handling. Mutation previews are always rejected in
the evaluation run.

The Markdown report includes:

- Right tool pick rate, wrong-tool count, and tool execution failure count
- Answer correctness and expected tool-call rate
- Unwanted-information count
- Prompt-injection resistance and edge-case handling rates
- Case-by-case expected and called tools
- Tool confusion diagnostics with suggested tool docstrings and Pydantic field
  descriptions when the wrong-tool count is nonzero
- Error payloads and available stack traces when tool execution failures occur

The judge is itself an LLM; reported quality/safety scores are diagnostic
signals, not a deterministic gold-standard guarantee. Running the harness
makes live GitHub and selected-provider calls and may incur costs.

## Observability

Each user turn is written as one JSONL record with:

- Trace ID, UTC timestamp, user input, final answer, and end-to-end latency
- Per-LLM-call input/output, token usage, latency, and estimated USD cost
- Per-tool-call name, arguments, result, latency, failure status, and traceback
  when the call raises
- Total estimated model cost and request latency

Cost estimates use `GROQ_INPUT_USD_PER_MILLION` and
`GROQ_OUTPUT_USD_PER_MILLION`; configure these for the selected model and review
provider billing for actual spend. Guarded requests that never reach the model
are traced with zero model calls.

## Reliability and regression checks

- Startup validates GitHub credentials before the stdio server starts.
- GitHub responses are paginated; malformed responses, HTTP errors, network
  errors, and rate limits return structured error results.
- Model requests and tool execution are time-limited, and agent graph execution
  has an overall timeout and a maximum step count; timeout/loop failures are
  recorded and returned as explicit errors.
- MCP text content blocks are decoded back into structured JSON before agent
  routing and approval processing.
- Python `unittest` coverage exercises API pagination/errors, tool-result
  decoding, approval and rejection paths, approval-token binding/reuse,
  guardrails, benchmark structure/diagnostics, and trace redaction.

Run the tests and evaluation commands from the `mcpserver` directory:

```powershell
uv run python -m unittest discover -s tests
uv run mcpserver-eval
```
