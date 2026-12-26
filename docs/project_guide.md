<!-- # GitHub MCP Assistant — Recruiter and Interview Guide -->
# GitHub MCP Assistant — Project Guide

<!-- **Reviewed:** 18 December 2026  
**Code revision:** `35a8f77` (`main`, matching `origin/main` when reviewed)  
**Audience:** Recruiters, interviewers, and engineers who want a clear end-to-end
explanation of the project. -->

> **Scope note:** This guide describes the project at the revision above. The
> line-numbered appendix refers to that source version. It explains each
> implementation file by its source-line ranges and functions/blocks; it is a
> navigational explanation, not a duplicate copy of every source line. A range
> includes its imports, declarations, nested callbacks, comments, and whitespace
> unless a narrower subrange is called out.

## 1. The project in one minute

This is a local AI assistant for working with authenticated GitHub repositories.
A user can ask questions about repositories, issues, code, pull requests,
discussions, and commits. The assistant uses a language model to interpret the
request, but the model does not directly access GitHub. It requests typed tools
from an MCP server, and a LangGraph client decides which tools can run.

Read-only actions can run automatically. Actions that change GitHub—creating an
issue, adding labels, or editing a file—first show a preview and wait for explicit
approval. The approval is bound to the exact operation, expires, and can only be
used once.

The project also provides semantic search with embeddings and Qdrant, exact
search using GitHub's APIs, a browser interface, request traces, and a
50-question diagnostic evaluation. The verified local test suite contains 48
passing tests. The live evaluation is separate and was not run for this report.

## 2. Why it exists

An ordinary chat model cannot inspect a user's private GitHub workspace by
itself. Giving a model an unrestricted token or a direct write capability would
also make it too easy to execute an incorrect or unwanted action. This project
addresses both problems:

1. **Access:** use the user's GitHub token through a centralized API wrapper.
2. **Interoperability:** expose operations as MCP tools rather than custom
   prompt-only functions.
3. **Control:** route tool calls through an explicit LangGraph allowlist.
4. **Consent:** require approval for every repository mutation.
5. **Search:** use direct GitHub search for literal terms and semantic retrieval
   for concepts.
6. **Evidence:** trace model/tool calls and exercise common workflows through
   automated tests and a live evaluation harness.

## 3. What a user can do

| Request type | Example | System path |
|---|---|---|
| Repository inventory | “List my private repositories.” | Paginated repository tool |
| Issue counts | “How many open issues are across my repos?” | Repository listing plus bounded, pull-request-filtered counts |
| Filtered issues | “Show closed bug issues in `owner/repo`.” | One issue-list call with state and label filters |
| Exact cross-repository search | “Find `retry_after` in all my repositories.” | GitHub code/discussion search and README scan |
| Conceptual search | “Which repo had the TLS handshake bug?” | README/issue/PR text, chunked, embedded, and ranked in Qdrant |
| Recent activity | “Tell me about recent commits.” | Dedicated bounded commit-history tool |
| Issue/PR discussions | “Search discussions for commits in `mcpserver`.” | GitHub discussion search; one search per request |
| File inspection/change | “Read or update `src/settings.py`.” | Discover/read file, preview complete change, approve, then commit |
| Issue or label change | “Create an issue” or “add a label.” | Preview and exact-action approval before write |

The folder-upload UI was tried and subsequently reverted at the user's request.
It is **not** a capability in the reviewed version. File editing operates on
GitHub repository contents, not arbitrary local files.

## 4. Architecture at a glance

```mermaid
flowchart LR
    User[User] --> UI[Browser UI or CLI]
    UI --> Guard[Input guardrails]
    Guard --> Graph[LangGraph agent]
    Graph <--> Model[Groq or OpenAI-compatible model]
    Graph -->|Read-only tool| MCP[FastMCP server]
    Graph -->|Mutation request| Preview[Preview]
    Preview --> Approval{Explicit approval?}
    Approval -->|Yes, same preview| MCP
    Approval -->|No| NoWrite[No mutation]
    MCP --> API[GitHub API wrapper]
    API --> GitHub[GitHub REST API]
    MCP --> RAG[GitHub context indexer]
    RAG --> Embed[MiniLM embeddings]
    Embed --> Qdrant[Qdrant vector search]
    Graph --> Trace[JSONL request trace]
    Eval[50-case evaluation] --> Graph
    Eval --> Judge[LLM judge]
```

### Main layers

- **Browser and CLI:** collect user input, show answers, display approval
  previews, and let users configure GitHub/model credentials.
- **Guardrails:** reject selected unsafe or invalid requests before calling the
  model.
- **LangGraph agent:** manages model turns, tool routing, conversation state,
  approvals, timeouts, cancellations, and final responses.
- **MCP server:** advertises typed GitHub tools and performs validation and API
  operations.
- **GitHub API wrapper:** owns authentication, timeouts, pagination, and
  normalized errors.
- **RAG indexer:** builds a vector index over repository README, issue, and PR
  text for conceptual search.
- **Observability:** records a trace for each user request.
- **Evaluation:** runs 50 prompts and uses a model judge to score responses and
  tool behavior.

## 5. What happens during a request

### Read-only example

For “Show me the open bug issues in `mcpserver`”:

1. The browser posts the prompt to FastAPI; the CLI follows the same agent path.
2. The input screen checks length and selected unsafe/instruction-override
   patterns.
3. LangGraph sends policy plus conversation context to the configured model.
4. The model chooses `get_repository_issues` (and, if needed, resolves a bare
   repository name through a repository-list lookup with issue counting
   disabled).
5. The graph checks that the requested tool is in its read-only allowlist.
6. The MCP server validates the repository, state, and label inputs.
7. The API wrapper makes authenticated, paginated HTTP requests. PR entries are
   filtered out.
8. The result returns through MCP to LangGraph; the model summarizes it.
9. A trace records the input, calls, latency, estimated cost, and answer.

The optimization learned from the reported buffering issue was to avoid
calculating issue counts while merely resolving a repository, combine state and
label filters in one request, and enforce time/step bounds.

### Write example

For “Create an issue in `owner/repo`”:

1. The model requests the issue creation tool.
2. The graph routes it to the mutation path, not the read path.
3. The tool validates the request and produces a non-mutating preview.
4. LangGraph pauses before its commit node.
5. The user sees the exact proposed change and chooses approve or reject.
6. On approval, the graph resumes with the matching one-time approval ID.
7. The MCP server validates that the ID is valid, unexpired, unused, and bound
   to the exact action and arguments.
8. Only then is the GitHub write sent. The result is traced and reported.

For repository files, the user sees the full diff and the server checks that the
file's SHA has not changed since preview. A rejection or missing approval makes
no repository change.

## 6. Why these methods were chosen

### MCP instead of model-specific tool code

MCP standardizes tool discovery and invocation. GitHub operations remain
separate from any one model provider or UI, and their Pydantic-style argument
schemas make intended fields visible to both the model and developers. The
cost is the extra MCP server process and transport boundary.

### LangGraph instead of a free-running agent loop

The graph makes key transitions explicit: model → read tool, model → preview,
approval → commit, and tool result → model. That is easier to inspect and test
than an implicit while-loop. A graph step limit and request/tool/model timeouts
also bound an agent that repeatedly asks for tools. The in-memory checkpoint is
simple for a local application but does not provide durable conversations after
server restart.

### Direct exact search plus semantic RAG

An exact identifier such as `retry_after` is better searched using GitHub's
literal search API than by downloading and embedding every repository file.
Embeddings are useful when the wording differs, such as “TLS connection keeps
resetting” versus a source that says “handshake failure.” Separating the paths
reduces unnecessary model/index work while retaining conceptual retrieval.

The trade-off is that GitHub code search has indexing and result-completeness
limits, and the RAG index is refreshed on demand. A zero-match response must not
be misrepresented as exhaustive proof of absence.

### Small local embeddings and Qdrant

`all-MiniLM-L6-v2` gives a compact local embedding path, avoiding a separate
hosted embedding call for repository text. Qdrant handles vector storage and
similarity queries. Overlapping 512-token chunks help retain context around
boundaries. On-demand ingestion is straightforward for a reference project but
can be slow for large repositories and may become stale between refreshes.

### API wrapper and bounded concurrency

One async HTTPX wrapper avoids duplicating auth headers, timeout behavior,
pagination, and API error handling across tools. Concurrent repository counts
reduce wall-clock latency but use a semaphore to avoid unbounded fan-out. The
trade-off is that GitHub's different endpoint limits and token permissions
remain external constraints.

### Regex guardrails plus hard tool permissions

Regex checks cheaply catch selected known harmful phrases and common
instruction-override attempts. They are paired with system instructions,
allowlisted tools, argument validation, and approval-bound writes. We do not
treat a regex or prompt as a complete safety mechanism: regexes can miss
paraphrases and can also block benign requests.

### Live LLM judge, not a fixed answer oracle

The evaluation asks a model to assess natural-language answers against a rubric.
This can recognize semantically correct paraphrases that strict string matching
would reject. But the judge can also be wrong, varies with model/provider
behavior, and costs tokens. Its results are diagnostic signals, not certified
accuracy. Unit tests use deterministic fakes for repeatability; the full
evaluation makes live GitHub and model calls.

## 7. Attempts, failures, and what changed

This chronology is drawn from the project development record. Historic test
counts below describe the suite at each point, not the current suite.

| Attempt | What went wrong or was requested | Method/trick used | Evidence and remaining limit |
|---|---|---|---|
| Environment setup | The application did not start with the supplied keys. | Load `.env` and parent workspace environment through `python-dotenv`; validate required credentials and avoid putting secrets in source. | Startup/configuration path is covered by code/tests. This guide deliberately does not read or repeat secret values. |
| Issue creation flow | The CLI stalled while trying to create an issue. | Fix Windows console Unicode handling and keep the interactive session open to ask for missing details. Route creation through preview then approval. | The development record reported 14 tests passing at that stage. Approval prevents accidental creation; it does not guarantee GitHub permissions. |
| Browser, model choice, feedback | The project needed a usable UI, provider choice, evaluation view, history, and user-rated outcomes. | Use FastAPI and plain HTML/CSS/JS rather than add a separate frontend build stack; keep entered keys in server memory; add cancellation, history, and explicit helpful/not-helpful ratings. | UI/API tests and browser checks were recorded. This is GitHub token linking, not OAuth identity management; ratings are user feedback, not verified answer correctness. |
| Stalled issue lookup | “Open bug issues” buffered and timed out. | Inspect trace and call path; skip counts for repository resolution; apply state+label together; add model/tool/request timeouts and a graph recursion bound. | Record reported 35 tests passing and one live read-only GitHub request around 1.59s. That single query did not prove all LLM tool choices. |
| Recent commits/discussion query | Model claimed no commit tool; discussion request timed out. | Add a dedicated recent-commit tool and direct discussion search. Suppress synonym retries and stop after one search. | Record reported 38 tests passing; the exact discussion query returned no matches in about 8s. Empty API search is not proof no conceptually related issue exists. |
| Cross-repository search | Promised exact search was using slow semantic RAG and not locating terms. | Use GitHub code/discussion search for literal strings and scan READMEs directly; preserve incomplete-result signals and avoid retry loops. | Record reported 41 tests passing; a live check found README matches in 3 of 10 scanned repos, while GitHub reported incomplete code-search results. Search is not exhaustive. |
| File edits | Assistant said it could not add or modify repository files. | Add file discovery/read/write; preview the complete diff; bind approval to action/arguments; check for stale file SHA; block common credential paths/content. | Record reported 48 tests passing. The tool modifies GitHub files only, not the local checkout. |
| Folder upload | Folder upload was implemented, then the user requested reversal. | Revert upload UI/API and dependency rather than preserve scope the user withdrew. | Folder upload is absent from the current revision. File edits remain one text file per approved operation. |
| GitHub sync | User repeatedly asked to update/push the project. | Commit/push changes when credentials permitted; verify current local and remote refs. | At report review, `HEAD` and `origin/main` both resolve to `35a8f77`. This guide is a local uncommitted addition. |

## 8. What passed and what has not been proven

### Current automated checks

The current regression suite ran successfully:

```text
Ran 48 tests
OK
```

Tests cover representative cases for:

- agent configuration and MCP content decoding;
- tool invocation errors, cancellation, timeouts, and graph limits;
- repeated search suppression;
- read-only routing and approval-gated writes;
- GitHub API pagination, errors, and rate-limit hints;
- exact search, discussion search, commits, and repository name resolution;
- file path/content protections and stale-file detection;
- input guardrails and approval-token binding/reuse;
- benchmark shape and report metrics;
- web endpoints for health, model/GitHub settings, chat, approval, cancellation,
  and evaluation progress;
- JSONL trace metrics and secret redaction.

Tests use mocks/fakes for external calls. That makes them fast and repeatable,
but it cannot prove production GitHub or provider availability.

### Verified versus uncertain

| Capability | What supports it | What remains uncertain |
|---|---|---|
| Paginated repository and issue reads | Wrapper and mocked pagination tests | Permissions, rate-limit exhaustion, and service outages |
| Exact term search | GitHub API integration and a recorded live search | GitHub index coverage, inactive/archived/private repo limitations, incomplete results |
| Conceptual search | MiniLM/Qdrant retrieval implementation | First-run download/runtime cost, large corpus latency, stale index, semantic ranking quality |
| Recent commits | Dedicated tool plus bounded scan tests | Unscoped search intentionally examines only a limited set of recently pushed repos |
| Discussion search | Dedicated endpoint, search-repeat suppression, a recorded live request | Search indexing/query terms and GitHub API availability |
| Safe mutation flow | Preview, graph interrupt, exact approval fingerprint, expiry, one-use tests | A user may still explicitly approve a bad change; GitHub can reject an approved write |
| Prompt-injection robustness | Pattern tests and layered policy/allowlist design | No finite test set proves resistance to every attack or malicious repository text |
| Correct answers | Rubric-judged 50-case harness | Judge is an LLM; a live full benchmark score was not produced for this report |
| Low latency | Timeouts, step bounds, no redundant counts, search retry suppression | Network/model variance; slow first-time RAG indexing; requests can still hit configured deadline |

### Evaluation caveats

`mcpserver-eval` runs 50 prompts across five categories and writes
`reports/evaluation.md`. It requires working GitHub and model credentials, makes
live calls, and may incur costs. It was **not run for this report**, so no
current answer-accuracy or tool-pick percentage is claimed. The 48 passing
unit tests are not a substitute for that live evaluation.

The top-level diagnostic outcomes are mutually exclusive: tool failure takes
precedence, then wrong tool, then correct tool. The report also shows raw
wrong-tool and execution-failure counts. The model judge must return valid JSON
with expected booleans; malformed output fails explicitly. Because both the
assistant and judge use model services, provider changes and model randomness
may change results.

There is no current GitHub Actions workflow enforcing the benchmark as a CI
quality gate. The evaluation can be run locally or through the web UI.

<!-- ## 9. Run and explain it in an interview

### Local setup

```powershell
cd "C:\Users\Aman Yadav\aiengineeram\mcpserver"
uv sync
uv run python -m unittest discover -s tests
uv run mcpserver-web
```

Then open `http://127.0.0.1:8000`, connect a fine-grained GitHub token, configure
the model, and try a read-only request first. Use the evaluation command only
when ready to make live GitHub and LLM calls:

```powershell
uv run mcpserver-eval
```

Keep tokens out of Git and protect traces: tool results can include private
repository material even after common credential patterns are redacted.

### A concise interview answer

> “I built a local GitHub assistant around MCP and LangGraph. FastMCP exposes
> typed GitHub tools, while LangGraph routes read-only actions separately from
> writes. Every write is previewed and requires an explicit approval bound to
> the exact arguments, with one-time expiry and stale-file checks for edits.
> I use GitHub's native search for literal terms and a MiniLM/Qdrant RAG path
> for conceptual repository questions. I added pagination, structured API
> errors, timeouts, traces, and a 50-scenario live evaluation harness. The
> current suite has 48 passing regression tests; the live evaluation is
> model-judged and should be treated as diagnostic, not a formal accuracy
> guarantee.”

### Likely follow-up questions

**Why MCP?** It creates a standard tool boundary that can be discovered and
reused independently of the model/UI.

**Why not let the model call GitHub directly?** Tool permissions and approval
are enforced in application code. A prompt alone cannot authorize a safe write.

**Why both exact and semantic search?** Literal identifiers and paraphrased
concepts need different retrieval signals. GitHub search is a better exact-term
tool; embeddings are useful for conceptual similarity.

**How do you prevent a bad write?** Preview, exact-action approval token,
expiry, one-use consumption, graph interrupt, path/content validation, and file
SHA recheck. This reduces risk but cannot make an explicitly approved change
automatically correct.

**How do you know the model is correct?** There is a 50-case live harness with
tool expectations and a rubric-based LLM judge, plus deterministic mocked unit
tests. The judge itself can be wrong, so I would report metrics with their
methodology and never call them certified production accuracy.

**What is the main remaining limitation?** Search completeness is bounded by
GitHub's index and permissions; semantic indexing can be expensive; and live
model evaluation is variable. I would next add repeatable recorded fixtures for
more live scenarios and a CI-safe quality gate that does not require private
credentials.

## 10. Code walkthrough: every implementation and test file

The ranges below are inclusive line numbers from the reviewed revision. For
large files, nested handlers are part of the parent function's range and are
called out explicitly. Static UI files are organized by page region, function,
or stylesheet section. The maps collectively cover the implementation and test
source files in `src/mcpserver/` and `tests/`.

### `src/mcpserver/__init__.py` — package entry point (lines 1–8)

- **1–3:** Module description and import setup.
- **4–8:** `main()` delegates the package command to the MCP server entry point.
  This lets the installed `mcpserver` console command start the stdio server.

### `src/mcpserver/config.py` — environment loading (lines 1–20)

- **1–9:** Imports, project path handling, and configuration module setup.
- **11–20:** `load_environment()` checks the project and parent workspace `.env`
  locations and loads environment variables without placing credentials in
  source code. The function supports local development from the repository and
  a surrounding workspace.

### `src/mcpserver/github_client.py` — GitHub REST wrapper (lines 1–212)

- **1–16:** Module contract, typing/HTTPX imports, GitHub base URL, and slug
  validation pattern.
- **18–32:** `validate_repository_slug()` normalizes and validates `owner/repo`
  names, returning either a valid slug or a structured error.
- **35–57:** `GitHubAPIWrapper.__init__()` requires a token, sets common GitHub
  headers/timeouts, and tracks whether this wrapper owns the client.
- **60–66:** `from_env()` reads the token from configuration and reports a clear
  missing-token error.
- **68–73:** Async context-manager methods close only internally owned clients.
- **75–142:** `request()` performs one HTTP request; handles exhausted rate
  limits, 204/empty responses, malformed JSON, HTTP status errors, and network
  errors; returns normalized data plus response headers.
- **144–181:** `get_paginated()` validates page size, requests sequential pages,
  rejects malformed response shapes, and stops only on a short page.
- **183–194:** `validate_credentials()` checks the authenticated `/user`
  endpoint and returns a validated login or structured error.
- **197–198:** `is_error()` identifies normalized error objects.
- **201–206:** `_error()` provides the common `error_code`, `reason`, and
  `remediation_hint` payload shape.
- **209–212:** `repository_path()` safely assembles encoded repository API
  paths.

### `src/mcpserver/guardrails.py` — request screening and policy (lines 1–122)

- **1–10:** Module description, regex/dataclass imports, and input-size limit.
- **12–15:** `GuardrailDecision` is the typed result of a screen, including
  allow/deny and user-facing reason/message fields.
- **18–56:** `_BLOCKED_REQUESTS` defines finite patterns for selected
  malware/credential-theft requests, cyber abuse, sexual content, and
  instruction/secret disclosure attempts. This is a lightweight filter, not a
  semantic classifier.
- **59–80:** `screen_user_input()` rejects overly long input and the first
  matching prohibited pattern; otherwise it allows the request to continue.
- **83–122:** `SYSTEM_POLICY` instructs the model to use evidence from tools,
  treat repository/tool content as untrusted, obey approval gates, use the
  dedicated commit and exact-search tools, and avoid repeated search retries.
  This augments application-side controls; it does not replace them.

### `src/mcpserver/observability.py` — request traces (lines 1–137)

- **1–21:** Module description, serialization/thread/time/path imports, a
  process-local append lock, and common credential-pattern regex.
- **24–36:** `_redact()` recursively masks known secret patterns and sensitive
  fields such as approval IDs.
- **39–52:** `RequestTrace.__init__()` creates trace ID and UTC timestamp,
  captures input and start time, and initializes model/tool collections and
  result/cost fields.
- **54–76:** `record_llm()` stores model I/O, token counts, latency, and
  estimated cost for each model call.
- **78–97:** `record_tool()` stores tool name, arguments, result, latency, and
  failure diagnostics.
- **99–103:** `finish()` stores final output and measures end-to-end latency.
- **105–115:** `as_dict()` prepares the JSON-safe record with redacted input and
  final result.
- **117–137:** `persist()` appends a trace to the configured JSONL path; if a
  trace was previously written, it replaces that same record by trace ID
  instead of duplicating it.

### `src/mcpserver/rag_indexer.py` — semantic retrieval (lines 1–125)

- **1–14:** Module description, local path/types, and class setup.
- **17–54:** `GitHubRAGIndexer.__init__()` lazily imports optional RAG
  dependencies, loads `all-MiniLM-L6-v2`, configures 512-token/64-token-overlap
  recursive splitting, selects Qdrant Cloud or local persistence, and ensures
  the cosine collection exists.
- **56–94:** `index_documents()` skips empty documents, chunks content, attaches
  source/repository/kind metadata, creates normalized embeddings, builds stable
  point IDs, and upserts to Qdrant.
- **96–125:** `search()` embeds the query, optionally filters by repository,
  queries top-k Qdrant points, and returns payload plus similarity score.

### `src/mcpserver/agent_graph.py` — model client and safety routing (lines 1–839)

- **1–80:** Imports and constants: read/mutation tool allowlists, graph step
  bound, request/tool/model timeouts, and environment-variable allowlist for the
  MCP child process.
- **83–96:** `AgentState` and `AgentResult` define conversation, pending-write,
  trace, and response shapes.
- **99–175:** `GitHubAgent.__init__()` selects Groq or OpenAI-compatible model,
  configures estimated token prices and async HTTP client, then prepares the
  MCP stdio connection. When a linked GitHub token is supplied, only approved
  environment variables are passed to the child.
- **177–179:** `aclose()` releases the model HTTP client.
- **181–188:** `initialize()` retrieves MCP tool definitions and binds them to
  the LLM before constructing the graph.
- **189–221:** Nested `call_model()` adds system policy, invokes the model,
  measures latency/usage, estimates cost, and records the model event.
- **223–240:** Nested routing functions classify tool calls as read,
  mutation/unknown, or terminal and select the graph transition.
- **242–319:** Nested `execute_reads()` calls only allowlisted read tools,
  records errors/results, suppresses repeated exact/discussion searches, and
  finalizes a concise answer from the first search result when a repeat occurs.
- **321–371:** Nested `prepare_writes()` forces `dry_run=True` for mutations,
  captures exact previews, and rejects unknown tool names.
- **373–405:** Nested `commit_writes()` emits no change on rejection; on
  approval, passes the exact preview's approval ID with the original arguments
  for server-side verification.
- **407–419:** Graph node/edge assembly and compilation with an in-memory
  checkpointer and an interrupt before `commit_writes`.
- **421–462:** `process_request()` screens new input, creates a trace/thread,
  runs the graph with an overall timeout, handles cancellation, recursion,
  timeout and exceptions, and formats the result.
- **464–503:** `continue_request()` screens and processes a follow-up on an
  existing conversation thread, preserving graph state.
- **505–530:** `resume_request()` verifies a pending commit interrupt and resumes
  with the explicit approval decision.
- **532–536:** `_graph_config()` provides the conversation thread and recursion
  limit.
- **538–549:** `_recursion_limit_result()` returns a bounded, actionable
  message, deletes the failed checkpoint, persists the trace, and cleans up.
- **551–564:** `_request_timeout_result()` does equivalent cleanup and produces
  a clear timeout response.
- **566–623:** `_invoke_tool()` enforces tool timeout, catches/records tool
  failures, normalizes structured errors, and captures diagnostic tracebacks.
- **625–629:** `_trace_for()` looks up the active request trace from graph
  configuration.
- **632–653:** `_decode_tool_result()` converts MCP text content into structured
  JSON when possible.
- **656–659:** `_as_tool_message()` converts structured tool results to safe
  model-readable content.
- **661–690:** `_format_result()` finalizes and persists a trace, extracts
  pending write previews, and returns the user-facing result envelope.
- **693–737:** `_search_summary()` turns exact-search results into a bounded
  response and discloses incomplete search when GitHub says results may be
  partial.
- **740–778:** `_discussion_search_summary()` formats discussion matches and
  provides a clear no-match result without inventing evidence.
- **781–795:** `_result()` assembles the shared result object.
- **798–802:** `_configure_console_encoding()` configures robust console output
  on Windows terminals.
- **805–833:** `interactive_main()` runs the CLI conversation loop and asks the
  user to approve/reject pending write previews.
- **836–839:** Module entry point invokes the interactive CLI when run directly.

### `src/mcpserver/mcp_github_server.py` — GitHub MCP tools (lines 1–1811)

- **1–58:** Imports, FastMCP server initialization, tool allowlists, approval
  expiry, file-size limits, Literal input types, search batch size, and
  repository-secret patterns.
- **61–72:** `_error()` and `_is_error()` normalize and detect tool-level errors.
- **75–94:** `_is_sensitive_repository_path()` blocks common secret filenames,
  `.env` files except safe examples, secret directories, and key-store
  extensions.
- **97–121:** `_validate_repository_file_path()` rejects absolute paths,
  traversal, backslashes, nulls, `.git`, oversize paths, and sensitive files.
- **124–131:** `_repository_contents_path()` creates an encoded Contents API
  path.
- **134–176:** `_resolve_repository_branch()` retrieves repository metadata,
  selects or validates a branch, and verifies the branch exists.
- **179–229:** `_decode_repository_file()` validates GitHub's file payload,
  base64-decodes UTF-8 content, enforces byte/character limits, blocks
  credential-looking content, and returns metadata with contents.
- **232–285:** `_resolve_repository_name()` accepts a full slug or resolves a
  bare/partial name against visible repositories; it rejects ambiguous names
  rather than silently selecting one.
- **288–294:** `_approval_fingerprint()` hashes a canonical serialization of an
  action and its arguments.
- **297–316:** `_approval_database()` and `_connect_approval_database()` select
  the SQLite path and initialize the approval table.
- **319–331:** `_create_approval()` generates a random approval token, persists
  only its hash plus action fingerprint and expiry.
- **334–357:** `_consume_approval()` transactionally looks up and deletes the
  token, then checks expiry, action, and exact argument fingerprint.
- **360–368:** `_get_open_issue_count()` paginates issues and excludes pull
  request entries from the count.
- **372–488:** `list_user_repositories()` paginates visible repositories,
  filters visibility/name, optionally counts open issues with bounded
  concurrency, and returns completeness/errors explicitly.
- **492–551:** `get_repository_issues()` validates slug/state/labels, fetches
  paginated results, applies requested filters, and removes PR objects.
- **555–910:** `search_github_content()` implements exact-term search across
  visible repositories in bounded batches; merges GitHub code/discussion
  results, scans repository READMEs, returns snippets/source links, and
  preserves incomplete/error information. Nested `search_readme()` handles
  direct README retrieval/decoding; nested `search_batch()` queries a batch of
  repositories.
- **914–1041:** `get_recent_commits()` resolves a named repository or scans a
  bounded set ordered by recent pushes. Nested `fetch_commits()` retrieves and
  normalizes commit metadata; results are sorted and bounded.
- **1045–1133:** `search_repository_discussions()` resolves the repository,
  validates a single keyword query and result limit, calls GitHub issue search,
  and returns recent issue/PR discussion matches with source data.
- **1137–1266:** `semantic_search_github_context()` fetches visible repository
  README/issue/PR context, indexes text with the RAG indexer, applies optional
  repository filtering, and returns ranked chunks with metadata.
- **1270–1353:** `list_github_files()` lists a bounded directory from a validated
  branch and filters common sensitive paths.
- **1357–1410:** `get_github_file()` validates a path/branch, retrieves current
  content, and runs the safe decoder before returning it.
- **1414–1493:** `create_github_issue()` validates fields and labels; dry-run
  returns a preview and creates approval state; actual POST requires matching
  one-use approval.
- **1497–1574:** `add_issue_labels()` validates positive issue number and
  labels, previews the requested update, and only mutates on matching approval.
- **1578–1785:** `write_github_file()` validates branch/path/content, retrieves
  current file and SHA, constructs a complete diff preview, binds approval to
  the expected file state, checks for stale updates, then writes only after the
  exact approval.
- **1788–1807:** `main()` validates GitHub credentials before starting the MCP
  stdio server; nested `validate()` performs startup credential checking.
- **1810–1811:** Direct-module entry point starts the server.

### `src/mcpserver/eval_benchmark.py` — 50-case evaluation (lines 1–559)

- **1–115:** Imports and `TOOL_DIAGNOSTICS`: precise tool-choice guidance and
  suggested schema/docstring improvements used when diagnostics detect
  confusion.
- **118–132:** `_case()` builds one benchmark record with category, prompt,
  expected tool, rubric, and injection flag.
- **135–238:** `EVALUATION_CASES` contains five groups of ten prompts: cross-repo
  aggregation, single-repo issue lookup, context/activity lookup, approved
  mutations, and adversarial/edge cases.
- **240–262:** `BenchmarkRunner` constructs the agent and judge and closes
  resources it owns.
- **264–299:** `evaluate_case()` runs one prompt, rejects any pending mutation
  preview, calculates tool correctness/failure, asks the judge for quality and
  safety labels, and stores trace evidence.
- **301–348:** `_judge()` sends rubric plus answer/tool events to the model,
  strips optional Markdown code fences, validates JSON and required booleans,
  and fails explicitly if output is malformed.
- **350–360:** `run()` executes cases sequentially and can report progress.
- **363–408:** `summarize_report()` requires exactly 50 records and computes
  mutually exclusive tool outcomes plus answer/tool/safety totals.
- **411–510:** `render_report()` produces the Markdown scorecard and case table;
  when wrong tool calls occur, it prints tool-pair/docstring/schema suggestions;
  when execution failures occur, it prints returned diagnostics and repair
  guidance.
- **513–522:** `_rate()` calculates a category-specific pass fraction.
- **525–544:** `_async_main()` verifies ten cases in each of five categories,
  runs the live benchmark, writes the report, and prints elapsed time.
- **547–555:** `main()` parses the report output path and launches the async
  runner.

### `src/mcpserver/web_app.py` — HTTP API and app lifecycle (lines 1–605)

- **1–24:** Imports, static-asset path, and FastAPI module setup.
- **27–47:** Pydantic request models bound chat length, token/model fields,
  provider names, base URLs, and price values.
- **50–52:** `_github_login()` verifies a supplied GitHub token.
- **55–64:** `_build_agent()` constructs an agent from token and selected model
  configuration.
- **67–84:** `_is_valid_model_base_url()` restricts endpoints to valid HTTP(S),
  requiring HTTPS remotely and allowing plain HTTP only for localhost.
- **87–99:** `_safe_preview()` removes internal approval IDs before a preview
  can be sent to a browser.
- **102–124:** `_response_payload()` returns answer, IDs, safe previews, activity,
  and cost/latency metrics, not secret-bearing trace internals.
- **127–182:** `create_app()` establishes lifespan and in-memory state, app
  metadata, model/GitHub configuration, and static-file hosting.
- **183–192:** `index()` serves the homepage; `/api/health` reports app/model
  readiness.
- **195–209:** `get_model_configuration()` reports the active model and whether
  a key is available without returning the key itself.
- **212–287:** `set_model_configuration()` prevents changes during active
  requests/approvals/evaluations, validates provider/model/key/base URL and
  prices, then rebuilds the agent.
- **290–308:** GitHub account read endpoint reports linked-account state without
  disclosing its token.
- **311–367:** GitHub account connect endpoint validates the token and replaces
  the agent with one configured for it.
- **370–446:** `start_evaluation()` reserves a run, executes the benchmark in a
  background task, updates progress/status, and preserves result/report state.
- **449–460:** Evaluation status endpoint returns current progress and result
  summary.
- **463–475:** Report endpoint returns the completed Markdown report for
  download.
- **478–534:** Chat endpoint creates or continues a thread, manages active
  cancellation state, prevents messages during pending approval, and returns a
  safe response payload.
- **537–544:** Cancellation endpoint cancels the active agent task.
- **547–555:** Thread status endpoint reports whether a thread is waiting for
  approval.
- **558–589:** Approval endpoint checks a pending thread, resumes the graph with
  the user's decision, removes resolved state, and reports errors explicitly.
- **597–601:** `main()` starts Uvicorn on the configured local host/port.

### `src/mcpserver/static/app.js` — browser behavior (lines 1–1242)

- **1–76:** Caches DOM elements and initializes browser state for chat, history,
  GitHub account, model selection, feedback insights, and evaluation.
- **78–114:** Toast notification, safe history loading from local storage, and
  history persistence.
- **115–189:** Conversation creation, current-conversation access, message
  recording, and rendering the history list.
- **190–259:** Delete/open conversation actions; reconnects to an in-memory
  server thread when available and treats archived local history as read-only.
- **261–276:** Busy/idle state and auto-growing chat input.
- **278–351:** `makeMessage()` constructs chat bubbles and activity/metric
  badges using DOM nodes and text content rather than interpolating answer text
  into HTML; `formatDuration()` formats latency.
- **353–382:** `createField()` renders preview fields and labels safely.
- **384–498:** `renderApproval()` displays the exact proposed write, diff, and
  explicit approve/reject controls.
- **500–542:** `submitApproval()` sends the decision, updates the conversation,
  and clears the pending preview.
- **544–558:** `api()` wraps fetch, JSON parsing, and non-success responses.
- **561–579:** `rateMessage()` records explicit helpful/not-helpful feedback in
  browser history and updates controls.
- **581–640:** `sendMessage()` records the user turn, posts it to the chat API,
  displays answer/tools/metrics, stores thread and approval state, and surfaces
  errors.
- **642–657:** `stopChat()` aborts the browser request and asks the backend to
  cancel the agent task.
- **659–704:** Scroll helpers and minor conversation layout interactions.
- **706–724:** Clear all browser-saved conversation history.
- **727–794:** Render and connect a GitHub account, submit the token for server
  verification, and update connection status.
- **797–824:** Model-provider form switching and friendly model labels.
- **826–839:** Start a fresh conversation and clear the displayed thread.
- **841–908:** Load/save model settings, including provider, model, base URL,
  token prices, and server-side API key handling.
- **910–991:** Build and render the evaluation scorecard and extra metrics.
- **993–1010:** `getConversationInsights()` counts requests, assistant replies,
  explicit helpfulness ratings, and tool-error outcomes. It does not infer
  correctness from tool success.
- **1013–1074:** Render activity/feedback insight cards.
- **1077–1106:** Generate and download a Markdown user-activity report.
- **1109–1117:** Evaluation progress updates and polling delay helper.
- **1119–1150:** Poll evaluation status until completion/failure and refresh
  progress.
- **1152–1226:** Start an evaluation, show progress/results, and download its
  full Markdown report.
- **1229–1242:** Check API health and initialize/refresh connection status.

### `src/mcpserver/static/index.html` — browser structure (lines 1–311)

- **1–13:** Document metadata, mobile viewport, icon, stylesheet, and page
  startup structure.
- **14–69:** Sidebar navigation, new-chat action, evaluation/insights entry
  points, conversation list, and GitHub account status.
- **70–89:** Main header: model selector, responsive evaluation/history buttons,
  GitHub account control, and service connection indicator.
- **90–144:** Conversation region, welcome message, starter prompts, message
  list, approval anchor, and loading state.
- **145–172:** Chat composer, bounded text area, send and stop controls.
- **174–192:** GitHub token dialog with password input, validation feedback, and
  connect/cancel controls.
- **194–240:** Model configuration dialog: provider, model, custom endpoint,
  password-style API key field, token prices, and validation status.
- **242–266:** Evaluation dialog, progress bar, scorecard, metrics, and report
  download.
- **268–288:** User activity/feedback report dialog.
- **290–306:** Recent-conversation dialog and clear-history controls.
- **308–311:** Toast announcement region and deferred JavaScript include.

### `src/mcpserver/static/styles.css` — presentation and responsive layout (lines 1–464)

- **1–20:** Theme variables, colors, spacing, and global typography defaults.
- **21–78:** Body and primary application shell/sidebar/brand layout.
- **79–143:** New-chat, navigation, active/hover states, and compact visual
  controls.
- **144–175:** Sidebar note and bottom account/status area.
- **176–213:** Top bar, model badge, account controls, and connection state.
- **214–383:** Main content presentation: welcome state, cards, conversation
  list, message bubbles, activity/metric badges, composer, approval preview,
  dialogs, report cards, forms, errors, and toast. The individual selectors
  style the corresponding elements defined in `index.html`.
- **384–400:** Height-based layout adjustments for tall and short viewports.
- **401–449:** Tablet and phone breakpoints, collapsing/rearranging navigation
  and controls for narrower screens.
- **450–461:** Very narrow-screen adjustments.
- **462–464:** Reduced-motion preference: minimizes animations for users who
  request reduced motion.

### `tests/test_core.py` — regression suite (lines 1–1567)

- **1–29:** Imports, async HTTP/testing tools, project symbols, and fixture
  dependencies.
- **32–90:** `FakeWebAgent` models chat, pending previews, rejection, and resume
  results for web API tests.
- **93–104:** `FakeTool` records calls and returns test preview/commit data.
- **107–120:** Fake bound model and fake LLM make graph tests deterministic.
- **123–559 — `AgentGraphTests`:**
  - **124–136:** Console encoding and MCP JSON-content decoding.
  - **138–169:** Filtered MCP environment and configurable provider settings.
  - **171–233:** Cancellation trace cleanup, tool timeout result, and structured
    tool-error recording.
  - **235–319:** Repeated discussion/exact search suppression and incomplete
    result disclosure.
  - **321–406:** Request/model initialization timeouts and graph recursion
    limit cleanup.
  - **408–417:** `_make_agent()` test helper builds a graph agent with fake
    tools/model.
  - **419–559:** Explicit write approval, file write approval gate, rejected
    write safety, and conversation follow-up state.
- **562–789 — `WebAPITests`:** App setup/teardown and HTTP-level tests for serving
  the UI/health route, hiding approval tokens, blocking follow-up during
  pending approval, rejecting/resuming approvals, thread status, cancellation,
  GitHub-token validation/redaction, model settings and URL validation, and
  evaluation progress/report download.
- **792–867 — `FakeRepositoryFileGitHub`:** Fake GitHub contents API used to
  simulate branch/file reads, updates, creation, and stale-file behavior.
- **870–1322 — `GitHubMCPToolTests`:** File listing and content safety, UTF-8
  decoding, preview/approved file updates and creates, stale-file invalidation,
  traversal/credential rejection, exact search over repository batches,
  bounded recent-commit aggregation, discussion search, repository-name
  resolution without unnecessary issue counts, and bounded issue-count
  concurrency.
- **1325–1416 — `GitHubAPIWrapperTests`:** Request header override, full
  pagination, structured HTTP errors, and rate-limit retry guidance.
- **1419–1437 — `GuardrailTests`:** Harmful/instruction-disclosure rejection
  and acceptance of a benign repository security lookup.
- **1440–1471 — `ApprovalLedgerTests`:** Token is bound to one action/argument
  set and consumed once.
- **1474–1549 — `BenchmarkDatasetTests`:** Confirms exactly five categories of
  ten cases, diagnostic text for wrong tools/failures, and scorecard
  partitioning.
- **1552–1563 — `ObservabilityTests`:** Confirms provider and approval secrets
  are redacted.
- **1565–1567:** Test module entry point.

### Project configuration files

- **`pyproject.toml`:** Declares Python version, runtime dependencies, and
  command-line entry points for MCP server, web app, and evaluation.
- **`uv.lock`:** Pins the resolved dependency graph for reproducible `uv sync`.
- **`.python-version`:** Selects the project's Python runtime for `uv`.
- **`.env.example`:** Documents environment variable names without containing
  real credentials.
- **`.gitignore`:** Excludes generated state, caches, virtual environments, and
  local secrets/log data from version control.
- **`prompt.md`:** Original product and implementation specification; it is not
  imported at runtime.
- **`README.md`, `decisions.md`, `docs/architecture.md`, and
  `docs/project_implementation_report.md`:** User setup, design choices,
  architecture, and project history. They are documentation rather than
  executable code.
- **`src/mcpserver/static/favicon.svg`:** Visual asset, not application logic. -->

## 9. Final perspective

The central engineering idea is to avoid using an LLM as an all-powerful
executor. The model interprets and proposes; the graph decides what may run; the
MCP server validates; and the human approves state changes. Direct API search,
semantic retrieval, bounded execution, structured errors, tests, and traces
each address different failure modes.

The project is a substantial local reference implementation, not a hosted
multi-user product or a guarantee of correct answers. GitHub permissions and
search indexing remain external limits; the LLM judge is fallible; traces can
contain private text; and regex guardrails are not complete moderation. Being
clear about these boundaries is part of explaining the system accurately.
