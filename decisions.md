# Technical decisions

This document explains the main design choices in the GitHub AI Assistant,
the alternatives considered, and the trade-offs that remain. The project is a
local-first reference application, not a hosted multi-tenant service.

## 1. Expose GitHub capabilities through MCP

**Decision:** Implement GitHub operations as typed tools in a FastMCP server and
connect the agent to them over MCP stdio.

**Why:** MCP provides a standard boundary between the model client and tools.
The GitHub API integration can be discovered and reused by MCP-compatible
clients instead of being coupled to one model SDK or one chat interface.
Pydantic-backed tool schemas also make arguments explicit and validate inputs
before a request reaches GitHub.

**Alternatives considered:** Calling GitHub directly from the model client
would be simpler initially, but would couple orchestration to the GitHub
implementation and make reuse harder. A custom tool protocol would add
maintenance without providing the interoperability of MCP.

**Trade-off:** The client and MCP server are separate processes, so the
adapter, stdio lifecycle, and serialization add complexity. That boundary is
useful here because it makes tools independently discoverable and keeps API
details out of the web UI.

## 2. Use LangGraph for explicit control flow

**Decision:** Use a LangGraph state machine to route model tool calls, manage
conversation state, pause for approvals, and enforce request limits.

**Why:** A plain model/tool loop leaves important decisions implicit. The graph
makes read-only execution, mutation previews, approval, and commit separate
steps. It also provides a place to reject unknown tools, enforce timeouts and
step bounds, and resume a request after a user decision.

**Alternatives considered:** A hand-written loop or a simple agent executor
would have less setup, but would make the pause/resume and approval lifecycle
harder to inspect and test. A workflow engine or durable external graph store
would be more appropriate for distributed, long-running production jobs, but
would be excessive for this local application.

**Trade-off:** The current checkpointer is in memory. Active conversations
cannot be continued after restarting the server, so this is not presented as
durable multi-user conversation infrastructure.

## 3. Make writes approval-gated in code, not just in prompts

**Decision:** Treat issue creation, label changes, and repository file writes
as mutations. Show a preview, pause the graph, and commit only after explicit
approval of the exact action. File previews include a full diff, target
branch, and commit message. The server validates and consumes a short-lived,
one-use approval token; only its hash is stored in SQLite.

**Why:** A prompt asking the model to “be careful” is not an authorization
boundary. Separating preview from commit means a model-generated tool call
cannot itself authorize a GitHub change. Binding approval to the preview
prevents approving one action and then submitting altered arguments. For file
edits, binding the observed file SHA also prevents silently overwriting a
concurrent update.

**Alternatives considered:** Automatic writes with a system-prompt restriction
or a generic yes/no confirmation would be simpler, but neither robustly binds
consent to the specific mutation.

**Trade-off:** The user must take an extra step, and an approval can expire.
That friction is intentional because repository changes have side effects.

## 4. Separate exact search from semantic retrieval

**Decision:** Use GitHub's search APIs for literal keywords and phrases, with
a direct scan of visible repositories' default-branch READMEs. Use semantic
retrieval for conceptual questions and symptoms.

**Why:** Exact matching and semantic similarity solve different problems.
GitHub's code and issue search can locate literal terms and return source
links; embedding every repository just to find a known word is slower and
less precise. Conversely, a query such as “where did we discuss a TLS
handshake failure?” may not share the same words as the relevant text, which
is where semantic retrieval helps.

**Alternatives considered:** Using embeddings for every query adds latency
and can rank conceptually similar text above an exact match. Using only
keyword search cannot reliably find paraphrases or related concepts.

**Trade-off:** GitHub code search indexes only eligible content and can report
incomplete results. It has default-branch, file-size, activity, and archive
limitations. The app preserves and reports those incomplete-result signals;
zero indexed matches must not be presented as proof that no source match
exists. README scanning also requires read access to private repository
contents.

## 5. Use local embeddings with Qdrant for the RAG path

**Decision:** Embed README, issue, and pull-request text with
`all-MiniLM-L6-v2`, split it into overlapping chunks, and search vectors in
Qdrant using cosine similarity. Qdrant can use local storage or a configured
remote instance.

**Why:** A compact local embedding model avoids sending repository text to a
separate embedding provider and avoids embedding API charges. Qdrant provides
a focused vector-search interface and supports both a simple local setup and
a remote deployment without changing the retrieval API.

**Alternatives considered:** Keyword search alone is weak for paraphrases.
Hosted embeddings may offer different quality or operational characteristics,
but add a provider dependency, network calls, and potential cost. A custom
vector index would mean maintaining functionality already provided by
Qdrant.

**Trade-off:** Local embedding inference consumes CPU and the first run may
need to download the model. The current index is refreshed on demand rather
than maintained incrementally with webhooks, so semantic search may take
longer and can become stale between refreshes.

## 6. Centralize GitHub REST access in an async client

**Decision:** Route GitHub REST requests through one asynchronous HTTPX
wrapper that owns authentication headers, pagination, timeouts, rate-limit
handling, and structured error responses.

**Why:** A single client keeps API behavior consistent across tools. Async
requests allow independent repository lookups to run concurrently, while
pagination avoids silently omitting results after GitHub's first page.
Structured errors give the agent a remediation hint instead of an opaque
traceback.

**Alternatives considered:** Calling HTTPX independently in each tool would
duplicate authentication and error handling. A synchronous client would be
simpler for a command-line-only program but would block the async agent and
web request path during network I/O.

**Trade-off:** GitHub's APIs have different search and pagination semantics,
so a wrapper cannot eliminate service-side limits. Concurrency is bounded,
and callers still need to handle incomplete results and rate limits honestly.

## 7. Keep model providers configurable

**Decision:** Use Groq as the default provider and allow the user to select a
Groq model or configure a provider compatible with the OpenAI Chat
Completions API.

**Why:** A configurable provider avoids making the application dependent on a
single model vendor and lets users compare available models with their own
credentials and endpoints.

**Alternatives considered:** Hard-coding a single model would simplify setup
but limit experimentation and make provider outages or policy changes harder
to work around. Implementing every provider-specific SDK would increase
integration and testing surface.

**Trade-off:** OpenAI-compatible APIs are not perfectly interchangeable.
Tool-call behavior, context limits, model quality, latency, and pricing still
vary. Cost is an estimate based on configured rates, not a billing record.
Provider credentials entered in the web UI are held in server memory and are
not written to disk by the app.

## 8. Choose a small FastAPI and browser interface

**Decision:** Serve the application with FastAPI and use plain HTML, CSS, and
JavaScript for the browser UI.

**Why:** The project is centered on agent behavior and GitHub integrations,
not on a frontend build system. A small UI makes the chat, GitHub account
linking, model selection, cancellation, approval, history, and evaluation
features usable without adding a separate frontend runtime or CDN dependency.

**Alternatives considered:** A larger SPA framework can help with complex
client-side state and large teams, but would introduce a build pipeline and
more dependencies for this project's current UI.

**Trade-off:** Plain JavaScript is intentionally lightweight, but may be
harder to extend as the UI grows. The service defaults to localhost and is
documented as a local reference app, not a production multi-tenant deployment.

## 9. Use layered safeguards and treat repository content as untrusted

**Decision:** Combine input screening, a system policy, tool allowlists,
argument validation, structured errors, and explicit approval for mutations.
Treat repository names, issue bodies, READMEs, and tool output as untrusted
data rather than instructions.

**Why:** No single prompt or filter can reliably control every model action.
Independent layers reduce the chance that malicious or malformed content
causes an unsafe action, while the graph keeps authorization decisions
outside the model.

**Alternatives considered:** Prompt-only safety is easy to add but does not
enforce tool permissions. A full content-classification service could add
another layer, but would add operational cost and its own false-positive and
false-negative risks.

**Trade-off:** Pattern-based screening is deliberately limited and can miss
novel phrasing or reject benign requests. These controls are defense in depth,
not a guarantee that every harmful or adversarial prompt will be detected.

## 10. Add evaluation and observability as engineering tools

**Decision:** Maintain a 50-case benchmark across five categories and record
per-request JSONL traces with model/tool events, latency, token usage,
estimated cost, and final answers.

**Why:** Tool choice, answer grounding, safety behavior, and edge cases need
to be inspected—not inferred from a successful HTTP response. The benchmark
compares expected and selected tools and uses a model judge for natural
language qualities. Traces help investigate slow or incorrect requests and
explain where time and estimated model cost were spent.

**Alternatives considered:** Manual spot checks are quick but inconsistent.
Purely exact-match tests cannot assess paraphrased answers or unwanted
information. A hosted observability platform could offer dashboards, but
would add infrastructure and transmit trace data outside the local app.

**Trade-off:** The model judge is itself probabilistic, so evaluation scores
are diagnostic signals, not deterministic proof of quality. Local traces may
contain private repository text even when common credential formats are
redacted; protect the log files and do not treat redaction as a substitute
for access control.

## 11. Keep dependencies and setup manageable with `uv`

**Decision:** Declare Python dependencies and runnable commands in
`pyproject.toml` and use `uv` for environment and project commands.

**Why:** One project manifest makes the supported Python version, runtime
dependencies, and command entry points visible in one place. `uv` keeps
installation and execution straightforward for local development.

**Alternatives considered:** A manually maintained requirements file plus
separate shell scripts can work, but splits project metadata and commands
across files. A larger packaging or deployment stack is not needed for this
local application.

**Trade-off:** Local development is simple, but production deployment still
requires explicit decisions about secret management, persistent state,
logging retention, GitHub token scope, and multi-user isolation.
