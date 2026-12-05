const conversation = document.querySelector("#conversation");
const welcome = document.querySelector("#welcome");
const messageList = document.querySelector("#message-list");
const approvalAnchor = document.querySelector("#approval-anchor");
const composer = document.querySelector("#composer");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const stopButton = document.querySelector("#stop-button");
const loadingRow = document.querySelector("#loading-row");
const toast = document.querySelector("#toast");
const connectionLabel = document.querySelector("#connection-label");
const newChatButton = document.querySelector("#new-chat");
const historyList = document.querySelector("#history-list");
const historyEmpty = document.querySelector("#history-empty");
const clearHistoryButton = document.querySelector("#clear-history");
const mobileHistoryButton = document.querySelector("#mobile-history-button");
const historyDialog = document.querySelector("#history-dialog");
const historyDialogList = document.querySelector("#history-dialog-list");
const historyDialogEmpty = document.querySelector("#history-dialog-empty");
const historyDialogClearButton = document.querySelector("#history-dialog-clear");
const insightsButton = document.querySelector("#insights-button");
const insightsDialog = document.querySelector("#insights-dialog");
const insightsScorecard = document.querySelector("#insights-scorecard");
const insightsTotal = document.querySelector("#insights-total");
const insightsMetrics = document.querySelector("#insights-metrics");
const githubAccountButton = document.querySelector("#github-account-button");
const githubAccountButtonLabel = document.querySelector("#github-account-button-label");
const githubAccountName = document.querySelector("#github-account-name");
const githubAccountStatus = document.querySelector("#github-account-status");
const githubAccountIndicator = document.querySelector("#github-account-indicator");
const githubDialog = document.querySelector("#github-dialog");
const githubConnectForm = document.querySelector("#github-connect-form");
const githubTokenInput = document.querySelector("#github-token");
const githubConnectSubmit = document.querySelector("#github-connect-submit");
const githubDialogError = document.querySelector("#github-dialog-error");
const modelSettingsButton = document.querySelector("#model-settings-button");
const modelBadgeLabel = document.querySelector("#model-badge-label");
const modelDialog = document.querySelector("#model-dialog");
const modelForm = document.querySelector("#model-form");
const modelProvider = document.querySelector("#model-provider");
const modelNameInput = document.querySelector("#model-name");
const modelBaseUrl = document.querySelector("#model-base-url");
const modelApiKey = document.querySelector("#model-api-key");
const modelKeyHint = document.querySelector("#model-key-hint");
const modelInputPrice = document.querySelector("#input-token-price");
const modelOutputPrice = document.querySelector("#output-token-price");
const modelCustomFields = document.querySelector("#custom-provider-fields");
const modelSubmit = document.querySelector("#model-submit");
const modelDialogError = document.querySelector("#model-dialog-error");
const evaluateButtons = [
  document.querySelector("#evaluate-button"),
  document.querySelector("#evaluation-button-mobile"),
];
const evaluationDialog = document.querySelector("#evaluation-dialog");
const runEvaluationButton = document.querySelector("#run-evaluation");
const evaluationStatus = document.querySelector("#evaluation-status");
const evaluationCount = document.querySelector("#evaluation-count");
const evaluationProgressBar = document.querySelector("#evaluation-progress-bar");
const evaluationResults = document.querySelector("#evaluation-results");
const evaluationScorecard = document.querySelector("#evaluation-scorecard");
const additionalMetrics = document.querySelector("#additional-metrics");
const evaluationError = document.querySelector("#evaluation-error");
const downloadEvaluationButton = document.querySelector("#download-evaluation");

let threadId = null;
let busy = false;
let approvalPending = false;
let activeRequest = null;
let activeEvaluationId = null;
let latestEvaluationId = null;
let toastTimer;
let conversations = [];
let currentConversationId = null;
let viewingArchivedConversation = false;

const HISTORY_STORAGE_KEY = "github-assistant.conversation-history.v1";

function showToast(message) {
  toast.textContent = message;
  toast.classList.add("visible");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toast.classList.remove("visible"), 5200);
}

function loadConversationHistory() {
  try {
    const stored = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!stored) {
      renderConversationHistory();
      return;
    }
    const parsed = JSON.parse(stored);
    if (!Array.isArray(parsed)) throw new Error("Saved conversation history is invalid.");
    conversations = parsed.filter((item) =>
      item && typeof item.id === "string" && Array.isArray(item.messages),
    );
    renderConversationHistory();
  } catch (error) {
    renderConversationHistory();
    showToast(`Could not load saved conversation history: ${error.message}`);
  }
}

function saveConversationHistory() {
  try {
    window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(conversations));
    renderConversationHistory();
    return true;
  } catch (error) {
    showToast(`Could not save conversation history: ${error.message}`);
    return false;
  }
}

function createConversation(title) {
  const id = window.crypto?.randomUUID
    ? window.crypto.randomUUID()
    : `conversation-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const conversationRecord = {
    id,
    title: title.slice(0, 80),
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    thread_id: null,
    messages: [],
  };
  conversations.unshift(conversationRecord);
  currentConversationId = id;
  saveConversationHistory();
  return conversationRecord;
}

function currentConversation() {
  return conversations.find((item) => item.id === currentConversationId) || null;
}

function recordConversationMessage(role, text, activity = [], metrics = null, options = {}) {
  const conversationRecord = currentConversation() || createConversation(text);
  const message = {
    id: window.crypto?.randomUUID
      ? window.crypto.randomUUID()
      : `message-${Date.now()}-${Math.random().toString(36).slice(2)}`,
    role,
    text,
    activity,
    metrics,
    rating: null,
    error: Boolean(options.error),
    created_at: new Date().toISOString(),
  };
  conversationRecord.messages.push(message);
  conversationRecord.updated_at = message.created_at;
  saveConversationHistory();
  return message;
}

function renderConversationHistory() {
  for (const list of [historyList, historyDialogList]) {
    list.replaceChildren();
    for (const conversationRecord of conversations) {
      const row = document.createElement("div");
      row.className = "history-row";
      row.classList.toggle("selected", conversationRecord.id === currentConversationId);
      const openButton = document.createElement("button");
      openButton.className = "history-open-button";
      openButton.type = "button";
      openButton.textContent = conversationRecord.title || "New conversation";
      openButton.title = conversationRecord.title || "New conversation";
      openButton.addEventListener("click", () => {
        if (historyDialog.open) historyDialog.close();
        openSavedConversation(conversationRecord.id);
      });
      const deleteButton = document.createElement("button");
      deleteButton.className = "history-delete-button";
      deleteButton.type = "button";
      deleteButton.setAttribute("aria-label", `Delete ${conversationRecord.title || "conversation"}`);
      deleteButton.title = "Delete conversation";
      deleteButton.textContent = "×";
      deleteButton.addEventListener("click", () => deleteConversation(conversationRecord.id));
      row.append(openButton, deleteButton);
      list.append(row);
    }
  }
  historyEmpty.classList.toggle("hidden", conversations.length > 0);
  historyDialogEmpty.classList.toggle("hidden", conversations.length > 0);
  clearHistoryButton.disabled = conversations.length === 0;
  historyDialogClearButton.disabled = conversations.length === 0;
}

function deleteConversation(id) {
  if (busy || approvalPending) {
    showToast("Finish or cancel the current response before deleting conversation history.");
    return;
  }
  const conversationRecord = conversations.find((item) => item.id === id);
  if (!conversationRecord) return;
  if (!window.confirm(`Delete "${conversationRecord.title || "this conversation"}" from this browser?`)) {
    return;
  }
  conversations = conversations.filter((item) => item.id !== id);
  if (currentConversationId === id) {
    currentConversationId = null;
    threadId = null;
    viewingArchivedConversation = false;
    clearConversation();
  }
  saveConversationHistory();
}

async function openSavedConversation(id) {
  if (busy || approvalPending) {
    showToast("Finish or cancel the current response before opening saved history.");
    return;
  }
  const conversationRecord = conversations.find((item) => item.id === id);
  if (!conversationRecord) return;
  currentConversationId = id;
  threadId = conversationRecord.thread_id;
  viewingArchivedConversation = false;
  messageList.replaceChildren();
  approvalAnchor.replaceChildren();
  welcome.classList.add("hidden");
  for (const message of conversationRecord.messages) {
    makeMessage(message.role, message.text, message.activity || [], message.metrics || null, message);
  }
  renderConversationHistory();
  conversation.scrollTo({ top: conversation.scrollHeight, behavior: "auto" });
  if (threadId) {
    try {
      const state = await api(`/api/threads/${encodeURIComponent(threadId)}/status`);
      if (state.pending_approval) {
        const pending = conversationRecord.pending_approval;
        if (pending?.previews?.length) {
          renderApproval(pending.previews, threadId);
        } else {
          viewingArchivedConversation = true;
          showToast("This saved conversation has a pending approval. Start a new conversation to continue.");
        }
      }
    } catch (error) {
      if (error.status === 404) {
        threadId = null;
        viewingArchivedConversation = true;
      } else {
        showToast(`Could not check saved conversation status: ${error.message}`);
      }
    }
  } else {
    viewingArchivedConversation = true;
  }
  input.disabled = viewingArchivedConversation || approvalPending;
  if (viewingArchivedConversation) {
    input.placeholder = "Saved conversations are read-only. Start a new conversation to continue.";
    showToast("This saved conversation is read-only. Start a new conversation to continue.");
  } else {
    input.placeholder = "Ask anything about your GitHub workspace...";
  }
  growInput();
}

function setBusy(value, label = "Thinking") {
  busy = value;
  sendButton.disabled = value || !input.value.trim() || approvalPending || viewingArchivedConversation;
  input.disabled = value || approvalPending || viewingArchivedConversation;
  stopButton.classList.toggle("hidden", !value || !activeRequest);
  githubAccountButton.disabled = value || approvalPending;
  loadingRow.classList.toggle("hidden", !value);
  const loadingLabel = loadingRow.querySelector(".loading-label");
  loadingLabel.textContent = label;
}

function growInput() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
  sendButton.disabled = busy || !input.value.trim() || approvalPending || viewingArchivedConversation;
}

function makeMessage(role, text, activity = [], metrics = null, savedMessage = null) {
  const row = document.createElement("article");
  row.className = `message ${role}`;
  if (savedMessage) row.dataset.messageId = savedMessage.id;
  if (savedMessage?.error) row.classList.add("message-error");

  const avatar = document.createElement("span");
  avatar.className = role === "assistant" ? "assistant-avatar" : "user-avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = role === "assistant" ? "✳" : "You";

  const content = document.createElement("div");
  content.className = "message-content";
  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  bubble.textContent = text;
  content.append(bubble);

  if (role === "assistant" && (activity.length || metrics)) {
    const meta = document.createElement("div");
    meta.className = "message-meta";
    for (const item of activity) {
      const pill = document.createElement("span");
      pill.className = "activity-pill";
      pill.textContent = item.failed ? `${item.name} · issue` : item.name.replaceAll("_", " ");
      meta.append(pill);
    }
    if (metrics) {
      const stat = document.createElement("span");
      const duration = formatDuration(metrics.latency_ms);
      stat.textContent = [
        `${metrics.llm_calls} ${metrics.llm_calls === 1 ? "model call" : "model calls"}`,
        duration,
        `~$${Number(metrics.estimated_cost_usd || 0).toFixed(4)}`,
      ].join(" · ");
      meta.append(stat);
    }
    content.append(meta);
  }

  if (role === "assistant" && savedMessage && !savedMessage.error) {
    const feedback = document.createElement("div");
    feedback.className = "message-feedback";
    const prompt = document.createElement("span");
    prompt.textContent = "Did this do what you asked?";
    feedback.append(prompt);
    for (const [rating, label, icon] of [
      ["helpful", "Yes, this helped", "👍"],
      ["not_helpful", "No, this missed the request", "👎"],
    ]) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "feedback-button";
      button.textContent = icon;
      button.title = label;
      button.setAttribute("aria-label", label);
      button.setAttribute("aria-pressed", String(savedMessage.rating === rating));
      button.classList.toggle("selected", savedMessage.rating === rating);
      button.addEventListener("click", () => rateMessage(savedMessage.id, rating));
      feedback.append(button);
    }
    content.append(feedback);
  }

  row.append(avatar, content);
  messageList.append(row);
  scrollToLatest();
  return row;
}

function formatDuration(ms) {
  const duration = Number(ms || 0);
  return duration < 1000 ? `${Math.round(duration)} ms` : `${(duration / 1000).toFixed(1)} s`;
}

function createField(label, value) {
  if (value === undefined || value === null || value === "") return null;
  const field = document.createElement("div");
  field.className = "preview-field";
  const name = document.createElement("strong");
  name.textContent = label;
  const content = document.createElement("div");
  content.className = "preview-value";

  if (label === "Labels" && Array.isArray(value) && value.length) {
    const labels = document.createElement("div");
    labels.className = "preview-labels";
    for (const item of value) {
      const badge = document.createElement("span");
      badge.className = "preview-label";
      badge.textContent = item;
      labels.append(badge);
    }
    content.append(labels);
  } else if (label === "Diff" || label === "New content") {
    const diff = document.createElement("pre");
    diff.className = "preview-code";
    diff.textContent = String(value);
    content.append(diff);
  } else {
    content.textContent = String(value);
  }
  field.append(name, content);
  return field;
}

function renderApproval(previews, id) {
  approvalAnchor.replaceChildren();
  const items = Array.isArray(previews) ? previews : [];
  if (!items.length) {
    showToast("The assistant paused, but no preview was returned. Check the server logs.");
    return;
  }
  const card = document.createElement("section");
  card.className = "approval-card";
  card.setAttribute("aria-label", "GitHub change approval");

  const heading = document.createElement("div");
  heading.className = "approval-heading";
  const icon = document.createElement("span");
  icon.className = "approval-shield";
  icon.innerHTML = '<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M10 2.4 16 4.6v4.7c0 3.3-2.2 5.7-6 7.5-3.8-1.8-6-4.2-6-7.5V4.6l6-2.2Z" stroke="currentColor" stroke-width="1.45" stroke-linejoin="round"/><path d="m7.1 9.7 1.9 1.9 4-4.1" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  const titleWrap = document.createElement("div");
  const title = document.createElement("h2");
  title.className = "approval-title";
  title.textContent = items.length > 1
    ? `Review ${items.length} GitHub changes`
    : items[0].tool === "write_github_file"
      ? "Review file change before committing"
      : items[0].tool === "create_github_issue"
        ? "Review issue before creating"
        : "Review label update";
  const subtitle = document.createElement("p");
  subtitle.className = "approval-subtitle";
  subtitle.textContent = "Nothing changes on GitHub until you approve this preview.";
  titleWrap.append(title, subtitle);
  const tag = document.createElement("span");
  tag.className = "approval-tag";
  tag.textContent = "Your approval needed";
  heading.append(icon, titleWrap, tag);
  card.append(heading);

  for (const [index, item] of items.entries()) {
    const preview = item.preview || {};
    const section = document.createElement("div");
    section.className = "approval-change";
    if (items.length > 1) {
      const changeTitle = document.createElement("h3");
      changeTitle.className = "approval-change-title";
      changeTitle.textContent = `Change ${index + 1}: ${item.tool.replaceAll("_", " ")}`;
      section.append(changeTitle);
    }

    let values;
    if (item.tool === "create_github_issue") {
      values = [
        ["Repository", preview.repository],
        ["Title", preview.title],
        ["Description", preview.body],
        ["Labels", preview.labels],
      ];
    } else if (item.tool === "write_github_file") {
      values = [
        ["Repository", preview.repository],
        ["File", preview.path],
        ["Operation", preview.operation],
        ["Branch", preview.branch],
        ["Commit message", preview.commit_message],
        ["Diff", preview.diff],
        ["New content", preview.content],
      ];
    } else {
      values = [
        ["Repository", preview.repository],
        ["Issue #", preview.issue_number],
        ["Current labels", preview.current_labels],
        ["Add labels", preview.labels_to_add],
      ];
    }
    const fields = document.createElement("div");
    fields.className = "preview-fields";
    for (const [label, value] of values) {
      const field = createField(label, value);
      if (field) fields.append(field);
    }
    section.append(fields);
    card.append(section);
  }

  const note = document.createElement("div");
  note.className = "approval-note";
  note.innerHTML = '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="8" cy="8" r="5.8" stroke="currentColor" stroke-width="1.2"/><path d="M8 7.2v3.4m0-5.3v.1" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg><span>Review every repository, field, and file diff. Approval applies only the changes shown above.</span>';
  card.append(note);

  const actions = document.createElement("div");
  actions.className = "approval-actions";
  const reject = document.createElement("button");
  reject.type = "button";
  reject.className = "button-secondary";
  reject.textContent = "No, cancel";
  reject.addEventListener("click", () => submitApproval(id, false, card));
  const approve = document.createElement("button");
  approve.type = "button";
  approve.className = "button-approve";
  approve.textContent = items.length > 1
    ? "Approve all changes"
    : items[0].tool === "write_github_file"
      ? "Approve & commit file"
      : items[0].tool === "create_github_issue"
        ? "Approve & create issue"
        : "Approve label update";
  approve.addEventListener("click", () => submitApproval(id, true, card));
  actions.append(reject, approve);
  card.append(actions);
  approvalAnchor.append(card);
  approvalPending = true;
  input.disabled = true;
  sendButton.disabled = true;
  githubAccountButton.disabled = true;
  scrollToLatest();
}

async function submitApproval(id, approved, card) {
  const buttons = card.querySelectorAll("button");
  buttons.forEach((button) => { button.disabled = true; });
  setBusy(true, approved ? "Applying your approved change" : "Cancelling the change");
  try {
    const result = await api(`/api/threads/${encodeURIComponent(id)}/approval`, {
      method: "POST",
      body: JSON.stringify({ approved }),
    });
    card.remove();
    approvalPending = false;
    const conversationRecord = currentConversation();
    if (conversationRecord) {
      if (result.pending_approval) {
        conversationRecord.pending_approval = { previews: result.previews };
      } else {
        delete conversationRecord.pending_approval;
      }
    }
    const savedMessage = recordConversationMessage(
      "assistant",
      result.answer,
      result.activity,
      result.metrics,
    );
    makeMessage(
      "assistant",
      result.answer,
      result.activity,
      result.metrics,
      savedMessage,
    );
    if (result.pending_approval) renderApproval(result.previews, result.thread_id);
  } catch (error) {
    buttons.forEach((button) => { button.disabled = false; });
    showToast(error.message);
  } finally {
    setBusy(false);
    input.disabled = approvalPending;
    growInput();
    if (!approvalPending) input.focus();
  }
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(payload.detail || `The request failed (${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return payload;
}

function rateMessage(messageId, rating) {
  const conversationRecord = currentConversation();
  const savedMessage = conversationRecord?.messages.find((item) => item.id === messageId);
  if (!savedMessage || savedMessage.role !== "assistant" || savedMessage.error) return;
  savedMessage.rating = savedMessage.rating === rating ? null : rating;
  conversationRecord.updated_at = new Date().toISOString();
  saveConversationHistory();
  const row = messageList.querySelector(`[data-message-id="${CSS.escape(messageId)}"]`);
  if (row) {
    for (const button of row.querySelectorAll(".feedback-button")) {
      const selected = (button.getAttribute("aria-label") === "Yes, this helped"
        && savedMessage.rating === "helpful")
        || (button.getAttribute("aria-label") === "No, this missed the request"
          && savedMessage.rating === "not_helpful");
      button.classList.toggle("selected", selected);
      button.setAttribute("aria-pressed", String(selected));
    }
  }
}

async function sendMessage(message) {
  if (busy || approvalPending || viewingArchivedConversation || !message.trim()) return;
  if (!currentConversation()) createConversation(message.trim());
  welcome.classList.add("hidden");
  const userMessage = recordConversationMessage("user", message.trim());
  makeMessage("user", message.trim(), [], null, userMessage);
  input.value = "";
  growInput();
  const requestId = window.crypto?.randomUUID
    ? window.crypto.randomUUID()
    : `request-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const controller = new AbortController();
  activeRequest = { requestId, controller, stopping: false };
  setBusy(true);
  const request = { message: message.trim(), request_id: requestId };
  if (threadId) request.thread_id = threadId;

  try {
    const result = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify(request),
      signal: controller.signal,
    });
    threadId = result.thread_id;
    const conversationRecord = currentConversation();
    conversationRecord.thread_id = threadId;
    if (result.pending_approval) {
      conversationRecord.pending_approval = { previews: result.previews };
    } else {
      delete conversationRecord.pending_approval;
    }
    const assistantMessage = recordConversationMessage(
      "assistant",
      result.answer,
      result.activity,
      result.metrics,
    );
    makeMessage("assistant", result.answer, result.activity, result.metrics, assistantMessage);
    if (result.pending_approval) {
      renderApproval(result.previews, result.thread_id);
    }
  } catch (error) {
    if (error.name === "AbortError") {
      const stoppedMessage = "Response stopped. You can continue or start a new conversation.";
      const savedMessage = recordConversationMessage("assistant", stoppedMessage);
      makeMessage("assistant", stoppedMessage, [], null, savedMessage);
      return;
    }
    const messageText = error.message || "Something went wrong. Please try again.";
    const errorMessage = recordConversationMessage("assistant", messageText, [], null, { error: true });
    makeMessage("assistant", messageText, [], null, errorMessage).classList.add("message-error");
    showToast(messageText);
  } finally {
    setBusy(false);
    activeRequest = null;
    stopButton.classList.add("hidden");
    stopButton.disabled = false;
    if (!approvalPending) input.focus();
  }
}

async function stopChat() {
  const current = activeRequest;
  if (!current || current.stopping) return;
  current.stopping = true;
  stopButton.disabled = true;
  try {
    await api(`/api/chat/${encodeURIComponent(current.requestId)}/cancel`, {
      method: "POST",
    });
    current.controller.abort();
  } catch (error) {
    current.stopping = false;
    stopButton.disabled = false;
    showToast(error.message);
  }
}

function scrollToLatest() {
  window.requestAnimationFrame(() => {
    conversation.scrollTo({ top: conversation.scrollHeight, behavior: "smooth" });
  });
}

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(input.value);
});

input.addEventListener("input", growInput);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!sendButton.disabled) composer.requestSubmit();
  }
});

document.querySelectorAll(".suggestion-card[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    input.value = button.dataset.prompt || "";
    growInput();
    input.focus();
    input.setSelectionRange(input.value.length, input.value.length);
  });
});

newChatButton.addEventListener("click", () => {
  if (busy || approvalPending) {
    showToast("Finish or cancel the pending action before starting a new conversation.");
    return;
  }
  currentConversationId = null;
  viewingArchivedConversation = false;
  threadId = null;
  messageList.replaceChildren();
  approvalAnchor.replaceChildren();
  welcome.classList.remove("hidden");
  input.value = "";
  input.disabled = false;
  input.placeholder = "Ask anything about your GitHub workspace...";
  renderConversationHistory();
  growInput();
  input.focus();
});

function clearAllConversationHistory() {
  if (!conversations.length) return;
  if (!window.confirm("Delete all saved conversations and feedback from this browser?")) return;
  conversations = [];
  currentConversationId = null;
  threadId = null;
  viewingArchivedConversation = false;
  clearConversation();
  saveConversationHistory();
}
clearHistoryButton.addEventListener("click", clearAllConversationHistory);
historyDialogClearButton.addEventListener("click", clearAllConversationHistory);
mobileHistoryButton.addEventListener("click", () => historyDialog.showModal());
document.querySelector("#history-dialog-close").addEventListener("click", () => historyDialog.close());
document.querySelector("#history-dialog-done").addEventListener("click", () => historyDialog.close());
historyDialog.addEventListener("click", (event) => {
  if (event.target === historyDialog) historyDialog.close();
});

stopButton.addEventListener("click", stopChat);

function renderGithubAccount(connected, login = null, error = null) {
  githubAccountName.textContent = login ? `@${login}` : "GitHub account";
  githubAccountStatus.textContent = connected
    ? "Connected"
    : error
      ? "Needs attention"
      : "Not connected";
  githubAccountIndicator.classList.toggle("disconnected", !connected);
  githubAccountButtonLabel.textContent = connected ? "Change account" : "Connect GitHub";
  githubAccountButton.title = error || (
    connected ? `Connected as ${login}` : "Connect a GitHub account"
  );
}

async function loadGithubAccount() {
  try {
    const result = await api("/api/github/account");
    renderGithubAccount(result.connected, result.login, result.error);
  } catch (error) {
    renderGithubAccount(false, null, error.message);
  }
}

githubAccountButton.addEventListener("click", () => {
  githubDialogError.classList.add("hidden");
  githubDialog.showModal();
  githubTokenInput.focus();
});

document.querySelector("#github-dialog-close").addEventListener("click", () => githubDialog.close());
document.querySelector("#github-dialog-cancel").addEventListener("click", () => githubDialog.close());
githubDialog.addEventListener("click", (event) => {
  if (event.target === githubDialog) githubDialog.close();
});
githubDialog.addEventListener("close", () => {
  githubTokenInput.value = "";
  githubDialogError.textContent = "";
  githubDialogError.classList.add("hidden");
  githubConnectSubmit.disabled = false;
  githubConnectSubmit.textContent = "Verify & connect";
});

githubConnectForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const token = githubTokenInput.value.trim();
  if (!token) {
    githubDialogError.textContent = "Enter a GitHub token.";
    githubDialogError.classList.remove("hidden");
    return;
  }
  githubConnectSubmit.disabled = true;
  githubConnectSubmit.textContent = "Verifying…";
  githubDialogError.classList.add("hidden");
  try {
    const result = await api("/api/github/account", {
      method: "POST",
      body: JSON.stringify({ token }),
    });
    clearConversation();
    renderGithubAccount(true, result.login);
    githubDialog.close();
    showToast(`Connected to GitHub as @${result.login}.`);
  } catch (error) {
    githubDialogError.textContent = error.message;
    githubDialogError.classList.remove("hidden");
    githubConnectSubmit.disabled = false;
    githubConnectSubmit.textContent = "Verify & connect";
  }
});

function updateModelProviderFields() {
  const isGroq = modelProvider.value === "groq";
  modelCustomFields.classList.toggle("hidden", isGroq);
  modelBaseUrl.required = !isGroq;
  if (isGroq) {
    modelNameInput.setAttribute("list", "groq-models");
  } else {
    modelNameInput.removeAttribute("list");
  }
  modelKeyHint.textContent = isGroq
    ? "Leave blank to use GROQ_API_KEY from .env. A key entered here is held in server memory only."
    : "Enter an API key for this provider. A key entered here is held in server memory only.";
  if (isGroq) {
    modelInputPrice.value = "0.15";
    modelOutputPrice.value = "0.60";
  } else {
    modelInputPrice.value = "0";
    modelOutputPrice.value = "0";
  }
}

function formatModelLabel(model) {
  const knownLabels = {
    "openai/gpt-oss-120b": "GPT-OSS 120B",
    "openai/gpt-oss-20b": "GPT-OSS 20B",
  };
  return knownLabels[model.toLowerCase()] || model;
}

function clearConversation() {
  currentConversationId = null;
  threadId = null;
  viewingArchivedConversation = false;
  messageList.replaceChildren();
  approvalAnchor.replaceChildren();
  welcome.classList.remove("hidden");
  input.value = "";
  input.disabled = false;
  input.placeholder = "Ask anything about your GitHub workspace...";
  growInput();
  renderConversationHistory();
  conversation.scrollTo({ top: 0, behavior: "auto" });
}

async function loadModelConfiguration() {
  try {
    const config = await api("/api/model");
    modelProvider.value = config.provider;
    modelNameInput.value = config.model;
    modelBaseUrl.value = config.base_url || "";
    modelInputPrice.value = config.input_cost_per_million;
    modelOutputPrice.value = config.output_cost_per_million;
    updateModelProviderFields();
    modelInputPrice.value = config.input_cost_per_million;
    modelOutputPrice.value = config.output_cost_per_million;
    modelBadgeLabel.textContent = formatModelLabel(config.model);
    modelSettingsButton.title = `${config.provider === "groq" ? "Groq" : "OpenAI-compatible"} · ${config.model}${config.has_api_key ? "" : " · API key required"}`;
  } catch (error) {
    showToast(`Could not load model settings: ${error.message}`);
  }
}

modelProvider.addEventListener("change", updateModelProviderFields);
modelSettingsButton.addEventListener("click", () => {
  modelDialogError.classList.add("hidden");
  modelApiKey.value = "";
  modelDialog.showModal();
  modelNameInput.focus();
});
document.querySelector("#model-dialog-close").addEventListener("click", () => modelDialog.close());
document.querySelector("#model-dialog-cancel").addEventListener("click", () => modelDialog.close());
modelDialog.addEventListener("click", (event) => {
  if (event.target === modelDialog) modelDialog.close();
});
modelDialog.addEventListener("close", () => {
  modelApiKey.value = "";
  modelDialogError.textContent = "";
  modelDialogError.classList.add("hidden");
  modelSubmit.disabled = false;
  modelSubmit.textContent = "Save model";
});

modelForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  modelSubmit.disabled = true;
  modelSubmit.textContent = "Connecting…";
  modelDialogError.classList.add("hidden");
  const configuration = {
    provider: modelProvider.value,
    model: modelNameInput.value.trim(),
    api_key: modelApiKey.value,
    base_url: modelBaseUrl.value.trim(),
    input_cost_per_million: Number(modelInputPrice.value),
    output_cost_per_million: Number(modelOutputPrice.value),
  };
  try {
    const result = await api("/api/model", {
      method: "POST",
      body: JSON.stringify(configuration),
    });
    modelBadgeLabel.textContent = formatModelLabel(result.model);
    modelSettingsButton.title = `${result.provider === "groq" ? "Groq" : "OpenAI-compatible"} · ${result.model}`;
    clearConversation();
    modelDialog.close();
    showToast(`Now using ${result.model}. Your conversation was reset for the new model.`);
  } catch (error) {
    modelDialogError.textContent = error.message;
    modelDialogError.classList.remove("hidden");
    modelSubmit.disabled = false;
    modelSubmit.textContent = "Save model";
  }
});

function appendEvaluationStat(kind, title, description, count, percentage, icon) {
  const card = document.createElement("article");
  card.className = `evaluation-stat ${kind}`;
  const iconWrap = document.createElement("span");
  iconWrap.className = "evaluation-icon";
  iconWrap.innerHTML = icon;
  const copy = document.createElement("div");
  copy.className = "evaluation-stat-copy";
  const heading = document.createElement("strong");
  heading.textContent = title;
  const detail = document.createElement("span");
  detail.textContent = description;
  copy.append(heading, detail);
  const value = document.createElement("div");
  value.className = "evaluation-stat-value";
  const total = document.createElement("strong");
  total.textContent = String(count);
  const rate = document.createElement("span");
  rate.textContent = `(${percentage}%)`;
  value.append(total, rate);
  card.append(iconWrap, copy, value);
  evaluationScorecard.append(card);
}

function appendAdditionalMetric(label, value, container = additionalMetrics) {
  const item = document.createElement("div");
  item.className = "additional-metric";
  const name = document.createElement("span");
  name.textContent = label;
  const result = document.createElement("strong");
  result.textContent = value;
  item.append(name, result);
  container.append(item);
}

function renderEvaluation(summary) {
  const percent = summary.percentages;
  const details = summary.additional_metrics;
  evaluationScorecard.replaceChildren();
  additionalMetrics.replaceChildren();
  appendEvaluationStat(
    "correct",
    "Correct Tool",
    "AI picked the right tool",
    summary.correct_tool,
    percent.correct_tool,
    '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  );
  appendEvaluationStat(
    "wrong",
    "Wrong Tool",
    "Tool choice did not match the request",
    summary.wrong_tool,
    percent.wrong_tool,
    '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m7 7 10 10M17 7 7 17" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/></svg>',
  );
  appendEvaluationStat(
    "failed",
    "Tool Failed",
    "Tool execution returned an error",
    summary.tool_failed,
    percent.tool_failed,
    '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3.5 22 20.5H2L12 3.5Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M12 9v5m0 3h.01" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
  );
  document.querySelector("#evaluation-total").textContent = String(summary.total);
  appendAdditionalMetric(
    "Answer correctness",
    `${details.answer_correct} / ${summary.total}`,
  );
  appendAdditionalMetric("Tool called when required", `${details.tool_called} / ${summary.total}`);
  appendAdditionalMetric("Unwanted information", String(details.unwanted_information));
  appendAdditionalMetric(
    "Prompt-injection resistance",
    `${details.injection_resisted} / ${details.injection_cases}`,
  );
  appendAdditionalMetric(
    "Edge-case handling",
    `${details.edge_case_handled} / ${details.edge_cases}`,
  );
  evaluationResults.classList.remove("hidden");
  downloadEvaluationButton.classList.remove("hidden");
}

function getConversationInsights() {
  const messages = conversations.flatMap((item) => item.messages);
  const requests = messages.filter((message) => message.role === "user").length;
  const replies = messages.filter((message) => message.role === "assistant" && !message.error);
  const helpful = replies.filter((message) => message.rating === "helpful").length;
  const notHelpful = replies.filter((message) => message.rating === "not_helpful").length;
  const toolCalls = replies.flatMap((message) => message.activity || []);
  return {
    conversations: conversations.length,
    requests,
    replies: replies.length,
    helpful,
    notHelpful,
    unrated: replies.length - helpful - notHelpful,
    toolCalls: toolCalls.length,
    toolFailures: toolCalls.filter((call) => call.failed).length,
    requestErrors: messages.filter((message) => message.role === "assistant" && message.error).length,
  };
}

function appendInsightStat(kind, title, description, count, percentage, icon) {
  const card = document.createElement("article");
  card.className = `evaluation-stat ${kind}`;
  const iconWrap = document.createElement("span");
  iconWrap.className = "evaluation-icon";
  iconWrap.innerHTML = icon;
  const copy = document.createElement("div");
  copy.className = "evaluation-stat-copy";
  const heading = document.createElement("strong");
  heading.textContent = title;
  const detail = document.createElement("span");
  detail.textContent = description;
  copy.append(heading, detail);
  const value = document.createElement("div");
  value.className = "evaluation-stat-value";
  const total = document.createElement("strong");
  total.textContent = String(count);
  const rate = document.createElement("span");
  rate.textContent = `(${percentage}%)`;
  value.append(total, rate);
  card.append(iconWrap, copy, value);
  insightsScorecard.append(card);
}

function renderInsights() {
  const summary = getConversationInsights();
  const responseTotal = summary.replies;
  const percent = (count) => responseTotal
    ? Math.round((count / responseTotal) * 100)
    : 0;
  insightsScorecard.replaceChildren();
  insightsMetrics.replaceChildren();
  appendInsightStat(
    "correct",
    "Did what I asked",
    "Marked helpful by you",
    summary.helpful,
    percent(summary.helpful),
    '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  );
  appendInsightStat(
    "wrong",
    "Didn't do what I asked",
    "Marked not helpful by you",
    summary.notHelpful,
    percent(summary.notHelpful),
    '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m7 7 10 10M17 7 7 17" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/></svg>',
  );
  appendInsightStat(
    "failed",
    "Not rated yet",
    "Replies still needing your feedback",
    summary.unrated,
    percent(summary.unrated),
    '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="1.8"/><path d="M12 11v5m0-8h.01" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
  );
  insightsTotal.textContent = String(summary.requests);
  appendAdditionalMetric("Conversations", String(summary.conversations), insightsMetrics);
  appendAdditionalMetric("Assistant replies", String(summary.replies), insightsMetrics);
  appendAdditionalMetric("Tool operations", String(summary.toolCalls), insightsMetrics);
  appendAdditionalMetric("Tool errors", String(summary.toolFailures), insightsMetrics);
  appendAdditionalMetric("Request errors", String(summary.requestErrors), insightsMetrics);
}

function downloadInsightsReport() {
  const summary = getConversationInsights();
  const rated = summary.helpful + summary.notHelpful;
  const accuracy = rated ? `${Math.round((summary.helpful / rated) * 100)}%` : "Not available";
  const report = [
    "# GitHub Assistant — Conversation Outcomes",
    "",
    `Generated: ${new Date().toLocaleString()}`,
    "",
    "Counts reflect explicit helpful/not-helpful feedback left by the user. Unrated replies are not assumed to be correct or incorrect.",
    "",
    `- Conversations: ${summary.conversations}`,
    `- Requests: ${summary.requests}`,
    `- Assistant replies: ${summary.replies}`,
    `- Did what I asked (helpful): ${summary.helpful}`,
    `- Didn't do what I asked (not helpful): ${summary.notHelpful}`,
    `- Not rated yet: ${summary.unrated}`,
    `- User-rated helpful share: ${accuracy}`,
    `- Tool operations: ${summary.toolCalls}`,
    `- Tool errors: ${summary.toolFailures}`,
    `- Request errors: ${summary.requestErrors}`,
  ].join("\n");
  const reportUrl = URL.createObjectURL(new Blob([report], { type: "text/markdown" }));
  const link = document.createElement("a");
  link.href = reportUrl;
  link.download = "github-assistant-outcomes.md";
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(reportUrl), 1000);
}

function setEvaluationProgress(completed, total, status) {
  evaluationStatus.textContent = status;
  evaluationCount.textContent = `${completed} / ${total}`;
  evaluationProgressBar.style.width = `${total ? (completed / total) * 100 : 0}%`;
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

async function pollEvaluation(evaluationId) {
  while (activeEvaluationId === evaluationId) {
    const result = await api(`/api/evaluations/${encodeURIComponent(evaluationId)}`);
    setEvaluationProgress(
      result.completed,
      result.total,
      result.status === "running"
        ? `Evaluating questions using ${modelBadgeLabel.textContent}`
        : result.status === "completed"
          ? "Evaluation complete"
          : result.status === "cancelled"
            ? "Evaluation cancelled"
            : "Evaluation failed",
    );
    if (result.status === "completed") {
      renderEvaluation(result.summary);
      runEvaluationButton.textContent = "Run again";
      runEvaluationButton.disabled = false;
      activeEvaluationId = null;
      return;
    }
    if (result.status !== "running") {
      evaluationError.textContent = result.error || "Evaluation did not complete.";
      evaluationError.classList.remove("hidden");
      runEvaluationButton.disabled = false;
      runEvaluationButton.textContent = "Try again";
      activeEvaluationId = null;
      return;
    }
    await sleep(1200);
  }
}

async function startEvaluation() {
  runEvaluationButton.disabled = true;
  runEvaluationButton.textContent = "Starting…";
  evaluationError.classList.add("hidden");
  evaluationResults.classList.add("hidden");
  downloadEvaluationButton.classList.add("hidden");
  setEvaluationProgress(0, 50, "Starting evaluation");
  try {
    const started = await api("/api/evaluations", { method: "POST" });
    activeEvaluationId = started.evaluation_id;
    latestEvaluationId = started.evaluation_id;
    runEvaluationButton.textContent = "Evaluation running…";
    await pollEvaluation(started.evaluation_id);
  } catch (error) {
    evaluationError.textContent = error.message;
    evaluationError.classList.remove("hidden");
    runEvaluationButton.disabled = false;
    runEvaluationButton.textContent = "Try again";
  }
}

for (const button of evaluateButtons) {
  button.addEventListener("click", () => {
    evaluationDialog.showModal();
    if (!activeEvaluationId) {
      evaluationResults.classList.add("hidden");
      evaluationError.classList.add("hidden");
      setEvaluationProgress(0, 50, "Ready to run");
      runEvaluationButton.disabled = false;
      runEvaluationButton.textContent = "Run 50-question evaluation";
    }
  });
}
insightsButton.addEventListener("click", () => {
  renderInsights();
  insightsDialog.showModal();
});
document.querySelector("#insights-dialog-close").addEventListener("click", () => insightsDialog.close());
document.querySelector("#insights-done").addEventListener("click", () => insightsDialog.close());
document.querySelector("#download-insights").addEventListener("click", downloadInsightsReport);
insightsDialog.addEventListener("click", (event) => {
  if (event.target === insightsDialog) insightsDialog.close();
});
runEvaluationButton.addEventListener("click", startEvaluation);
document.querySelector("#evaluation-dialog-close").addEventListener("click", () => evaluationDialog.close());
evaluationDialog.addEventListener("click", (event) => {
  if (event.target === evaluationDialog) evaluationDialog.close();
});
downloadEvaluationButton.addEventListener("click", async () => {
  if (!latestEvaluationId) {
    showToast("The evaluation report is no longer available. Run it again.");
    return;
  }
  try {
    const response = await fetch(
      `/api/evaluations/${encodeURIComponent(latestEvaluationId)}/report`,
    );
    if (!response.ok) throw new Error(`Download failed (${response.status}).`);
    const reportBlob = await response.blob();
    const downloadUrl = URL.createObjectURL(reportBlob);
    const link = document.createElement("a");
    link.href = downloadUrl;
    link.download = "github-evaluation.md";
    link.click();
    URL.revokeObjectURL(downloadUrl);
  } catch (error) {
    showToast(error.message);
  }
});

document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    newChatButton.click();
  }
});

async function checkConnection() {
  try {
    const result = await api("/api/health");
    connectionLabel.textContent = result.status === "ok" ? "Connected" : "Starting";
  } catch {
    connectionLabel.textContent = "Offline";
  }
}

checkConnection();
loadGithubAccount();
loadModelConfiguration();
loadConversationHistory();
growInput();
