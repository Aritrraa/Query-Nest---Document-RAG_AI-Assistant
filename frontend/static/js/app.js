/* Query Nest — Dark Editorial Research Workspace Controller */
(() => {
  const TAB_META = {
    overview: { title: "Overview", group: "Main" },
    chat: { title: "Research Chat", group: "Main" },
    library: { title: "Document Library", group: "Main" },
    verify: { title: "Claim Verification", group: "Analysis" },
    contradictions: { title: "Contradiction Lab", group: "Analysis" },
    graph: { title: "Knowledge Graph", group: "Analysis" },
    intelligence: { title: "Research Intelligence", group: "Intelligence", intel: "gaps" },
    methodologies: { title: "Methodology Comparison", group: "Intelligence", intel: "methodologies" },
    timeline: { title: "Research Timeline", group: "Intelligence", intel: "timeline" },
    settings: { title: "Settings", group: "System" },
  };

  const state = {
    activeTab: "chat",
    chatMode: "direct",
    intelMode: "gaps",
    conversationId: null,
    conversations: [],
    verifications: [],
    documents: [],
    selectedDocIds: new Set(),
    pendingFiles: [],
    citationRegistry: new Map(),
    citationSeq: 0,
    graphData: null,
    activeGraphType: "ALL",
    activeGraphCluster: "ALL",
    graphSearchQuery: "",
    graphRelFilter: "ALL",
    focusedNodeId: null,
    focusHops: 1,
    cy: null,
    intelController: null,
    contradictionsController: null,
    evalSummary: null,
  };

  // ------------------------------------------------------------------
  // Helpers & Safe Rendering
  // ------------------------------------------------------------------
  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  function registerCitation(cit) {
    const key = `cit_${++state.citationSeq}`;
    state.citationRegistry.set(key, cit);
    return key;
  }

  function renderSafeMarkdown(mdText, citations = []) {
    const byId = new Map((citations || []).map((c) => [c.citation_id, c]));
    const normalized = (mdText || "").replace(/\[((?:C\d+\s*[,;]\s*)+C\d+)\]/g, (_m, inner) =>
      inner
        .split(/[,;]/)
        .map((p) => `[${p.trim()}]`)
        .join(" ")
    );
    let html;
    if (window.marked && window.DOMPurify) {
      html = window.DOMPurify.sanitize(window.marked.parse(normalized));
    } else {
      html = `<p>${escapeHtml(normalized).replace(/\n/g, "<br>")}</p>`;
    }
    html = html.replace(/\[C(\d+)\]/g, (full, num) => {
      const cid = `C${num}`;
      const cit = byId.get(cid);
      if (!cit) return full;
      const key = registerCitation(cit);
      return `<button type="button" class="citation-chip" data-cite-key="${key}" title="${escapeHtml(cit.filename)} · ${escapeHtml(cit.location || "")}">[${cid}]</button>`;
    });
    return html;
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    let data = {};
    try {
      data = await res.json();
    } catch {
      data = { error: `Unexpected server response (${res.status})` };
    }
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  function setBusy(active, message = "Processing...") {
    const bar = document.getElementById("busyBar");
    const msg = document.getElementById("busyMessage");
    if (active) {
      msg.textContent = message;
      bar.hidden = false;
    } else {
      bar.hidden = true;
    }
  }

  function showToast(message, type = "info") {
    const stack = document.getElementById("toastStack");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  function getScopedDocumentIds() {
    const indexed = state.documents.filter((d) => d.status === "indexed");
    if (state.selectedDocIds.size === 0 || state.selectedDocIds.size === indexed.length) {
      return null;
    }
    return Array.from(state.selectedDocIds);
  }

  function updateScopeLabels() {
    const indexed = state.documents.filter((d) => d.status === "indexed");
    const label = document.getElementById("chatScopeLabel");
    if (!indexed.length) {
      label.textContent = "No indexed documents — upload files or load the sample corpus";
      return;
    }
    const scoped = getScopedDocumentIds();
    label.textContent = scoped
      ? `Filtered to ${scoped.length} of ${indexed.length} document(s)`
      : `Searching all ${indexed.length} indexed document(s)`;
  }

  // ------------------------------------------------------------------
  // Evidence Inspector
  // ------------------------------------------------------------------
  function openInspector(cit) {
    document.getElementById("appShell").classList.remove("inspector-closed");
    const body = document.getElementById("inspectorBody");

    const scoresHtml =
      cit.hybrid_score !== undefined || cit.vector_score !== undefined
        ? `
      <div class="score-row">
        <div class="score-cell">Vector: ${cit.vector_score ?? "—"}</div>
        <div class="score-cell">BM25: ${cit.bm25_score ?? "—"}</div>
        <div class="score-cell">Hybrid RRF: ${cit.hybrid_score ?? "—"}</div>
        <div class="score-cell">Rerank: ${cit.rerank_score != null ? cit.rerank_score : "—"}</div>
      </div>`
        : "";

    body.innerHTML = `
      <div class="stack-sm">
        <div class="inline-row-between">
          <span class="badge badge-accent">${escapeHtml(cit.citation_id || "SOURCE")}</span>
          <span class="muted-small"><code>${escapeHtml(cit.chunk_id || "")}</code></span>
        </div>
        <div>
          <strong style="font-family:var(--font-serif);font-size:1.12rem;font-weight:400;">${escapeHtml(cit.document_title || cit.filename || "Document")}</strong>
          <div class="muted-small">${escapeHtml(cit.filename || "")}</div>
          <div class="muted-small">${escapeHtml(cit.location || "Document Body")}</div>
        </div>
        ${scoresHtml}
        <div>
          <div class="section-kicker" style="margin-bottom:0.35rem;">Extracted Source Passage</div>
          <div class="inspector-passage">${escapeHtml(cit.full_text || cit.excerpt || "No passage text available.")}</div>
        </div>
      </div>
    `;
  }

  document.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-cite-key]");
    if (!btn) return;
    const cit = state.citationRegistry.get(btn.dataset.citeKey);
    if (cit) openInspector(cit);
  });

  // ------------------------------------------------------------------
  // Navigation, Theme & Hash Routing
  // ------------------------------------------------------------------
  function switchTab(tab, autoRunIntel = true) {
    const meta = TAB_META[tab] || TAB_META.chat;
    const resolvedTab = TAB_META[tab] ? tab : "chat";
    state.activeTab = resolvedTab;

    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === resolvedTab);
    });

    const panelId = meta.intel ? "tab-intelligence" : `tab-${resolvedTab}`;
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === panelId);
    });

    document.getElementById("workspaceTitle").textContent = meta.title;
    document.getElementById("workspaceBreadcrumb").textContent = `Query Nest / ${meta.group} / ${meta.title}`;
    document.getElementById("sidebar").classList.remove("open");

    if (window.location.hash !== `#${resolvedTab}`) {
      history.replaceState(null, "", `#${resolvedTab}`);
    }

    if (meta.intel) {
      state.intelMode = meta.intel;
      document.querySelectorAll(".intel-tab-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.intel === meta.intel);
      });
      if (autoRunIntel && state.documents.some((d) => d.status === "indexed")) {
        runIntelligence(false);
      }
    }

    if (resolvedTab === "overview") {
      renderOverview();
    } else if (resolvedTab === "graph" && state.cy) {
      setTimeout(() => state.cy.resize(), 60);
    }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("qn_theme", theme);
    const label = document.getElementById("currentThemeLabel");
    if (label) {
      label.textContent = theme === "light" ? "Current: Light Paper" : "Current: Dark Editorial";
    }
    if (state.cy && state.graphData) buildCytoscape(state.graphData);
  }

  function initTheme() {
    const saved = localStorage.getItem("qn_theme") || "dark";
    applyTheme(saved);
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
  }

  // ------------------------------------------------------------------
  // Health, Overview & Document Library
  // ------------------------------------------------------------------
  async function refreshHealth() {
    try {
      const h = await apiFetch("/api/health");
      const pill = document.getElementById("apiStatusPill");
      const text = document.getElementById("apiStatusText");
      if (h.llm_configured) {
        pill.className = "status-pill ready";
        text.textContent = `${h.llm_model}`;
      } else {
        pill.className = "status-pill error";
        text.textContent = "API key missing";
      }
      document.getElementById("corpusStats").innerHTML =
        `<span>${h.indexed_documents} docs</span><span>&middot;</span><span>${h.total_chunks} chunks</span>`;
      document.getElementById("topbarContextBadge").textContent =
        `${h.indexed_documents} indexed · ${h.total_chunks} chunks`;
      document.getElementById("ovDocsCount").textContent = String(h.indexed_documents ?? 0);
      document.getElementById("ovChunksCount").textContent = String(h.total_chunks ?? 0);
      document.getElementById("ovVectorsSub").textContent = `${h.vector_count ?? 0} vectors in ChromaDB`;
    } catch {
      document.getElementById("apiStatusPill").className = "status-pill error";
      document.getElementById("apiStatusText").textContent = "Server offline";
    }
  }

  async function refreshDocuments() {
    try {
      const data = await apiFetch("/api/documents");
      state.documents = data.documents || [];
      const indexedIds = new Set(
        state.documents.filter((d) => d.status === "indexed").map((d) => d.document_id)
      );
      for (const id of Array.from(state.selectedDocIds)) {
        if (!indexedIds.has(id)) state.selectedDocIds.delete(id);
      }
      renderScopeList();
      renderDocumentTable();
      updateScopeLabels();
      await refreshHealth();
      renderOverview();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderScopeList() {
    const container = document.getElementById("scopeDocList");
    const indexed = state.documents.filter((d) => d.status === "indexed");
    if (!indexed.length) {
      container.innerHTML = `<div class="muted-small">No indexed documents yet.</div>`;
      return;
    }
    container.innerHTML = indexed
      .map((doc) => {
        const checked = state.selectedDocIds.has(doc.document_id) ? "checked" : "";
        return `
          <label class="scope-item" title="${escapeHtml(doc.filename)}">
            <input type="checkbox" class="scope-checkbox" value="${escapeHtml(doc.document_id)}" ${checked}>
            <span>${escapeHtml(doc.filename)}</span>
          </label>
        `;
      })
      .join("");

    container.querySelectorAll(".scope-checkbox").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedDocIds.add(cb.value);
        else state.selectedDocIds.delete(cb.value);
        updateScopeLabels();
      });
    });
  }

  function renderDocumentTable() {
    const tbody = document.getElementById("documentTableBody");
    const q = (document.getElementById("docSearchInput")?.value || "").trim().toLowerCase();
    const typeFilter = document.getElementById("docTypeFilter")?.value || "ALL";

    const filtered = state.documents.filter((doc) => {
      if (typeFilter !== "ALL" && doc.file_type !== typeFilter) return false;
      if (!q) return true;
      return (
        (doc.filename || "").toLowerCase().includes(q) ||
        (doc.document_title || "").toLowerCase().includes(q)
      );
    });

    if (!filtered.length) {
      const msg = state.documents.length
        ? "No documents match the current search or file-type filter."
        : "No documents uploaded yet. Upload files above or load the sample corpus.";
      tbody.innerHTML = `<tr><td colspan="8" class="muted-small">${msg}</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((doc) => {
        const countLabel =
          doc.file_type === ".xlsx" || doc.file_type === ".xls"
            ? `${doc.sheet_count || 0} sheet(s)`
            : `${doc.page_count || 0} page(s)`;
        const statusClass =
          doc.status === "indexed"
            ? "badge-indexed"
            : doc.status === "failed"
            ? "badge-failed"
            : "badge-neutral";
        const dateStr = doc.created_at ? new Date(doc.created_at).toLocaleDateString() : "—";
        const errHint = doc.error_message
          ? `<div class="muted-small" style="color:var(--danger);">${escapeHtml(doc.error_message)}</div>`
          : "";
        return `
          <tr>
            <td>
              <strong>${escapeHtml(doc.document_title || doc.filename)}</strong>
              <div class="muted-small">${escapeHtml(doc.filename)}${doc.is_sample ? " · Sample" : ""}</div>
              ${errHint}
            </td>
            <td><code>${escapeHtml(doc.file_type)}</code></td>
            <td><span class="badge ${statusClass}">${escapeHtml(doc.status)}</span></td>
            <td>${escapeHtml(countLabel)}</td>
            <td><code>${doc.chunk_count || 0}</code></td>
            <td>${escapeHtml(doc.publication_date || "Undated")}</td>
            <td>${escapeHtml(dateStr)}</td>
            <td>
              <button class="btn btn-danger-outline btn-sm delete-doc-btn" data-doc-id="${escapeHtml(doc.document_id)}" data-doc-name="${escapeHtml(doc.filename)}" type="button">
                Delete
              </button>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll(".delete-doc-btn").forEach((btn) => {
      btn.addEventListener("click", () => deleteDocument(btn.dataset.docId, btn.dataset.docName));
    });
  }

  function renderOverview() {
    const failedCount = state.documents.filter((d) => d.status === "failed").length;
    const totalCount = state.documents.length;
    document.getElementById("ovDocsSub").textContent =
      failedCount > 0 ? `${totalCount} total (${failedCount} failed)` : `${totalCount} total in library`;

    const s = state.evalSummary;
    if (s) {
      document.getElementById("ovRecall").textContent = s.recall_at_5 != null ? String(s.recall_at_5) : "—";
      document.getElementById("ovEvalMeta").textContent = `${s.total_questions ?? 0} benchmark queries · MRR ${s.mrr_at_5 ?? "—"}`;
      document.getElementById("ovCitValidity").textContent = s.citation_validity_rate != null ? String(s.citation_validity_rate) : "—";
      document.getElementById("ovLatencyMeta").textContent =
        s.warm_retrieval_latency_ms != null ? `Warm retrieval ${s.warm_retrieval_latency_ms} ms` : "Avg retrieval latency";
    }

    const convBox = document.getElementById("ovConversationsList");
    if (!state.conversations.length) {
      convBox.innerHTML = "No conversations recorded yet.";
    } else {
      convBox.innerHTML = state.conversations
        .slice(0, 5)
        .map(
          (c) => `
          <div class="inline-row-between" style="padding:0.45rem 0;border-bottom:1px solid var(--border-subtle);">
            <span>${escapeHtml(c.title || "Research Session")}</span>
            <button type="button" class="text-btn ov-open-conv-btn" data-conv-id="${escapeHtml(c.conversation_id)}">Open &rarr;</button>
          </div>`
        )
        .join("");
      convBox.querySelectorAll(".ov-open-conv-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await loadConversation(btn.dataset.convId);
          switchTab("chat");
        });
      });
    }

    const verBox = document.getElementById("ovVerificationsList");
    if (!state.verifications.length) {
      verBox.innerHTML = "No claims verified yet.";
    } else {
      verBox.innerHTML = state.verifications
        .slice(0, 5)
        .map(
          (v, idx) => `
          <div class="inline-row-between" style="padding:0.45rem 0;border-bottom:1px solid var(--border-subtle);">
            <span style="max-width:72%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(v.claim)}</span>
            <button type="button" class="badge ${verdictBadgeClass(v.verdict)} ov-ver-btn" data-ver-idx="${idx}" style="cursor:pointer;">${escapeHtml(v.verdict)}</button>
          </div>`
        )
        .join("");
      verBox.querySelectorAll(".ov-ver-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          renderVerificationResult(state.verifications[Number(btn.dataset.verIdx)]);
          switchTab("verify");
        });
      });
    }

    const docBox = document.getElementById("ovDocumentsList");
    if (!state.documents.length) {
      docBox.innerHTML = "No documents uploaded yet.";
    } else {
      docBox.innerHTML = state.documents
        .slice(0, 6)
        .map(
          (d) => `
          <div class="inline-row-between" style="padding:0.45rem 0;border-bottom:1px solid var(--border-subtle);">
            <div>
              <strong>${escapeHtml(d.document_title || d.filename)}</strong>
              <span class="muted-small"> &middot; ${escapeHtml(d.filename)}</span>
            </div>
            <div class="inline-row">
              <code>${d.chunk_count || 0} chunks</code>
              <span class="badge ${d.status === "indexed" ? "badge-indexed" : "badge-failed"}">${escapeHtml(d.status)}</span>
            </div>
          </div>`
        )
        .join("");
    }
  }

  async function loadSampleCorpus() {
    setBusy(true, "Loading & indexing sample research corpus...");
    try {
      const data = await apiFetch("/api/sample-corpus/load", { method: "POST" });
      const loadedCount = (data.loaded || []).length;
      const skippedCount = (data.skipped_duplicates || []).length;
      if (loadedCount > 0) {
        showToast(`Loaded ${loadedCount} sample research document(s).`, "success");
      } else if (skippedCount > 0) {
        showToast("Sample corpus is already indexed.", "info");
      }
      (data.errors || []).forEach((e) => showToast(e, "error"));
      await refreshDocuments();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function deleteDocument(docId, docName) {
    if (!confirm(`Delete "${docName}" and remove its chunks, vectors, and cached analyses?`)) return;
    setBusy(true, `Deleting ${docName}...`);
    try {
      await apiFetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      showToast(`Deleted "${docName}".`, "success");
      await refreshDocuments();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  // ------------------------------------------------------------------
  // Upload Dropzone
  // ------------------------------------------------------------------
  function renderPendingFiles() {
    const list = document.getElementById("pendingFileList");
    const submitBtn = document.getElementById("uploadSubmitBtn");
    if (!state.pendingFiles.length) {
      list.innerHTML = "";
      submitBtn.disabled = true;
      return;
    }
    submitBtn.disabled = false;
    list.innerHTML = state.pendingFiles
      .map(
        (f) => `
      <div class="pending-file-row">
        <span>${escapeHtml(f.name)}</span>
        <span class="muted-small">${(f.size / 1024 / 1024).toFixed(2)} MB</span>
      </div>`
      )
      .join("");
  }

  async function handleUploadSubmit(e) {
    e.preventDefault();
    if (!state.pendingFiles.length) return;
    setBusy(true, "Extracting text, preserving metadata & indexing into ChromaDB...");
    try {
      const formData = new FormData();
      state.pendingFiles.forEach((f) => formData.append("file", f));
      const res = await fetch("/api/documents/upload", { method: "POST", body: formData });
      const data = await res.json();
      if ((data.uploaded || []).length) {
        showToast(`Indexed ${data.uploaded.length} document(s).`, "success");
      }
      (data.duplicates || []).forEach((msg) => showToast(msg, "warning"));
      (data.errors || []).forEach((msg) => showToast(msg, "error"));
      if (data.error) showToast(data.error, "error");
      state.pendingFiles = [];
      document.getElementById("fileInput").value = "";
      renderPendingFiles();
      await refreshDocuments();
    } catch (err) {
      showToast(err.message || "Upload failed.", "error");
    } finally {
      setBusy(false);
    }
  }

  // ------------------------------------------------------------------
  // Research Chat & Persistence
  // ------------------------------------------------------------------
  function emptyChatMarkup() {
    return `
      <div class="empty-state" id="chatEmptyState">
        <h2>Investigate your <em>document collection</em></h2>
        <p>Ask cross-document questions, compare methodologies, inspect limitations, or follow up across turns. Every answer separates grounded evidence from interpretation.</p>
        <div class="prompt-grid">
          <button class="prompt-chip" type="button" data-prompt="Compare the main methodologies and experimental datasets across the uploaded documents.">
            Compare methodologies &amp; datasets across documents
          </button>
          <button class="prompt-chip" type="button" data-prompt="What key performance improvements and trade-offs are reported, and what limitations are acknowledged?">
            Summarize findings, trade-offs &amp; limitations
          </button>
          <button class="prompt-chip" type="button" data-prompt="Where do the uploaded documents disagree or reach different conclusions?">
            Identify diverging conclusions across sources
          </button>
          <button class="prompt-chip" type="button" data-prompt="Critically evaluate the evidence strength and assumptions made in these studies.">
            Critically review assumptions &amp; evidence quality
          </button>
        </div>
      </div>
    `;
  }

  function appendUserBubble(text, modeLabel = state.chatMode) {
    const empty = document.getElementById("chatEmptyState");
    if (empty) empty.remove();
    const feed = document.getElementById("chatFeed");
    const card = document.createElement("div");
    card.className = "msg-card user";
    card.innerHTML = `
      <div class="msg-meta"><span>Researcher</span><span>${escapeHtml((modeLabel || "direct").replace("_", " "))}</span></div>
      <div class="msg-body">${escapeHtml(text)}</div>
    `;
    feed.appendChild(card);
    feed.scrollTop = feed.scrollHeight;
  }

  function appendAssistantCard(payload) {
    const empty = document.getElementById("chatEmptyState");
    if (empty) empty.remove();
    const feed = document.getElementById("chatFeed");
    const citations = payload.citations || [];
    const card = document.createElement("div");
    card.className = "msg-card assistant";

    const t = payload.telemetry || {};
    const statsLabel = t.chunks_retrieved
      ? `${t.chunks_retrieved} chunks · ${t.retrieval_latency_ms}ms retrieval · ${t.total_latency_ms}ms total`
      : "No chunks retrieved";

    const bodyHtml = renderSafeMarkdown(payload.answer_markdown || payload.summary_markdown || "", citations);

    const renderList = (items) =>
      items && items.length
        ? `<ul>${items.map((x) => `<li>${renderSafeMarkdown(x, citations)}</li>`).join("")}</ul>`
        : `<p class="muted-small">None reported.</p>`;

    const epistemicHtml =
      payload.supported_by_documents || payload.reasonable_interpretations || payload.gaps_or_unestablished
        ? `
      <div class="epistemic-grid">
        <div class="epistemic-box">
          <h4>Supported by Documents</h4>
          ${renderList(payload.supported_by_documents)}
        </div>
        <div class="epistemic-box">
          <h4>Reasonable Interpretations</h4>
          ${renderList(payload.reasonable_interpretations)}
        </div>
        <div class="epistemic-box">
          <h4>Not Established / Gaps</h4>
          ${renderList(payload.gaps_or_unestablished)}
        </div>
      </div>`
        : "";

    const stripHtml = citations.length
      ? `<div class="citation-strip">${citations
          .map((c) => {
            const key = registerCitation(c);
            return `<button type="button" class="source-pill" data-cite-key="${key}">
              <strong>[${escapeHtml(c.citation_id)}]</strong>
              <span>${escapeHtml(c.filename)}</span>
              <span class="muted-small">(${escapeHtml(c.location || "")})</span>
            </button>`;
          })
          .join("")}</div>`
      : "";

    card.innerHTML = `
      <div class="msg-meta">
        <span>Query Nest · ${escapeHtml((payload.mode || "summary").replace("_", " ").toUpperCase())}</span>
        <span>${escapeHtml(statsLabel)}</span>
      </div>
      <div class="msg-body">${bodyHtml}</div>
      ${epistemicHtml}
      ${stripHtml}
    `;
    feed.appendChild(card);
    feed.scrollTop = feed.scrollHeight;
  }

  async function sendChatQuestion(question) {
    const trimmed = question.trim();
    if (!trimmed) return;
    appendUserBubble(trimmed);
    document.getElementById("chatInput").value = "";
    setBusy(true, "Running hybrid retrieval, reranking & grounded synthesis...");
    try {
      const data = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: trimmed,
          conversation_id: state.conversationId,
          mode: state.chatMode,
          document_ids: getScopedDocumentIds(),
        }),
      });
      state.conversationId = data.conversation_id;
      localStorage.setItem("qn_conversation_id", data.conversation_id);
      appendAssistantCard(data);
      refreshConversationsList();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function loadConversation(conversationId) {
    try {
      const msgData = await apiFetch(`/api/conversations/${encodeURIComponent(conversationId)}/messages`);
      const messages = msgData.messages || [];
      const feed = document.getElementById("chatFeed");
      if (!messages.length) return;
      state.conversationId = conversationId;
      localStorage.setItem("qn_conversation_id", conversationId);
      feed.innerHTML = "";
      messages.forEach((m) => {
        if (m.role === "user") {
          appendUserBubble(m.content, m.mode);
        } else if (m.role === "assistant") {
          const meta = m.metadata || {};
          appendAssistantCard({
            answer_markdown: m.content,
            mode: m.mode || "direct",
            citations: m.citations || [],
            supported_by_documents: meta.supported_by_documents,
            reasonable_interpretations: meta.reasonable_interpretations,
            gaps_or_unestablished: meta.gaps_or_unestablished,
            telemetry: meta.telemetry || {},
          });
        }
      });
    } catch {
      // Non-blocking
    }
  }

  async function refreshConversationsList() {
    try {
      const listData = await apiFetch("/api/conversations");
      state.conversations = listData.conversations || [];
      renderOverview();
      return state.conversations;
    } catch {
      return [];
    }
  }

  async function restoreLatestConversation() {
    const convs = await refreshConversationsList();
    if (!convs.length) {
      localStorage.removeItem("qn_conversation_id");
      return;
    }
    const savedId = localStorage.getItem("qn_conversation_id");
    const target = (savedId && convs.find((c) => c.conversation_id === savedId)) || convs[0];
    if (savedId && target.conversation_id !== savedId) {
      localStorage.setItem("qn_conversation_id", target.conversation_id);
    }
    await loadConversation(target.conversation_id);
  }

  async function summarizeScope() {
    setBusy(true, "Synthesizing structured multi-document summary...");
    try {
      const data = await apiFetch("/api/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document_ids: getScopedDocumentIds() }),
      });
      appendUserBubble(`Summarize selected documents (${(data.documents_summarized || []).join(", ")})`);
      appendAssistantCard(data);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function resetChatSession(clearRemote = false) {
    if (clearRemote && state.conversationId) {
      try {
        await apiFetch(`/api/conversations/${encodeURIComponent(state.conversationId)}`, {
          method: "DELETE",
        });
      } catch {
        // Ignore cleanup errors
      }
    }
    state.conversationId = null;
    localStorage.removeItem("qn_conversation_id");
    document.getElementById("chatFeed").innerHTML = emptyChatMarkup();
    refreshConversationsList();
  }

  // ------------------------------------------------------------------
  // Claim Verification
  // ------------------------------------------------------------------
  function verdictBadgeClass(verdict) {
    if (verdict === "SUPPORTED") return "badge-supported";
    if (verdict === "PARTIALLY SUPPORTED") return "badge-partial";
    if (verdict === "CONTRADICTED") return "badge-contradicted";
    return "badge-neutral";
  }

  function renderEvidenceCards(items, cssClass) {
    if (!items || !items.length) {
      return `<p class="muted-small">None found in retrieved passages.</p>`;
    }
    return items
      .map((item) => {
        const key = registerCitation(item);
        return `
          <div class="evidence-item ${cssClass}">
            <div class="inline-row-between">
              <strong>${escapeHtml(item.filename)}</strong>
              <button type="button" class="citation-chip" data-cite-key="${key}">[${escapeHtml(item.citation_id)}]</button>
            </div>
            <div class="muted-small">${escapeHtml(item.location || "")}</div>
            <div>${escapeHtml(item.point || "")}</div>
          </div>
        `;
      })
      .join("");
  }

  function renderVerificationResult(v) {
    const area = document.getElementById("verifyResultArea");
    const allCits = [...(v.supporting_evidence || []), ...(v.contradicting_evidence || [])];
    area.innerHTML = `
      <div class="panel-card stack-md">
        <div class="inline-row-between">
          <div class="inline-row">
            <span class="badge ${verdictBadgeClass(v.verdict)}">${escapeHtml(v.verdict)}</span>
            <span class="badge badge-neutral">Confidence: ${escapeHtml(v.confidence || "MEDIUM")}</span>
          </div>
          <span class="muted-small">${escapeHtml(v.scope_note || "Closed-corpus verification")}</span>
        </div>
        <div>
          <div class="section-kicker">Evaluated Claim</div>
          <p><strong>${escapeHtml(v.claim)}</strong></p>
        </div>
        <div class="msg-body">
          <div class="section-kicker">Reasoned Explanation</div>
          <div>${renderSafeMarkdown(v.explanation || "", allCits)}</div>
        </div>
        ${
          v.context_comparison
            ? `<div><div class="section-kicker">Context &amp; Condition Comparison</div><p class="muted">${escapeHtml(v.context_comparison)}</p></div>`
            : ""
        }
        ${
          v.confidence_explanation
            ? `<div><div class="section-kicker">Evidence Strength Note</div><p class="muted-small">${escapeHtml(v.confidence_explanation)}</p></div>`
            : ""
        }
        <div class="split-grid">
          <div class="stack-sm">
            <h4>Supporting Evidence (${(v.supporting_evidence || []).length})</h4>
            ${renderEvidenceCards(v.supporting_evidence, "supporting")}
          </div>
          <div class="stack-sm">
            <h4>Contradicting / Qualifying Evidence (${(v.contradicting_evidence || []).length})</h4>
            ${renderEvidenceCards(v.contradicting_evidence, "contradicting")}
          </div>
        </div>
      </div>
    `;
  }

  async function refreshVerifications() {
    try {
      const data = await apiFetch("/api/verifications");
      const items = data.verifications || [];
      state.verifications = items;
      renderOverview();

      const list = document.getElementById("verifyHistoryList");
      if (!items.length) {
        list.innerHTML = "No claims verified yet.";
        return;
      }
      list.innerHTML = items
        .slice(0, 8)
        .map(
          (v, idx) => `
          <div class="inline-row-between" style="padding:0.45rem 0;border-bottom:1px solid var(--border-subtle);">
            <span>${escapeHtml(v.claim)}</span>
            <div class="inline-row">
              <span class="badge ${verdictBadgeClass(v.verdict)}">${escapeHtml(v.verdict)}</span>
              <button type="button" class="text-btn view-ver-btn" data-ver-idx="${idx}">View</button>
            </div>
          </div>`
        )
        .join("");
      list.querySelectorAll(".view-ver-btn").forEach((btn) => {
        btn.addEventListener("click", () => renderVerificationResult(items[Number(btn.dataset.verIdx)]));
      });
    } catch {
      // Non-blocking
    }
  }

  // ------------------------------------------------------------------
  // Contradiction Lab
  // ------------------------------------------------------------------
  async function runContradictions(forceRefresh = false) {
    if (state.contradictionsController) {
      state.contradictionsController.abort();
    }
    const controller = new AbortController();
    state.contradictionsController = controller;
    setBusy(true, "Analyzing cross-document statements and potential conflicts...");
    const topicFocus = document.getElementById("contradictionTopicInput").value.trim();
    const area = document.getElementById("contradictionsResultArea");
    try {
      const data = await apiFetch("/api/contradictions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          document_ids: getScopedDocumentIds(),
          topic_focus: topicFocus,
          force_refresh: forceRefresh,
        }),
      });
      const conflicts = data.potential_contradictions || [];
      if (!conflicts.length) {
        area.innerHTML = `
          <div class="panel-card">
            <h3>No cross-document contradictions surfaced</h3>
            <p class="muted">${escapeHtml(data.message || data.summary || "No diverging statements were detected across the selected documents.")}</p>
          </div>
        `;
        return;
      }
      area.innerHTML = `
        <div class="panel-card">
          <div class="inline-row-between">
            <strong>${conflicts.length} potential divergence(s) identified across ${data.documents_analyzed} documents</strong>
            ${data.cached ? '<span class="badge badge-neutral">Cached</span>' : ""}
          </div>
          <p class="muted mt-sm">${escapeHtml(data.summary || "")}</p>
        </div>
        ${conflicts
          .map((c) => {
            const keyA = registerCitation(c.document_a);
            const keyB = registerCitation(c.document_b);
            const badgeCls = c.is_genuine_conflict ? "badge-contradicted" : "badge-partial";
            return `
              <div class="conflict-card">
                <div class="inline-row-between">
                  <h3>${escapeHtml(c.topic)}</h3>
                  <span class="badge ${badgeCls}">${escapeHtml(c.conflict_type)}</span>
                </div>
                <div class="split-grid">
                  <div class="evidence-item">
                    <div class="inline-row-between">
                      <strong>${escapeHtml(c.document_a.filename)}</strong>
                      <button type="button" class="citation-chip" data-cite-key="${keyA}">[${escapeHtml(c.document_a.citation_id)}]</button>
                    </div>
                    <div class="muted-small">${escapeHtml(c.document_a.location)}</div>
                    <p>${escapeHtml(c.document_a.statement)}</p>
                    <div class="muted-small">"${escapeHtml(c.document_a.excerpt)}"</div>
                  </div>
                  <div class="evidence-item">
                    <div class="inline-row-between">
                      <strong>${escapeHtml(c.document_b.filename)}</strong>
                      <button type="button" class="citation-chip" data-cite-key="${keyB}">[${escapeHtml(c.document_b.citation_id)}]</button>
                    </div>
                    <div class="muted-small">${escapeHtml(c.document_b.location)}</div>
                    <p>${escapeHtml(c.document_b.statement)}</p>
                    <div class="muted-small">"${escapeHtml(c.document_b.excerpt)}"</div>
                  </div>
                </div>
                <div>
                  <div class="section-kicker">Contextual Explanation</div>
                  <p class="muted">${escapeHtml(c.explanation)}</p>
                </div>
              </div>
            `;
          })
          .join("")}
      `;
    } catch (err) {
      if (err.name === "AbortError") return;
      area.innerHTML = `<div class="panel-card" style="border-left:3px solid var(--danger);"><strong>Analysis failed</strong><p class="muted">${escapeHtml(err.message)}</p></div>`;
      showToast(err.message, "error");
    } finally {
      if (state.contradictionsController === controller) {
        setBusy(false);
      }
    }
  }

  // ------------------------------------------------------------------
  // Knowledge Graph Explorer (Cytoscape.js)
  // ------------------------------------------------------------------
  const NODE_COLORS = {
    Algorithm: "#a78bfa",
    Method: "#85b89a",
    Dataset: "#d5b477",
    Metric: "#38bdf8",
    Technology: "#7dd3fc",
    Concept: "#a0a0a0",
    Researcher: "#c4b5fd",
    Organization: "#99f6e4",
    Finding: "#d78b8b",
  };

  function renderGraphTypeFilters(data) {
    const wrap = document.getElementById("graphTypeFilters");
    const types = Object.keys((data && data.stats && data.stats.entity_types) || {});
    if (!types.length) {
      wrap.innerHTML = "";
      return;
    }
    const allBtn = `<button type="button" class="filter-chip ${state.activeGraphType === "ALL" ? "active" : ""}" data-gtype="ALL">All Types (${data.stats.node_count})</button>`;
    const typeBtns = types
      .map(
        (t) => `<button type="button" class="filter-chip ${state.activeGraphType === t ? "active" : ""}" data-gtype="${escapeHtml(t)}">${escapeHtml(t)} (${data.stats.entity_types[t]})</button>`
      )
      .join("");
    wrap.innerHTML = allBtn + typeBtns;
    wrap.querySelectorAll(".filter-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeGraphType = btn.dataset.gtype;
        renderGraphTypeFilters(state.graphData);
        buildCytoscape(state.graphData);
      });
    });
  }

  function showClusterDetails(cluster) {
    const box = document.getElementById("graphClusterDetail");
    if (!cluster) {
      box.innerHTML = `<span class="muted-small">Select a cluster pill above to inspect its entities, related documents, and key relationships.</span>`;
      return;
    }
    const docs = (cluster.related_documents || [])
      .map((d) => `<span class="badge badge-neutral">${escapeHtml(d.filename)}</span>`)
      .join(" ");
    const ents = (cluster.important_entities || [])
      .map((e) => `<button type="button" class="filter-chip cluster-ent-btn" data-node-id="${escapeHtml(e.id)}">${escapeHtml(e.label)} (${e.degree})</button>`)
      .join(" ");
    const rels = (cluster.key_relationships || [])
      .map((r) => `<div class="muted-small">&bull; <strong>${escapeHtml(r.source_label)}</strong> <code>${escapeHtml(r.relation)}</code> <strong>${escapeHtml(r.target_label)}</strong></div>`)
      .join("");

    box.innerHTML = `
      <div class="inline-row-between">
        <strong>${escapeHtml(cluster.cluster_name)}</strong>
        <span class="badge badge-accent">${cluster.entity_count} entities &middot; ${cluster.edge_count} edges</span>
      </div>
      <div class="muted-small">Topics: ${escapeHtml((cluster.main_topics || []).join(", "))}</div>
      <div><div class="section-kicker" style="margin-bottom:0.25rem;">Important Entities</div><div class="chip-row">${ents}</div></div>
      <div><div class="section-kicker" style="margin-bottom:0.25rem;">Related Documents</div><div class="chip-row">${docs}</div></div>
      <div><div class="section-kicker" style="margin-bottom:0.25rem;">Key Relationships</div><div class="stack-sm">${rels || '<span class="muted-small">No internal edges</span>'}</div></div>
    `;
    box.querySelectorAll(".cluster-ent-btn").forEach((btn) => {
      btn.addEventListener("click", () => focusAndInspectNode(btn.dataset.nodeId, 1));
    });
  }

  function renderGraphClusters(data) {
    const bar = document.getElementById("graphClusterBar");
    const clusters = (data && data.clusters) || [];
    document.getElementById("graphClusterCountLabel").textContent = `${clusters.length} cluster(s)`;
    if (!clusters.length) {
      bar.innerHTML = "";
      showClusterDetails(null);
      return;
    }
    const allPill = `<button type="button" class="filter-chip ${state.activeGraphCluster === "ALL" ? "active" : ""}" data-cluster-id="ALL">All Clusters (${clusters.length})</button>`;
    const clusterPills = clusters
      .map(
        (c) => `<button type="button" class="filter-chip ${state.activeGraphCluster === c.cluster_id ? "active" : ""}" data-cluster-id="${escapeHtml(c.cluster_id)}">${escapeHtml(c.cluster_name)} (${c.entity_count})</button>`
      )
      .join("");
    bar.innerHTML = allPill + clusterPills;
    bar.querySelectorAll(".filter-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeGraphCluster = btn.dataset.clusterId;
        state.focusedNodeId = null;
        renderGraphClusters(state.graphData);
        const found = clusters.find((c) => c.cluster_id === state.activeGraphCluster) || null;
        showClusterDetails(found);
        buildCytoscape(state.graphData);
      });
    });
    const active = clusters.find((c) => c.cluster_id === state.activeGraphCluster) || clusters[0];
    showClusterDetails(active);
  }

  function renderCrossDocumentPanel(data) {
    const grid = document.getElementById("graphInsightsGrid");
    const list = document.getElementById("graphCrossDocList");
    const items = (data && data.cross_document_entities) || [];
    document.getElementById("graphCrossDocCountLabel").textContent = `${items.length} shared entity(ies)`;
    if (!data || !data.nodes || !data.nodes.length) {
      grid.style.display = "none";
      return;
    }
    grid.style.display = "grid";
    if (!items.length) {
      list.innerHTML = `<span class="muted-small">Upload or select at least 2 related documents to discover shared cross-document entities.</span>`;
      return;
    }
    list.innerHTML = items
      .slice(0, 8)
      .map(
        (item) => `
      <div class="evidence-item">
        <div class="inline-row-between">
          <button type="button" class="text-btn cross-doc-node-btn" data-node-id="${escapeHtml(item.entity_id)}">${escapeHtml(item.canonical_name)}</button>
          <span class="badge badge-accent">${item.document_count} docs</span>
        </div>
        <div class="muted-small">${escapeHtml(item.type)} &middot; ${escapeHtml((item.documents || []).map((d) => d.filename).join(", "))}</div>
        ${
          item.related_methodologies && item.related_methodologies.length
            ? `<div class="muted-small">Methods: ${escapeHtml(item.related_methodologies.join(", "))}</div>`
            : ""
        }
        ${
          item.shared_datasets && item.shared_datasets.length
            ? `<div class="muted-small">Datasets: ${escapeHtml(item.shared_datasets.join(", "))}</div>`
            : ""
        }
        ${
          item.conflicting_relationships && item.conflicting_relationships.length
            ? `<div class="muted-small" style="color:var(--danger);">Conflicting edges: ${item.conflicting_relationships.length}</div>`
            : ""
        }
      </div>`
      )
      .join("");
    list.querySelectorAll(".cross-doc-node-btn").forEach((btn) => {
      btn.addEventListener("click", () => focusAndInspectNode(btn.dataset.nodeId, 1));
    });
  }

  function focusAndInspectNode(nodeId, hops = 1) {
    if (!state.graphData) return;
    const node = (state.graphData.nodes || []).find((n) => n.id === nodeId);
    if (!node) return;
    state.focusedNodeId = nodeId;
    state.focusHops = hops;
    buildCytoscape(state.graphData);
    showNodeDetails(node);
  }

  function showNodeDetails(nodeData) {
    const panel = document.getElementById("graphDetailPanel");
    const connectedEdges = (state.graphData.edges || []).filter(
      (e) => e.source === nodeData.id || e.target === nodeData.id
    );
    const docsHtml = (nodeData.documents || [])
      .map((d) => `<span class="badge badge-neutral">${escapeHtml(d.filename)}</span>`)
      .join(" ");

    const aliasesHtml =
      nodeData.aliases && nodeData.aliases.length
        ? `<div class="muted-small">Merged aliases: ${escapeHtml(nodeData.aliases.join(", "))}</div>`
        : "";

    const edgesHtml = connectedEdges
      .map((e) => {
        const key = registerCitation(e.citation);
        const neighborId = e.source === nodeData.id ? e.target : e.source;
        const neighborLabel = e.source === nodeData.id ? e.target_label : e.source_label;
        const arrow = e.source === nodeData.id ? "→" : "←";
        const tag = e.inferred ? "Inferred" : "Direct";
        return `
          <div class="evidence-item">
            <div class="inline-row-between">
              <strong>${escapeHtml(e.relation)}</strong>
              <div class="inline-row">
                <span class="badge badge-neutral">${Math.round((e.confidence || 0.8) * 100)}%</span>
                <span class="badge ${e.inferred ? "badge-partial" : "badge-supported"}">${tag}</span>
              </div>
            </div>
            <div>
              ${arrow} <button type="button" class="text-btn jump-node-btn" data-node-id="${escapeHtml(neighborId)}">${escapeHtml(neighborLabel)}</button>
            </div>
            <div class="muted-small">${escapeHtml(e.supporting_evidence || e.evidence_note || "")}</div>
            <button type="button" class="citation-chip" data-cite-key="${key}">[${escapeHtml(e.citation.citation_id)}] ${escapeHtml(e.source_document || e.citation.filename)} · ${escapeHtml(e.page_or_section || e.citation.location)}</button>
          </div>
        `;
      })
      .join("");

    const evHtml = (nodeData.evidence || [])
      .slice(0, 6)
      .map((ev) => {
        const key = registerCitation(ev);
        return `<button type="button" class="source-pill" data-cite-key="${key}"><strong>[${escapeHtml(ev.citation_id)}]</strong><span>${escapeHtml(ev.filename)} · ${escapeHtml(ev.location)}</span></button>`;
      })
      .join("");

    panel.innerHTML = `
      <div class="inline-row-between">
        <h3>${escapeHtml(nodeData.label)}</h3>
        <span class="badge badge-accent">${escapeHtml(nodeData.type)}</span>
      </div>
      <div class="muted-small">
        Degree: ${nodeData.degree} &middot; Mentions: ${nodeData.mention_count}
        ${nodeData.cluster_name ? ` &middot; Cluster: ${escapeHtml(nodeData.cluster_name)}` : ""}
        ${nodeData.cross_document ? " &middot; <strong>Cross-Document</strong>" : ""}
      </div>
      ${aliasesHtml}
      <p class="muted">${escapeHtml(nodeData.description || "")}</p>
      <div class="inline-row">
        <button type="button" class="btn btn-outline btn-sm" id="focus1HopBtn">Focus 1-Hop</button>
        <button type="button" class="btn btn-outline btn-sm" id="expand2HopBtn">Expand 2-Hop</button>
        <button type="button" class="btn btn-ghost btn-sm" id="unfocusNodeBtn">Full View</button>
      </div>
      <div>
        <div class="section-kicker" style="margin-bottom:0.3rem;">Source Documents (${(nodeData.documents || []).length})</div>
        <div class="chip-row">${docsHtml}</div>
      </div>
      <div>
        <div class="section-kicker" style="margin-bottom:0.3rem;">Supporting Excerpts</div>
        <div class="stack-sm">${evHtml || '<span class="muted-small">No direct excerpts</span>'}</div>
      </div>
      <div>
        <div class="section-kicker" style="margin-bottom:0.3rem;">Connected Entities &amp; Edges (${connectedEdges.length})</div>
        <div class="stack-sm">${edgesHtml || '<span class="muted-small">No connected edges</span>'}</div>
      </div>
    `;

    document.getElementById("focus1HopBtn").addEventListener("click", () => focusAndInspectNode(nodeData.id, 1));
    document.getElementById("expand2HopBtn").addEventListener("click", () => focusAndInspectNode(nodeData.id, 2));
    document.getElementById("unfocusNodeBtn").addEventListener("click", () => {
      state.focusedNodeId = null;
      buildCytoscape(state.graphData);
    });
    panel.querySelectorAll(".jump-node-btn").forEach((btn) => {
      btn.addEventListener("click", () => focusAndInspectNode(btn.dataset.nodeId, 1));
    });
  }

  function showEdgeDetails(edgeData) {
    const panel = document.getElementById("graphDetailPanel");
    const key = registerCitation(edgeData.citation);
    panel.innerHTML = `
      <div class="inline-row-between">
        <h3>${escapeHtml(edgeData.relation)}</h3>
        <div class="inline-row">
          <span class="badge badge-neutral">Conf: ${Math.round((edgeData.confidence || 0.8) * 100)}%</span>
          <span class="badge ${edgeData.inferred ? "badge-partial" : "badge-supported"}">${edgeData.inferred ? "Inferred" : "Direct"}</span>
        </div>
      </div>
      <p>
        <button type="button" class="text-btn edge-jump-btn" data-node-id="${escapeHtml(edgeData.source)}">${escapeHtml(edgeData.source_label)}</button>
        &rarr;
        <button type="button" class="text-btn edge-jump-btn" data-node-id="${escapeHtml(edgeData.target)}">${escapeHtml(edgeData.target_label)}</button>
      </p>
      <div class="muted-small">Method: <code>${escapeHtml(edgeData.extraction_method || "llm_extraction")}</code></div>
      <div>
        <div class="section-kicker" style="margin-bottom:0.25rem;">Supporting Evidence</div>
        <p class="muted">${escapeHtml(edgeData.supporting_evidence || edgeData.evidence_note || "")}</p>
      </div>
      <div>
        <div class="section-kicker" style="margin-bottom:0.25rem;">Source Reference</div>
        <button type="button" class="source-pill" data-cite-key="${key}">
          <strong>[${escapeHtml(edgeData.citation.citation_id)}]</strong>
          <span>${escapeHtml(edgeData.source_document || edgeData.citation.filename)} (${escapeHtml(edgeData.page_or_section || edgeData.citation.location)})</span>
        </button>
      </div>
    `;
    panel.querySelectorAll(".edge-jump-btn").forEach((btn) => {
      btn.addEventListener("click", () => focusAndInspectNode(btn.dataset.nodeId, 1));
    });
  }

  function _collectHopNeighbors(seedId, maxHops, allEdges) {
    const visited = new Set([seedId]);
    let frontier = new Set([seedId]);
    for (let h = 0; h < maxHops; h++) {
      const next = new Set();
      allEdges.forEach((e) => {
        if (frontier.has(e.source) && !visited.has(e.target)) {
          visited.add(e.target);
          next.add(e.target);
        }
        if (frontier.has(e.target) && !visited.has(e.source)) {
          visited.add(e.source);
          next.add(e.source);
        }
      });
      frontier = next;
    }
    return visited;
  }

  function buildCytoscape(data) {
    const container = document.getElementById("cyGraph");
    const emptyOverlay = document.getElementById("graphEmptyOverlay");
    if (!data || !data.nodes || !data.nodes.length) {
      emptyOverlay.style.display = "grid";
      if (state.cy) {
        state.cy.destroy();
        state.cy = null;
      }
      return;
    }
    emptyOverlay.style.display = "none";

    const query = (state.graphSearchQuery || "").trim().toLowerCase();
    let filteredNodes = data.nodes.filter((n) => {
      if (state.activeGraphType !== "ALL" && n.type !== state.activeGraphType) return false;
      if (state.activeGraphCluster !== "ALL" && n.cluster_id !== state.activeGraphCluster) return false;
      if (query) {
        const labelMatch = (n.label || "").toLowerCase().includes(query);
        const aliasMatch = (n.aliases || []).some((a) => a.toLowerCase().includes(query));
        if (!labelMatch && !aliasMatch) return false;
      }
      return true;
    });

    if (state.focusedNodeId) {
      const hopIds = _collectHopNeighbors(state.focusedNodeId, state.focusHops, data.edges || []);
      filteredNodes = filteredNodes.filter((n) => hopIds.has(n.id));
    }

    const allowedIds = new Set(filteredNodes.map((n) => n.id));
    const filteredEdges = (data.edges || []).filter((e) => {
      if (!allowedIds.has(e.source) || !allowedIds.has(e.target)) return false;
      if (state.graphRelFilter === "DIRECT" && e.inferred) return false;
      if (state.graphRelFilter === "INFERRED" && !e.inferred) return false;
      return true;
    });

    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    const textColor = isLight ? "#141413" : "#f4f2ee";
    const edgeColor = isLight ? "#787772" : "#52525b";

    const elements = [
      ...filteredNodes.map((n) => ({
        data: { ...n, color: NODE_COLORS[n.type] || "#a0a0a0" },
      })),
      ...filteredEdges.map((e) => ({ data: { ...e } })),
    ];

    if (state.cy) state.cy.destroy();
    const layoutName = document.getElementById("graphLayoutSelect").value || "cose";
    const layoutCfg =
      layoutName === "cose"
        ? {
            name: "cose",
            animate: false,
            padding: 36,
            nodeRepulsion: 14000,
            idealEdgeLength: 115,
            spacingFactor: 1.35,
          }
        : layoutName === "concentric"
        ? {
            name: "concentric",
            animate: false,
            padding: 36,
            minNodeSpacing: 45,
            concentric: (node) => node.data("degree") || 1,
            levelWidth: () => 2,
          }
        : { name: layoutName, animate: false, padding: 36 };

    state.cy = window.cytoscape({
      container,
      elements,
      style: [
        {
          selector: "node",
          style: {
            label: "data(label)",
            "background-color": "data(color)",
            color: textColor,
            "font-size": "10.5px",
            "font-family": "Inter, sans-serif",
            "text-valign": "bottom",
            "text-margin-y": 6,
            "text-background-color": isLight ? "#f6f5f1" : "#090909",
            "text-background-opacity": 0.85,
            "text-background-padding": "2px",
            "text-max-width": "130px",
            "text-wrap": "ellipsis",
            width: "mapData(degree, 0, 10, 22, 44)",
            height: "mapData(degree, 0, 10, 22, 44)",
          },
        },
        {
          selector: "node[?cross_document]",
          style: {
            "border-width": 2,
            "border-color": "#f4f2ee",
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.4,
            "line-color": edgeColor,
            "target-arrow-color": edgeColor,
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            label: "data(relation)",
            "font-size": "8px",
            color: edgeColor,
            "text-rotation": "autorotate",
            "text-background-color": isLight ? "#f6f5f1" : "#090909",
            "text-background-opacity": 0.82,
            "text-background-padding": "1px",
          },
        },
        {
          selector: "edge[?inferred]",
          style: { "line-style": "dashed" },
        },
        {
          selector: "node:selected",
          style: {
            "border-width": 3,
            "border-color": "#a78bfa",
          },
        },
        {
          selector: ".dimmed",
          style: { opacity: 0.18 },
        },
      ],
      layout: layoutCfg,
    });

    state.cy.on("tap", "node", (evt) => {
      const target = evt.target;
      state.cy.elements().addClass("dimmed");
      target.closedNeighborhood().removeClass("dimmed");
      showNodeDetails(target.data());
    });
    state.cy.on("tap", "edge", (evt) => {
      const target = evt.target;
      state.cy.elements().addClass("dimmed");
      target.removeClass("dimmed");
      target.connectedNodes().removeClass("dimmed");
      showEdgeDetails(target.data());
    });
    state.cy.on("tap", (evt) => {
      if (evt.target === state.cy) {
        state.cy.elements().removeClass("dimmed");
      }
    });
  }

  function resetGraphFilters() {
    state.activeGraphType = "ALL";
    state.activeGraphCluster = "ALL";
    state.graphSearchQuery = "";
    state.graphRelFilter = "ALL";
    state.focusedNodeId = null;
    state.focusHops = 1;
    const searchEl = document.getElementById("graphSearchInput");
    const relEl = document.getElementById("graphRelFilter");
    if (searchEl) searchEl.value = "";
    if (relEl) relEl.value = "ALL";
    if (state.graphData) {
      renderGraphTypeFilters(state.graphData);
      renderGraphClusters(state.graphData);
      buildCytoscape(state.graphData);
      if (state.cy) state.cy.fit(null, 30);
    }
  }

  async function loadKnowledgeGraph(forceRefresh = false) {
    setBusy(true, "Extracting entities, relationships, clusters & cross-document links...");
    try {
      const data = await apiFetch("/api/knowledge-graph", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_ids: getScopedDocumentIds(),
          force_refresh: forceRefresh,
        }),
      });
      state.graphData = data;
      state.activeGraphType = "ALL";
      state.activeGraphCluster = "ALL";
      state.focusedNodeId = null;
      const s = data.stats || {};
      document.getElementById("graphStatsLine").textContent =
        `${s.node_count || 0} nodes · ${s.edge_count || 0} edges (${s.direct_edges_count || 0} direct / ${s.inferred_edges_count || 0} inferred) · ${s.cluster_count || 0} clusters · ${s.cross_document_count || 0} cross-doc`;

      renderGraphTypeFilters(data);
      renderGraphClusters(data);
      renderCrossDocumentPanel(data);
      buildCytoscape(data);
      if (data.nodes && data.nodes.length) {
        showToast(
          `Graph ready: ${s.node_count} nodes, ${s.edge_count} edges, ${s.cluster_count} clusters (${data.extraction_mode}).`,
          "success"
        );
      } else {
        showToast("No entities extracted — upload or load documents first.", "warning");
      }
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  // ------------------------------------------------------------------
  // Research Intelligence
  // ------------------------------------------------------------------
  function renderInlineCits(citations) {
    if (!citations || !citations.length) return "";
    return `<div class="chip-row mt-sm">${citations
      .map((c) => {
        const key = registerCitation(c);
        return `<button type="button" class="citation-chip" data-cite-key="${key}">[${escapeHtml(c.citation_id)}] ${escapeHtml(c.filename)}</button>`;
      })
      .join("")}</div>`;
  }

  async function runIntelligence(forceRefresh = false) {
    const mode = state.intelMode;
    const area = document.getElementById("intelResultArea");
    const endpoints = {
      gaps: "/api/intelligence/gaps",
      methodologies: "/api/intelligence/methodologies",
      timeline: "/api/intelligence/timeline",
    };
    if (state.intelController) {
      state.intelController.abort();
    }
    const controller = new AbortController();
    state.intelController = controller;
    setBusy(true, `Running ${mode} intelligence analysis...`);
    area.innerHTML = `<div class="panel-card"><p class="muted">Running ${escapeHtml(mode)} analysis...</p></div>`;
    try {
      const data = await apiFetch(endpoints[mode], {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          document_ids: getScopedDocumentIds(),
          force_refresh: forceRefresh,
        }),
      });

      if (mode === "gaps") {
        const renderSection = (title, items, titleKey, bodyKey) => `
          <div class="panel-card">
            <h3>${escapeHtml(title)}</h3>
            <div class="stack-sm mt-sm">
              ${
                items && items.length
                  ? items
                      .map(
                        (it) => `
                    <div class="evidence-item">
                      <strong>${escapeHtml(it[titleKey] || "")}</strong>
                      <p class="muted">${escapeHtml(it[bodyKey] || "")}</p>
                      ${renderInlineCits(it.citations)}
                    </div>`
                      )
                      .join("")
                  : '<p class="muted-small">None observed in this corpus.</p>'
              }
            </div>
          </div>
        `;
        area.innerHTML = `
          <div class="panel-card" style="border-left:3px solid var(--warning);">
            <strong>Scope Disclaimer</strong>
            <p class="muted">${escapeHtml(data.scope_disclaimer || "")}</p>
          </div>
          <div class="split-grid">
            ${renderSection("Repeated Limitations", data.repeated_limitations, "limitation", "observation")}
            ${renderSection("High-Attention Topics", data.high_attention_topics, "topic", "coverage_summary")}
            ${renderSection("Frequent Methods", data.frequent_methods, "method", "usage_context")}
            ${renderSection("Limited Coverage Areas", data.limited_coverage_areas, "area", "evidence_note")}
            ${renderSection("Underexplored Combinations", data.underexplored_combinations, "combination", "rationale")}
            ${renderSection("Future Research Questions", data.future_research_questions, "question", "grounded_motivation")}
          </div>
        `;
      } else if (mode === "methodologies") {
        const rows = data.comparisons || [];
        if (!rows.length) {
          area.innerHTML = `<div class="panel-card"><p class="muted">No indexed documents available to compare.</p></div>`;
          return;
        }
        area.innerHTML = `
          <div class="panel-card">
            <div class="panel-header">
              <h3>Structured Methodology Comparison (${rows.length} documents)</h3>
            </div>
            <div class="table-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Objective</th>
                    <th>Methodology</th>
                    <th>Models / Algorithms</th>
                    <th>Dataset</th>
                    <th>Metrics</th>
                    <th>Findings</th>
                    <th>Limitations</th>
                    <th>Sources</th>
                  </tr>
                </thead>
                <tbody>
                  ${rows
                    .map(
                      (r) => `
                    <tr>
                      <td><strong>${escapeHtml(r.document_title)}</strong><div class="muted-small">${escapeHtml(r.filename)}</div></td>
                      <td>${escapeHtml(r.research_objective)}</td>
                      <td>${escapeHtml(r.methodology)}</td>
                      <td>${escapeHtml(r.models_or_algorithms)}</td>
                      <td>${escapeHtml(r.dataset_information)}</td>
                      <td>${escapeHtml(r.evaluation_metrics)}</td>
                      <td>${escapeHtml(r.reported_findings)}</td>
                      <td>${escapeHtml(r.limitations)}</td>
                      <td>${renderInlineCits(r.citations)}</td>
                    </tr>`
                    )
                    .join("")}
                </tbody>
              </table>
            </div>
          </div>
        `;
      } else {
        const items = data.timeline || [];
        if (!items.length) {
          area.innerHTML = `<div class="panel-card"><p class="muted">No indexed documents available for timeline construction.</p></div>`;
          return;
        }
        area.innerHTML = `
          <div class="timeline-list">
            ${items
              .map(
                (t) => `
              <div class="timeline-card">
                <div class="inline-row-between">
                  <div class="inline-row">
                    <span class="badge badge-accent">${escapeHtml(t.publication_year)}</span>
                    <span class="badge badge-neutral">${escapeHtml(t.date_source)}</span>
                  </div>
                  <span class="muted-small">${escapeHtml(t.filename)}</span>
                </div>
                <h3 style="margin-top:0.4rem;">${escapeHtml(t.document_title)}</h3>
                <div class="muted-small">Authors: ${escapeHtml(t.authors)}</div>
                <div class="stack-sm mt-sm">
                  <div><strong>Focus:</strong> ${escapeHtml(t.research_focus)}</div>
                  <div><strong>Methodology:</strong> ${escapeHtml(t.methodology)}</div>
                  <div><strong>Main Findings:</strong> ${escapeHtml(t.main_findings)}</div>
                  <div><strong>Key Developments:</strong> ${escapeHtml(t.important_developments)}</div>
                </div>
                ${renderInlineCits(t.citations)}
              </div>`
              )
              .join("")}
          </div>
        `;
      }
    } catch (err) {
      if (err.name === "AbortError") return;
      area.innerHTML = `<div class="panel-card" style="border-left:3px solid var(--danger);"><strong>Analysis failed</strong><p class="muted">${escapeHtml(err.message)}</p></div>`;
      showToast(err.message, "error");
    } finally {
      if (state.intelController === controller) {
        setBusy(false);
      }
    }
  }

  // ------------------------------------------------------------------
  // Evaluation & Settings
  // ------------------------------------------------------------------
  async function refreshEvaluation() {
    const area = document.getElementById("evaluationMetricsArea");
    try {
      const data = await apiFetch("/api/evaluation");
      if (!data.available || !data.results) {
        area.innerHTML = `No benchmark run recorded yet. Run <code>python evaluation/run_eval.py</code> to generate real metrics.`;
        return;
      }
      const m = data.results.summary || {};
      state.evalSummary = m;
      renderOverview();
      area.innerHTML = `
        <div class="metric-grid">
          <div class="metric-box"><div class="metric-value">${m.recall_at_5 ?? "—"}</div><div class="metric-label">Recall@5</div></div>
          <div class="metric-box"><div class="metric-value">${m.citation_validity_rate ?? "—"}</div><div class="metric-label">Citation Validity</div></div>
          <div class="metric-box"><div class="metric-value">${m.claim_accuracy ?? "—"}</div><div class="metric-label">Claim Accuracy</div></div>
          <div class="metric-box"><div class="metric-value">${m.avg_retrieval_latency_ms ?? "—"} ms</div><div class="metric-label">Avg Retrieval Latency</div></div>
          <div class="metric-box"><div class="metric-value">${m.avg_e2e_latency_ms ?? "—"} ms</div><div class="metric-label">Avg E2E Latency</div></div>
          <div class="metric-box"><div class="metric-value">${m.total_questions ?? "—"}</div><div class="metric-label">Benchmark Cases</div></div>
        </div>
        <div class="muted-small mt-sm">Measured at: ${escapeHtml(data.results.run_timestamp || "")}</div>
      `;
    } catch {
      area.textContent = "Unable to load evaluation metrics.";
    }
  }

  async function loadSettings() {
    try {
      const s = await apiFetch("/api/settings");
      const modelSelect = document.getElementById("settingModel");
      const activeModel = s.llm_model || "gemini-3.5-flash-lite";
      if (!Array.from(modelSelect.options).some((opt) => opt.value === activeModel)) {
        const opt = document.createElement("option");
        opt.value = activeModel;
        opt.textContent = activeModel;
        modelSelect.prepend(opt);
      }
      modelSelect.value = activeModel;
      if (s.llm_configured) {
        const statusText = document.getElementById("apiStatusText");
        if (statusText) statusText.textContent = activeModel;
      }
      document.getElementById("settingDefaultMode").value = s.default_chat_mode || "direct";
      document.getElementById("settingUseReranker").checked = Boolean(s.use_reranker);
      document.getElementById("settingResearcherName").value = s.researcher_name || "Lead Researcher";
      document.getElementById("settingResearcherOrg").value = s.researcher_org || "Query Nest Research Lab";
      document.getElementById("sidebarProfileName").textContent = s.researcher_name || "Lead Researcher";

      document.getElementById("settingApiKeyMasked").textContent = s.api_key_masked || "Not configured";
      document.getElementById("settingEmbedProvider").textContent = s.embedding_provider || "local";
      document.getElementById("settingEmbedModel").textContent = s.local_embed_model || "all-MiniLM-L6-v2";
      document.getElementById("settingMaxUpload").textContent = `${s.max_upload_mb || 100} MB`;

      // Apply saved default chat mode on initial load
      if (s.default_chat_mode) {
        state.chatMode = s.default_chat_mode;
        document.querySelectorAll(".seg-btn[data-mode]").forEach((b) => {
          b.classList.toggle("active", b.dataset.mode === state.chatMode);
        });
      }
    } catch {
      // Non-blocking
    }
  }

  async function saveSettings(e) {
    e.preventDefault();
    setBusy(true, "Saving workspace preferences...");
    try {
      const payload = {
        llm_model: document.getElementById("settingModel").value,
        default_chat_mode: document.getElementById("settingDefaultMode").value,
        use_reranker: document.getElementById("settingUseReranker").checked,
        researcher_name: document.getElementById("settingResearcherName").value.trim(),
        researcher_org: document.getElementById("settingResearcherOrg").value.trim(),
      };
      const updated = await apiFetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      document.getElementById("sidebarProfileName").textContent = updated.researcher_name || "Lead Researcher";
      await refreshHealth();
      showToast("Settings saved.", "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  // ------------------------------------------------------------------
  // Event Wiring
  // ------------------------------------------------------------------
  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.getElementById("collapseSidebarBtn").addEventListener("click", () => {
      document.getElementById("appShell").classList.toggle("sidebar-collapsed");
    });
    document.getElementById("mobileMenuBtn").addEventListener("click", () => {
      const shell = document.getElementById("appShell");
      if (window.innerWidth <= 860) {
        shell.classList.add("inspector-closed");
        document.getElementById("sidebar").classList.toggle("open");
      } else {
        shell.classList.toggle("sidebar-collapsed");
      }
    });
    document.getElementById("topbarSettingsBtn").addEventListener("click", () => switchTab("settings"));
    document.getElementById("toggleInspectorBtn").addEventListener("click", () => {
      document.getElementById("appShell").classList.toggle("inspector-closed");
    });
    document.getElementById("closeInspectorBtn").addEventListener("click", () => {
      document.getElementById("appShell").classList.add("inspector-closed");
    });

    document.getElementById("ovOpenChatBtn").addEventListener("click", () => switchTab("chat"));
    document.getElementById("ovOpenVerifyBtn").addEventListener("click", () => switchTab("verify"));
    document.getElementById("ovOpenLibraryBtn").addEventListener("click", () => switchTab("library"));

    document.getElementById("selectAllDocsBtn").addEventListener("click", () => {
      state.selectedDocIds.clear();
      renderScopeList();
      updateScopeLabels();
    });
    document.getElementById("sidebarSampleBtn").addEventListener("click", loadSampleCorpus);
    document.getElementById("librarySampleBtn").addEventListener("click", loadSampleCorpus);

    // Chat controls
    document.querySelectorAll(".seg-btn[data-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.chatMode = btn.dataset.mode;
        document.querySelectorAll(".seg-btn[data-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });

    document.getElementById("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      sendChatQuestion(document.getElementById("chatInput").value);
    });

    document.getElementById("chatInput").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        sendChatQuestion(e.target.value);
      }
    });

    document.getElementById("chatFeed").addEventListener("click", (e) => {
      const chip = e.target.closest(".prompt-chip[data-prompt]");
      if (chip) sendChatQuestion(chip.dataset.prompt);
    });

    document.getElementById("summarizeBtn").addEventListener("click", summarizeScope);
    document.getElementById("newSessionBtn").addEventListener("click", () => resetChatSession(false));
    document.getElementById("clearChatBtn").addEventListener("click", () => resetChatSession(true));

    // Claim verification
    document.querySelectorAll(".prompt-chip[data-claim]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("claimInput").value = btn.dataset.claim;
      });
    });

    document.getElementById("verifyForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const claim = document.getElementById("claimInput").value.trim();
      if (!claim) return showToast("Please enter a claim to verify.", "warning");
      setBusy(true, "Retrieving supporting & contradicting passages...");
      try {
        const res = await apiFetch("/api/verify-claim", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ claim, document_ids: getScopedDocumentIds() }),
        });
        renderVerificationResult(res);
        await refreshVerifications();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        setBusy(false);
      }
    });

    // Contradiction Lab
    document.getElementById("runContradictionsBtn").addEventListener("click", () => runContradictions(false));
    document.getElementById("refreshContradictionsBtn").addEventListener("click", () => runContradictions(true));

    // Knowledge Graph
    document.getElementById("buildGraphBtn").addEventListener("click", () => loadKnowledgeGraph(false));
    document.getElementById("refreshGraphBtn").addEventListener("click", () => loadKnowledgeGraph(true));
    document.getElementById("fitGraphBtn").addEventListener("click", () => {
      if (state.cy) state.cy.fit(null, 30);
    });
    document.getElementById("zoomInGraphBtn").addEventListener("click", () => {
      if (state.cy) state.cy.zoom(state.cy.zoom() * 1.2);
    });
    document.getElementById("zoomOutGraphBtn").addEventListener("click", () => {
      if (state.cy) state.cy.zoom(state.cy.zoom() * 0.82);
    });
    document.getElementById("resetGraphViewBtn").addEventListener("click", resetGraphFilters);
    document.getElementById("graphLayoutSelect").addEventListener("change", () => {
      if (state.graphData) buildCytoscape(state.graphData);
    });
    document.getElementById("graphSearchInput").addEventListener("input", (e) => {
      state.graphSearchQuery = e.target.value;
      if (state.graphData) buildCytoscape(state.graphData);
    });
    document.getElementById("graphRelFilter").addEventListener("change", (e) => {
      state.graphRelFilter = e.target.value;
      if (state.graphData) buildCytoscape(state.graphData);
    });

    // Research Intelligence sub-tabs
    document.querySelectorAll(".intel-tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mapTab = {
          gaps: "intelligence",
          methodologies: "methodologies",
          timeline: "timeline",
        };
        switchTab(mapTab[btn.dataset.intel] || "intelligence", true);
      });
    });
    document.getElementById("runIntelBtn").addEventListener("click", () => runIntelligence(false));
    document.getElementById("refreshIntelBtn").addEventListener("click", () => runIntelligence(true));

    // Upload & Library Filters
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      state.pendingFiles = Array.from(e.dataTransfer.files || []);
      renderPendingFiles();
    });
    fileInput.addEventListener("change", (e) => {
      state.pendingFiles = Array.from(e.target.files || []);
      renderPendingFiles();
    });
    document.getElementById("uploadForm").addEventListener("submit", handleUploadSubmit);
    document.getElementById("docSearchInput").addEventListener("input", renderDocumentTable);
    document.getElementById("docTypeFilter").addEventListener("change", renderDocumentTable);

    document.getElementById("clearLibraryBtn").addEventListener("click", async () => {
      if (!confirm("Delete ALL documents, chunks, vectors, and cached analyses?")) return;
      setBusy(true, "Clearing document library...");
      try {
        await apiFetch("/api/documents/clear", { method: "POST" });
        showToast("Document library cleared.", "success");
        await refreshDocuments();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        setBusy(false);
      }
    });
    document.getElementById("reloadEvalBtn").addEventListener("click", refreshEvaluation);

    // Settings
    document.getElementById("settingsForm").addEventListener("submit", saveSettings);
    document.getElementById("themeToggleBtn").addEventListener("click", toggleTheme);
  }

  document.addEventListener("DOMContentLoaded", async () => {
    initTheme();
    if (window.innerWidth <= 1200) {
      document.getElementById("appShell").classList.add("inspector-closed");
    }
    bindEvents();
    const initialHash = (window.location.hash || "").replace("#", "");
    if (initialHash && TAB_META[initialHash]) {
      switchTab(initialHash, false);
    } else {
      switchTab("chat", false);
    }
    await Promise.all([
      loadSettings(),
      refreshDocuments(),
      restoreLatestConversation(),
      refreshVerifications(),
      refreshEvaluation(),
    ]);
  });
})();
