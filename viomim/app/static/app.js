const state = {
  domains: [],
  currentDomain: null,
  currentIndex: 0,
  totalInDomain: 0,
  lastPayload: null,
  filterQuery: "",
};

const els = {
  domainSelect: document.getElementById("domain-select"),
  prevBtn: document.getElementById("prev-btn"),
  randomBtn: document.getElementById("random-btn"),
  nextBtn: document.getElementById("next-btn"),
  caseCounter: document.getElementById("case-counter"),
  caseIdPill: document.getElementById("case-id-pill"),
  streamPill: document.getElementById("stream-pill"),
  fieldFilter: document.getElementById("field-filter"),
  caseFieldsContainer: document.getElementById("case-fields-container"),
  treatmentText: document.getElementById("treatment-text"),
  dischargeFieldsContainer: document.getElementById("discharge-fields-container"),
  tabLeft: document.getElementById("tab-left"),
  tabRight: document.getElementById("tab-right"),
  panelLeft: document.getElementById("panel-left"),
  panelRight: document.getElementById("panel-right"),
};

function formatBytes(bytes) {
  if (bytes == null) return "—";
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function setLoading(isLoading) {
  els.randomBtn.disabled = isLoading;
  els.prevBtn.disabled = isLoading;
  els.nextBtn.disabled = isLoading;
  els.domainSelect.disabled = isLoading;
}

function renderKVRow(field, value) {
  const row = document.createElement("div");
  row.className = "kv-row";

  const keyEl = document.createElement("span");
  keyEl.className = "kv-key";
  keyEl.textContent = field;

  const valEl = document.createElement("div");
  valEl.className = "kv-val";
  valEl.textContent = value;

  row.appendChild(keyEl);
  row.appendChild(valEl);
  return row;
}

function renderCase() {
  const payload = state.lastPayload;
  if (!payload) return;

  const { record, meta } = payload;
  const query = state.filterQuery.trim().toLowerCase();

  state.currentIndex = meta.index;
  state.totalInDomain = meta.total;

  els.caseCounter.textContent = `${meta.domain_name} — Case #${meta.index + 1} / ${meta.total.toLocaleString()}`;
  els.caseIdPill.textContent = `case_id: ${record.case_id} | hadm_id: ${record.hadm_id || "—"}`;
  els.streamPill.textContent = `Streamed: ${formatBytes(meta.bytes_streamed)} (${meta.source.toUpperCase()})`;

  // Left panel: group clinical_case_fields by category
  els.caseFieldsContainer.innerHTML = "";
  const grouped = new Map();
  for (const item of record.clinical_case_fields || []) {
    if (
      query &&
      !item.field.toLowerCase().includes(query) &&
      !item.value.toLowerCase().includes(query)
    ) {
      continue;
    }
    const group = item.group || "Fields";
    if (!grouped.has(group)) grouped.set(group, []);
    grouped.get(group).push(item);
  }

  if (grouped.size === 0) {
    els.caseFieldsContainer.innerHTML = `<div class="empty-state">No clinical case fields match "${query}".</div>`;
  } else {
    for (const [groupName, items] of grouped.entries()) {
      const section = document.createElement("div");
      section.className = "field-group";

      const title = document.createElement("h3");
      title.className = "field-group-title";
      title.textContent = groupName;

      const list = document.createElement("div");
      list.className = "kv-list";
      for (const item of items) {
        list.appendChild(renderKVRow(item.field, item.value));
      }

      section.appendChild(title);
      section.appendChild(list);
      els.caseFieldsContainer.appendChild(section);
    }
  }

  // Right panel: free-text treatment recommendation
  els.treatmentText.textContent =
    record.treatment_recommendation || "No treatment recommendation text available.";

  // Right panel: discharge fields
  els.dischargeFieldsContainer.innerHTML = "";
  const dischargeFields = (record.discharge_fields || []).filter(
    (item) =>
      !query ||
      item.field.toLowerCase().includes(query) ||
      item.value.toLowerCase().includes(query)
  );

  if (dischargeFields.length === 0) {
    els.dischargeFieldsContainer.innerHTML = `<div class="empty-state">No discharge fields match filter.</div>`;
  } else {
    for (const item of dischargeFields) {
      els.dischargeFieldsContainer.appendChild(renderKVRow(item.field, item.value));
    }
  }
}

async function fetchCase(url) {
  setLoading(true);
  try {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    state.lastPayload = await res.json();
    renderCase();
  } catch (err) {
    els.caseFieldsContainer.innerHTML = `<div class="empty-state">Error loading case: ${err.message}</div>`;
  } finally {
    setLoading(false);
  }
}

function loadRandomCase() {
  if (!state.currentDomain) return;
  fetchCase(`/api/cases/random?domain=${encodeURIComponent(state.currentDomain)}`);
}

function loadAdjacentCase(delta) {
  if (!state.currentDomain || state.totalInDomain <= 0) return;
  const nextIdx = (state.currentIndex + delta + state.totalInDomain) % state.totalInDomain;
  fetchCase(`/api/cases/${encodeURIComponent(state.currentDomain)}/${nextIdx}`);
}

async function init() {
  try {
    const res = await fetch("/api/domains");
    const data = await res.json();
    state.domains = data.domains || [];

    els.domainSelect.innerHTML = "";
    for (const d of state.domains) {
      const opt = document.createElement("option");
      opt.value = d.slug;
      opt.textContent = `${d.name} (${d.count.toLocaleString()} cases)`;
      els.domainSelect.appendChild(opt);
    }

    if (state.domains.length > 0) {
      state.currentDomain = state.domains[0].slug;
      loadRandomCase();
    } else {
      els.caseFieldsContainer.innerHTML = `<div class="empty-state">No clinical domains found in dataset manifest.</div>`;
    }
  } catch (err) {
    els.caseFieldsContainer.innerHTML = `<div class="empty-state">Failed to load domains: ${err.message}</div>`;
  }
}

els.domainSelect.addEventListener("change", (e) => {
  state.currentDomain = e.target.value;
  loadRandomCase();
});

els.randomBtn.addEventListener("click", loadRandomCase);
els.prevBtn.addEventListener("click", () => loadAdjacentCase(-1));
els.nextBtn.addEventListener("click", () => loadAdjacentCase(1));

els.fieldFilter.addEventListener("input", (e) => {
  state.filterQuery = e.target.value;
  renderCase();
});

// Mobile tab switching
els.tabLeft.addEventListener("click", () => {
  els.tabLeft.classList.add("active");
  els.tabRight.classList.remove("active");
  els.panelLeft.classList.add("active-pane");
  els.panelRight.classList.remove("active-pane");
});

els.tabRight.addEventListener("click", () => {
  els.tabRight.classList.add("active");
  els.tabLeft.classList.remove("active");
  els.panelRight.classList.add("active-pane");
  els.panelLeft.classList.remove("active-pane");
});

init();
