const API_BASE = process.env.REACT_APP_API_BASE || "http://localhost:8000";
const JSON_HEADERS = { "Content-Type": "application/json" };

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      detail = body.detail || JSON.stringify(body);
    } catch (error) {
      try {
        detail = await response.text();
      } catch (ignored) {
        // keep HTTP status
      }
    }
    throw new Error(detail);
  }
  return response.json();
}

function query(params = {}) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      search.append(key, value);
    }
  });
  const text = search.toString();
  return text ? `?${text}` : "";
}

export const getStrategies = () => request("/research/strategies");

export const researchRepair = (payload) =>
  request("/research/repair", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const getTrace = (runId) => request(`/research/traces/${runId}`);

export const submitFeedback = (payload) =>
  request("/research/feedback", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const getReviews = (params = {}) =>
  request(`/research/reviews${query(params)}`);

export const getStoreRules = (params = {}) =>
  request(`/research/store/rules${query(params)}`);

export const createRule = (payload) =>
  request("/research/store/rules", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const getStoreCases = (params = {}) =>
  request(`/research/store/cases${query(params)}`);

export const createCase = (payload) =>
  request("/research/store/cases", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const getStoreStats = () => request("/research/store/stats");

export const getStoreAudit = (params = {}) =>
  request(`/research/store/audit${query(params)}`);

export const getStoreDatasets = () => request("/research/store/datasets");

export const clearStoreKnowledge = (payload = {}) =>
  request("/research/store/clear", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const importBundledKnowledge = (dataset) =>
  request(`/research/store/import/${encodeURIComponent(dataset)}`, {
    method: "POST",
  });

export const bootstrapKnowledge = (dataset, file) => {
  const formData = new FormData();
  formData.append("file", file);
  return request(`/research/store/bootstrap/${encodeURIComponent(dataset)}`, {
    method: "POST",
    body: formData,
  });
};

export const importKnowledgeFiles = (dataset, rulesFile, casesFile) => {
  const formData = new FormData();
  if (rulesFile) formData.append("rules_file", rulesFile);
  if (casesFile) formData.append("cases_file", casesFile);
  return request(`/research/store/import-files/${encodeURIComponent(dataset)}`, {
    method: "POST",
    body: formData,
  });
};

export const getRuleCandidates = (params = {}) =>
  request(`/research/evolution/candidates${query(params)}`);

export const discoverCandidates = (payload) =>
  request("/research/evolution/discover", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const draftRuleCandidates = (payload) =>
  request("/research/evolution/draft", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const draftRulesFromCleanSample = (file, payload = {}) => {
  const formData = new FormData();
  formData.append("file", file);
  Object.entries(payload).forEach(([key, value]) => {
    if (value !== undefined && value !== null) formData.append(key, value);
  });
  return request("/research/evolution/draft-clean", {
    method: "POST",
    body: formData,
  });
};

export const checkCandidate = (candidateId, payload = {}) =>
  request(`/research/evolution/candidates/${candidateId}/check`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const editCandidate = (candidateId, payload = {}) =>
  request(`/research/evolution/candidates/${candidateId}/edit`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const deferCandidate = (candidateId, payload = {}) =>
  request(`/research/evolution/candidates/${candidateId}/defer`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const getConfirmedValues = (params = {}) =>
  request(`/research/store/confirmed-values${query(params)}`);

export const recheckRuleCounterexamples = (ruleId, payload = {}) =>
  request(`/research/store/rules/${ruleId}/recheck-counterexamples`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const approveCandidate = (candidateId, payload = {}) =>
  request(`/research/evolution/candidates/${candidateId}/approve`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const rejectCandidate = (candidateId, payload = {}) =>
  request(`/research/evolution/candidates/${candidateId}/reject`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const editCandidateScope = (candidateId, payload = {}) =>
  request(`/research/evolution/candidates/${candidateId}/edit-scope`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export const setRuleStatus = (ruleId, action, payload = {}) =>
  request(`/research/store/rules/${ruleId}/${action}`, {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });

export { API_BASE };
