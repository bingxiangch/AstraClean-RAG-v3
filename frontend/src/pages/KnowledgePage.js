import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Chip,
  Checkbox,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
  MenuItem,
  Paper,
  Stack,
  Tab,
  Tabs,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Typography,
  useTheme,
} from "@mui/material";

import {
  approveCandidate,
  checkCandidate,
  clearStoreKnowledge,
  createCase,
  createRule,
  deferCandidate,
  discoverCandidates,
  draftRuleCandidates,
  draftRulesFromCleanSample,
  editCandidate,
  getConfirmedValues,
  getRuleCandidates,
  getStoreCases,
  getStoreDatasets,
  getStoreRules,
  importBundledKnowledge,
  importKnowledgeFiles,
  rejectCandidate,
  setRuleStatus,
  recheckRuleCounterexamples,
} from "../api/research";

const statusColor = (status) => {
  if (status === "active" || status === "promoted") return "success";
  if (status === "disabled" || status === "unverified") return "warning";
  if (status === "revoked" || status === "rejected") return "error";
  return "default";
};

const checkColor = (status) => {
  if (status === "pass") return "success";
  if (status === "fail") return "error";
  return "warning";
};

const uniqueCorrections = (items) => {
  const seen = new Set();
  return items.filter((item) => {
    const key = `${item.dirty_value}\u0000${item.corrected_value}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
};

const KnowledgePage = () => {
  const theme = useTheme();
  const borderColor = theme.palette.border.main;
  const [tab, setTab] = useState(0);
  const [rules, setRules] = useState([]);
  const [cases, setCases] = useState([]);
  const [candidates, setCandidates] = useState([]);
  const [confirmedValues, setConfirmedValues] = useState([]);
  const [datasets, setDatasets] = useState({ stored: [], bundled: [] });
  const [loading, setLoading] = useState(false);
  const [discovering, setDiscovering] = useState(false);
  const [error, setError] = useState(null);
  const [notice, setNotice] = useState(null);
  const [importName, setImportName] = useState("addresstable");
  const [ruleFile, setRuleFile] = useState(null);
  const [caseFile, setCaseFile] = useState(null);
  const [discovery, setDiscovery] = useState({ dataset: "addresstable" });
  const [draftSource, setDraftSource] = useState("corrections");
  const [draftModel, setDraftModel] = useState("local_small");
  const [cleanSampleFile, setCleanSampleFile] = useState(null);
  const [details, setDetails] = useState(null);
  const [candidateEditor, setCandidateEditor] = useState({ open: false, candidate: null, description: "", applicability: "", exceptions: "" });
  const [ruleDialog, setRuleDialog] = useState({ open: false, dataset: "addresstable", column: "", description: "" });
  const [caseDialog, setCaseDialog] = useState({ open: false, dataset: "addresstable", column: "", dirtyValue: "", correctedValue: "" });
  const [clearDialog, setClearDialog] = useState({ open: false, allDatasets: false, alsoDerived: false, busy: false });
  const [learnDialog, setLearnDialog] = useState({
    open: false,
    step: 0,
    column: "",
    modelProfile: "strong",
    candidate: null,
    approvedRule: null,
    busy: false,
    error: null,
  });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ruleResult, caseResult, candidateResult, datasetResult, confirmedResult] = await Promise.all([
        getStoreRules(),
        getStoreCases({ include_covered: true }),
        getRuleCandidates(),
        getStoreDatasets(),
        getConfirmedValues(),
      ]);
      setRules(ruleResult);
      setCases(caseResult);
      setCandidates(candidateResult);
      setDatasets(datasetResult);
      setConfirmedValues(confirmedResult);
    } catch (loadError) {
      setError(loadError.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  const visibleRules = rules;
  const casesById = useMemo(
    () => Object.fromEntries(cases.map((item) => [item.case_id, item])),
    [cases]
  );

  const correctionColumns = useMemo(() => {
    const counts = new Map();
    cases.forEach((item) => {
      if (item.status !== "active") return;
      if (item.dataset_scope && importName && item.dataset_scope !== importName) return;
      counts.set(item.column, (counts.get(item.column) || 0) + 1);
    });
    return Array.from(counts.entries())
      .map(([column, count]) => ({ column, count }))
      .sort((left, right) => left.column.localeCompare(right.column));
  }, [cases, importName]);

  const learnCases = useMemo(
    () =>
      cases.filter(
        (item) =>
          item.status === "active" &&
          item.column === learnDialog.column &&
          (!item.dataset_scope || !importName || item.dataset_scope === importName)
      ),
    [cases, learnDialog.column, importName]
  );

  const learnCandidateCases = useMemo(() => {
    if (!learnDialog.candidate) return [];
    const ids = new Set(learnDialog.candidate.support_case_ids || []);
    return uniqueCorrections(cases.filter((item) => ids.has(item.case_id)));
  }, [cases, learnDialog.candidate]);

  const onImport = async () => {
    if (!importName) return;
    setError(null);
    try {
      const response = await importBundledKnowledge(importName);
      setNotice(`Imported ${response.rules} rules and ${response.cases} correction cases for ${response.dataset}.`);
      await load();
    } catch (importError) {
      setError(importError.message);
    }
  };

  const onImportFiles = async () => {
    if (!importName || (!ruleFile && !caseFile)) return;
    setError(null);
    try {
      const response = await importKnowledgeFiles(importName, ruleFile, caseFile);
      setNotice(`Imported ${response.rules} rules and ${response.cases} correction cases for ${response.dataset}.`);
      setRuleFile(null);
      setCaseFile(null);
      await load();
    } catch (importError) {
      setError(importError.message);
    }
  };

  const onClearStore = async () => {
    const dataset = clearDialog.allDatasets ? null : importName.trim();
    if (!clearDialog.allDatasets && !dataset) {
      setError("Enter the dataset to clear, or tick 'Clear every dataset'.");
      return;
    }
    setClearDialog((current) => ({ ...current, busy: true }));
    setError(null);
    try {
      const response = await clearStoreKnowledge({
        dataset,
        rules: true,
        cases: true,
        candidates: clearDialog.alsoDerived,
        confirmed_values: clearDialog.alsoDerived,
        reviews: clearDialog.alsoDerived,
        actor: "ui-reviewer",
      });
      const target = response.dataset || (clearDialog.allDatasets ? "all datasets" : dataset);
      setNotice(
        `Cleared ${response.deleted?.rules ?? 0} rule(s) and ${response.deleted?.cases ?? 0} case(s) for ${target}.`
      );
      setClearDialog({ open: false, allDatasets: false, alsoDerived: false, busy: false });
      await load();
    } catch (clearError) {
      setError(clearError.message);
      setClearDialog((current) => ({ ...current, busy: false }));
    }
  };

  const closeLearnDialog = () => {
    setLearnDialog({
      open: false,
      step: 0,
      column: "",
      modelProfile: "strong",
      candidate: null,
      approvedRule: null,
      busy: false,
      error: null,
    });
  };

  const openLearnDialog = () => {
    const preferred =
      correctionColumns.find((item) => item.column === "region") ||
      correctionColumns[0];
    if (!preferred) {
      setNotice("No active correction cases found. Import CL cases first.");
      return;
    }
    setLearnDialog({
      open: true,
      step: 0,
      column: preferred.column,
      modelProfile: "strong",
      candidate: null,
      approvedRule: null,
      busy: false,
      error: null,
    });
  };

  const onDraftLearnedRule = async () => {
    if (!importName || !learnDialog.column) return;
    setLearnDialog((current) => ({
      ...current,
      busy: true,
      error: null,
      candidate: null,
    }));
    try {
      const response = await draftRuleCandidates({
        dataset: importName,
        column: learnDialog.column,
        source: "corrections",
        max_rules_per_column: 1,
        max_values_per_column: 50,
        run_checks: true,
        model_profile: learnDialog.modelProfile,
        actor: "ui-reviewer",
      });
      const candidate = (response.candidates || [])[0];
      if (!candidate) {
        setLearnDialog((current) => ({
          ...current,
          busy: false,
          error:
            (response.notes || []).join(" ") ||
            "The model did not draft a rule for this column.",
        }));
        return;
      }
      setLearnDialog((current) => ({
        ...current,
        busy: false,
        step: 1,
        candidate,
        error: null,
      }));
    } catch (draftError) {
      setLearnDialog((current) => ({
        ...current,
        busy: false,
        error: draftError.message,
      }));
    }
  };

  const onApproveLearnedRule = async () => {
    const candidate = learnDialog.candidate;
    if (!candidate) return;
    const checks = candidate.checks;
    const failed = Boolean(
      checks &&
        (checks.consistency?.status === "fail" ||
          checks.preservation?.status === "fail")
    );
    let reason = "approved in acquisition wizard";
    if (failed) {
      const input = window.prompt(
        "Checks failed. Enter a reason for the reviewer override:",
        ""
      );
      if (input === null) return;
      if (!input.trim()) {
        setLearnDialog((current) => ({
          ...current,
          error: "A reason is required to override failed checks.",
        }));
        return;
      }
      reason = input.trim();
    }
    setLearnDialog((current) => ({ ...current, busy: true, error: null }));
    try {
      const response = await approveCandidate(candidate.candidate_id, {
        actor: "ui-reviewer",
        reason,
        acknowledge_check_failure: failed,
      });
      setLearnDialog((current) => ({
        ...current,
        busy: false,
        step: 2,
        approvedRule: response.rule,
      }));
      setNotice(`Rule added to DKB: ${response.rule?.rule_id || ""}`);
      await load();
    } catch (approveError) {
      setLearnDialog((current) => ({
        ...current,
        busy: false,
        error: approveError.message,
      }));
    }
  };

  const onRejectLearnedRule = async () => {
    const candidate = learnDialog.candidate;
    if (!candidate) return;
    if (!window.confirm("Reject this candidate rule?")) return;
    setLearnDialog((current) => ({ ...current, busy: true, error: null }));
    try {
      await rejectCandidate(candidate.candidate_id, {
        actor: "ui-reviewer",
        reason: "rejected in acquisition wizard",
      });
      setNotice("Candidate rejected; no rule was added.");
      await load();
      closeLearnDialog();
    } catch (rejectError) {
      setLearnDialog((current) => ({
        ...current,
        busy: false,
        error: rejectError.message,
      }));
    }
  };

  const onAddRule = async () => {
    try {
      await createRule({
        dataset: ruleDialog.dataset,
        column: ruleDialog.column,
        description: ruleDialog.description,
      });
      setRuleDialog({ open: false, dataset: ruleDialog.dataset, column: "", description: "" });
      setNotice("Rule added to DKB.");
      await load();
    } catch (createError) {
      setError(createError.message);
    }
  };

  const onAddCase = async () => {
    try {
      await createCase({
        dataset: caseDialog.dataset,
        column: caseDialog.column,
        dirty_value: caseDialog.dirtyValue,
        corrected_value: caseDialog.correctedValue,
      });
      setCaseDialog({ open: false, dataset: caseDialog.dataset, column: "", dirtyValue: "", correctedValue: "" });
      setNotice("Correction added to CL.");
      await load();
    } catch (createError) {
      setError(createError.message);
    }
  };

  const onRuleStatus = async (rule, action) => {
    if (action === "revoke" && !window.confirm("Revoke this rule? It remains in the audit history.")) {
      return;
    }
    try {
      await setRuleStatus(rule.rule_id, action, { actor: "ui-reviewer" });
      setNotice(action === "revoke" ? "Rule revoked." : action === "disable" ? "Rule disabled." : "Rule enabled.");
      await load();
    } catch (statusError) {
      setError(statusError.message);
    }
  };

  const onRecheckCounterexamples = async (rule) => {
    try {
      const updated = await recheckRuleCounterexamples(rule.rule_id, {
        actor: "ui-reviewer",
        model_profile: draftModel,
      });
      setDetails({ type: "rule", item: updated });
      setNotice("Counterexample check complete.");
      await load();
    } catch (recheckError) {
      setError(recheckError.message);
    }
  };

  const onDraft = async () => {
    setDiscovering(true);
    setError(null);
    try {
      const response = await draftRuleCandidates({
        dataset: discovery.dataset,
        source: draftSource,
        model_profile: draftModel,
        max_rules_per_column: 5,
        run_checks: true,
        actor: "ui-reviewer",
      });
      setCandidates(response.candidates || []);
      setNotice(
        response.candidates?.length
          ? `Drafted ${response.candidates.length} rule(s) with ${response.model_id || draftModel}. Review the checks and approve them in the table.`
          : (response.notes || []).join(" ") || "No new rules were drafted."
      );
      setTab(2);
    } catch (draftError) {
      setError(draftError.message);
    } finally {
      setDiscovering(false);
    }
  };

  const onDraftClean = async () => {
    if (!cleanSampleFile || !discovery.dataset) return;
    setDiscovering(true);
    setError(null);
    try {
      const response = await draftRulesFromCleanSample(cleanSampleFile, {
        dataset: discovery.dataset,
        model_profile: draftModel,
        max_rules_per_column: 5,
        max_rows: 100,
        run_checks: true,
        actor: "ui-reviewer",
      });
      setCandidates(response.candidates || []);
      setCleanSampleFile(null);
      setNotice(
        response.candidates?.length
          ? `Drafted ${response.candidates.length} rule(s) from the clean sample with ${response.model_id || draftModel}.`
          : (response.notes || []).join(" ") || "No new rules were drafted."
      );
      setTab(2);
    } catch (draftError) {
      setError(draftError.message);
    } finally {
      setDiscovering(false);
    }
  };

  const onDiscover = async () => {
    setDiscovering(true);
    setError(null);
    try {
      const response = await discoverCandidates({
        dataset: discovery.dataset,
        use_store: true,
        validate_candidates: true,
        actor: "ui-reviewer",
      });
      setCandidates(response.candidates || []);
      setNotice(`Discovery finished: ${response.candidates?.length || 0} candidate rule(s).`);
      setTab(2);
    } catch (discoverError) {
      setError(discoverError.message);
    } finally {
      setDiscovering(false);
    }
  };

  const onApprove = async (candidate) => {
    const checks = candidate.checks;
    const failed = Boolean(
      checks &&
        (checks.consistency?.status === "fail" ||
          checks.preservation?.status === "fail")
    );
    let reason = "approved in Knowledge UI";
    if (failed) {
      reason = window.prompt(
        "Checks failed. Enter a reason for the reviewer override:",
        ""
      );
      if (reason === null) return;
      if (!reason.trim()) {
        setError("A reason is required to override failed checks.");
        return;
      }
    }
    try {
      await approveCandidate(candidate.candidate_id, {
        actor: "ui-reviewer",
        reason,
        acknowledge_check_failure: failed,
      });
      setNotice("Candidate approved and added to DKB.");
      await load();
      setTab(0);
    } catch (approveError) {
      setError(approveError.message);
    }
  };

  const onCheck = async (candidate) => {
    try {
      const updated = await checkCandidate(candidate.candidate_id, {
        actor: "ui-reviewer",
        model_profile: draftModel,
      });
      setCandidates((current) =>
        current.map((item) =>
          item.candidate_id === updated.candidate_id ? updated : item
        )
      );
      setNotice("Candidate checks refreshed.");
    } catch (checkError) {
      setError(checkError.message);
    }
  };

  const onDefer = async (candidate) => {
    const reason = window.prompt("Deferral reason (optional):", "");
    if (reason === null) return;
    try {
      const updated = await deferCandidate(candidate.candidate_id, {
        actor: "ui-reviewer",
        reason,
      });
      setCandidates((current) =>
        current.map((item) =>
          item.candidate_id === updated.candidate_id ? updated : item
        )
      );
      setNotice("Candidate deferred.");
    } catch (deferError) {
      setError(deferError.message);
    }
  };

  const onEditCandidate = async () => {
    try {
      const updated = await editCandidate(candidateEditor.candidate.candidate_id, {
        actor: "ui-reviewer",
        description: candidateEditor.description,
        applicability_text: candidateEditor.applicability,
        exceptions: candidateEditor.exceptions
          .split("\n")
          .map((item) => item.trim())
          .filter(Boolean),
        model_profile: draftModel,
      });
      setCandidates((current) =>
        current.map((item) =>
          item.candidate_id === updated.candidate_id ? updated : item
        )
      );
      setCandidateEditor({ open: false, candidate: null, description: "", applicability: "", exceptions: "" });
      setNotice("Candidate edited and checks rerun.");
    } catch (editError) {
      setError(editError.message);
    }
  };

  const onReject = async (candidate) => {
    if (!window.confirm("Reject this candidate rule?")) return;
    try {
      await rejectCandidate(candidate.candidate_id, { actor: "ui-reviewer", reason: "rejected in Knowledge UI" });
      setNotice("Candidate rejected.");
      await load();
    } catch (rejectError) {
      setError(rejectError.message);
    }
  };

  return (
    <Box height="100%" width="100%" border={5} borderColor={borderColor} p={2} overflow="auto">
      <Typography variant="h5" fontWeight="bold">Knowledge</Typography>
      <Typography variant="body2" color="text.secondary" mb={2}>
        Domain rules (DKB) and validated correction history (CL). Recurring corrections can become candidate rules, then join DKB after validation and approval.
      </Typography>

      <Paper sx={{ p: 2, mb: 2 }}>
        <Stack spacing={1.5}>
          <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap">
            <TextField size="small" label="Dataset for imports" value={importName} onChange={(event) => setImportName(event.target.value)} />
            <Button variant="outlined" onClick={onImport} disabled={!importName}>Import bundled rules and cases</Button>
            <Button variant="outlined" color="error" onClick={() => setClearDialog({ open: true, allDatasets: false, alsoDerived: false, busy: false })}>
              Clear stored knowledge
            </Button>
            <Typography variant="caption" color="text.secondary">
              Stored: {datasets.stored.join(", ") || "none"} · Bundled: {datasets.bundled.join(", ") || "none"}
            </Typography>
          </Stack>
          <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap">
            <Button variant="outlined" component="label" size="small">
              Choose KB JSON
              <input hidden type="file" accept=".json,.jsonl" onChange={(event) => setRuleFile(event.target.files?.[0] || null)} />
            </Button>
            <Typography variant="caption" color="text.secondary">{ruleFile?.name || "No KB file"}</Typography>
            <Button variant="outlined" component="label" size="small">
              Choose CL JSON
              <input hidden type="file" accept=".json,.jsonl" onChange={(event) => setCaseFile(event.target.files?.[0] || null)} />
            </Button>
            <Typography variant="caption" color="text.secondary">{caseFile?.name || "No CL file"}</Typography>
            <Button variant="contained" size="small" onClick={onImportFiles} disabled={!importName || (!ruleFile && !caseFile)}>
              Import JSON files
            </Button>
          </Stack>
          <Typography variant="caption" color="text.secondary">
            Simple format — KB: {"{id, attr, text}"}; CL: {"{id, attr, dirty, clean, context}"}. Extended fields are also accepted.
          </Typography>
        </Stack>
      </Paper>

      {notice && <Alert severity="success" sx={{ mb: 2 }} onClose={() => setNotice(null)}>{notice}</Alert>}
      {error && <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError(null)}>{error}</Alert>}

      <Tabs value={tab} onChange={(_, value) => setTab(value)} sx={{ mb: 1 }}>
        <Tab label={`Domain Rules (DKB) · ${visibleRules.length}`} />
        <Tab label={`Correction History (CL) · ${cases.length}`} />
        <Tab label={`Learn Rules · ${candidates.length}`} />
      </Tabs>

      {tab === 0 && (
        <>
          <Stack direction="row" spacing={2} alignItems="center" mb={1}>
            <Button variant="contained" size="small" onClick={() => setRuleDialog((current) => ({ ...current, open: true }))}>Add rule</Button>
            <Typography variant="caption" color="text.secondary">
              Textual rules describe conventions. Executable rules are created by bootstrap, discovery, or imports.
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Click a row to inspect applicability, provenance and checks.
            </Typography>
          </Stack>
          <Paper square>
            <TableContainer>
              <Table size="small" stickyHeader>
                <TableHead><TableRow><TableCell>Rule</TableCell><TableCell>Column</TableCell><TableCell>Dataset</TableCell><TableCell>Source</TableCell><TableCell>Version</TableCell><TableCell>Status</TableCell><TableCell>Actions</TableCell></TableRow></TableHead>
                <TableBody>
                  {visibleRules.map((rule) => (
                    <TableRow
                      key={rule.rule_id}
                      hover
                      sx={{ cursor: "pointer" }}
                      onClick={() => setDetails({ type: "rule", item: rule })}
                    >
                      <TableCell sx={{ maxWidth: 420 }}>{rule.description || "Rule for this column"}</TableCell>
                      <TableCell>{rule.column}</TableCell>
                      <TableCell>{rule.dataset_scope || "—"}</TableCell>
                      <TableCell><Chip size="small" variant="outlined" label={rule.metadata?.source_type || rule.origin} /></TableCell>
                      <TableCell>{rule.version || 1}</TableCell>
                      <TableCell><Chip size="small" label={rule.status} color={statusColor(rule.status)} /></TableCell>
                      <TableCell onClick={(event) => event.stopPropagation()}>
                        <Stack direction="row" spacing={0.5} flexWrap="wrap">
                          <Button size="small" onClick={() => setDetails({ type: "rule", item: rule })}>Details</Button>
                          {rule.status === "active" && <Button size="small" onClick={() => onRuleStatus(rule, "disable")}>Disable</Button>}
                          {rule.status === "disabled" && <Button size="small" onClick={() => onRuleStatus(rule, "activate")}>Enable</Button>}
                          {rule.status !== "revoked" && <Button size="small" color="error" onClick={() => onRuleStatus(rule, "revoke")}>Revoke</Button>}
                        </Stack>
                      </TableCell>
                    </TableRow>
                  ))}
                  {!visibleRules.length && <TableRow><TableCell colSpan={7}><Typography variant="body2" color="text.secondary">No rules yet. Import a dataset, add a rule, or approve a discovered candidate.</Typography></TableCell></TableRow>}
                </TableBody>
              </Table>
            </TableContainer>
          </Paper>
        </>
      )}

      {tab === 1 && (
        <>
          <Stack direction="row" spacing={2} alignItems="center" mb={1}>
            <Button variant="contained" size="small" color="secondary" onClick={openLearnDialog} disabled={!correctionColumns.length}>
              Learn rule from corrections
            </Button>
            <Button variant="contained" size="small" onClick={() => setCaseDialog((current) => ({ ...current, open: true }))}>Add correction</Button>
            <Typography variant="caption" color="text.secondary">
              Accepted and edited decisions from Clean are added here automatically.
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Confirmed-correct originals: {confirmedValues.length}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Click a row to inspect context and reviewer provenance.
            </Typography>
          </Stack>
          <Paper square>
            <TableContainer>
              <Table size="small" stickyHeader>
                <TableHead><TableRow><TableCell>Original value</TableCell><TableCell>Corrected value</TableCell><TableCell>Column</TableCell><TableCell>Dataset</TableCell><TableCell>Status</TableCell><TableCell>Source</TableCell><TableCell>Covered by</TableCell><TableCell>Actions</TableCell></TableRow></TableHead>
                <TableBody>
                  {cases.map((item) => (
                    <TableRow
                      key={item.case_id}
                      hover
                      sx={{ cursor: "pointer" }}
                      onClick={() => setDetails({ type: "case", item })}
                    >
                      <TableCell>{item.dirty_value || "—"}</TableCell>
                      <TableCell>{item.corrected_value}</TableCell>
                      <TableCell>{item.column}</TableCell>
                      <TableCell>{item.dataset_scope || "—"}</TableCell>
                      <TableCell><Chip size="small" label={item.status} /></TableCell>
                      <TableCell>{item.validation_source || "—"}</TableCell>
                      <TableCell>{item.covered_by_rule || "—"}</TableCell>
                      <TableCell onClick={(event) => event.stopPropagation()}>
                        <Button size="small" onClick={() => setDetails({ type: "case", item })}>Details</Button>
                      </TableCell>
                    </TableRow>
                  ))}
                  {!cases.length && <TableRow><TableCell colSpan={8}><Typography variant="body2" color="text.secondary">No correction cases yet. Accept or edit a repair in Clean, or add one here.</Typography></TableCell></TableRow>}
                </TableBody>
              </Table>
            </TableContainer>
          </Paper>
        </>
      )}

      {tab === 2 && (
        <>
          <Paper sx={{ p: 2, mb: 2 }}>
            <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap">
              <TextField size="small" label="Dataset" value={discovery.dataset} onChange={(event) => setDiscovery({ dataset: event.target.value })} />
              <TextField select size="small" label="Source" value={draftSource} onChange={(event) => setDraftSource(event.target.value)} sx={{ minWidth: 210 }}>
                <MenuItem value="corrections">Corrections (CL)</MenuItem>
              </TextField>
              <TextField select size="small" label="Model" value={draftModel} onChange={(event) => setDraftModel(event.target.value)} sx={{ minWidth: 180 }}>
                <MenuItem value="local_small">Local small</MenuItem>
                <MenuItem value="strong">Strong (configured)</MenuItem>
              </TextField>
              <Button variant="contained" onClick={onDraft} disabled={!discovery.dataset || discovering}>
                {discovering ? <CircularProgress size={20} /> : "Generate from corrections"}
              </Button>
              <Button variant="text" size="small" onClick={onDiscover} disabled={!discovery.dataset || discovering}>
                Advanced: validated discovery
              </Button>
            </Stack>
            <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap" sx={{ mt: 1.5 }}>
              <Button variant="outlined" component="label" size="small">
                Choose clean CSV
                <input hidden type="file" accept=".csv" onChange={(event) => setCleanSampleFile(event.target.files?.[0] || null)} />
              </Button>
              <Typography variant="caption" color="text.secondary">{cleanSampleFile?.name || "No clean sample selected"}</Typography>
              <Button variant="contained" size="small" onClick={onDraftClean} disabled={!cleanSampleFile || !discovery.dataset || discovering}>
                Generate from clean sample
              </Button>
            </Stack>
            <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 1 }}>
              The selected LLM drafts textual rules from validated corrections or an uploaded clean CSV. Drafts remain candidates until explicitly approved; consistency and preservation checks are LLM-assisted review evidence, not guarantees.
            </Typography>
          </Paper>
          <Paper square>
            <TableContainer>
              <Table size="small" stickyHeader>
                <TableHead><TableRow><TableCell>Candidate rule</TableCell><TableCell>Column</TableCell><TableCell>Source</TableCell><TableCell>Checks</TableCell><TableCell>Evidence</TableCell><TableCell>Actions</TableCell></TableRow></TableHead>
                <TableBody>
                  {candidates.map((candidate) => {
                    const proposed = candidate.proposed_rule || {};
                    const validation = candidate.validation || {};
                    const checks = candidate.checks;
                    const consistency = checks?.consistency?.status;
                    const preservation = checks?.preservation?.status;
                    const supportCases = uniqueCorrections(
                      (candidate.support_case_ids || []).map((caseId) => casesById[caseId]).filter(Boolean)
                    );
                    const canApprove = ["candidate", "unverified", "deferred"].includes(candidate.status)
                      && (Boolean(checks) || validation.passed);
                    return (
                      <TableRow key={candidate.candidate_id} hover>
                        <TableCell sx={{ maxWidth: 340 }}>
                          <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap">
                            <Typography variant="body2">{proposed.description || `Rule for ${proposed.column || "column"}`}</Typography>
                            <Chip size="small" label={candidate.status} color={statusColor(candidate.status)} />
                          </Stack>
                        </TableCell>
                        <TableCell>{proposed.column}</TableCell>
                        <TableCell>
                          <Chip size="small" variant="outlined" label={proposed.metadata?.source_type || proposed.origin || "manual"} />
                        </TableCell>
                        <TableCell>
                          {checks ? (
                            <Stack direction="row" spacing={0.5} flexWrap="wrap">
                              <Chip size="small" color={consistency === "pass" ? "success" : consistency === "fail" ? "error" : "warning"} label={`consistency: ${consistency || "unverified"}`} />
                              <Chip size="small" color={preservation === "pass" ? "success" : preservation === "fail" ? "error" : "warning"} label={`preservation: ${preservation || "unverified"}`} />
                            </Stack>
                          ) : (
                            <Chip size="small" color={validation.passed ? "success" : "warning"} label={validation.passed ? "hold-out validated" : "not validated"} />
                          )}
                        </TableCell>
                        <TableCell>
                          <Typography variant="caption" color="text.secondary">
                            {supportCases.length || (candidate.support_case_ids || []).length} supporting case(s)
                          </Typography>
                        </TableCell>
                        <TableCell>
                          {candidate.status === "promoted" ? (
                            <Typography variant="caption" color="text.secondary">Added to DKB</Typography>
                          ) : (
                            <Stack direction="row" spacing={0.5} flexWrap="wrap">
                              <Button size="small" onClick={() => setDetails({ type: "candidate", item: candidate })}>Details</Button>
                              {canApprove && <Button size="small" onClick={() => onApprove(candidate)}>Approve</Button>}
                              <Button size="small" onClick={() => setCandidateEditor({
                                open: true,
                                candidate,
                                description: proposed.description || "",
                                applicability: proposed.applicability_text || "",
                                exceptions: (proposed.exceptions || []).join("\n"),
                              })}>Edit & recheck</Button>
                              <Button size="small" onClick={() => onCheck(candidate)}>Recheck</Button>
                              {["candidate", "unverified", "deferred"].includes(candidate.status) && <Button size="small" onClick={() => onDefer(candidate)}>Defer</Button>}
                              {["candidate", "unverified", "deferred"].includes(candidate.status) && <Button size="small" color="error" onClick={() => onReject(candidate)}>Reject</Button>}
                            </Stack>
                          )}
                        </TableCell>
                      </TableRow>
                    );
                  })}
                  {!candidates.length && <TableRow><TableCell colSpan={6}><Typography variant="body2" color="text.secondary">No candidate rules. Add correction cases, then generate or discover rules.</Typography></TableCell></TableRow>}
                </TableBody>
              </Table>
            </TableContainer>
          </Paper>
        </>
      )}

      <Dialog open={learnDialog.open} onClose={() => !learnDialog.busy && closeLearnDialog()} fullWidth maxWidth="md">
        <DialogTitle>
          {learnDialog.step === 0
            ? "Learn a rule from corrections"
            : learnDialog.step === 1
            ? "Review the drafted rule"
            : "Rule added to DKB"}
        </DialogTitle>
        <DialogContent dividers>
          <Stack direction="row" spacing={1} sx={{ mb: 2 }} flexWrap="wrap">
            <Chip size="small" label="1 Choose cases" color={learnDialog.step >= 0 ? "primary" : "default"} variant={learnDialog.step === 0 ? "filled" : "outlined"} />
            <Chip size="small" label="2 Review rule" color={learnDialog.step >= 1 ? "primary" : "default"} variant={learnDialog.step === 1 ? "filled" : "outlined"} />
            <Chip size="small" label="3 Done" color={learnDialog.step >= 2 ? "success" : "default"} variant={learnDialog.step === 2 ? "filled" : "outlined"} />
          </Stack>
          {learnDialog.error && (
            <Alert severity="error" sx={{ mb: 2 }} onClose={() => setLearnDialog((current) => ({ ...current, error: null }))}>
              {learnDialog.error}
            </Alert>
          )}
          {learnDialog.step === 0 && (
            <Stack spacing={2}>
              <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap">
                <Typography variant="body2">
                  Dataset: <strong>{importName || "—"}</strong>
                </Typography>
                <TextField
                  select
                  size="small"
                  label="Column"
                  value={learnDialog.column}
                  onChange={(event) => setLearnDialog((current) => ({ ...current, column: event.target.value }))}
                  sx={{ minWidth: 190 }}
                >
                  {correctionColumns.map(({ column, count }) => (
                    <MenuItem key={column} value={column}>{column} ({count} corrections)</MenuItem>
                  ))}
                </TextField>
                <TextField
                  select
                  size="small"
                  label="Drafting model"
                  value={learnDialog.modelProfile}
                  onChange={(event) => setLearnDialog((current) => ({ ...current, modelProfile: event.target.value }))}
                  sx={{ minWidth: 180 }}
                >
                  <MenuItem value="strong">Strong (configured)</MenuItem>
                  <MenuItem value="local_small">Local small</MenuItem>
                </TextField>
              </Stack>
              {!correctionColumns.length && (
                <Alert severity="warning">No active correction cases in the store. Import CL cases first.</Alert>
              )}
              <Paper variant="outlined" sx={{ p: 1.5, maxHeight: 240, overflow: "auto" }}>
                <Typography variant="subtitle2" gutterBottom>Validated corrections shown to the model</Typography>
                <Stack spacing={0.5}>
                  {learnCases.slice(0, 10).map((item) => (
                    <Typography key={item.case_id} variant="body2">
                      [{item.case_id}] <strong>{item.dirty_value}</strong> → <strong>{item.corrected_value}</strong>
                    </Typography>
                  ))}
                  {!learnCases.length && (
                    <Typography variant="body2" color="text.secondary">No active corrections for this column.</Typography>
                  )}
                  {learnCases.length > 10 && (
                    <Typography variant="caption" color="text.secondary">... and {learnCases.length - 10} more</Typography>
                  )}
                </Stack>
              </Paper>
              <Typography variant="caption" color="text.secondary">
                The model drafts at most one rule from these corrections. The rule is not added to the DKB until you approve it.
                <strong> Demo example:</strong> AddressTable / region expands state codes to full names.
              </Typography>
            </Stack>
          )}
          {learnDialog.step === 1 && learnDialog.candidate && (
            <Stack spacing={2}>
              <Paper variant="outlined" sx={{ p: 1.5 }}>
                <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" sx={{ mb: 1 }}>
                  <Chip size="small" label={`column: ${learnDialog.candidate.proposed_rule?.column || learnDialog.column}`} />
                  <Chip size="small" label={learnDialog.candidate.status} />
                </Stack>
                <Typography variant="body1" sx={{ whiteSpace: "pre-wrap" }}>
                  {learnDialog.candidate.proposed_rule?.description || "No rule text."}
                </Typography>
              </Paper>
              <Paper variant="outlined" sx={{ p: 1.5 }}>
                <Typography variant="subtitle2" gutterBottom>Supported by</Typography>
                <Stack direction="row" spacing={1} flexWrap="wrap">
                  {learnCandidateCases.map((item) => (
                    <Chip key={item.case_id} size="small" label={`${item.dirty_value} → ${item.corrected_value}`} />
                  ))}
                  {!learnCandidateCases.length && (
                    <Typography variant="body2" color="text.secondary">No supporting cases listed.</Typography>
                  )}
                </Stack>
              </Paper>
              <Paper variant="outlined" sx={{ p: 1.5 }}>
                <Typography variant="subtitle2" gutterBottom>Checks</Typography>
                {learnDialog.candidate.checks ? (
                  <Stack spacing={1}>
                    <Stack direction="row" spacing={1} flexWrap="wrap">
                      <Chip size="small" color={checkColor(learnDialog.candidate.checks.consistency?.status)} label={`consistency: ${learnDialog.candidate.checks.consistency?.status || "unverified"}`} />
                      <Chip size="small" color={checkColor(learnDialog.candidate.checks.preservation?.status)} label={`preservation: ${learnDialog.candidate.checks.preservation?.status || "unverified"}`} />
                    </Stack>
                    {learnDialog.candidate.checks.consistency?.reason && (
                      <Typography variant="caption" color="text.secondary">Consistency: {learnDialog.candidate.checks.consistency.reason}</Typography>
                    )}
                    {learnDialog.candidate.checks.preservation?.reason && (
                      <Typography variant="caption" color="text.secondary">Preservation: {learnDialog.candidate.checks.preservation.reason}</Typography>
                    )}
                    {(learnDialog.candidate.checks.consistency?.counterexample_ids || []).length > 0 && (
                      <Typography variant="caption" color="error">Counterexamples: {learnDialog.candidate.checks.consistency.counterexample_ids.join(", ")}</Typography>
                    )}
                    {(learnDialog.candidate.checks.preservation?.changed_value_ids || []).length > 0 && (
                      <Typography variant="caption" color="error">Would change: {learnDialog.candidate.checks.preservation.changed_value_ids.join(", ")}</Typography>
                    )}
                  </Stack>
                ) : (
                  <Typography variant="body2" color="text.secondary">No checks were returned.</Typography>
                )}
              </Paper>
              <Typography variant="caption" color="text.secondary">
                Accept only if the rule matches the organization's convention. Failed checks require an explicit override reason.
              </Typography>
            </Stack>
          )}
          {learnDialog.step === 2 && (
            <Stack spacing={2} alignItems="flex-start">
              <Alert severity="success" sx={{ width: "100%" }}>Rule added to the DKB.</Alert>
              <Paper variant="outlined" sx={{ p: 1.5, width: "100%" }}>
                <Typography variant="body1">{learnDialog.approvedRule?.description || "Approved rule"}</Typography>
                <Typography variant="caption" color="text.secondary">rule_id: {learnDialog.approvedRule?.rule_id || "—"}</Typography>
              </Paper>
              <Typography variant="caption" color="text.secondary">
                It is now retrieved through the same DKB path as other rules. You can see it in Domain Rules (DKB).
              </Typography>
            </Stack>
          )}
        </DialogContent>
        <DialogActions>
          {learnDialog.step === 0 && (
            <>
              <Button onClick={closeLearnDialog} disabled={learnDialog.busy}>Cancel</Button>
              <Button variant="contained" onClick={onDraftLearnedRule} disabled={learnDialog.busy || !importName || !learnDialog.column}>
                {learnDialog.busy ? <CircularProgress size={20} /> : "Draft rule"}
              </Button>
            </>
          )}
          {learnDialog.step === 1 && (
            <>
              <Button onClick={() => setLearnDialog((current) => ({ ...current, step: 0, candidate: null }))} disabled={learnDialog.busy}>Back</Button>
              <Button color="error" onClick={onRejectLearnedRule} disabled={learnDialog.busy}>Reject</Button>
              <Button variant="contained" color="success" onClick={onApproveLearnedRule} disabled={learnDialog.busy}>
                {learnDialog.busy ? <CircularProgress size={20} /> : "Approve & add to DKB"}
              </Button>
            </>
          )}
          {learnDialog.step === 2 && (
            <>
              <Button onClick={closeLearnDialog}>Close</Button>
              <Button variant="contained" onClick={() => { setTab(0); closeLearnDialog(); }}>View in DKB</Button>
            </>
          )}
        </DialogActions>
      </Dialog>

      <Dialog open={ruleDialog.open} onClose={() => setRuleDialog((current) => ({ ...current, open: false }))} fullWidth maxWidth="sm">
        <DialogTitle>Add a domain rule</DialogTitle>
        <DialogContent>
          <Stack spacing={2} mt={1}>
            <TextField label="Dataset" value={ruleDialog.dataset} onChange={(event) => setRuleDialog((current) => ({ ...current, dataset: event.target.value }))} />
            <TextField label="Column" value={ruleDialog.column} onChange={(event) => setRuleDialog((current) => ({ ...current, column: event.target.value }))} />
            <TextField
              label="Rule description"
              multiline
              minRows={3}
              value={ruleDialog.description}
              onChange={(event) => setRuleDialog((current) => ({ ...current, description: event.target.value }))}
              helperText="Describe the cleaning convention in plain language."
            />
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setRuleDialog((current) => ({ ...current, open: false }))}>Cancel</Button>
          <Button variant="contained" onClick={onAddRule} disabled={!ruleDialog.dataset || !ruleDialog.column || !ruleDialog.description}>Add rule</Button>
        </DialogActions>
      </Dialog>

      <Dialog open={caseDialog.open} onClose={() => setCaseDialog((current) => ({ ...current, open: false }))} fullWidth maxWidth="sm">
        <DialogTitle>Add a correction case</DialogTitle>
        <DialogContent>
          <Stack spacing={2} mt={1}>
            <TextField label="Dataset" value={caseDialog.dataset} onChange={(event) => setCaseDialog((current) => ({ ...current, dataset: event.target.value }))} />
            <TextField label="Column" value={caseDialog.column} onChange={(event) => setCaseDialog((current) => ({ ...current, column: event.target.value }))} />
            <TextField label="Original value" value={caseDialog.dirtyValue} onChange={(event) => setCaseDialog((current) => ({ ...current, dirtyValue: event.target.value }))} />
            <TextField label="Corrected value" value={caseDialog.correctedValue} onChange={(event) => setCaseDialog((current) => ({ ...current, correctedValue: event.target.value }))} />
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setCaseDialog((current) => ({ ...current, open: false }))}>Cancel</Button>
          <Button variant="contained" onClick={onAddCase} disabled={!caseDialog.dataset || !caseDialog.column || !caseDialog.correctedValue}>Add correction</Button>
        </DialogActions>
      </Dialog>

      <Dialog open={clearDialog.open} onClose={() => !clearDialog.busy && setClearDialog((current) => ({ ...current, open: false }))} fullWidth maxWidth="sm">
        <DialogTitle>Clear stored knowledge</DialogTitle>
        <DialogContent>
          <Stack spacing={2} mt={1}>
            <Typography>
              Delete stored DKB rules and CL cases for{" "}
              <strong>{clearDialog.allDatasets ? "all datasets" : importName || "the selected dataset"}</strong>?
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Bundled JSONL files and the audit history are not deleted. You can import your own KB/CL files afterwards.
            </Typography>
            <FormControlLabel
              control={<Checkbox checked={clearDialog.allDatasets} onChange={(event) => setClearDialog((current) => ({ ...current, allDatasets: event.target.checked }))} />}
              label="Clear every dataset"
            />
            <FormControlLabel
              control={<Checkbox checked={clearDialog.alsoDerived} onChange={(event) => setClearDialog((current) => ({ ...current, alsoDerived: event.target.checked }))} />}
              label="Also clear candidates, confirmed values and the review queue"
            />
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setClearDialog((current) => ({ ...current, open: false }))} disabled={clearDialog.busy}>Cancel</Button>
          <Button color="error" variant="contained" onClick={onClearStore} disabled={clearDialog.busy || (!clearDialog.allDatasets && !importName.trim())}>
            {clearDialog.busy ? <CircularProgress size={20} /> : "Clear"}
          </Button>
        </DialogActions>
      </Dialog>

      <Dialog open={Boolean(details)} onClose={() => setDetails(null)} fullWidth maxWidth="md">
        <DialogTitle>
          {details?.type === "candidate"
            ? "Candidate details"
            : details?.type === "case"
            ? "Correction case details"
            : "Domain rule details"}
        </DialogTitle>
        <DialogContent dividers>
          {details?.type === "case" && (
            <Stack spacing={2} mt={1}>
              <Paper variant="outlined" sx={{ p: 1.5 }}>
                <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap">
                  <Chip size="small" label={`column: ${details.item.column || "—"}`} />
                  <Chip size="small" label={`dataset: ${details.item.dataset_scope || "—"}`} />
                  <Chip size="small" label={details.item.status} color={statusColor(details.item.status)} />
                  <Chip size="small" variant="outlined" label={`source: ${details.item.validation_source || "—"}`} />
                  {details.item.covered_by_rule && <Chip size="small" variant="outlined" label={`covered by: ${details.item.covered_by_rule}`} />}
                </Stack>
                <Stack direction="row" spacing={2} alignItems="center" sx={{ mt: 1.5 }} flexWrap="wrap">
                  <Typography variant="h6" sx={{ wordBreak: "break-word" }}>{details.item.dirty_value || "—"}</Typography>
                  <Typography color="text.secondary">→</Typography>
                  <Typography variant="h6" color="primary" sx={{ wordBreak: "break-word" }}>{details.item.corrected_value || "—"}</Typography>
                </Stack>
                <Typography variant="caption" color="text.secondary">case_id: {details.item.case_id}</Typography>
              </Paper>
              <Paper variant="outlined" sx={{ p: 1.5 }}>
                <Typography variant="subtitle2" gutterBottom>Record context</Typography>
                {Object.keys(details.item.row_context || {}).length ? (
                  <Stack spacing={0.5}>
                    {Object.entries(details.item.row_context || {}).map(([key, value]) => (
                      <Typography key={key} variant="body2"><strong>{key}:</strong> {String(value)}</Typography>
                    ))}
                  </Stack>
                ) : (
                  <Typography variant="body2" color="text.secondary">No row context recorded.</Typography>
                )}
              </Paper>
              <Paper variant="outlined" sx={{ p: 1.5 }}>
                <Typography variant="subtitle2" gutterBottom>Review provenance</Typography>
                <Stack spacing={0.5}>
                  <Typography variant="body2"><strong>Reviewer decision:</strong> {details.item.reviewer_decision || "—"}</Typography>
                  <Typography variant="body2"><strong>Created:</strong> {details.item.created_at || "—"}</Typography>
                  <Typography variant="body2"><strong>Policy version:</strong> {details.item.policy_version || "—"}</Typography>
                  <Typography variant="body2"><strong>Evidence IDs:</strong> {(details.item.evidence_ids || []).join(", ") || "—"}</Typography>
                </Stack>
                {Object.keys(details.item.metadata || {}).length > 0 && (
                  <Typography variant="caption" component="pre" sx={{ whiteSpace: "pre-wrap", mt: 1, m: 0 }}>
                    {JSON.stringify(details.item.metadata, null, 2)}
                  </Typography>
                )}
              </Paper>
            </Stack>
          )}
          {details && details.type !== "case" && (
            <Stack spacing={1.5} mt={1}>
              <Typography variant="body2" sx={{ whiteSpace: "pre-wrap" }}>
                {(details.item.proposed_rule || details.item).description || "—"}
              </Typography>
              <Stack direction="row" spacing={1} flexWrap="wrap">
                <Chip size="small" label={`column: ${(details.item.proposed_rule || details.item).column || "—"}`} />
                <Chip size="small" label={`source: ${(details.item.proposed_rule || details.item).origin || "—"}`} />
                <Chip size="small" label={`status: ${(details.item.proposed_rule || details.item).status || details.item.status || "—"}`} />
                {details.type === "candidate" && <Chip size="small" label={`checks: ${details.item.checks ? "performed" : "not performed"}`} />}
              </Stack>
              {(details.item.proposed_rule || details.item).applicability_text && (
                <Typography variant="body2">
                  <strong>Applicability:</strong> {(details.item.proposed_rule || details.item).applicability_text}
                </Typography>
              )}
              {((details.item.proposed_rule || details.item).exceptions || []).length > 0 && (
                <Typography variant="body2">
                  <strong>Exceptions:</strong> {((details.item.proposed_rule || details.item).exceptions || []).join("; ")}
                </Typography>
              )}
              {(details.item.support_case_ids || []).length > 0 && (
                <Typography variant="body2">
                  <strong>Support cases:</strong> {(details.item.support_case_ids || []).join(", ")}
                </Typography>
              )}
              <Typography variant="caption" component="pre" sx={{ whiteSpace: "pre-wrap", m: 0 }}>
                {JSON.stringify(
                  details.type === "candidate"
                    ? {
                        applicability: details.item.proposed_rule?.applicability_text,
                        exceptions: details.item.proposed_rule?.exceptions,
                        support_case_ids: details.item.support_case_ids,
                        checks: details.item.checks,
                        conflicts: details.item.conflicts,
                      }
                    : {
                        applicability: details.item.applicability_text,
                        exceptions: details.item.exceptions,
                        support_case_ids: details.item.support_case_ids,
                        provenance: details.item.provenance,
                        check_results: details.item.check_results,
                        metadata: details.item.metadata,
                        approved_by: details.item.approved_by,
                        approved_at: details.item.approved_at,
                      },
                  null,
                  2
                )}
              </Typography>
            </Stack>
          )}
        </DialogContent>
        <DialogActions>
          {details?.type === "rule" && <Button onClick={() => onRecheckCounterexamples(details.item)}>Recheck counterexamples</Button>}
          <Button onClick={() => setDetails(null)}>Close</Button>
        </DialogActions>
      </Dialog>

      <Dialog open={candidateEditor.open} onClose={() => setCandidateEditor((current) => ({ ...current, open: false }))} fullWidth maxWidth="sm">
        <DialogTitle>Edit candidate and rerun checks</DialogTitle>
        <DialogContent>
          <Stack spacing={2} mt={1}>
            <TextField label="Rule description" multiline minRows={3} value={candidateEditor.description} onChange={(event) => setCandidateEditor((current) => ({ ...current, description: event.target.value }))} />
            <TextField label="Applicability conditions" multiline minRows={2} value={candidateEditor.applicability} onChange={(event) => setCandidateEditor((current) => ({ ...current, applicability: event.target.value }))} />
            <TextField label="Exceptions (one per line)" multiline minRows={2} value={candidateEditor.exceptions} onChange={(event) => setCandidateEditor((current) => ({ ...current, exceptions: event.target.value }))} />
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setCandidateEditor({ open: false, candidate: null, description: "", applicability: "", exceptions: "" })}>Cancel</Button>
          <Button variant="contained" onClick={onEditCandidate} disabled={!candidateEditor.description}>Save and recheck</Button>
        </DialogActions>
      </Dialog>

      {loading && <CircularProgress size={18} sx={{ position: "fixed", bottom: 24, right: 24 }} />}
    </Box>
  );
};

export default KnowledgePage;
