import React, { useEffect, useMemo, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControl,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Stack,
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

import { cleanData, parseData } from "../utilities/data";
import { getStoreDatasets, researchRepair, submitFeedback } from "../api/research";
import EvidencePanel from "../components/EvidencePanel";

// The demo always uses the paper's proposed Rule-Case orchestration.
// Experimental strategy selection stays in the backend experiment runner.
const DEMO_STRATEGY = "mediation";
const DEMO_MODEL_PROFILE = "local_small";

const toCsv = (rows, columns) => {
  const escape = (value) => {
    const text = value === undefined || value === null ? "" : String(value);
    return `"${text.replace(/"/g, '""')}"`;
  };
  return [columns.map(escape).join(","), ...rows.map((row) => columns.map((column) => escape(row[column])).join(","))].join("\n");
};

const decisionLabel = (status) => {
  if (status === "accepted") return "Accepted";
  if (status === "edited") return "Edited";
  if (status === "rejected") return "Rejected";
  if (status === "confirmed") return "Confirmed correct";
  return status;
};

const CleanPage = ({ onNavigate }) => {
  const theme = useTheme();
  const borderColor = theme.palette.border.main;
  const [datasets, setDatasets] = useState({ stored: [], bundled: [] });
  const [file, setFile] = useState({ name: "No file selected", columns: [], content: null });
  const [config, setConfig] = useState({
    dataset: "addresstable",
    targetColumn: "",
    contextColumns: [],
    maxRows: 5,
    instruction: "",
    modelProfile: DEMO_MODEL_PROFILE,
    topKRules: 3,
    topKCases: 3,
  });
  const [result, setResult] = useState({ runId: null, rows: {}, selectedIndex: null, loading: false, error: null });
  const [dialog, setDialog] = useState({ open: false, index: null, value: "" });

  useEffect(() => {
    getStoreDatasets().then(setDatasets).catch(() => setDatasets({ stored: [], bundled: [] }));
  }, []);

  const rowIndices = useMemo(() => {
    if (!file.content) return [];
    return file.content.map((_, index) => index).slice(0, Math.max(1, Number(config.maxRows) || 1));
  }, [file.content, config.maxRows]);

  const onUpload = async (files) => {
    if (!files || files.length === 0) return;
    const selected = files[0];
    const parsed = await parseData(selected);
    const cleaned = cleanData(parsed);
    setFile({ name: selected.name, columns: cleaned.columns, content: cleaned.cleanObjArr });
    setConfig((current) => ({
      ...current,
      targetColumn: "",
      contextColumns: [],
    }));
    setResult({ runId: null, rows: {}, selectedIndex: null, loading: false, error: null });
  };

  const onRun = async () => {
    if (!file.content || !config.targetColumn) return;
    setResult((current) => ({ ...current, loading: true, error: null }));
    const cells = rowIndices.map((index) => {
      const context = {};
      config.contextColumns.forEach((column) => {
        context[column] = file.content[index][column];
      });
      return {
        cell_id: `row-${index}:${config.targetColumn}`,
        column: config.targetColumn,
        value: file.content[index][config.targetColumn],
        context,
        dataset: config.dataset,
        instruction: config.instruction.trim() || null,
      };
    });
    try {
      const response = await researchRepair({
        strategy: DEMO_STRATEGY,
        cells,
        knowledge: { store: true, dataset: config.dataset },
        top_k_rules: Number(config.topKRules) || 3,
        top_k_cases: Number(config.topKCases) || 3,
        model_profile: config.modelProfile || DEMO_MODEL_PROFILE,
        persist_reviews: true,
      });
      const cellsById = Object.fromEntries(cells.map((cell) => [cell.cell_id, cell]));
      const rows = {};
      response.results.forEach((item) => {
        rows[item.cell_id] = {
          ...item,
          feedbackStatus: null,
          cellContext: cellsById[item.cell_id]?.context || {},
          instruction: cellsById[item.cell_id]?.instruction || "",
        };
      });
      setResult({ runId: response.run_id, rows, selectedIndex: rowIndices.length ? rowIndices[0] : null, loading: false, error: null });
    } catch (error) {
      setResult((current) => ({ ...current, loading: false, error: error.message }));
    }
  };

  const sendFeedback = async (index, decision, finalValue) => {
    const cellId = `row-${index}:${config.targetColumn}`;
    const row = result.rows[cellId];
    if (!row || !result.runId) return;
    const verification = row.verification || {};
    try {
      const feedback = await submitFeedback({
        run_id: result.runId,
        cell_id: cellId,
        dataset: config.dataset,
        column: config.targetColumn,
        dirty_value: row.observed_value ?? file.content[index][config.targetColumn],
        row_context: row.cellContext || {},
        instruction: row.instruction || null,
        proposed_value: row.primary,
        final_value: decision === "edit" ? finalValue : null,
        decision,
        reviewer: "ui-reviewer",
        evidence_ids: verification.evidence_ids || [],
        review_reasons: verification.review_reasons || [],
        violations: verification.violations || [],
        knowledge_condition: row.trace?.knowledge_condition || null,
      });
      const corrected = feedback.case?.corrected_value;
      if (corrected !== undefined && corrected !== null) {
        setFile((current) => {
          const content = [...current.content];
          content[index] = { ...content[index], [config.targetColumn]: corrected };
          return { ...current, content };
        });
      }
      setResult((current) => ({
        ...current,
        rows: {
          ...current.rows,
          [cellId]: { ...current.rows[cellId], feedbackStatus: feedback.review.status },
        },
      }));
      setDialog({ open: false, index: null, value: "" });
    } catch (error) {
      setResult((current) => ({ ...current, error: error.message }));
    }
  };

  const downloadCsv = () => {
    if (!file.content) return;
    const blob = new Blob([toCsv(file.content, file.columns)], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${file.name.replace(/\.csv$/i, "")}_clean.csv`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const selectedRow = result.selectedIndex !== null ? result.rows[`row-${result.selectedIndex}:${config.targetColumn}`] : null;

  return (
    <Box display="flex" height="100%" width="100%" border={5} borderColor={borderColor}>
      <Box width="26%" height="100%" borderRight={5} borderColor={borderColor} overflow="auto">
        <Paper square sx={{ p: 2, minHeight: "100%" }}>
          <Typography variant="h5" fontWeight="bold">Clean</Typography>
          <Typography variant="body2" color="text.secondary" mb={2}>
            Upload a dirty CSV, choose a column, and review repairs proposed from DKB rules and correction history.
          </Typography>
          <Stack spacing={2}>
            <Button variant="contained" component="label" fullWidth>
              Upload dirty CSV
              <input hidden type="file" accept=".csv" onChange={(event) => onUpload(event.target.files)} />
            </Button>
            <Typography variant="caption">{file.name}</Typography>

            <TextField
              size="small"
              label="Dataset"
              value={config.dataset}
              onChange={(event) => setConfig((current) => ({ ...current, dataset: event.target.value }))}
              helperText={
                datasets.stored.length
                  ? `Knowledge available for: ${datasets.stored.join(", ")}`
                  : "No stored knowledge yet — add or import it in Knowledge."
              }
            />
            <Button size="small" onClick={() => onNavigate("knowledge")}>Open Knowledge</Button>

            <FormControl fullWidth size="small" disabled={!file.content}>
              <InputLabel>Target column</InputLabel>
              <Select
                label="Target column"
                value={config.targetColumn}
                onChange={(event) => setConfig((current) => ({ ...current, targetColumn: event.target.value }))}
              >
                {file.columns.map((column) => <MenuItem key={column} value={column}>{column}</MenuItem>)}
              </Select>
            </FormControl>

            <FormControl fullWidth size="small" disabled={!file.content}>
              <InputLabel>Context columns (optional)</InputLabel>
              <Select
                multiple
                label="Context columns (optional)"
                value={config.contextColumns}
                onChange={(event) => setConfig((current) => ({ ...current, contextColumns: event.target.value }))}
                renderValue={(selected) => (selected.length ? selected.join(", ") : "None")}
              >
                {file.columns.filter((column) => column !== config.targetColumn).map((column) => (
                  <MenuItem key={column} value={column}>{column}</MenuItem>
                ))}
              </Select>
            </FormControl>

            <TextField
              size="small"
              label="Instruction (optional)"
              multiline
              minRows={2}
              value={config.instruction}
              onChange={(event) => setConfig((current) => ({ ...current, instruction: event.target.value }))}
              helperText="One-off target policy for this run. Save lasting conventions as DKB rules."
            />

            <TextField
              size="small"
              type="number"
              label="Rows to clean"
              value={config.maxRows}
              onChange={(event) => setConfig((current) => ({ ...current, maxRows: event.target.value }))}
            />

            <FormControl fullWidth size="small">
              <InputLabel>Model</InputLabel>
              <Select
                label="Model"
                value={config.modelProfile}
                onChange={(event) => setConfig((current) => ({ ...current, modelProfile: event.target.value }))}
              >
                <MenuItem value="local_small">Local small</MenuItem>
                <MenuItem value="strong">Strong (configured)</MenuItem>
              </Select>
            </FormControl>
            <Stack direction="row" spacing={1}>
              <TextField size="small" type="number" label="DKB top-k" value={config.topKRules} onChange={(event) => setConfig((current) => ({ ...current, topKRules: event.target.value }))} />
              <TextField size="small" type="number" label="CL top-k" value={config.topKCases} onChange={(event) => setConfig((current) => ({ ...current, topKCases: event.target.value }))} />
            </Stack>
            <Button variant="contained" color="success" onClick={onRun} disabled={!file.content || !config.targetColumn || result.loading}>
              {result.loading ? <CircularProgress size={22} /> : "Run cleaning"}
            </Button>
            <Button variant="outlined" onClick={downloadCsv} disabled={!file.content}>Download corrected CSV</Button>
            <Typography variant="caption" color="text.secondary">
              Uses the proposed Rule–Case orchestration. Experimental strategies remain in the backend runner.
              Accepted and edited values are written to the exported CSV.
            </Typography>
          </Stack>
        </Paper>
      </Box>

      <Box width="74%" height="100%" display="flex" flexDirection="column">
        <Box flex={1} overflow="auto" p={2}>
          {result.error && (
            <Alert severity="error" sx={{ mb: 2 }} onClose={() => setResult((current) => ({ ...current, error: null }))}>
              {result.error}
            </Alert>
          )}
          <Paper square>
            <TableContainer>
              <Table size="small" stickyHeader sx={{ "& .MuiTableCell-root": { py: 0.5 } }}>
                <TableHead>
                  <TableRow>
                    <TableCell>Row</TableCell>
                    <TableCell>Original value</TableCell>
                    <TableCell>Suggested repair</TableCell>
                    <TableCell>Status</TableCell>
                    <TableCell>Decision</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {rowIndices.map((index) => {
                    const cellId = `row-${index}:${config.targetColumn}`;
                    const row = result.rows[cellId];
                    const observed = row?.observed_value ?? file.content[index]?.[config.targetColumn];
                    const original = observed ?? "—";
                    const unchanged = Boolean(row?.unchanged);
                    const statusLabel = row?.feedbackStatus
                      ? decisionLabel(row.feedbackStatus)
                      : unchanged
                      ? "Unchanged"
                      : row?.routing_decision === "suggest"
                      ? "Suggested"
                      : "Needs review";
                    const statusColor = row?.feedbackStatus
                      ? "success"
                      : unchanged
                      ? "default"
                      : row?.routing_decision === "suggest"
                      ? "success"
                      : "warning";
                    const decided = Boolean(row?.feedbackStatus);
                    return (
                      <TableRow key={cellId} hover selected={result.selectedIndex === index} onClick={() => setResult((current) => ({ ...current, selectedIndex: index }))}>
                        <TableCell>{index}</TableCell>
                        <TableCell>{original}</TableCell>
                        <TableCell>{row?.primary ?? "—"}</TableCell>
                        <TableCell>
                          {row ? (
                            <Chip size="small" color={statusColor} label={statusLabel} />
                          ) : "—"}
                        </TableCell>
                        <TableCell onClick={(event) => event.stopPropagation()}>
                          {row && !decided && (
                            unchanged ? (
                              <Stack direction="row" spacing={0.5} flexWrap="wrap">
                                <Button size="small" color="success" onClick={() => sendFeedback(index, "confirm", null)}>Confirm original</Button>
                                <Button size="small" onClick={() => setDialog({ open: true, index, value: row.primary || "" })}>Edit</Button>
                              </Stack>
                            ) : (
                              <Stack direction="row" spacing={0.5} flexWrap="wrap">
                                <Button size="small" disabled={!row.primary} onClick={() => sendFeedback(index, "accept", null)}>Accept</Button>
                                <Button size="small" onClick={() => setDialog({ open: true, index, value: row.primary || "" })}>Edit</Button>
                                <Button size="small" color="error" onClick={() => sendFeedback(index, "reject", null)}>Reject</Button>
                                <Button size="small" onClick={() => sendFeedback(index, "confirm", null)}>Confirm original</Button>
                              </Stack>
                            )
                          )}
                          {row && decided && <Typography variant="caption" color="text.secondary">Recorded</Typography>}
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </TableContainer>
          </Paper>
          {!file.content && <Typography variant="body2" color="text.secondary" sx={{ mt: 2 }}>Upload a CSV to start.</Typography>}
        </Box>
        <Box height="43%" borderTop={5} borderColor={borderColor} p={2} overflow="auto">
          <EvidencePanel
            result={selectedRow}
            rowIndex={result.selectedIndex}
            targetColumn={config.targetColumn}
          />
        </Box>
      </Box>

      <Dialog open={dialog.open} onClose={() => setDialog({ open: false, index: null, value: "" })} fullWidth>
        <DialogTitle>Confirm the correction</DialogTitle>
        <DialogContent>
          <TextField autoFocus fullWidth margin="dense" label="Confirmed value" value={dialog.value} onChange={(event) => setDialog((current) => ({ ...current, value: event.target.value }))} />
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDialog({ open: false, index: null, value: "" })}>Cancel</Button>
          <Button variant="contained" onClick={() => sendFeedback(dialog.index, "edit", dialog.value)}>Confirm</Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default CleanPage;
