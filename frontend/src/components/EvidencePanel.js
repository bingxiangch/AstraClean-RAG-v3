import React from "react";
import { Box, Chip, Paper, Stack, Typography } from "@mui/material";

const EvidencePanel = ({ result, rowIndex, targetColumn }) => {
  if (!result) {
    return (
      <Typography variant="body2" color="text.secondary">
        Select a row to see the DKB rules and CL cases used for its repair.
      </Typography>
    );
  }

  const trace = result.trace || {};
  const verification = result.verification || {};
  const mediation = result.mediation_result || trace.mediation_result || {};
  const rules = trace.retrieved_rules || [];
  const cases = trace.retrieved_cases || [];
  const supportRuleIds = new Set(verification.support_rule_ids || []);
  const supportCaseIds = new Set(verification.support_case_ids || []);
  const supported =
    verification.rule_support === "demonstrated" ||
    verification.case_support === "demonstrated";
  const unchanged = Boolean(result.unchanged);
  const state = mediation.state || result.evidence_state;
  const stateLabel =
    state === "aligned" ? "Aligned" : state === "conflicting" ? "Conflicting" : state === "insufficient" ? "Insufficient" : null;
  const stateColor =
    state === "aligned" ? "success" : state === "conflicting" ? "error" : state === "insufficient" ? "warning" : "default";

  return (
    <Stack spacing={1}>
      <Stack direction="row" spacing={1.5} alignItems="center" flexWrap="wrap">
        <Typography variant="subtitle1" fontWeight="bold">
          Evidence for row {rowIndex} · {targetColumn}
        </Typography>
        {stateLabel && <Chip size="small" color={stateColor} label={stateLabel} />}
        <Chip
          size="small"
          color={unchanged ? "default" : result.routing_decision === "suggest" ? "success" : "warning"}
          label={unchanged ? "Unchanged" : result.routing_decision === "suggest" ? "Ready to accept" : "Needs human review"}
        />
        <Typography variant="caption" color="text.secondary">
          DKB and CL evidence for the selected cell
        </Typography>
      </Stack>

      <Stack direction={{ xs: "column", md: "row" }} spacing={1.25} alignItems="stretch">
        <Paper variant="outlined" sx={{ p: 1.25, flex: 1, minWidth: 0 }}>
          <Typography variant="subtitle2" gutterBottom>Repair</Typography>
          <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap">
            <Typography variant="body2" color="text.secondary">Original</Typography>
            <Typography variant="body2"><strong>{result.observed_value ?? "—"}</strong></Typography>
            <Typography color="text.secondary">→</Typography>
            <Typography variant="body2" color="primary"><strong>{result.primary ?? "No repair proposed"}</strong></Typography>
          </Stack>
        </Paper>

        {stateLabel && (
          <Paper variant="outlined" sx={{ p: 1.25, flex: 1.4, minWidth: 0 }}>
            <Typography variant="subtitle2" gutterBottom>Mediation</Typography>
            <Typography variant="body2" sx={{ maxHeight: 58, overflow: "auto" }}>
              {mediation.justification || result.justification || "No justification was returned."}
            </Typography>
            {state === "conflicting" && (
              <Stack spacing={0.25} sx={{ mt: 0.75 }}>
                {mediation.disagreement && (
                  <Typography variant="caption" color="error"><strong>Disagreement:</strong> {mediation.disagreement}</Typography>
                )}
                {mediation.dkb_interpretation && (
                  <Typography variant="caption"><strong>DKB:</strong> {mediation.dkb_interpretation}</Typography>
                )}
                {mediation.cl_pattern && (
                  <Typography variant="caption"><strong>CL:</strong> {mediation.cl_pattern}</Typography>
                )}
              </Stack>
            )}
            {mediation.unsupported && (
              <Typography variant="caption" color="warning.main" sx={{ display: "block", mt: 0.75 }}>
                Unsupported model proposal: neither source establishes support.
              </Typography>
            )}
          </Paper>
        )}
      </Stack>

      <Stack direction={{ xs: "column", md: "row" }} spacing={1.25} alignItems="stretch">
        <Paper variant="outlined" sx={{ p: 1.25, flex: 1, minWidth: 0, maxHeight: 190, overflow: "auto" }}>
          <Typography variant="subtitle2" gutterBottom>
            Domain rules (DKB) · {rules.length}
          </Typography>
          <Stack spacing={0.75}>
            {rules.map((rule) => (
              <Box key={rule.rule_id}>
                <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap">
                  <Typography variant="body2">{rule.description || "Rule for this column"}</Typography>
                  {supportRuleIds.has(rule.rule_id) && (
                    <Chip size="small" color="success" label="Supported this repair" />
                  )}
                </Stack>
              </Box>
            ))}
            {!rules.length && (
              <Typography variant="body2" color="text.secondary">
                No DKB rule was retrieved for this column and context.
              </Typography>
            )}
          </Stack>
        </Paper>

        <Paper variant="outlined" sx={{ p: 1.25, flex: 1, minWidth: 0, maxHeight: 190, overflow: "auto" }}>
          <Typography variant="subtitle2" gutterBottom>
            Correction history (CL) · {cases.length}
          </Typography>
          <Stack spacing={0.75}>
            {cases.map((item) => (
              <Box key={item.case_id}>
                <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap">
                  <Typography variant="body2">
                    <strong>{item.dirty_value}</strong> → <strong>{item.corrected_value}</strong>
                  </Typography>
                  {supportCaseIds.has(item.case_id) && (
                    <Chip size="small" color="success" label="Supported this repair" />
                  )}
                </Stack>
              </Box>
            ))}
            {!cases.length && (
              <Typography variant="body2" color="text.secondary">
                No correction case was retrieved for this column and context.
              </Typography>
            )}
          </Stack>
        </Paper>
      </Stack>

      <Typography variant="caption" color="text.secondary">
        {state === "conflicting"
          ? "The knowledge sources disagree. Review the conflict summary before deciding."
          : state === "insufficient"
          ? "Neither source provides established support for this proposal; treat it as unsupported."
          : unchanged
          ? "The system kept the original value; no change is proposed."
          : supported
          ? "This repair is backed by retrieved knowledge. Accept it only if it matches your data convention."
          : "No rule or case directly supports this repair, so it was routed to human review."}
      </Typography>
    </Stack>
  );
};

export default EvidencePanel;
