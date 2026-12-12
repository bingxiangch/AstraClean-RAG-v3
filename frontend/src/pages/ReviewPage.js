import React, { useCallback, useEffect, useState } from "react";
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
  Paper,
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

import { getReviews, submitFeedback } from "../api/research";

const ReviewPage = () => {
  const theme = useTheme();
  const borderColor = theme.palette.border.main;
  const [reviews, setReviews] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dialog, setDialog] = useState({ open: false, review: null, value: "" });

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setReviews(await getReviews({ status: "pending", limit: 500 }));
    } catch (loadError) {
      setError(loadError.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  const sendFeedback = async (review, decision, finalValue) => {
    try {
      await submitFeedback({
        run_id: review.run_id,
        cell_id: review.cell_id,
        dataset: review.dataset,
        column: review.column,
        dirty_value: review.dirty_value,
        row_context: review.row_context || {},
        instruction: review.instruction || null,
        proposed_value: review.proposed_value,
        final_value: decision === "edit" ? finalValue : null,
        decision,
        reviewer: "ui-reviewer",
        evidence_ids: review.evidence_ids || [],
        review_reasons: review.review_reasons || [],
        violations: review.violations || [],
        knowledge_condition: review.knowledge_condition || null,
      });
      setDialog({ open: false, review: null, value: "" });
      await load();
    } catch (feedbackError) {
      setError(feedbackError.message);
    }
  };

  return (
    <Box height="100%" width="100%" border={5} borderColor={borderColor} p={2} overflow="auto">
      <Typography variant="h5" fontWeight="bold">Review Queue</Typography>
      <Typography variant="body2" color="text.secondary" mb={2}>
        Repairs that need a human decision. Accepted or edited values become validated correction cases.
      </Typography>
      <Stack direction="row" spacing={2} mb={2} alignItems="center">
        <Button variant="outlined" onClick={load} disabled={loading}>
          {loading ? <CircularProgress size={20} /> : "Refresh"}
        </Button>
        <Typography variant="caption" color="text.secondary">{reviews.length} pending</Typography>
      </Stack>
      {error && <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError(null)}>{error}</Alert>}
      <Paper square>
        <TableContainer>
          <Table size="small" stickyHeader>
            <TableHead>
              <TableRow>
                <TableCell>Column</TableCell>
                <TableCell>Original value</TableCell>
                <TableCell>Proposed repair</TableCell>
                <TableCell>Evidence state</TableCell>
                <TableCell>Review reason</TableCell>
                <TableCell>Justification</TableCell>
                <TableCell>Actions</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {reviews.map((review) => (
                <TableRow key={review.decision_id} hover>
                  <TableCell>{review.column}</TableCell>
                  <TableCell>{review.dirty_value}</TableCell>
                  <TableCell>{review.proposed_value ?? "—"}</TableCell>
                  <TableCell>
                    {review.evidence_state ? (
                      <Chip
                        size="small"
                        color={review.evidence_state === "aligned" ? "success" : review.evidence_state === "conflicting" ? "error" : "warning"}
                        label={review.evidence_state}
                      />
                    ) : "—"}
                  </TableCell>
                  <TableCell sx={{ maxWidth: 360 }}>
                    {(review.review_reasons || []).join("; ") || "Needs review"}
                  </TableCell>
                  <TableCell sx={{ maxWidth: 360 }}>
                    {review.justification || "—"}
                    {review.unsupported && (
                      <Typography variant="caption" color="warning.main" display="block">
                        Unsupported model proposal
                      </Typography>
                    )}
                  </TableCell>
                  <TableCell>
                    <Stack direction="row" spacing={0.5} flexWrap="wrap">
                      <Button size="small" disabled={!review.proposed_value} onClick={() => sendFeedback(review, "accept", null)}>Accept</Button>
                      <Button size="small" onClick={() => setDialog({ open: true, review, value: review.proposed_value || "" })}>Edit</Button>
                      <Button size="small" color="error" onClick={() => sendFeedback(review, "reject", null)}>Reject</Button>
                      <Button size="small" onClick={() => sendFeedback(review, "confirm", null)}>Confirm original</Button>
                    </Stack>
                  </TableCell>
                </TableRow>
              ))}
              {!reviews.length && !loading && (
                <TableRow><TableCell colSpan={7}><Typography variant="body2" color="text.secondary">No pending reviews.</Typography></TableCell></TableRow>
              )}
            </TableBody>
          </Table>
        </TableContainer>
      </Paper>
      <Dialog open={dialog.open} onClose={() => setDialog({ open: false, review: null, value: "" })} fullWidth>
        <DialogTitle>Edit confirmed correction</DialogTitle>
        <DialogContent>
          <TextField autoFocus fullWidth margin="dense" label="Confirmed value" value={dialog.value} onChange={(event) => setDialog((current) => ({ ...current, value: event.target.value }))} />
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDialog({ open: false, review: null, value: "" })}>Cancel</Button>
          <Button variant="contained" onClick={() => sendFeedback(dialog.review, "edit", dialog.value)}>Confirm</Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default ReviewPage;
