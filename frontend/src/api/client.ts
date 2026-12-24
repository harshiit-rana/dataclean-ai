// Thin fetch wrapper for the plain request/response endpoints. The SSE endpoint
// (POST /api/profile/{id}) is handled separately in api/sse.ts.

import type {
  ApplicationSummary,
  ApplyResult,
  Comparison,
  BusinessRule,
  CorrelationResult,
  ErrorResponse,
  FinaliseResult,
  GoalContext,
  GoalContextResponse,
  ImproveRequest,
  ExportAcceptance,
  ModelHistory,
  PredictionHistory,
  PromotionCriteria,
  PromotionDecision,
  Reproduction,
  RunPairComparison,
  VersionDiff,
  ModelPlan,
  ModelResult,
  PreviewResponse,
  ReadinessResponse,
  RulesResponse,
  TrainRequest,
  UploadResponse,
} from "./types";
import { sessionHeaders, storeSessionToken } from "@/lib/sessionToken";

export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(
    public error: string,
    public detail: string,
    public status: number,
    public code?: string
  ) {
    super(detail);
  }
}

/** Every request to the API (#155): the sign-in cookie goes with it (`credentials: "include"`, needed when the
 * frontend and API are on different ports in development), and so does the header the server requires on every
 * write, which a form on another site cannot set (docs/decisions/0005-accounts.md). */
export const CSRF_HEADERS = { "X-Requested-With": "dataclean" } as const;

export function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  return fetch(`${API_BASE_URL}${path}`, {
    ...init,
    credentials: "include",
    headers: { ...CSRF_HEADERS, ...(init.headers ?? {}) },
  });
}

export async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = (await response.json()) as ErrorResponse;
    throw new ApiError(body.error, body.detail, response.status, body.code);
  }
  return response.json() as Promise<T>;
}

/** Every request scoped to a session goes through here, so none can be written without its
 * access token. The mirror of attaching the check at the router on the server. */
async function sessionFetch(
  sessionId: string,
  path: string,
  init: RequestInit = {}
): Promise<Response> {
  return apiFetch(path, {
    ...init,
    headers: { ...(init.headers ?? {}), ...sessionHeaders(sessionId) },
  });
}

/** Downloads a session file through fetch rather than a plain `<a download>` link.
 *
 * A link can't carry the access-token header, and putting the token in the query string
 * would write it into server logs, browser history and any referrer — exactly the places it
 * must not be. Fetching to a blob keeps it in the header, and has the side benefit that a
 * failure surfaces as a readable message instead of the browser rendering raw JSON. */
export async function downloadSessionFile(
  sessionId: string,
  path: string,
  filename: string
): Promise<void> {
  const response = await sessionFetch(sessionId, path);
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as ErrorResponse | null;
    throw new ApiError(
      body?.error ?? "Download failed",
      body?.detail ?? `HTTP ${response.status}`,
      response.status
    );
  }

  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export async function uploadCsv(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await apiFetch("/api/upload", {
    method: "POST",
    body: formData,
  });
  const body = await handleResponse<UploadResponse>(response);
  // Kept for the rest of this session's requests; everything after upload needs it.
  storeSessionToken(body.session_id, body.session_token);
  return body;
}

export interface ProjectInfo {
  kept: boolean;
  name: string | null;
  kept_at: string | null;
  file_name: string | null;
}

/** Whether this session is a project kept until deleted (#120). */
export async function fetchProject(sessionId: string): Promise<ProjectInfo> {
  return handleResponse<ProjectInfo>(await sessionFetch(sessionId, `/api/session/${sessionId}/project`));
}

/** Keeps the session as a project under `name`, or renames it. `token` is set only when the server had to issue one. */
export async function keepProject(sessionId: string, name: string): Promise<ProjectInfo & { token: string | null }> {
  return handleResponse(
    await sessionFetch(sessionId, `/api/session/${sessionId}/keep`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    })
  );
}

/** A new key for the project; the old one stops working at once. */
export async function rotateProjectToken(sessionId: string): Promise<{ token: string }> {
  return handleResponse(await sessionFetch(sessionId, `/api/session/${sessionId}/token/rotate`, { method: "POST" }));
}

/** Deletes the session or project for good: every file and its saved state. */
export async function deleteSession(
  sessionId: string
): Promise<{ deleted: string; files_removed: number; bytes_removed: number; checkpoint_deleted: boolean }> {
  return handleResponse(await sessionFetch(sessionId, `/api/session/${sessionId}`, { method: "DELETE" }));
}

/** Cleans a new CSV the way this session's file was cleaned, and scores it if a model was
 * trained. The session's token goes with it -- the new file is read against this session's
 * data and model. */
export async function applyToNewFile(
  sessionId: string,
  file: File,
  outcomeWindowDays?: number
): Promise<ApplyResult> {
  const formData = new FormData();
  formData.append("file", file);
  // Answers take this long to arrive: rows that recent are left out of the performance check.
  if (outcomeWindowDays) formData.append("outcome_window_days", String(outcomeWindowDays));
  return handleResponse<ApplyResult>(
    await sessionFetch(sessionId, `/api/apply/${sessionId}`, { method: "POST", body: formData })
  );
}

/** The files this session's model was used on before, newest first. */
export async function fetchApplications(sessionId: string): Promise<ApplicationSummary[]> {
  const response = await sessionFetch(sessionId, `/api/apply/${sessionId}`);
  return (await handleResponse<{ applications: ApplicationSummary[] }>(response)).applications;
}

/** What the model in use predicted at training time and on each file since. */
export async function fetchPredictionHistory(sessionId: string): Promise<PredictionHistory> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/prediction-history`);
  return handleResponse<PredictionHistory>(response);
}

export async function fetchPreview(sessionId: string): Promise<PreviewResponse> {
  return handleResponse<PreviewResponse>(
    await sessionFetch(sessionId, `/api/preview/${sessionId}`)
  );
}

/** Recomputed server-side from the file as it currently stands, so it stays correct after an
 * undo or a conversational edit. Safe to re-fetch after any change. */
export async function fetchReadiness(sessionId: string): Promise<ReadinessResponse> {
  return handleResponse<ReadinessResponse>(
    await sessionFetch(sessionId, `/api/readiness/${sessionId}`)
  );
}

// --- Business rules ------------------------------------------------------------------

export async function fetchRules(sessionId: string): Promise<RulesResponse> {
  return handleResponse<RulesResponse>(await sessionFetch(sessionId, `/api/rules/${sessionId}`));
}

/** Replaces the session's rules with exactly this list. The caller always holds the full set,
 * so there is no add/remove -- partial updates would let client and server drift apart. */
export async function saveRules(
  sessionId: string,
  rules: BusinessRule[]
): Promise<RulesResponse> {
  const response = await sessionFetch(sessionId, `/api/rules/${sessionId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rules }),
  });
  return handleResponse<RulesResponse>(response);
}

// --- Model building ------------------------------------------------------------------

export async function fetchModelPlan(sessionId: string): Promise<ModelPlan> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/plan`);
  return handleResponse<ModelPlan>(response);
}

export async function trainModel(
  sessionId: string,
  request: TrainRequest
): Promise<ModelResult> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  return handleResponse<ModelResult>(response);
}

/** Searches for a better model and returns an ordinary result with the trail attached.
 *
 * Slow by nature -- it fits a model many times over -- so callers should say so rather than
 * leaving a spinner with no explanation. */
export async function improveModel(
  sessionId: string,
  request: ImproveRequest
): Promise<ModelResult> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/improve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  return handleResponse<ModelResult>(response);
}

/** Opens the sealed final holdout and scores the current model on it, once.
 *
 * A second call, for this model or another, returns the stored result with a note rather than
 * evaluating again: a second model scored on rows the first result may have informed is not an
 * independent evaluation. */
export async function finaliseModel(sessionId: string): Promise<FinaliseResult> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/finalise`, {
    method: "POST",
  });
  return handleResponse<FinaliseResult>(response);
}

/** The last evaluation, so returning to the page doesn't mean retraining. 404 when nothing
 * has been trained yet, which callers treat as "no model", not an error. */
export async function fetchModelResult(sessionId: string): Promise<ModelResult | null> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/result`);
  if (response.status === 404) return null;
  return handleResponse<ModelResult>(response);
}

/** The run history, newest first, a page at a time: `before` asks for the entries older than
 * that run. */
export async function fetchModelHistory(
  sessionId: string,
  page: { before?: string; limit?: number } = {}
): Promise<ModelHistory> {
  const params = new URLSearchParams();
  if (page.before) params.set("before", page.before);
  if (page.limit) params.set("limit", String(page.limit));
  const query = params.toString();
  const response = await sessionFetch(
    sessionId,
    `/api/model/${sessionId}/history${query ? `?${query}` : ""}`
  );
  return handleResponse<ModelHistory>(response);
}

/** Makes a stored run the model in use again. Refused (409, code "data_changed") when the data
 * has changed since it was trained: its scores would describe rows that are no longer the data. */
export async function restoreRun(sessionId: string, runId: string): Promise<ModelResult> {
  const response = await sessionFetch(
    sessionId,
    `/api/model/${sessionId}/runs/${encodeURIComponent(runId)}/restore`,
    { method: "POST" }
  );
  return handleResponse<ModelResult>(response);
}

/** Re-runs a recorded run's configuration on the same data and says whether its numbers come back. */
export async function reproduceRun(sessionId: string, runId: string): Promise<Reproduction> {
  const response = await sessionFetch(
    sessionId,
    `/api/model/${sessionId}/runs/${encodeURIComponent(runId)}/reproduce`,
    { method: "POST" }
  );
  return handleResponse<Reproduction>(response);
}

/** Run `a` against run `b`: what differed and whether the score moved beyond the noise. */
export async function compareRuns(sessionId: string, a: string, b: string): Promise<RunPairComparison> {
  const response = await sessionFetch(
    sessionId,
    `/api/model/${sessionId}/runs/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`
  );
  return handleResponse<RunPairComparison>(response);
}

/** What changed between two versions of the session's data. */
export async function fetchVersionDiff(sessionId: string, from: number, to: number): Promise<VersionDiff> {
  const response = await sessionFetch(
    sessionId,
    `/api/session/${sessionId}/versions/diff?from=${from}&to=${to}`
  );
  return handleResponse<VersionDiff>(response);
}

/** Runs the exported scripts and checks the rebuilt model agrees with the app's on every held-out row. */
export async function verifyExport(sessionId: string): Promise<ExportAcceptance> {
  const response = await sessionFetch(sessionId, `/api/export/${sessionId}/verify`, { method: "POST" });
  return handleResponse<ExportAcceptance>(response);
}

/** The last such check of the model in use. */
export async function fetchExportVerification(sessionId: string): Promise<ExportAcceptance> {
  const response = await sessionFetch(sessionId, `/api/export/${sessionId}/verify`);
  return handleResponse<ExportAcceptance>(response);
}

/** Starts a comparison of the model in use (or `championRunId`) with a challenger, on criteria fixed now. */
export async function startComparison(
  sessionId: string,
  challengerRunId: string,
  criteria: PromotionCriteria,
  championRunId?: string
): Promise<Comparison> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/comparisons`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ challenger_run_id: challengerRunId, champion_run_id: championRunId, criteria }),
  });
  return handleResponse<Comparison>(response);
}

/** Scores both models on the same rows of a labelled file and checks the criteria. */
export async function evaluateComparison(sessionId: string, comparisonId: string, file: File): Promise<Comparison> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await sessionFetch(
    sessionId,
    `/api/model/${sessionId}/comparisons/${encodeURIComponent(comparisonId)}/evaluate`,
    { method: "POST", body: formData }
  );
  return handleResponse<Comparison>(response);
}

/** Promotes or rejects the challenger; the reason is stored as written. */
export async function decideComparison(
  sessionId: string,
  comparisonId: string,
  decision: "promote" | "reject",
  reason: string,
  override: boolean
): Promise<PromotionDecision> {
  const response = await sessionFetch(
    sessionId,
    `/api/model/${sessionId}/comparisons/${encodeURIComponent(comparisonId)}/decision`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision, reason: reason || null, override }),
    }
  );
  return handleResponse<PromotionDecision>(response);
}

export async function fetchDecisions(sessionId: string): Promise<PromotionDecision[]> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/decisions`);
  return (await handleResponse<{ decisions: PromotionDecision[] }>(response)).decisions;
}

/** Puts back the champion the last promotion replaced. */
export async function rollBack(sessionId: string, reason: string): Promise<PromotionDecision> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/rollback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason: reason || null }),
  });
  return handleResponse<PromotionDecision>(response);
}

export async function fetchModelCard(sessionId: string): Promise<string> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/card`);
  const body = await handleResponse<{ markdown: string }>(response);
  return body.markdown;
}

export async function fetchFeatureCorrelations(
  sessionId: string
): Promise<CorrelationResult> {
  const response = await sessionFetch(sessionId, `/api/model/${sessionId}/correlations`);
  return handleResponse<CorrelationResult>(response);
}

export interface AuditReportResponse {
  session_id: string;
  markdown: string;
  has_pdf: boolean;
}

export async function fetchAuditReport(sessionId: string): Promise<AuditReportResponse> {
  const response = await sessionFetch(sessionId, `/api/export/${sessionId}/report`);
  return handleResponse<AuditReportResponse>(response);
}

export interface ActionLogEntry {
  action_id: string;
  card_id: string | null;
  column_name: string;
  operation: string;
  /** "superseded" means it was approved and an earlier approved fix had already dealt with
   * what it addressed — not a failure. */
  status: "applied" | "rejected" | "undone" | "superseded";
  /** The user's own words, verbatim (FR-30). */
  rejection_reason: string | null;
  /** Why the app couldn't run it — kept separate so it's never shown as the user's words. */
  failure_reason: string | null;
  before_stats: Record<string, number> | null;
  after_stats: Record<string, number> | null;
}

export async function fetchActionLog(sessionId: string): Promise<{ actions: ActionLogEntry[] }> {
  const response = await sessionFetch(sessionId, `/api/actions/${sessionId}`);
  return handleResponse<{ actions: ActionLogEntry[] }>(response);
}

export async function undoAction(
  sessionId: string,
  actionId: string
): Promise<{ actions: ActionLogEntry[]; report_regenerated: boolean }> {
  const response = await sessionFetch(sessionId, `/api/undo/${sessionId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action_id: actionId }),
  });
  return handleResponse<{ actions: ActionLogEntry[]; report_regenerated: boolean }>(response);
}

export interface ChatResult {
  applied: boolean;
  message: string;
  actions: ActionLogEntry[];
}

export async function sendChatMessage(
  sessionId: string,
  message: string
): Promise<ChatResult> {
  const response = await sessionFetch(sessionId, `/api/chat/${sessionId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
  return handleResponse<ChatResult>(response);
}

export async function submitGoalContext(
  sessionId: string,
  goal: GoalContext
): Promise<GoalContextResponse> {
  const response = await sessionFetch(sessionId, `/api/goal/${sessionId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(goal),
  });
  return handleResponse<GoalContextResponse>(response);
}

// --- Data health (#157) ---------------------------------------------------------------------

export interface HealthDimension {
  key: "completeness" | "uniqueness" | "validity" | "consistency";
  label: string;
  score: number | null;
  formula: string;
  passing: number;
  checked: number;
  failing: number;
  columns: { column: string; failing: number; checked: number }[];
  note: string | null;
}

export interface HealthReport {
  rows: number;
  columns: number;
  score: number | null;
  score_formula: string;
  dimensions: HealthDimension[];
}

export interface QualityResponse {
  session_id: string;
  current: HealthReport;
  /** The original file's report, once cleaning has run; null before. */
  original: HealthReport | null;
}

export async function fetchQuality(sessionId: string): Promise<QualityResponse> {
  return handleResponse<QualityResponse>(await sessionFetch(sessionId, `/api/quality/${sessionId}`));
}

// --- Privacy (#159) -------------------------------------------------------------------------

export interface SensitiveColumn {
  column: string;
  kind: string;
  label: string;
  basis: "values" | "header";
  share: number | null;
  example: string | null;
}

export interface PrivacyResponse {
  session_id: string;
  sensitive_columns: SensitiveColumn[];
  masking: boolean;
  provider: string;
  sent_to_provider: string[];
  never_sent: string[];
}

export async function fetchPrivacy(sessionId: string): Promise<PrivacyResponse> {
  return handleResponse<PrivacyResponse>(await sessionFetch(sessionId, `/api/privacy/${sessionId}`));
}

// --- Column profiles (#158) -----------------------------------------------------------------

export interface ColumnProfile {
  column: string;
  dtype: string;
  meaning: string;
  meaning_label: string;
  meaning_basis: string;
  rows: number;
  filled: number;
  missing: number;
  distinct: number;
  top_values: { value: string; count: number }[];
  other_values: number;
  numbers?: { min: number | null; p25: number | null; median: number | null; p75: number | null; max: number | null; mean: number | null; std: number | null };
  histogram?: { from: number | null; to: number | null; count: number }[];
  lengths?: { min: number; median: number; max: number };
  gaps_by_position?: { from_row: number; to_row: number; missing: number; rows: number }[];
  gaps_clustered?: boolean;
}

export async function fetchColumnProfile(sessionId: string, column: string): Promise<ColumnProfile> {
  return handleResponse<ColumnProfile>(
    await sessionFetch(sessionId, `/api/columns/${sessionId}/profile?column=${encodeURIComponent(column)}`)
  );
}

// --- Data contracts (#162) ------------------------------------------------------------------

export interface ContractColumn {
  name: string;
  type: "number" | "date" | "text" | "boolean" | "empty";
  required: boolean;
  missing_share: number;
  unique: boolean;
  minimum?: number;
  maximum?: number;
  earliest?: string;
  latest?: string;
  allowed?: string[];
}

export interface DataContract {
  version: number;
  name: string;
  source: string;
  created_at: string;
  reference_rows: number;
  columns: ContractColumn[];
  rules: Record<string, unknown>[];
}

export interface ContractLine {
  expectation: string;
  column: string | null;
  status: "pass" | "fail" | "warn" | "not_checked";
  severity: "fail" | "warn";
  detail: string;
  rows: number;
  example_rows: number[];
}

export interface ContractReport {
  session_id: string;
  file_name: string;
  passed: boolean;
  counts: Record<"pass" | "fail" | "warn" | "not_checked", number>;
  rows: number;
  reference_rows: number;
  new_columns: string[];
  lines: ContractLine[];
}

export async function fetchContract(sessionId: string): Promise<DataContract | null> {
  const response = await sessionFetch(sessionId, `/api/contract/${sessionId}`);
  if (response.status === 404) return null;
  return handleResponse<DataContract>(response);
}

export async function saveContract(sessionId: string): Promise<DataContract> {
  return handleResponse<DataContract>(await sessionFetch(sessionId, `/api/contract/${sessionId}`, { method: "POST" }));
}

export async function checkContract(sessionId: string, file: File): Promise<ContractReport> {
  const form = new FormData();
  form.append("file", file);
  return handleResponse<ContractReport>(
    await sessionFetch(sessionId, `/api/contract/${sessionId}/check`, { method: "POST", body: form })
  );
}

// --- What-if (#165) -------------------------------------------------------------------------

export interface WhatIfAlternative {
  operation: string;
  label: string;
  trade_off: string | null;
  error?: string;
  rows_before?: number;
  rows_after?: number;
  rows_dropped?: number;
  values_changed?: number;
  after?: { missing: number; distinct: number; mean?: number; median?: number; std?: number; min?: number; max?: number };
  histogram_after?: number[] | null;
  answers_kept?: Record<string, { before: number; after: number }>;
}

export interface WhatIfReport {
  column: string;
  issue_type: string;
  is_target: boolean;
  before: { missing: number; distinct: number; mean?: number; median?: number; std?: number; min?: number; max?: number };
  histogram_edges: number[] | null;
  histogram_before: number[] | null;
  alternatives: WhatIfAlternative[];
}

export async function fetchWhatIf(sessionId: string, column: string, issueType: string): Promise<WhatIfReport> {
  const query = `column=${encodeURIComponent(column)}&issue_type=${encodeURIComponent(issueType)}`;
  return handleResponse<WhatIfReport>(await sessionFetch(sessionId, `/api/whatif/${sessionId}?${query}`));
}

// --- Comparing two files (#167) -------------------------------------------------------------

export interface CompareReport {
  session_id: string;
  file_name: string;
  against: "original" | "cleaned";
  rows_old: number;
  rows_new: number;
  columns_added: string[];
  columns_removed: string[];
  key: string | null;
  key_refused?: string;
  matched_on: string;
  only_old: number;
  only_new: number;
  only_old_keys?: string[];
  only_new_keys?: string[];
  matched?: number;
  changed: number | null;
  changes_by_column: { column: string; changed: number }[];
  examples: { key: string; column: string; old: string; new: string }[];
}

export async function compareFile(
  sessionId: string, file: File, options: { key?: string; against?: "original" | "cleaned" } = {}
): Promise<CompareReport> {
  const form = new FormData();
  form.append("file", file);
  const query = new URLSearchParams();
  if (options.key) query.set("key", options.key);
  if (options.against) query.set("against", options.against);
  const suffix = query.toString() ? `?${query}` : "";
  return handleResponse<CompareReport>(
    await sessionFetch(sessionId, `/api/compare/${sessionId}${suffix}`, { method: "POST", body: form })
  );
}
