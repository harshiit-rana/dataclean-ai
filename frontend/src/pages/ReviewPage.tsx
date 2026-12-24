import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { AgentStatusBar } from "@/components/review/AgentStatusBar";
import { ApprovalBar } from "@/components/review/ApprovalBar";
import { ColumnDetailPanel } from "@/components/review/ColumnDetailPanel";
import { DataTable } from "@/components/review/DataTable";
import { IssueCountSummary } from "@/components/review/IssueCountSummary";
import { SuggestionCardView } from "@/components/review/SuggestionCardView";
import { useProfileStream } from "@/hooks/useProfileStream";
import { reasonsForRejectedCards } from "@/lib/decisions";
import { ApiError, fetchPreview } from "@/api/client";
import { DataHealthCard } from "@/components/quality/DataHealthCard";
import { PrivacyPanel } from "@/components/quality/PrivacyPanel";
import { WhatIfPanel } from "@/components/review/WhatIfPanel";
import type { ColumnIssue, PreviewResponse } from "@/api/types";

/** Page 2, PRD US-04/US-06: shows the uploaded data as a table (click a column header to
 * inspect what it holds and what was flagged in it), with the streamed suggestion cards
 * below for approve/reject. Decisions go to POST /api/resume together, from the approval bar.
 *
 * A reload replays the saved cards rather than profiling again -- see routes_profile.py. */
export function ReviewPage() {
  const { sessionId } = useParams();
  const navigate = useNavigate();
  const stream = useProfileStream(sessionId ?? null);
  const [decisions, setDecisions] = useState<Record<string, "approved" | "rejected">>({});
  // FR-30: the user's own words for why a fix was declined, carried through to the audit
  // report verbatim. Kept beside `decisions` rather than inside it so a reason typed, then
  // un-rejected, then re-rejected isn't lost.
  const [skipReasons, setSkipReasons] = useState<Record<string, string>>({});
  // card_id -> an alternative fix chosen on the what-if panel (#165).
  const [chosenFixes, setChosenFixes] = useState<Record<string, string>>({});
  const issueTypeById = useMemo(
    () => Object.fromEntries(stream.issues.map((issue) => [issue.issue_id, issue.issue_type])),
    [stream.issues]
  );
  const [preview, setPreview] = useState<PreviewResponse | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [selectedColumn, setSelectedColumn] = useState<string | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    setPreviewError(null);
    fetchPreview(sessionId)
      .then((data) => {
        setPreview(data);
        setPreviewError(null);
      })
      .catch((err) => {
        setPreview(null);
        setPreviewError(
          err instanceof ApiError ? `${err.error}: ${err.detail}` : String(err?.message ?? err)
        );
      });
  }, [sessionId]);

  const issuesByColumn = useMemo(() => {
    const grouped: Record<string, ColumnIssue[]> = {};
    for (const issue of stream.issues) {
      (grouped[issue.column_name] ??= []).push(issue);
    }
    return grouped;
  }, [stream.issues]);

  const inProgressCardIds = useMemo(() => {
    const completed = new Set(stream.cards.map((c) => c.card_id));
    return Object.keys(stream.streamingCardText).filter((id) => !completed.has(id));
  }, [stream.cards, stream.streamingCardText]);

  const selectedColumnMeta = preview?.columns.find((c) => c.name === selectedColumn) ?? null;

  // Stable identities so the memoized DataTable and the suggestion cards don't re-render
  // on every streamed-text flush.
  const handleDecide = useCallback((cardId: string, decision: "approved" | "rejected") => {
    setDecisions((prev) => ({ ...prev, [cardId]: decision }));
  }, []);

  const handleReasonChange = useCallback((cardId: string, reason: string) => {
    setSkipReasons((prev) => ({ ...prev, [cardId]: reason }));
  }, []);

  const handleSelectColumn = useCallback((name: string) => {
    setSelectedColumn((cur) => (cur === name ? null : name));
  }, []);

  const decisionCounts = useMemo(() => {
    const values = stream.cards.map((c) => decisions[c.card_id]);
    return {
      approved: values.filter((d) => d === "approved").length,
      rejected: values.filter((d) => d === "rejected").length,
      undecided: values.filter((d) => d === undefined).length,
    };
  }, [stream.cards, decisions]);

  const handleSubmit = () => {
    if (!sessionId) return;
    // Only reasons for cards actually rejected -- a reason typed and then reversed would
    // otherwise show up in the report against a fix that was applied.
    const reasons = reasonsForRejectedCards(decisions, skipReasons);
    // The cleaning run streams on the Clean page, which starts it on mount.
    // Only for cards that were approved: a chosen fix on a rejected card means nothing.
    const chosen = Object.fromEntries(Object.entries(chosenFixes).filter(([id]) => decisions[id] === "approved"));
    navigate(`/clean/${sessionId}`, { state: { decisions, skipReasons: reasons, chosenFixes: chosen } });
  };

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-6 p-8">
      <div>
        <h1 className="text-2xl font-semibold">Review suggestions</h1>
        <p className="text-muted-foreground">
          Approve or reject each fix. Nothing changes in your data until you approve it.
        </p>
      </div>

      {/* How healthy the file is before anything changes (#157). */}
      {sessionId && <DataHealthCard sessionId={sessionId} />}
      {sessionId && <PrivacyPanel sessionId={sessionId} />}

      <div className="flex items-center justify-between">
        <AgentStatusBar
          status={stream.status}
          currentAgent={stream.currentAgent}
          statusMessage={stream.statusMessage}
        />
        <IssueCountSummary counts={stream.issueCounts} />
      </div>

      {stream.status === "error" && stream.errorStatus === 409 ? (
        // Already reviewed and cleaned -- a reload of this page, or the back button. Not an
        // error to apologise for; there is somewhere to go.
        <div className="rounded-md border border-border bg-muted/40 p-4 text-sm">
          <p>{stream.error}</p>
          <Link to={`/clean/${sessionId}`} className="mt-2 inline-block text-primary underline">
            Go to the cleaning page
          </Link>
        </div>
      ) : (
        stream.status === "error" && <p role="alert" className="text-sm text-destructive">{stream.error}</p>
      )}

      {stream.partialWarning && (
        <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-3 text-sm">
          <p className="font-medium text-amber-700 dark:text-amber-500">
            Not every suggestion could be written
          </p>
          <p className="mt-1 text-muted-foreground">{stream.partialWarning}</p>
        </div>
      )}

      {previewError && (
        <div role="alert" className="rounded-md border border-destructive/50 p-3 text-sm text-destructive">
          <p className="font-medium">Couldn't load the data table</p>
          <p className="text-xs">{previewError}</p>
        </div>
      )}

      {preview && (
        <DataTable
          preview={preview}
          issuesByColumn={issuesByColumn}
          selectedColumn={selectedColumn}
          onSelectColumn={handleSelectColumn}
        />
      )}

      {preview && selectedColumnMeta && (
        <ColumnDetailPanel
          column={selectedColumnMeta}
          issues={issuesByColumn[selectedColumnMeta.name] ?? []}
          preview={preview}
          onClose={() => setSelectedColumn(null)}
        />
      )}

      <div className="flex flex-col gap-4">
        {stream.cards.map((card) => {
          const issueType = issueTypeById[card.issue_id];
          const comparable = sessionId && card.operation && (issueType === "missing_values" || issueType === "outliers");
          return (
            <div key={card.card_id}>
              <SuggestionCardView
                card={card}
                decision={decisions[card.card_id] ?? null}
                onDecide={handleDecide}
                reason={skipReasons[card.card_id] ?? ""}
                onReasonChange={handleReasonChange}
              />
              {comparable && (
                <WhatIfPanel
                  sessionId={sessionId!}
                  column={card.column_name}
                  issueType={issueType}
                  current={card.operation ?? null}
                  chosen={chosenFixes[card.card_id] ?? null}
                  onChoose={(operation) =>
                    setChosenFixes((all) => {
                      const next = { ...all };
                      if (operation) next[card.card_id] = operation;
                      else delete next[card.card_id];
                      return next;
                    })
                  }
                />
              )}
            </div>
          );
        })}

        {inProgressCardIds.map((cardId) => (
          <div
            key={cardId}
            className="rounded-lg border border-dashed border-border p-4 text-sm text-muted-foreground"
          >
            <p className="mb-1 font-medium">Writing suggestion...</p>
            <p className="whitespace-pre-wrap">{stream.streamingCardText[cardId]}</p>
          </div>
        ))}
      </div>

      {stream.status === "interrupted" && stream.cards.length === 0 && (
        <p className="text-sm text-muted-foreground">No issues found -- your data looks clean.</p>
      )}

      <ApprovalBar
        total={stream.cards.length}
        approvedCount={decisionCounts.approved}
        rejectedCount={decisionCounts.rejected}
        undecidedCount={decisionCounts.undecided}
        submitting={false}
        // Enabled once the run has stopped producing cards and there is at least one to act
        // on -- not only on a clean finish. Keying it to "interrupted" alone meant that a
        // stream which failed on its last card left ten good suggestions on screen with the
        // only button on the page permanently dead. The backend applies explicitly approved
        // ids and nothing else, so submitting a partial set was always safe.
        disabled={
          stream.cards.length === 0 ||
          stream.status === "idle" ||
          stream.status === "streaming"
        }
        onSubmit={handleSubmit}
      />
    </div>
  );
}
