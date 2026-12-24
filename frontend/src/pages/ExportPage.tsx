import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { START_PATH } from "@/lib/routes";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { buttonClasses } from "@/components/ui/button";
import { ContractCard } from "@/components/contract/ContractCard";
import { CompareCard } from "@/components/contract/CompareCard";
import { SaveRecipe } from "@/components/recipes/Recipes";
import { useAccountsMode } from "@/lib/auth";
import { DownloadButton } from "@/components/ui/download-button";
import { Card, CardContent } from "@/components/ui/card";
import { ReadinessPanel } from "@/components/readiness/ReadinessPanel";
import { ExportCheck } from "@/components/export/ExportCheck";
import { ApiError, fetchAuditReport } from "@/api/client";

/** Page 4, PRD §8.3 / FR-41..44: preview the audit report and download the artifacts.
 *
 * Everything served here is generated server-side into the session folder. The user's own
 * file is never touched. */
export function ExportPage() {
  const { sessionId } = useParams();
  const accountsMode = useAccountsMode();
  const [markdown, setMarkdown] = useState<string | null>(null);
  const [hasPdf, setHasPdf] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    fetchAuditReport(sessionId)
      .then((data) => {
        setMarkdown(data.markdown);
        setHasPdf(data.has_pdf);
        setError(null);
      })
      .catch((err) =>
        setError(err instanceof ApiError ? err.detail : String(err?.message ?? err))
      );
  }, [sessionId]);

  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-6 p-8">
      <div>
        <h1 className="text-2xl font-semibold">Export</h1>
        <p className="text-muted-foreground">
          Your cleaned data and a report documenting every change — including the ones you
          declined, in your own words.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        <DownloadButton
          sessionId={sessionId!}
          path={`/api/export/${sessionId}/zip`}
          filename="dataclean_export.zip"
          onError={setError}
        >
          Download everything (.zip)
        </DownloadButton>
        <DownloadButton
          sessionId={sessionId!}
          path={`/api/export/${sessionId}/csv`}
          filename="cleaned.csv"
          variant="outline"
          onError={setError}
        >
          Cleaned CSV only
        </DownloadButton>
        {/* The cleaning as a script, with the learned values written in: reproduces this
            file, and cleans next month's the same way without the app. */}
        <DownloadButton
          sessionId={sessionId!}
          path={`/api/export/${sessionId}/clean-script`}
          filename="clean.py"
          variant="outline"
          onError={setError}
        >
          Cleaning script (clean.py)
        </DownloadButton>
        {hasPdf && (
          <DownloadButton
            sessionId={sessionId!}
            path={`/api/export/${sessionId}/pdf`}
            filename="audit_report.pdf"
            variant="outline"
            onError={setError}
          >
            Report PDF only
          </DownloadButton>
        )}
        {/* Every column described, with what cleaning did to it (#166). */}
        <DownloadButton
          sessionId={sessionId!}
          path={`/api/dictionary/${sessionId}?format=md`}
          filename="data-dictionary.md"
          variant="outline"
          onError={setError}
        >
          Data dictionary (.md)
        </DownloadButton>
        <DownloadButton
          sessionId={sessionId!}
          path={`/api/dictionary/${sessionId}?format=csv`}
          filename="data-dictionary.csv"
          variant="outline"
          onError={setError}
        >
          Data dictionary (.csv)
        </DownloadButton>
        <Link to={`/apply/${sessionId}`} className={buttonClasses("outline")}>
          Use this on a new file
        </Link>
        <Link to={START_PATH} className={buttonClasses("ghost")}>
          Clean another file
        </Link>
      </div>
      <ExportCheck sessionId={sessionId!} />
      <ContractCard sessionId={sessionId!} />
      <CompareCard sessionId={sessionId!} />
      {accountsMode && <SaveRecipe sessionId={sessionId!} defaultName="Monthly clean" />}
      <p className="text-xs text-muted-foreground">
        In the CSV downloads, a text cell that begins with =, +, -, @ or a tab is written with a
        leading &apos; so a spreadsheet opens it as text instead of running it as a formula. The
        data itself is unchanged; a text editor will show the extra &apos;.
      </p>

      {sessionId && <ReadinessPanel sessionId={sessionId} />}

      {error && (
        <div role="alert" className="rounded-md border border-destructive/50 p-3 text-sm text-destructive">
          <p className="font-medium">Couldn't load the report</p>
          <p className="text-xs">{error}</p>
        </div>
      )}

      {!hasPdf && markdown && (
        <p className="rounded-md border border-border bg-muted p-3 text-xs text-muted-foreground">
          The PDF couldn't be generated in this environment, so the archive includes the
          report as markdown instead.
        </p>
      )}

      {markdown && (
        <Card>
          <CardContent className="p-6">
            <div className="report-preview text-sm">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{markdown}</ReactMarkdown>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
