import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { FileDropzone } from "@/components/upload/FileDropzone";
import { SampleFiles } from "@/components/upload/SampleFiles";
import { GoalForm } from "@/components/upload/GoalForm";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { KeptProjects } from "@/components/project/KeptProjects";
import { useAccountsMode } from "@/lib/auth";
import { ApiError, submitGoalContext, uploadCsv } from "@/api/client";
import type { GoalContext, UploadResponse } from "@/api/types";

/** Page 1, PRD US-01/US-02: upload a CSV, describe the goal, then move to Page 2 which
 * starts profiling. */
export function UploadPage() {
  const navigate = useNavigate();
  const accountsMode = useAccountsMode();
  const [file, setFile] = useState<File | null>(null);
  const [upload, setUpload] = useState<UploadResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // The file is sent as soon as it's chosen rather than on submit, so the goal form can
  // offer a real list of column names to pick a prediction target from.
  const handleFileSelected = async (selected: File) => {
    setFile(selected);
    setUpload(null);
    setError(null);
    setUploading(true);
    try {
      setUpload(await uploadCsv(selected));
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Couldn't reach the server, so the file wasn't uploaded. Check that the backend is running and try again.");
      setFile(null);
    } finally {
      setUploading(false);
    }
  };

  const handleSubmit = async (goal: GoalContext) => {
    if (!upload) {
      setError("Choose a CSV, Excel or JSON file first.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      await submitGoalContext(upload.session_id, goal);
      navigate(`/review/${upload.session_id}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Something went wrong. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto flex max-w-2xl flex-col gap-6 px-4 py-10 sm:px-6 sm:py-14">
      <div className="animate-fade-up">
        <h1 className="text-3xl font-semibold tracking-tight">Start a new session</h1>
        <p className="mt-2 text-muted-foreground">
          Upload a CSV and say what it's for. You'll approve every fix before it runs.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>1. Upload your CSV</CardTitle>
        </CardHeader>
        <CardContent>
          <FileDropzone onFileSelected={handleFileSelected} selectedFile={file} />
          {!upload && <SampleFiles onFile={handleFileSelected} disabled={uploading} />}
          {uploading && (
            <p role="status" className="mt-2 text-xs text-muted-foreground">Reading your file…</p>
          )}
          {upload && (
            <p className="mt-2 text-xs text-muted-foreground">
              {upload.row_count.toLocaleString()} rows, {upload.column_count} columns.
              {upload.converted_from?.format === "xlsx" && (
                <>
                  {" "}Read from the sheet “{upload.converted_from.sheet}”
                  {upload.converted_from.sheets.length > 1 &&
                    ` (the first of ${upload.converted_from.sheets.length}; save another sheet on its own to use it)`}
                  .
                </>
              )}
            </p>
          )}
          {upload?.converted_from && upload.converted_from.formulas_without_values > 0 && (
            <p role="status" className="mt-2 rounded-md border border-amber-500/40 bg-amber-500/5 p-2 text-xs">
              {upload.converted_from.formulas_without_values.toLocaleString()} formula cell
              {upload.converted_from.formulas_without_values === 1 ? " has" : "s have"} no saved value and read as
              empty. Open the file in Excel and save it again to keep their results.
            </p>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>2. Tell us your goal</CardTitle>
        </CardHeader>
        <CardContent>
          <GoalForm
            onSubmit={handleSubmit}
            submitting={submitting || uploading}
            columns={upload?.columns ?? []}
          />
        </CardContent>
      </Card>

      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}

      {/* With accounts the project list is the server's, on /projects (#155); without, it is this browser's keys. */}
      {!accountsMode && <KeptProjects />}
    </div>
  );
}
