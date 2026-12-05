import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { CheckCircle2, MailCheck, XCircle } from "lucide-react";
import { askForReset, confirmEmail, resetPassword } from "@/api/auth";
import { ApiError } from "@/api/client";
import { AuthShell, Field, FormError, PasswordInput } from "@/components/auth/AuthShell";
import { Button, buttonClasses } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useAuth } from "@/lib/auth";

const message = (err: unknown) => (err instanceof ApiError ? err.detail : "Couldn't reach the server. Try again.");

/** Reads `?token=` once and takes it out of the address bar, so it does not stay in history or get shared. */
function useTokenFromAddress(): string {
  const [token] = useState(() => new URLSearchParams(window.location.search).get("token") ?? "");
  useEffect(() => {
    if (window.location.search.includes("token=")) {
      window.history.replaceState(window.history.state, "", window.location.pathname);
    }
  }, []);
  return token;
}

export function ForgotPasswordPage() {
  const { config } = useAuth();
  const [email, setEmail] = useState("");
  const [sent, setSent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (config && !config.email_enabled) {
    return (
      <AuthShell title="Reset your password" subtitle="This server doesn't send email.">
        <p className="text-sm text-muted-foreground">
          Ask whoever runs it to reset your password. They can do it in one command.
        </p>
        <Link to="/login" className={`${buttonClasses("outline")} mt-4 w-full`}>Back to sign in</Link>
      </AuthShell>
    );
  }

  if (sent) {
    return (
      <AuthShell title="Check your email">
        <div className="flex flex-col items-center gap-3 text-center text-sm" role="status">
          <MailCheck className="h-8 w-8 text-primary" aria-hidden />
          <p>If an account uses <strong>{email}</strong>, a link to choose a new password is on its way. It works for one hour.</p>
        </div>
        <Link to="/login" className={`${buttonClasses("outline")} mt-6 w-full`}>Back to sign in</Link>
      </AuthShell>
    );
  }

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await askForReset(email);
      setSent(true);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthShell title="Reset your password" subtitle="We'll email you a link to choose a new one.">
      <form onSubmit={submit} className="space-y-4">
        <Field id="email" label="Email">
          <Input id="email" type="email" autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoFocus />
        </Field>
        <FormError message={error} />
        <Button type="submit" className="w-full" disabled={busy}>
          {busy ? "Sending..." : "Send the link"}
        </Button>
      </form>
    </AuthShell>
  );
}

export function ResetPasswordPage() {
  const token = useTokenFromAddress();
  const { config } = useAuth();
  const [password, setPassword] = useState("");
  const [again, setAgain] = useState("");
  const [done, setDone] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const minLength = config?.min_password_length ?? 10;

  if (done) {
    return (
      <AuthShell title="Password changed">
        <p role="status" className="text-center text-sm">You've been signed out everywhere. Sign in with the new password.</p>
        <Link to="/login" className={`${buttonClasses()} mt-6 w-full`}>Sign in</Link>
      </AuthShell>
    );
  }

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (password !== again) return setError("The two passwords don't match.");
    if (password.length < minLength) return setError(`Use at least ${minLength} characters.`);
    setBusy(true);
    setError(null);
    try {
      await resetPassword(token, password);
      setDone(true);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthShell title="Choose a new password">
      {!token ? (
        <FormError message="This link is incomplete. Open it again from the email, or ask for a new one." />
      ) : (
        <form onSubmit={submit} className="space-y-4">
          <Field id="password" label="New password" hint={`At least ${minLength} characters.`}>
            <PasswordInput id="password" value={password} onChange={setPassword} autoComplete="new-password" hintId="password-hint" />
          </Field>
          <Field id="again" label="Type it again">
            <PasswordInput id="again" value={again} onChange={setAgain} autoComplete="new-password" />
          </Field>
          <FormError message={error} />
          <Button type="submit" className="w-full" disabled={busy}>
            {busy ? "Saving..." : "Save the new password"}
          </Button>
        </form>
      )}
      <p className="mt-4 text-center text-sm">
        <Link to="/forgot-password" className="text-muted-foreground hover:text-foreground">Ask for a new link</Link>
      </p>
    </AuthShell>
  );
}

export function VerifyEmailPage() {
  const token = useTokenFromAddress();
  const { refresh, status } = useAuth();
  const [state, setState] = useState<"working" | "done" | "failed">(token ? "working" : "failed");
  const [error, setError] = useState<string | null>(token ? null : "This link is incomplete.");
  const started = useRef(false);

  useEffect(() => {
    // Once: a token is single-use, and StrictMode runs effects twice in development.
    if (!token || started.current) return;
    started.current = true;
    confirmEmail(token)
      .then(() => {
        setState("done");
        void refresh();
      })
      .catch((err) => {
        setState("failed");
        setError(message(err));
      });
  }, [token, refresh]);

  return (
    <AuthShell title={state === "done" ? "Email confirmed" : state === "working" ? "Confirming..." : "That link didn't work"}>
      <div className="flex flex-col items-center gap-3 text-center text-sm" role="status">
        {state === "done" && <CheckCircle2 className="h-8 w-8 text-primary" aria-hidden />}
        {state === "failed" && <XCircle className="h-8 w-8 text-destructive" aria-hidden />}
        {state === "done" && <p>Thanks. Your email address is confirmed.</p>}
        {state === "failed" && <p>{error} You can send a new one from your account page.</p>}
      </div>
      {state !== "working" && (
        <Link to={status === "signed-in" ? "/start" : "/login"} className={`${buttonClasses()} mt-6 w-full`}>
          {status === "signed-in" ? "Continue" : "Sign in"}
        </Link>
      )}
    </AuthShell>
  );
}
