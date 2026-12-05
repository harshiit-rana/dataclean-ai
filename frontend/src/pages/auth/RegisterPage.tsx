import { useState } from "react";
import { Link, Navigate, useNavigate, useSearchParams } from "react-router-dom";
import { signUp } from "@/api/auth";
import { ApiError } from "@/api/client";
import { AuthShell, Field, FormError, PasswordInput } from "@/components/auth/AuthShell";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { safeNext, useAuth } from "@/lib/auth";

export function RegisterPage() {
  const { status, setUser, config } = useAuth();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const next = safeNext(params.get("next"));
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const minLength = config?.min_password_length ?? 10;

  if (status === "signed-in") return <Navigate to={next} replace />;

  if (config && !config.allow_registration) {
    return (
      <AuthShell title="Sign-up is closed" subtitle="New accounts on this server are made by whoever runs it.">
        <p className="text-sm text-muted-foreground">
          Already have an account?{" "}
          <Link to="/login" className="font-medium text-foreground underline-offset-4 hover:underline">
            Sign in
          </Link>
        </p>
      </AuthShell>
    );
  }

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (password.length < minLength) {
      setError(`Use at least ${minLength} characters for the password.`);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setUser(await signUp(email, password, name));
      navigate(next, { replace: true });
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Couldn't reach the server. Try again.");
      setBusy(false);
    }
  };

  return (
    <AuthShell
      title="Create your account"
      subtitle="Your projects stay with your account, on any device."
      footer={
        <>
          Already have one?{" "}
          <Link to={`/login${params.get("next") ? `?next=${encodeURIComponent(next)}` : ""}`} className="font-medium text-foreground underline-offset-4 hover:underline">
            Sign in
          </Link>
        </>
      }
    >
      <form onSubmit={submit} className="space-y-4">
        <Field id="name" label={<>Name <span className="font-normal text-muted-foreground">(optional)</span></>}>
          <Input id="name" autoComplete="name" value={name} maxLength={80} onChange={(e) => setName(e.target.value)} autoFocus />
        </Field>
        <Field id="email" label="Email">
          <Input id="email" type="email" autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} required />
        </Field>
        <Field id="password" label="Password" hint={`At least ${minLength} characters. A short sentence works well.`}>
          <PasswordInput id="password" value={password} onChange={setPassword} autoComplete="new-password" hintId="password-hint" minLength={minLength} />
        </Field>
        <FormError message={error} />
        <Button type="submit" className="w-full" disabled={busy}>
          {busy ? "Creating your account..." : "Create account"}
        </Button>
      </form>
    </AuthShell>
  );
}
