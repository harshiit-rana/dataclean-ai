import { useState } from "react";
import { Link, Navigate, useNavigate, useSearchParams } from "react-router-dom";
import { signIn } from "@/api/auth";
import { ApiError } from "@/api/client";
import { AuthShell, Field, FormError, PasswordInput } from "@/components/auth/AuthShell";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { safeNext, useAuth } from "@/lib/auth";

export function LoginPage() {
  const { status, setUser, config } = useAuth();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const next = safeNext(params.get("next"));
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (status === "signed-in") return <Navigate to={next} replace />;

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      setUser(await signIn(email, password));
      navigate(next, { replace: true });
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Couldn't reach the server. Try again.");
      setBusy(false);
    }
  };

  const keepNext = params.get("next") ? `?next=${encodeURIComponent(next)}` : "";

  return (
    <AuthShell
      title="Sign in"
      subtitle="Welcome back. Your projects are where you left them."
      footer={
        config?.allow_registration !== false && (
          <>
            New here?{" "}
            <Link to={`/register${keepNext}`} className="font-medium text-foreground underline-offset-4 hover:underline">
              Create an account
            </Link>
          </>
        )
      }
    >
      <form onSubmit={submit} className="space-y-4" noValidate={false}>
        <Field id="email" label="Email">
          <Input id="email" type="email" autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoFocus />
        </Field>
        <Field
          id="password"
          label={
            <span className="flex w-full items-center justify-between">
              Password
              <Link to="/forgot-password" className="text-xs font-normal text-muted-foreground hover:text-foreground">
                Forgot it?
              </Link>
            </span>
          }
        >
          <PasswordInput id="password" value={password} onChange={setPassword} autoComplete="current-password" />
        </Field>
        <FormError message={error} />
        <Button type="submit" className="w-full" disabled={busy}>
          {busy ? "Signing in..." : "Sign in"}
        </Button>
      </form>
    </AuthShell>
  );
}
