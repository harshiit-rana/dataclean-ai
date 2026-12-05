import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { changePassword, deleteAccount, resendConfirmation, updateName } from "@/api/auth";
import { ApiError } from "@/api/client";
import { Field, FormError, PasswordInput } from "@/components/auth/AuthShell";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { useAuth } from "@/lib/auth";

const message = (err: unknown) => (err instanceof ApiError ? err.detail : "That didn't work. Try again.");

function Saved({ text }: { text: string | null }) {
  return text ? <p role="status" className="text-sm text-primary">{text}</p> : null;
}

/** The signed-in user's settings (#155): name, email confirmation, password, and deleting the account. */
export function AccountPage() {
  const { user, setUser, config, signOut } = useAuth();
  const navigate = useNavigate();
  if (!user) return null;

  return (
    <div className="mx-auto max-w-2xl space-y-6 px-4 py-10 sm:px-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Account</h1>
        <p className="mt-1 text-sm text-muted-foreground">{user.email}</p>
      </div>
      <ProfileCard name={user.name} onSaved={setUser} />
      {config?.email_enabled && !user.email_verified && <ConfirmEmailCard />}
      <PasswordCard minLength={config?.min_password_length ?? 10} />
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Sign out</CardTitle>
        </CardHeader>
        <CardContent>
          <Button variant="outline" onClick={async () => { await signOut(); navigate("/"); }}>
            Sign out of this browser
          </Button>
        </CardContent>
      </Card>
      <DeleteCard onDeleted={() => { setUser(null); navigate("/"); }} />
    </div>
  );
}

function ProfileCard({ name, onSaved }: { name: string; onSaved: (user: import("@/api/auth").User) => void }) {
  const [value, setValue] = useState(name);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setSaved(null);
    setError(null);
    try {
      onSaved(await updateName(value));
      setSaved("Saved.");
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Name</CardTitle>
      </CardHeader>
      <CardContent>
        <form onSubmit={submit} className="flex flex-wrap items-end gap-3">
          <div className="min-w-[14rem] flex-1">
            <Field id="account-name" label="Your name">
              <Input id="account-name" value={value} maxLength={80} autoComplete="name" onChange={(e) => setValue(e.target.value)} />
            </Field>
          </div>
          <Button type="submit" variant="outline" disabled={busy || value === name}>Save</Button>
        </form>
        <div className="mt-3 space-y-2">
          <Saved text={saved} />
          <FormError message={error} />
        </div>
      </CardContent>
    </Card>
  );
}

function ConfirmEmailCard() {
  const [sent, setSent] = useState(false);
  const [error, setError] = useState<string | null>(null);
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Confirm your email</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="text-sm text-muted-foreground">
          We sent a link when you signed up. Confirming lets you reset your password if you forget it.
        </p>
        <Button
          variant="outline"
          disabled={sent}
          onClick={() => resendConfirmation().then(() => setSent(true), (err) => setError(message(err)))}
        >
          {sent ? "Sent. Check your inbox." : "Send the link again"}
        </Button>
        <FormError message={error} />
      </CardContent>
    </Card>
  );
}

function PasswordCard({ minLength }: { minLength: number }) {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (next.length < minLength) return setError(`Use at least ${minLength} characters.`);
    setBusy(true);
    setSaved(null);
    setError(null);
    try {
      await changePassword(current, next);
      setCurrent("");
      setNext("");
      setSaved("Password changed. Other browsers have been signed out.");
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Password</CardTitle>
      </CardHeader>
      <CardContent>
        <form onSubmit={submit} className="space-y-4">
          <Field id="current-password" label="Current password">
            <PasswordInput id="current-password" value={current} onChange={setCurrent} autoComplete="current-password" />
          </Field>
          <Field id="new-password" label="New password" hint={`At least ${minLength} characters.`}>
            <PasswordInput id="new-password" value={next} onChange={setNext} autoComplete="new-password" hintId="new-password-hint" />
          </Field>
          <Saved text={saved} />
          <FormError message={error} />
          <Button type="submit" disabled={busy || !current || !next}>
            {busy ? "Saving..." : "Change password"}
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}

function DeleteCard({ onDeleted }: { onDeleted: () => void }) {
  const [open, setOpen] = useState(false);
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await deleteAccount(password);
      onDeleted();
    } catch (err) {
      setError(message(err));
      setBusy(false);
    }
  };

  return (
    <Card className="border-destructive/40">
      <CardHeader>
        <CardTitle className="text-base">Delete account</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="text-sm text-muted-foreground">
          Deletes your account and every project in it: uploads, cleaned versions, models and reports. This cannot be
          undone. Copies in any backups of this server remain.
        </p>
        {!open ? (
          <Button variant="outline" onClick={() => setOpen(true)}>Delete my account...</Button>
        ) : (
          <form onSubmit={submit} className="space-y-3">
            <Field id="delete-password" label="Type your password to confirm">
              <PasswordInput id="delete-password" value={password} onChange={setPassword} autoComplete="current-password" />
            </Field>
            <FormError message={error} />
            <div className="flex gap-2">
              <Button type="submit" variant="destructive" disabled={busy || !password}>
                {busy ? "Deleting..." : "Delete for good"}
              </Button>
              <Button type="button" variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
            </div>
          </form>
        )}
      </CardContent>
    </Card>
  );
}
