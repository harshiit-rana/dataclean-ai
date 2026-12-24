import { Suspense, lazy } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import { SiteHeader } from "@/components/layout/SiteHeader";
import { SiteFooter } from "@/components/layout/SiteFooter";
import { StepIndicator } from "@/components/layout/StepIndicator";
import { LandingPage } from "@/pages/LandingPage";
import { UploadPage } from "@/pages/UploadPage";
import { ReviewPage } from "@/pages/ReviewPage";
import { CleanPage } from "@/pages/CleanPage";
import { ExportPage } from "@/pages/ExportPage";
import { ApplyPage } from "@/pages/ApplyPage";
import { ProjectBar } from "@/components/project/ProjectBar";
import { RouteFocus } from "@/components/ui/route-focus";
import { RequireAuth } from "@/lib/auth";
import { LoginPage } from "@/pages/auth/LoginPage";
import { RegisterPage } from "@/pages/auth/RegisterPage";
import { ForgotPasswordPage, ResetPasswordPage, VerifyEmailPage } from "@/pages/auth/PasswordPages";
import { AccountPage } from "@/pages/auth/AccountPage";
import { ProjectsPage } from "@/pages/ProjectsPage";
import { DashboardPage } from "@/pages/DashboardPage";
import { AppShell } from "@/components/layout/AppShell";
import { PUBLIC_PATHS } from "@/lib/routes";

// Split out: the model page is the only thing that pulls in the charting library, and it
// roughly doubles the bundle. Someone who only ever cleans a CSV should not download it.
const ModelPage = lazy(() =>
  import("@/pages/ModelPage").then((module) => ({ default: module.ModelPage }))
);

export default function App() {
  const { pathname } = useLocation();
  const routes = (
    <Routes>
      <Route path="/" element={<LandingPage />} />
      <Route path="/app" element={<RequireAuth><DashboardPage /></RequireAuth>} />
      <Route path="/start" element={<RequireAuth><UploadPage /></RequireAuth>} />
      <Route path="/review/:sessionId" element={<RequireAuth><ReviewPage /></RequireAuth>} />
      <Route path="/clean/:sessionId" element={<RequireAuth><CleanPage /></RequireAuth>} />
      <Route
        path="/model/:sessionId"
        element={
          <RequireAuth>
            <Suspense
              fallback={<div className="mx-auto max-w-3xl p-8 text-sm text-muted-foreground">Loading the model builder...</div>}
            >
              <ModelPage />
            </Suspense>
          </RequireAuth>
        }
      />
      <Route path="/export/:sessionId" element={<RequireAuth><ExportPage /></RequireAuth>} />
      <Route path="/apply/:sessionId" element={<RequireAuth><ApplyPage /></RequireAuth>} />
      {/* Accounts (#155). Sign-in pages are open; the account and project list need a sign-in. */}
      <Route path="/login" element={<LoginPage />} />
      <Route path="/register" element={<RegisterPage />} />
      <Route path="/forgot-password" element={<ForgotPasswordPage />} />
      <Route path="/reset-password" element={<ResetPasswordPage />} />
      <Route path="/verify-email" element={<VerifyEmailPage />} />
      <Route path="/account" element={<RequireAuth><AccountPage /></RequireAuth>} />
      <Route path="/projects" element={<RequireAuth><ProjectsPage /></RequireAuth>} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );

  // The landing and sign-in pages keep the public header and footer; everything else is the app, with its sidebar
  // (#164).
  if (!PUBLIC_PATHS.includes(pathname)) {
    return (
      <AppShell
        top={
          // On every page of a session: where it is in the flow, and keep it as a project, rename it, delete it
          // (#120, #150).
          <Routes>
            <Route path="/:step/:sessionId" element={<><StepIndicator /><ProjectBar /></>} />
            <Route path="*" element={null} />
          </Routes>
        }
      >
        <RouteFocus />
        {routes}
      </AppShell>
    );
  }

  return (
    <>
      {/* Landmarks, so a screen reader can jump straight to the page's content (#101). */}
      <header className="sticky top-0 z-40">
        <SiteHeader />
      </header>
      <RouteFocus />
      <main id="main">{routes}</main>
      <SiteFooter />
    </>
  );
}
