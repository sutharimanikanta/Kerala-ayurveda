import { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  checkHealth,
  getCorpusStatus,
  getPolicies,
  resetCorpus,
  runGeneration,
  runQuery,
  uploadDocument,
} from "./api";
import { replayGeneration, replayPolicies, replayResult } from "./replay";
import type {
  CorpusStatus,
  PlaygroundResult,
  PolicySummary,
  TraceEvent,
} from "./types";

type Mode = "query" | "generate";
type View = "playground" | "knowledge";
type EntryStage = "welcome" | "notice" | "app";
type AccessRole = "guest" | "admin";
type Theme = "dark" | "light";

const demoCorpus: CorpusStatus = {
  upload_enabled: false,
  total_chunks: 1248,
  primary_chunks: 32,
  reference_chunks: 1216,
  processed_documents: [
    "approved_product_dossier",
    "reference_compendium",
    "safety_and_usage_guidance",
  ],
  persistent: true,
};

function policyInstructions(policyId: string) {
  if (policyId === "financial-demo") {
    return "Use neutral financial language. Distinguish facts, assumptions, risks, and historical performance. Do not provide personalized investment advice.";
  }

  if (policyId === "legal-demo") {
    return "Distinguish source text from interpretation. Identify jurisdiction and dates when available. Provide general information, not individualized legal advice.";
  }
  return "Use concise, evidence-qualified language. Prioritize approved product information and keep practical guidance easy to scan.";
}

const demoOnly = import.meta.env.VITE_DEMO_ONLY === "true";

function hasDefaultCorpus(policyId: string) {
  return policyId === "healthcare-ayurveda";
}

function formatTime(milliseconds: number | null | undefined) {
  if (milliseconds === null || milliseconds === undefined) return "—";
  if (milliseconds < 1000) return `${milliseconds} ms`;
  return `${(milliseconds / 1000).toFixed(2)} s`;
}

function TraceItem({
  event,
  index,
  revealed,
}: {
  event: TraceEvent;
  index: number;
  revealed: boolean;
}) {
  return (
    <li className={`trace-item ${revealed ? "trace-item--visible" : ""}`}>
      <span className="trace-index">{String(index + 1).padStart(2, "0")}</span>
      <div className="trace-copy">
        <div className="trace-heading">
          <span>{event.step_type}</span>
          <span className="mono">{formatTime(event.elapsed_ms)}</span>
        </div>
        <p>{event.message}</p>
      </div>
    </li>
  );
}

export function App() {
  const [entryStage, setEntryStage] = useState<EntryStage>("welcome");
  const [accessRole, setAccessRole] = useState<AccessRole>("guest");
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = window.localStorage.getItem("verity-theme");
    return saved === "light" ? "light" : "dark";
  });
  const [demo, setDemo] = useState(true);
  const [mode, setMode] = useState<Mode>("query");
  const [view, setView] = useState<View>("playground");
  const [policies, setPolicies] = useState<PolicySummary[]>(replayPolicies);
  const [policyId, setPolicyId] = useState(replayPolicies[0].id);
  const [prompt, setPrompt] = useState(
    "What can be established from the approved product and reference sources?",
  );
  const [additionalInstructions, setAdditionalInstructions] = useState(
    policyInstructions(replayPolicies[0].id),
  );
  const [result, setResult] = useState<PlaygroundResult>({
    kind: "query",
    data: replayResult(replayPolicies[0].id),
  });
  const [revealedSteps, setRevealedSteps] = useState(6);
  const [hasLiveResult, setHasLiveResult] = useState(false);
  const [ready, setReady] = useState(false);
  const [loading, setLoading] = useState(false);
  const [runStartedAt, setRunStartedAt] = useState<number | null>(null);
  const [runClock, setRunClock] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [adminToken, setAdminToken] = useState("");
  const [adminVerified, setAdminVerified] = useState(false);
  const [corpus, setCorpus] = useState<CorpusStatus>(demoCorpus);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [authLoading, setAuthLoading] = useState(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("verity-theme", theme);
  }, [theme]);

  useEffect(() => {
    if (demo) {
      setPolicies(replayPolicies);
      setReady(false);
      setResult({ kind: "query", data: replayResult(policyId) });
      setHasLiveResult(true);
      setRevealedSteps(0);
      const timer = window.setInterval(() => {
        setRevealedSteps((current) => {
          if (current >= 6) {
            window.clearInterval(timer);
            return current;
          }
          return current + 1;
        });
      }, 320);
      return () => window.clearInterval(timer);
    }

    let active = true;
    setHasLiveResult(false);
    setLoading(false);
    setRunStartedAt(null);
    setRunClock(0);
    void Promise.all([getPolicies(), checkHealth()])
      .then(([items, health]) => {
        if (!active) return;
        setPolicies(items);
        setReady(health);
        if (items.length && !items.some((item) => item.id === policyId)) {
          setPolicyId(items[0].id);
        }
      })
      .catch((caught: unknown) => {
        if (!active) return;
        setReady(false);
        setError(caught instanceof Error ? caught.message : "Unable to connect.");
      });
    return () => {
      active = false;
    };
  }, [demo]);

  useEffect(() => {
    if (!loading || runStartedAt === null) return;
    const timer = window.setInterval(() => {
      setRunClock(Date.now() - runStartedAt);
    }, 100);
    return () => window.clearInterval(timer);
  }, [loading, runStartedAt]);

  useEffect(() => {
    if (demo) {
      setResult({ kind: "query", data: replayResult(policyId) });
      setRevealedSteps(6);
    }
  }, [policyId, demo]);

  useEffect(() => {
    setAdditionalInstructions(policyInstructions(policyId));
  }, [policyId]);

  useEffect(() => {
    if (demo) {
      setCorpus(demoCorpus);
      setAdminVerified(false);
      return;
    }
    if (!adminToken || !ready) {
      setAdminVerified(false);
      return;
    }

    let active = true;
    setAdminVerified(false);
    setError(null);
    const timer = window.setTimeout(() => {
      void getCorpusStatus(adminToken)
        .then((nextCorpus) => {
          if (!active) return;
          setCorpus(nextCorpus);
          setAdminVerified(true);
          setError(null);
        })
        .catch((caught: unknown) => {
          if (!active) return;
          setAdminVerified(false);
          setError(
            caught instanceof Error ? caught.message : "Unable to load corpus.",
          );
        });
    }, 400);

    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [adminToken, demo, ready]);

  const trace = result.kind === "query"
    ? result.data.execution_trace
    : result.data.execution_trace;
  const answer = result.kind === "query"
    ? result.data.result.answer
    : result.data.final_output.text;
  const sources = result.kind === "query"
    ? result.data.result.citations
    : result.data.final_output.citations;
  const retries = result.kind === "generation" ? result.data.total_retries : 0;
  const elapsed = result.kind === "query"
    ? result.data.elapsed_ms
    : result.data.elapsed_ms;
  const blockingFlags = result.kind === "generation"
    ? result.data.fact_check.high_severity
    : 0;
  const showResult = demo || hasLiveResult;
  const displayedElapsed = loading ? runClock : showResult ? elapsed : 0;
  const displayedSources = showResult ? sources.length : 0;
  const displayedBlockingFlags = showResult ? blockingFlags : 0;
  const displayedRetries = showResult ? retries : 0;
  const activePolicy = useMemo(
    () => policies.find((item) => item.id === policyId) ?? policies[0],
    [policies, policyId],
  );
  const missingPolicyCorpus =
    accessRole === "guest" &&
    !hasDefaultCorpus(policyId) &&
    showResult &&
    /i don['’]?t have that information/i.test(answer);

  async function submit() {
    setError(null);
    if (demo) {
      const next: PlaygroundResult = mode === "query"
        ? { kind: "query", data: replayResult(policyId) }
        : { kind: "generation", data: replayGeneration(policyId) };
      if (next.kind === "query") next.data.result.query = prompt;
      setResult(next);
      setRevealedSteps(0);
      const eventCount = next.kind === "query"
        ? next.data.execution_trace.length
        : next.data.execution_trace.length;
      for (let index = 1; index <= eventCount; index += 1) {
        await new Promise((resolve) => window.setTimeout(resolve, 300));
        setRevealedSteps(index);
      }
      return;
    }

    setLoading(true);
    setHasLiveResult(false);
    setRunStartedAt(Date.now());
    setRunClock(0);
    try {
      if (mode === "query") {
        const response = await runQuery(prompt, policyId, additionalInstructions);
        setResult({ kind: "query", data: response });
        setRevealedSteps(response.execution_trace.length);
      } else {
        const response = await runGeneration(prompt, policyId, additionalInstructions);
        setResult({ kind: "generation", data: response });
        setRevealedSteps(response.execution_trace.length);
      }
      setHasLiveResult(true);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Request failed.");
    } finally {
      setLoading(false);
      setRunStartedAt(null);
    }
  }

  async function handleUpload() {
    if (!selectedFile) return;
    setUploading(true);
    setError(null);
    try {
      const response = await uploadDocument(selectedFile, adminToken);
      setCorpus(response.corpus);
      setSelectedFile(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function handleReset() {
    const approved = window.confirm(
      "Reset the indexed corpus? Source PDFs remain unless explicitly removed elsewhere.",
    );
    if (!approved) return;
    setUploading(true);
    setError(null);
    try {
      const response = await resetCorpus(adminToken, false);
      setCorpus(response.corpus);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Reset failed.");
    } finally {
      setUploading(false);
    }
  }

  async function continueAsAdmin() {
    if (!adminToken.trim()) {
      setError("Enter the configured admin token.");
      return;
    }
    setAuthLoading(true);
    setError(null);
    try {
      const nextCorpus = await getCorpusStatus(adminToken);
      setCorpus(nextCorpus);
      setAdminVerified(true);
      setAccessRole("admin");
      setDemo(false);
      setEntryStage("notice");
    } catch (caught) {
      setAdminVerified(false);
      setError(caught instanceof Error ? caught.message : "Unable to verify access.");
    } finally {
      setAuthLoading(false);
    }
  }

  function continueAsGuest() {
    setError(null);
    setAdminToken("");
    setAdminVerified(false);
    setAccessRole("guest");
    setCorpus({
      ...demoCorpus,
      total_chunks: 0,
      primary_chunks: 0,
      reference_chunks: 0,
      processed_documents: [],
      persistent: false,
    });
    setView("playground");
    setDemo(demoOnly);
    setEntryStage("notice");
  }

  function renderThemeToggle() {
    return (
      <button
        className="theme-button"
        type="button"
        aria-label={`Switch to ${theme === "dark" ? "day" : "dark"} mode`}
        onClick={() => setTheme((current) => current === "dark" ? "light" : "dark")}
      >
        <span className="theme-button-icon" aria-hidden="true">
          {theme === "dark" ? "Sun" : "Moon"}
        </span>
        <span>{theme === "dark" ? "Day mode" : "Dark mode"}</span>
      </button>
    );
  }

  if (entryStage === "welcome") {
    return (
      <main className="entry-shell">
        <header className="entry-header">
          <div className="brand">
            <span className="brand-mark">V</span>
            <div>
              <strong>Verity RAG</strong>
              <span>Compliance & fact-checking engine</span>
            </div>
          </div>
          {renderThemeToggle()}
        </header>

        <section className="welcome-layout">
          <div className="welcome-copy">
            <p className="eyebrow">EVIDENCE-GROUNDED AI WORKSPACE</p>
            <h1>Generate with context.<br />Review with confidence.</h1>
            <p className="welcome-lead">
              Query the approved knowledge corpus, generate policy-aware content,
              and inspect every source and compliance step in one focused workspace.
            </p>
            <div className="welcome-features">
              <div><span>01</span><p>Grounded questions with source references</p></div>
              <div><span>02</span><p>Policy-aware content generation and review</p></div>
              <div><span>03</span><p>Visible retrieval, latency, flags, and retries</p></div>
            </div>
            <div className="corpus-guidance">
              <strong>{demoOnly ? "What this public demo shows" : "Current knowledge availability"}</strong>
              <p>{demoOnly
                ? "The public site replays sanitized example outputs and traces. It does not contact a backend, use credentials, or expose the private corpus."
                : "This installation includes the verified Ayurvedic-context corpus. Financial and Legal policy packs require an Admin to upload their corresponding domain documents before they can provide meaningful answers."}</p>
            </div>
          </div>

          <div className="access-card">
            <div className="access-card-heading">
              <span className="section-number">ACCESS</span>
            <h2>{demoOnly ? "Explore the public demo" : "Choose how to continue"}</h2>
            <p>{demoOnly
              ? "This static portfolio demo uses sanitized cached traces and requires no backend, credentials, or paid infrastructure."
              : "Guest access never grants document or maintenance permissions."}</p>
            </div>

            <div className="access-option guest-option">
              <div>
                <span className="role-label">READ & GENERATE</span>
                <h3>Continue as Guest</h3>
                <p>Ask questions, generate content, and review pipeline output without admin access.</p>
              </div>
              <button className="primary-button" onClick={continueAsGuest}>
                Continue as Guest <span aria-hidden="true">→</span>
              </button>
            </div>

            {!demoOnly && <div className="access-divider"><span>or</span></div>}

            {!demoOnly && <div className="access-option">
              <span className="role-label">ADMINISTRATION</span>
              <h3>Admin access</h3>
              <p>Use the configured admin token to manage the knowledge corpus.</p>
              <p className="access-detail">
                Admin access is required to upload PDFs, add domain context, and
                manage the existing corpus.
              </p>
              <label className="field">
                <span>Admin token</span>
                <input
                  className="token-input"
                  type="password"
                  autoComplete="off"
                  value={adminToken}
                  onChange={(event) => setAdminToken(event.target.value)}
                  placeholder="Enter configured admin token"
                  onKeyDown={(event) => {
                    if (event.key === "Enter") void continueAsAdmin();
                  }}
                />
              </label>
              {error && <div className="error-banner">{error}</div>}
              <button
                className="secondary-button"
                disabled={authLoading || !adminToken.trim()}
                onClick={() => void continueAsAdmin()}
              >
                {authLoading ? "Verifying access…" : "Continue as Admin"}
              </button>
            </div>}
          </div>
        </section>
        <footer className="entry-footer">
          <span>{demoOnly
            ? "No API keys, tokens, uploaded files, or live infrastructure are used."
            : "Tokens remain in page memory and are never saved by the frontend."}</span>
          <span>Generated content requires human review.</span>
        </footer>
      </main>
    );
  }

  if (entryStage === "notice") {
    return (
      <main className="entry-shell notice-shell">
        <header className="entry-header">
          <div className="brand">
            <span className="brand-mark">V</span>
            <div>
              <strong>Verity RAG</strong>
              <span>{demoOnly ? "Public portfolio demo" : accessRole === "admin" ? "Admin session" : "Guest session"}</span>
            </div>
          </div>
          <div className="entry-actions">
            {renderThemeToggle()}
            <button className="text-button" onClick={() => setEntryStage("welcome")}>Back</button>
          </div>
        </header>

        <section className="notice-layout">
          <div className="notice-hero">
            <span className={`session-badge session-badge--${accessRole}`}>
              {demoOnly ? "PUBLIC DEMO" : accessRole === "admin" ? "ADMIN ACCESS" : "GUEST ACCESS"}
            </span>
            <p className="eyebrow">GETTING STARTED</p>
            <h1>Your evidence workspace is ready.</h1>
            <p>
              {demoOnly
                ? "Explore cached question and content-generation examples, then inspect the synthetic sources and execution trace."
                : "Use approved knowledge to answer questions or generate structured content, then review the sources and pipeline trace before relying on the result."}
            </p>
            <button className="primary-button enter-button" onClick={() => setEntryStage("app")}>
              Enter Application <span aria-hidden="true">→</span>
            </button>
          </div>

          <div className="notice-grid">
            <article className="notice-card">
              <span className="notice-index">01</span>
              <h3>Select a prompt</h3>
              <p>Ask a focused question or provide a clear content brief.</p>
            </article>
            <article className="notice-card">
              <span className="notice-index">02</span>
              <h3>Choose a policy</h3>
              <p>Select the domain and optional answering instructions.</p>
            </article>
            <article className="notice-card">
              <span className="notice-index">03</span>
              <h3>Generate and review</h3>
              <p>Inspect the grounded result, citations, flags, and latency.</p>
            </article>
          </div>

          <div className="availability-notice">
            <div>
              <span className="role-label">GUEST</span>
              <p>{demoOnly ? "Explore sanitized replay examples without credentials." : "Explore and use the knowledge currently available to the application."}</p>
            </div>
            <div>
              <span className="role-label">ADMIN</span>
              <p>{demoOnly ? "Unavailable in the public static demo." : "Upload PDFs and manage the persistent knowledge corpus."}</p>
            </div>
            <div>
              <span className="role-label">AYURVEDIC CONTEXT</span>
              <p>{demoOnly ? "Shown with synthetic approved-source examples." : "Available in this installation and used by the Healthcare / Ayurveda policy."}</p>
            </div>
            <div>
              <span className="role-label">OTHER POLICIES</span>
              <p>{demoOnly ? "Shown as replay examples only; live use needs domain documents." : "Require an Admin to upload the relevant domain-specific documents first."}</p>
            </div>
          </div>

          <div className="capability-strip">
            <span>Capabilities</span>
            <div>Question answering</div>
            <div>Content generation</div>
            <div>Source references</div>
            <div>Pipeline trace</div>
            <div className={accessRole === "admin" ? "" : "restricted"}>Document upload{accessRole !== "admin" ? " · Admin only" : ""}</div>
          </div>
        </section>
      </main>
    );
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">V</span>
          <div>
            <strong>Verity RAG</strong>
            <span>Compliance & fact-checking engine</span>
          </div>
        </div>
        <div className="topbar-controls">
          <span className={`session-badge session-badge--${accessRole}`}>
            {demoOnly ? "PUBLIC DEMO" : accessRole === "admin" ? "ADMIN ACCESS" : "GUEST ACCESS"}
          </span>
          {renderThemeToggle()}
          <div className={`connection ${demo ? "connection--demo" : ready ? "connection--live" : "connection--offline"}`}>
            <span />
            {demoOnly ? "Static demo" : demo ? "Replay mode" : ready ? "API ready" : "API unavailable"}
          </div>
          {!demoOnly && <label className="toggle">
            <span>Demo</span>
            <input
              type="checkbox"
              checked={demo}
              onChange={(event) => {
                setError(null);
                setDemo(event.target.checked);
              }}
            />
            <span className="toggle-track" />
          </label>}
        </div>
      </header>

      <div className="app-frame">
        <aside className="sidebar">
          <p className="sidebar-label">WORKSPACE</p>
          <button className={view === "playground" ? "active" : ""} onClick={() => setView("playground")}>
            <span>01</span> Playground
          </button>
          {accessRole === "admin" && <button className={view === "knowledge" ? "active" : ""} onClick={() => setView("knowledge")}>
            <span>02</span> Knowledge base
          </button>}
          <div className="sidebar-separator" />
          <p className="sidebar-label">RUNTIME</p>
          <div className="runtime-row"><span>Mode</span><strong>{demoOnly ? "Static" : demo ? "Replay" : "Live"}</strong></div>
          <div className="runtime-row"><span>Policy</span><strong>{activePolicy?.domain}</strong></div>
          <div className="runtime-row"><span>Index</span><strong>{accessRole === "admin" ? corpus.total_chunks : "Read-only"}</strong></div>
        </aside>

        <div className="content-frame">
          <section className="page-intro">
            <div>
              <p className="eyebrow">{view === "playground" ? "POLICY-AWARE GENERATION" : "CORPUS OPERATIONS"}</p>
              <h1>{view === "playground" ? "Evidence in. Defensible output out." : "Manage the knowledge behind every answer."}</h1>
              <p>{view === "playground"
                ? "Inspect retrieval, source grounding, policy checks, retries, and latency in one execution."
                : "Upload approved PDFs, inspect persistent index health, and rebuild only when required."}</p>
            </div>
            <span className="environment-badge">{demoOnly ? "PUBLIC STATIC DEMO" : demo ? "SANITIZED REPLAY" : "LIVE ENVIRONMENT"}</span>
          </section>

      {view === "playground" || accessRole === "guest" ? <section className="workspace">
        <div className="left-panel panel">
          <div className="panel-heading">
            <div>
              <span className="section-number">01</span>
              <h2>Run workflow</h2>
            </div>
            <span className="status-pill">{demoOnly ? "Cached showcase" : demo ? "Cached trace" : "Live request"}</span>
          </div>

          <div className="segmented">
            <button className={mode === "query" ? "active" : ""} onClick={() => {
              setMode("query");
              if (!demo) setHasLiveResult(false);
            }}>
              Question
            </button>
            <button className={mode === "generate" ? "active" : ""} onClick={() => {
              setMode("generate");
              if (!demo) setHasLiveResult(false);
            }}>
              Generate
            </button>
          </div>

          <label className="field">
            <span>Policy pack</span>
            <select value={policyId} onChange={(event) => setPolicyId(event.target.value)}>
              {policies.map((policy) => (
                <option key={policy.id} value={policy.id}>
                  {policy.display_name}
                </option>
              ))}
            </select>
          </label>
          <p className="field-note">{activePolicy?.description}</p>
          {accessRole === "guest" && !hasDefaultCorpus(policyId) && (
            <div className="policy-context-notice">
              <strong>Additional context required</strong>
              <p>
                This policy pack is available, but its domain corpus is not part
                of the verified default installation. An Admin must upload the
                relevant PDF documents before meaningful responses are expected.
              </p>
            </div>
          )}

          <label className="field">
            <span>Additional answering instructions</span>
            <textarea
              className="instruction-input"
              value={additionalInstructions}
              rows={3}
              maxLength={2000}
              onChange={(event) => setAdditionalInstructions(event.target.value)}
              placeholder="Optional: requested tone, output format, audience, or focus"
            />
            <small>
              Style and format only. These instructions cannot override evidence,
              citations, or active compliance rules.
            </small>
          </label>

          <label className="field">
            <span>{mode === "query" ? "Question" : "Content brief"}</span>
            <textarea
              value={prompt}
              rows={7}
              maxLength={mode === "query" ? 4000 : 8000}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder="Ask a source-grounded question..."
            />
          </label>

          {error && <div className="error-banner">{error}</div>}

          <button
            className="primary-button"
            disabled={!prompt.trim() || loading || (!demo && !ready)}
            onClick={() => void submit()}
          >
            {loading ? "Running showcase…" : demoOnly ? "Run public demo" : demo ? "Replay execution" : "Run live pipeline"}
            <span aria-hidden="true">→</span>
          </button>

          <div className="result-card">
            <div className="result-meta">
              <span>Grounded result</span>
              <span className="mono">{formatTime(displayedElapsed)}</span>
            </div>
            {loading ? (
              <div className="result-loading" aria-live="polite">
                <span className="spinner" />
                <div>
                  <strong>Generating grounded result</strong>
                  <p>The backend is retrieving sources and applying the active policy.</p>
                </div>
              </div>
            ) : showResult ? (
              <>
                <div className="answer" aria-live="polite">
                  <ReactMarkdown>{answer}</ReactMarkdown>
                </div>
                {missingPolicyCorpus && (
                  <div className="missing-corpus-notice">
                    No suitable sources were found for this policy. Ask an Admin
                    to upload the relevant {activePolicy?.domain} documents, then
                    run the question again.
                  </div>
                )}
                <div className="citation-list">
                  {sources.map((source) => (
                    <span key={source.label} title={`${source.doc_id}, page ${source.page}`}>
                      [{source.label}] {source.doc_id}
                    </span>
                  ))}
                </div>
              </>
            ) : (
              <div className="empty-result" aria-live="polite">
                Run the live pipeline to display a grounded response and sources.
              </div>
            )}
          </div>
        </div>

        <div className="right-panel panel">
          <div className="panel-heading">
            <div>
              <span className="section-number">02</span>
              <h2>Agent pipeline</h2>
            </div>
            <span className="mono muted">{showResult ? result.data.request_id : loading ? "REQUEST IN FLIGHT" : "NO LIVE RUN"}</span>
          </div>

          <div className="metric-grid">
            <div>
              <span>Latency</span>
              <strong>{formatTime(displayedElapsed)}</strong>
            </div>
            <div>
              <span>Sources</span>
              <strong>{displayedSources}</strong>
            </div>
            <div>
              <span>Blocking flags</span>
              <strong className={displayedBlockingFlags ? "metric-warning" : "metric-success"}>{displayedBlockingFlags}</strong>
            </div>
            <div>
              <span>Retries</span>
              <strong>{displayedRetries}</strong>
            </div>
          </div>

          <ol className="trace-list">
            {loading ? (
              <>
                <li className="trace-item trace-item--visible">
                  <span className="trace-index trace-index--active"><span className="spinner spinner--small" /></span>
                  <div className="trace-copy">
                    <div className="trace-heading"><span>REQUESTED</span><span className="mono">0 ms</span></div>
                    <p>Request accepted by the live API</p>
                  </div>
                </li>
                <li className="trace-item trace-item--visible trace-item--running">
                  <span className="trace-index trace-index--active"><span className="spinner spinner--small" /></span>
                  <div className="trace-copy">
                    <div className="trace-heading"><span>PROCESSING</span><span className="mono">{formatTime(runClock)}</span></div>
                    <p>Retrieving evidence, generating content, and applying the active policy</p>
                  </div>
                </li>
              </>
            ) : showResult ? trace.map((event, index) => (
              <TraceItem
                key={`${event.timestamp}-${event.step_type}`}
                event={event}
                index={index}
                revealed={!demo || index < revealedSteps}
              />
            )) : (
              <li className="trace-empty">
                <span className="trace-empty-dot" />
                Waiting for a live execution
              </li>
            )}
          </ol>

          <div className="policy-summary">
            <span>Active policy</span>
            <strong>{activePolicy?.display_name}</strong>
            <div>
              <span className="mono">{activePolicy?.id}@{activePolicy?.version}</span>
              <span className="scope-tag">{activePolicy?.domain}</span>
            </div>
          </div>
        </div>
      </section> : (
        <section className="knowledge-layout">
          <div className="knowledge-main panel">
            <div className="panel-heading">
              <div><span className="section-number">01</span><h2>Knowledge sources</h2></div>
              <span className="status-pill">{corpus.persistent ? "Persistent" : "Memory only"}</span>
            </div>

            {demo ? (
              <div className="demo-notice">
                <strong>Replay preview</strong>
                <p>Document controls are available in Live Mode after server-side upload is enabled. All displayed documents below are synthetic.</p>
              </div>
            ) : (
              <label className="field">
                <span>Admin token</span>
                <input
                  className="token-input"
                  type="password"
                  autoComplete="off"
                  value={adminToken}
                  onChange={(event) => setAdminToken(event.target.value)}
                  placeholder="X-Admin-Token"
                />
                <small>
                  {adminVerified
                    ? "Access verified. Corpus controls are enabled."
                    : "Held in page memory only. Access is verified before upload controls are enabled."}
                </small>
              </label>
            )}

            <label
            className={`dropzone ${demo || !adminVerified || !ready ? "dropzone--disabled" : ""}`}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
              if (!demo && adminVerified && ready) setSelectedFile(event.dataTransfer.files[0] ?? null);
              }}
            >
              <input
                type="file"
                accept="application/pdf,.pdf"
                disabled={demo || !adminVerified || !ready}
                onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)}
              />
              <span className="upload-icon">PDF</span>
              <strong>{selectedFile ? selectedFile.name : "Select or drop an approved PDF"}</strong>
              <span>Maximum configured server limit · PDF signature validated</span>
            </label>

            <button
              className="primary-button"
              disabled={demo || !adminVerified || !selectedFile || uploading || !ready}
              onClick={() => void handleUpload()}
            >
              {uploading ? "Processing corpus…" : "Upload and index document"}
              <span>→</span>
            </button>

            {error && <div className="error-banner">{error}</div>}

            <div className="document-section">
              <div className="document-heading">
                <span>Indexed documents</span>
                <span>{corpus.processed_documents.length}</span>
              </div>
              <div className="document-list">
                {corpus.processed_documents.length ? corpus.processed_documents.map((document, index) => (
                  <div className="document-row" key={document}>
                    <span className="document-icon">P</span>
                    <div><strong>{document}</strong><span>Indexed reference · persistent</span></div>
                    <span className="mono">DOC-{String(index + 1).padStart(2, "0")}</span>
                  </div>
                )) : <div className="empty-state">No additional PDF documents have been indexed.</div>}
              </div>
            </div>
          </div>

          <aside className="knowledge-side">
            <div className="panel">
              <div className="panel-heading"><div><span className="section-number">02</span><h2>Index status</h2></div></div>
              <div className="index-stats">
                <div><span>Total chunks</span><strong>{corpus.total_chunks.toLocaleString()}</strong></div>
                <div><span>Primary sources</span><strong>{corpus.primary_chunks}</strong></div>
                <div><span>Reference chunks</span><strong>{corpus.reference_chunks.toLocaleString()}</strong></div>
                <div><span>Storage</span><strong>{corpus.persistent ? "Persistent" : "Ephemeral"}</strong></div>
              </div>
            </div>
            <div className="panel danger-panel">
              <span className="eyebrow">MAINTENANCE</span>
              <h3>Reset indexed corpus</h3>
              <p>This removes persisted retrieval indexes and rebuilds built-in policy data. Uploaded source files remain.</p>
              <button
                className="danger-button"
                disabled={demo || !adminVerified || uploading || !ready}
                onClick={() => void handleReset()}
              >
                Reset corpus
              </button>
            </div>
          </aside>
        </section>
      )}
        </div>
      </div>

      <footer>
        <span>{demoOnly
          ? "Public showcase only: synthetic replay data, no backend or credentials."
          : "Replay data is synthetic and sanitized."}</span>
        <span>Run the full repository locally for live RAG, uploads, and corpus management.</span>
      </footer>
    </main>
  );
}
