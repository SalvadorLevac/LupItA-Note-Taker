import { useEffect, useRef, useState } from "react";
import { api, invoke, isTauri, setupApi, type DownloadItem, type PullState, type Settings, type SystemInfo } from "../api";
import { MicIcon } from "../components/Icons";

type Step = "pc" | "speakers" | "models" | "report" | "done";
const STEPS: [Step, string][] = [["pc", "This PC"], ["speakers", "Speaker recognition"], ["models", "Speech models"], ["report", "Report AI"], ["done", "Ready"]];

/** Opens in the default browser; inside the desktop window a plain link would do nothing. */
function A({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noreferrer" onClick={(e) => {
      if (!isTauri()) return;
      e.preventDefault();
      import("@tauri-apps/plugin-shell").then(({ open }) => open(href)).catch(() => {});
    }}>{children}</a>
  );
}

const gb = (b: number) => (b / 1024 ** 3).toFixed(b > 1024 ** 3 * 10 ? 0 : 1);

function usePoll<T>(fn: () => Promise<T>, active: boolean, ms = 1000): T | null {
  const [v, setV] = useState<T | null>(null);
  useEffect(() => {
    if (!active) return;
    let stop = false;
    const tick = () => fn().then((r) => { if (!stop) setV(r); }).catch(() => {}).finally(() => { if (!stop) setTimeout(tick, ms); });
    tick();
    return () => { stop = true; };
  }, [active]); // eslint-disable-line react-hooks/exhaustive-deps
  return v;
}

/** First-run setup: speaker token, model downloads and the report AI. Every step can be skipped and redone in Settings. */
export default function Setup({ settings, onDone }: { settings: Settings; onDone: (s: Settings) => void }) {
  const [step, setStep] = useState<Step>("pc");
  const [sys, setSys] = useState<SystemInfo | null>(null);
  const [s, setS] = useState(settings);
  const save = async (patch: Record<string, unknown>) => { const n = await api.saveSettings(patch); setS(n); return n; };

  useEffect(() => { setupApi.system().then(setSys).catch(() => {}); }, []);

  const finish = async () => onDone(await save({ setup: { completed: true } }));
  const idx = STEPS.findIndex(([k]) => k === step);

  return (
    <div className="main" style={{ maxWidth: 780, margin: "0 auto", paddingTop: 48 }}>
      <div className="row between">
        <div className="row" style={{ gap: 12 }}>
          <div className="brand-mark" style={{ width: 40, height: 40 }}><MicIcon /></div>
          <h1>Set up NoteTaker</h1>
        </div>
        {step !== "done" && <button className="btn" onClick={finish}>Skip setup</button>}
      </div>
      <ol className="row" style={{ listStyle: "none", padding: 0, margin: 0, gap: 6, flexWrap: "wrap" }} aria-label="Setup steps">
        {STEPS.map(([k, l], i) => (
          <li key={k} className={`badge ${i === idx ? "ready" : ""}`} aria-current={i === idx ? "step" : undefined}
            style={{ opacity: i > idx ? 0.55 : 1 }}>{i < idx ? "✓ " : `${i + 1}. `}{l}</li>
        ))}
      </ol>

      {step === "pc" && <PcStep sys={sys} s={s} save={save} next={() => setStep("speakers")} />}
      {step === "speakers" && <SpeakersStep s={s} next={() => setStep("models")} back={() => setStep("pc")} />}
      {step === "models" && <ModelsStep next={() => setStep("report")} back={() => setStep("speakers")} />}
      {step === "report" && <ReportStep sys={sys} s={s} save={save} next={() => setStep("done")} back={() => setStep("models")} />}
      {step === "done" && (
        <section className="card col" style={{ gap: 10 }}>
          <h2>You're ready</h2>
          <span>Start a recording from <b>New recording</b>. Everything here can be changed later in <b>Settings &amp; voices</b>, where you can also run this setup again.</span>
          <div className="row"><button className="btn primary" style={{ minHeight: 44 }} onClick={finish}>Open NoteTaker</button></div>
        </section>
      )}
    </div>
  );
}

function Nav({ back, next, nextLabel = "Continue", disabled }: { back?: () => void; next: () => void; nextLabel?: string; disabled?: boolean }) {
  return (
    <div className="row" style={{ gap: 8 }}>
      {back && <button className="btn" onClick={back}>Back</button>}
      <button className="btn primary" style={{ minHeight: 40 }} onClick={next} disabled={disabled}>{nextLabel}</button>
    </div>
  );
}

function PcStep({ sys, s, save, next }: { sys: SystemInfo | null; s: Settings; save: (p: Record<string, unknown>) => Promise<Settings>; next: () => void }) {
  const [accuracy, setAccuracy] = useState<string>(s.transcription?.accuracy ?? "balanced");
  const touched = useRef(false);
  useEffect(() => { if (sys && !touched.current) setAccuracy(sys.recommended_accuracy); }, [sys]);
  const levels: [string, string][] = [
    ["fast", "Fast: smallest model, quickest on any PC"],
    ["balanced", "Balanced: good for most PCs without a graphics card"],
    ["accurate", "Accurate: Whisper large-v3-turbo, best with an NVIDIA graphics card"],
    ["maximum", "Maximum: Whisper large-v3, slowest, graphics card strongly advised"],
  ];
  return (
    <section className="card col" style={{ gap: 12 }}>
      <h2>This PC</h2>
      {!sys ? <span className="muted">Checking this PC…</span> : (
        <div className="col" style={{ gap: 4 }}>
          <span>Memory: <b>{sys.ram_gb} GB</b></span>
          <span>Graphics card: <b>{sys.gpu ? `${sys.gpu.name}${sys.gpu.vram_gb ? ` (${sys.gpu.vram_gb} GB)` : ""}` : "none found"}</b>
            {sys.gpu && (sys.gpu_usable ? <span className="ok"> · will be used</span> : <span className="muted"> · not usable by the AI libraries, the processor will be used</span>)}</span>
        </div>
      )}
      <fieldset className="col" style={{ border: 0, padding: 0, margin: 0, gap: 6 }}>
        <legend style={{ fontWeight: 600, marginBottom: 6 }}>Transcription accuracy after the meeting</legend>
        {levels.map(([k, l]) => (
          <label key={k} className="row" style={{ gap: 8 }}>
            <input type="radio" name="acc" checked={accuracy === k} onChange={() => { touched.current = true; setAccuracy(k); }} />
            {l}{sys?.recommended_accuracy === k && <span className="badge ready">Recommended</span>}
          </label>
        ))}
      </fieldset>
      <Nav next={async () => { await save({ transcription: { accuracy } }); next(); }} />
    </section>
  );
}

function SpeakersStep({ s, next, back }: { s: Settings; next: () => void; back: () => void }) {
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; msg: string } | null>(null);
  const saved = s.secrets_set?.huggingface_token;
  const check = async () => {
    setBusy(true);
    setResult(null);
    try {
      const r = await setupApi.checkHfToken(token);
      const errs = Object.values(r.repos).filter((x) => !x.ok).map((x) => x.error).filter(Boolean);
      setResult(r.ok ? { ok: true, msg: "Token works. It is saved in Windows Credential Manager." } : { ok: false, msg: errs.join("\n") || "The token was not accepted." });
    } catch (e) {
      setResult({ ok: false, msg: String((e as Error).message ?? e) });
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="card col" style={{ gap: 12 }}>
      <h2>Speaker recognition (optional)</h2>
      <span style={{ lineHeight: 1.6 }}>
        To tell voices apart on this PC, NoteTaker uses the free pyannote models. Their makers ask each user to accept their terms once, with a free Hugging Face account:
      </span>
      <ol style={{ margin: 0, paddingLeft: 20, lineHeight: 1.8 }}>
        <li>Create a free account at <A href="https://huggingface.co/join">huggingface.co/join</A>.</li>
        <li>Accept the terms on <A href="https://huggingface.co/pyannote/speaker-diarization-community-1">speaker-diarization-community-1</A>.</li>
        <li>Create a <b>Read</b> token at <A href="https://huggingface.co/settings/tokens">huggingface.co/settings/tokens</A> and paste it here.</li>
      </ol>
      <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
        <input type="password" autoComplete="off" style={{ flex: "1 1 320px" }} value={token} onChange={(e) => setToken(e.target.value)}
          placeholder={saved ? "•••••••• saved (paste a new one to replace it)" : "hf_…"} aria-label="Hugging Face token" />
        <button className="btn" disabled={!token.trim() || busy} onClick={check}>{busy ? "Checking…" : "Check and save"}</button>
      </div>
      {result && <div className={`banner ${result.ok ? "" : "warn"}`} style={{ whiteSpace: "pre-wrap" }}>{result.msg}</div>}
      <span className="small muted">Without it, NoteTaker still transcribes everything, but all speech is labelled as one speaker. You can add the token later in Settings.</span>
      <Nav back={back} next={next} nextLabel={result?.ok || saved ? "Continue" : "Continue without it"} />
    </section>
  );
}

function ModelsStep({ next, back }: { next: () => void; back: () => void }) {
  const [started, setStarted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setupApi.startDownloads().then(() => setStarted(true)).catch((e) => setError(String(e.message ?? e)));
  }, []);
  const st = usePoll(setupApi.downloads, started && !error);
  const items: DownloadItem[] = st?.items ?? [];
  const failed = items.filter((i) => i.state === "error");
  const done = Boolean(st?.done);
  return (
    <section className="card col" style={{ gap: 12 }}>
      <h2>Speech models</h2>
      <span className="muted">Downloading the models now means the first meeting starts right away. You can continue while this runs.</span>
      {error && <div className="banner warn">{error}</div>}
      <ul className="col" style={{ listStyle: "none", padding: 0, margin: 0, gap: 10 }} aria-live="polite">
        {items.map((i) => {
          const pct = i.total ? Math.min(100, Math.round((i.bytes / i.total) * 100)) : i.state === "done" ? 100 : 0;
          return (
            <li key={i.id} className="col" style={{ gap: 4 }}>
              <div className="row between">
                <span>{i.label}</span>
                <span className="small muted">
                  {i.state === "done" && "✓ Ready"}
                  {i.state === "pending" && "Waiting"}
                  {i.state === "skipped" && (i.note ?? "Skipped")}
                  {i.state === "error" && "Failed"}
                  {i.state === "downloading" && (i.total ? `${gb(i.bytes)} of ${gb(i.total)} GB` : `${gb(i.bytes)} GB`)}
                </span>
              </div>
              {i.state !== "skipped" && (
                <div className="meter-bar" style={{ background: "#ECEDE9", height: 8 }}>
                  <div style={{ width: `${pct}%`, background: i.state === "error" ? "#B45309" : "#0F766E" }} />
                </div>
              )}
              {i.error && <span className="small" style={{ color: "var(--warn)" }}>{i.error}</span>}
            </li>
          );
        })}
        {!items.length && !error && <li className="muted">Preparing…</li>}
      </ul>
      {done && failed.length > 0 && (
        <div className="row"><button className="btn" onClick={() => { setStarted(false); setupApi.startDownloads().then(() => setStarted(true)); }}>Try the failed downloads again</button></div>
      )}
      <Nav back={back} next={next} nextLabel={done ? "Continue" : "Continue (keep downloading)"} />
    </section>
  );
}

function ReportStep({ sys, s, save, next, back }: { sys: SystemInfo | null; s: Settings; save: (p: Record<string, unknown>) => Promise<Settings>; next: () => void; back: () => void }) {
  const [choice, setChoice] = useState<"local" | "cloud">("local");
  const model = sys?.recommended_ollama_model ?? s.local.ollama_model ?? "qwen3:8b";
  const [ollama, setOllama] = useState<{ running: boolean; installed: boolean; models: string[] } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pulling, setPulling] = useState(false);
  const [key, setKey] = useState("");
  const pull = usePoll<PullState>(setupApi.pullStatus, pulling, 1000);
  const tauri = isTauri();

  const refresh = () => setupApi.ollama().then(setOllama).catch(() => setOllama({ running: false, installed: false, models: [] }));
  useEffect(() => { refresh(); }, []);
  useEffect(() => {
    if (pull && (pull.status === "success" || pull.error)) { setPulling(false); refresh(); if (pull.error) setError(pull.error); }
  }, [pull]);

  const hasModel = Boolean(ollama?.models.some((m) => m === model || m === `${model}:latest`));
  const run = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label);
    setError(null);
    try { await fn(); } catch (e) { setError(String((e as Error).message ?? e)); } finally { setBusy(null); }
  };
  const waitForOllama = async () => {
    for (let i = 0; i < 40; i++) {
      const st = await setupApi.ollama().catch(() => null);
      if (st?.running) { setOllama(st); return; }
      await new Promise((r) => setTimeout(r, 1500));
    }
    throw new Error("Ollama did not start. Open Ollama from the Start menu, then press Check again.");
  };
  const pct = pull?.total ? Math.round((pull.completed / pull.total) * 100) : 0;

  return (
    <section className="card col" style={{ gap: 12 }}>
      <h2>Report AI</h2>
      <span className="muted">Writes the summary, decisions, action items and topics after each meeting.</span>
      <div className="col" style={{ gap: 6 }} role="radiogroup" aria-label="Where reports are written">
        <label className="row" style={{ gap: 8 }}>
          <input type="radio" checked={choice === "local"} onChange={() => setChoice("local")} />
          <span><b>On this PC</b> with Ollama and {model}: free and private; reports take a few minutes. Download: about {model.includes("14b") ? "9" : model.includes("4b") ? "2.5" : "5"} GB.</span>
        </label>
        <label className="row" style={{ gap: 8 }}>
          <input type="radio" checked={choice === "cloud"} onChange={() => setChoice("cloud")} />
          <span><b>In the cloud</b> with your own API key (Claude by default): reports in seconds; the transcript is sent to that provider.</span>
        </label>
      </div>

      {choice === "local" && (
        <div className="col" style={{ gap: 10 }}>
          {!ollama ? <span className="muted">Checking Ollama…</span> : !ollama.running && !ollama.installed ? (
            <div className="col" style={{ gap: 8 }}>
              <span>Ollama is not installed.</span>
              {tauri ? (
                <div className="row"><button className="btn primary" disabled={!!busy}
                  onClick={() => run("install", async () => { await invoke("install_ollama"); await waitForOllama(); })}>
                  {busy === "install" ? "Installing Ollama… (Windows may ask for permission)" : "Install Ollama"}</button></div>
              ) : (
                <span>Install it from <A href="https://ollama.com/download/windows">ollama.com/download</A>, then press Check again.</span>
              )}
            </div>
          ) : !ollama.running ? (
            <div className="row" style={{ gap: 8 }}>
              <span>Ollama is installed but not running.</span>
              {tauri && <button className="btn" disabled={!!busy} onClick={() => run("start", async () => { await invoke("start_ollama"); await waitForOllama(); })}>
                {busy === "start" ? "Starting…" : "Start Ollama"}</button>}
            </div>
          ) : hasModel ? (
            <span className="ok">✓ Ollama is running and {model} is ready.</span>
          ) : (
            <div className="col" style={{ gap: 8 }}>
              <span>Ollama is running. Next, download {model}.</span>
              {pulling || (pull && pull.status !== "success" && !pull.error && pull.model) ? (
                <div className="col" style={{ gap: 4 }} aria-live="polite">
                  <div className="meter-bar" style={{ background: "#ECEDE9", height: 8 }}><div style={{ width: `${pct}%`, background: "#0F766E" }} /></div>
                  <span className="small muted">{pull?.status ?? "starting"}{pull?.total ? ` · ${gb(pull.completed)} of ${gb(pull.total)} GB` : ""}</span>
                </div>
              ) : (
                <div className="row"><button className="btn primary" onClick={() => run("pull", async () => { await setupApi.pull(model); setPulling(true); })}>Download {model}</button></div>
              )}
            </div>
          )}
          <div className="row"><button className="btn small" onClick={refresh}>Check again</button></div>
        </div>
      )}

      {choice === "cloud" && (
        <div className="col" style={{ gap: 8 }}>
          <span>Paste your Anthropic API key (from <A href="https://console.anthropic.com/settings/keys">console.anthropic.com</A>). Other providers (OpenAI, Groq, OpenRouter, LM Studio) are in Settings.</span>
          <div className="row" style={{ gap: 8 }}>
            <input type="password" autoComplete="off" style={{ flex: "1 1 320px" }} value={key} onChange={(e) => setKey(e.target.value)}
              placeholder={s.secrets_set?.anthropic_api_key ? "•••••••• saved" : "sk-ant-…"} aria-label="Anthropic API key" />
          </div>
        </div>
      )}

      {error && <div className="banner warn" style={{ whiteSpace: "pre-wrap" }}>{error}</div>}
      <Nav back={back}
        nextLabel={choice === "local" ? (hasModel ? "Continue" : "Continue (finish later)") : "Save and continue"}
        disabled={choice === "cloud" && !key.trim() && !s.secrets_set?.anthropic_api_key}
        next={() => run("save", async () => {
          if (choice === "local") await save({ engines: { report: "local" }, local: { ollama_model: model } });
          else await save({ engines: { report: "cloud" }, cloud: { report_provider: "anthropic" },
            ...(key.trim() ? { secrets: { anthropic_api_key: key.trim() } } : {}) });
          next();
        })} />
    </section>
  );
}
