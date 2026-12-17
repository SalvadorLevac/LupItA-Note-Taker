import { useEffect, useRef, useState } from "react";
import { invoke } from "../api";
import { MicIcon } from "../components/Icons";

interface RuntimeStatus {
  ready: boolean;
  needs_update: boolean;
  variant: string | null;
  gpu: string | null;
  cuda_version: string | null;
  recommended_variant: "cuda" | "cpu";
  app_version: string;
}

interface Progress { step: number; steps: number; label: string; line: string | null }

/** First launch (or after an update): installs Python and the AI libraries into AppData. */
export default function RuntimeSetup({ onDone }: { onDone: () => void }) {
  const [status, setStatus] = useState<RuntimeStatus | null>(null);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [lines, setLines] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const started = useRef(false);

  const install = async () => {
    setRunning(true);
    setError(null);
    setLines([]);
    try {
      await invoke("install_runtime", { variant: null });
      onDone();
    } catch (e) {
      setError(String(e));
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    import("@tauri-apps/api/event").then(({ listen }) =>
      listen<Progress>("runtime-progress", (e) => {
        setProgress(e.payload);
        const line = e.payload.line;
        if (line) setLines((ls) => [...ls.slice(-7), line]);
      }).then((u) => { unlisten = u; }));
    invoke<RuntimeStatus>("runtime_status").then((s) => {
      setStatus(s);
      // an update of an existing installation runs by itself: it is quick and needs no decision
      if (s.ready && s.needs_update && !started.current) {
        started.current = true;
        install();
      }
    }).catch((e) => setError(String(e)));
    return () => unlisten?.();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const updating = Boolean(status?.ready && status.needs_update);
  const cuda = status?.recommended_variant === "cuda";
  const pct = progress ? Math.round(((progress.step - 1) / progress.steps) * 100 + (running ? 100 / progress.steps / 2 : 0)) : 0;

  return (
    <div className="main" style={{ maxWidth: 760, margin: "0 auto", paddingTop: 64 }}>
      <div className="row" style={{ gap: 12 }}>
        <div className="brand-mark" style={{ width: 40, height: 40 }}><MicIcon /></div>
        <h1>{updating ? "Updating NoteTaker's AI engine" : "Welcome to NoteTaker"}</h1>
      </div>
      <p className="muted" style={{ margin: 0, fontSize: 15, lineHeight: 1.6 }}>
        {updating
          ? "A new version needs a quick update of the AI engine. This usually takes under a minute."
          : "First, NoteTaker installs its AI engine on this PC. Everything stays on your computer; this happens once."}
      </p>

      {status && !updating && (
        <section className="card col" style={{ gap: 8 }}>
          <h2>This PC</h2>
          {cuda ? (
            <span>Graphics card: <b>{status.gpu}</b> (CUDA {status.cuda_version}). NoteTaker will use it for fast transcription and speaker recognition.
              Download: about <b>4 GB</b>.</span>
          ) : status.gpu ? (
            <span>Graphics card: <b>{status.gpu}</b>, but its driver is too old for the AI libraries (CUDA {status.cuda_version ?? "unknown"}; 12.6 or newer needed).
              NoteTaker will use the processor. To use the card, update the NVIDIA driver and run setup again. Download: about <b>1 GB</b>.</span>
          ) : (
            <span>No NVIDIA graphics card found, so NoteTaker will use the processor. Download: about <b>1 GB</b>.</span>
          )}
          <span className="small muted">Installed in your user folder (AppData). Uninstalling NoteTaker removes the app; you can delete this folder to free the space.</span>
        </section>
      )}

      {(running || progress) && (
        <section className="card col" style={{ gap: 10 }} aria-live="polite">
          <div className="row between">
            <b>{progress?.label ?? "Starting…"}</b>
            {progress && <span className="small muted">Step {progress.step} of {progress.steps}</span>}
          </div>
          <div className="meter-bar" style={{ background: "#ECEDE9" }}>
            <div style={{ width: `${pct}%`, background: "#0F766E" }} />
          </div>
          <pre style={{ margin: 0, fontSize: 12, color: "#5B6067", whiteSpace: "pre-wrap", minHeight: 60 }}>{lines.join("\n")}</pre>
          {progress?.step === 3 && running && <span className="small muted">The AI libraries are large; this step can take several minutes.</span>}
        </section>
      )}

      {error && (
        <div className="banner warn">
          <b>The installation did not finish.</b>
          {"\n"}{error}
          {"\n\n"}Check the internet connection and free disk space (about 6 GB), then try again.
        </div>
      )}

      {!updating && (
        <div className="row">
          <button className="btn primary" style={{ minHeight: 44 }} disabled={running || !status} onClick={install}>
            {error ? "Try again" : running ? "Installing…" : "Install the AI engine"}
          </button>
        </div>
      )}
      {updating && error && <button className="btn primary" onClick={install} disabled={running}>Try again</button>}
    </div>
  );
}
