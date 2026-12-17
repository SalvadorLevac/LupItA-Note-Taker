import { useEffect, useState } from "react";
import { api, connect, subscribe, type RecordingStatus, type Settings } from "./api";
import { emit, useLive } from "./live";
import Library from "./screens/Library";
import Recording from "./screens/Recording";
import Report from "./screens/Report";
import SettingsScreen from "./screens/Settings";
import RuntimeSetup from "./screens/RuntimeSetup";
import Setup from "./screens/Setup";
import { MicIcon } from "./components/Icons";

export type Route =
  | { name: "library" }
  | { name: "record" }
  | { name: "report"; id: string; anchor?: "voices" }
  | { name: "settings" };

export default function App() {
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [route, setRoute] = useState<Route>({ name: "library" });
  const [status, setStatus] = useState<RecordingStatus>({ recording: false });
  const [settings, setSettings] = useState<Settings | null>(null);
  const [needsRuntime, setNeedsRuntime] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let unsub = () => {};
    connect()
      .then(async (state) => {
        if (state === "needs_runtime") {
          setNeedsRuntime(true);
          return;
        }
        setNeedsRuntime(false);
        setSettings(await api.settings());
        const st = await api.status();
        setStatus(st);
        if (st.recording) setRoute({ name: "record" });
        unsub = subscribe(emit);
        setReady(true);
      })
      .catch((e) => setError(String(e.message ?? e)));
    return () => unsub();
  }, [attempt]);

  useLive((e) => {
    if (e.type === "status") setStatus(e);
    if (e.type === "ai_paused") setStatus((s) => ({ ...s, ai_paused: e.paused }));
  });

  if (needsRuntime) return <RuntimeSetup onDone={() => { setNeedsRuntime(false); setAttempt((a) => a + 1); }} />;
  if (error) return <div className="main"><div className="banner warn">{error}</div></div>;
  if (!ready || !settings) return <div className="main muted">Starting NoteTaker…</div>;

  if (!settings.setup?.completed) return <Setup settings={settings} onDone={setSettings} />;

  const go = (r: Route) => setRoute(r);
  const engines = settings.engines;
  const label = (v: string, localName: string) =>
    v === "local" ? <span className="ok">Local ({localName})</span> : <span className="cloud">Cloud</span>;

  return (
    <div className="app">
      <nav className="nav" aria-label="Main">
        <div className="brand">
          <div className="brand-mark"><MicIcon /></div>NoteTaker
        </div>
        {status.recording ? (
          <button className="nav-btn recording" onClick={() => go({ name: "record" })}>● Recording…</button>
        ) : (
          <button className="nav-btn rec" onClick={() => go({ name: "record" })}>● New recording</button>
        )}
        <button className={`nav-btn ${route.name === "library" || route.name === "report" ? "active" : ""}`}
          onClick={() => go({ name: "library" })}>Meetings</button>
        <button className={`nav-btn ${route.name === "settings" ? "active" : ""}`}
          onClick={() => go({ name: "settings" })}>Settings &amp; voices</button>
        <div className="nav-foot">
          <b>AI engines</b>
          <div>Transcription · {label(engines.stt, "Whisper")}</div>
          <div>Speakers · {label(engines.diarization, "pyannote")}</div>
          <div>Report · {label(engines.report, "Ollama")}</div>
          <button className="btn small" style={{ marginTop: 10, width: "100%", minHeight: 36,
            background: status.ai_paused ? "#FCD34D" : "#262A2F", color: status.ai_paused ? "#1A1D21" : "#E8E8E4",
            borderColor: status.ai_paused ? "#FCD34D" : "#3A3F45" }}
            aria-pressed={!!status.ai_paused}
            title={status.ai_paused ? "Continue transcription and reports" : "Pause transcription and reports to free up your computer; recording continues"}
            onClick={() => api.pauseAI(!status.ai_paused).then((r) => setStatus((s) => ({ ...s, ai_paused: r.ai_paused })))}>
            {status.ai_paused ? "▶ Resume AI" : "❚❚ Pause AI"}
          </button>
        </div>
      </nav>
      <main className="main">
        {route.name === "library" && <Library go={go} />}
        {route.name === "record" && <Recording go={go} status={status} settings={settings} />}
        {route.name === "report" && <Report id={route.id} go={go} />}
        {route.name === "settings" && <SettingsScreen settings={settings} onSaved={setSettings} />}
      </main>
    </div>
  );
}
