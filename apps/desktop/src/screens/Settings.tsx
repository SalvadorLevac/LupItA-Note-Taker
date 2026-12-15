import { useEffect, useState } from "react";
import { api, type Device, type Settings } from "../api";

type Voice = { id: string; display_name: string; samples: number; meetings: number };

export default function SettingsScreen({ settings, onSaved }: { settings: Settings; onSaved: (s: Settings) => void }) {
  const [devices, setDevices] = useState<Device[]>([]);
  const [loopback, setLoopback] = useState(false);
  const [testing, setTesting] = useState<string | null>(null);
  const [level, setLevel] = useState(0);
  const [voices, setVoices] = useState<Voice[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [keys, setKeys] = useState({ deepgram_api_key: "", anthropic_api_key: "", huggingface_token: "" });

  const refresh = async (announce = false) => {
    try {
      const d = await api.devices();
      setDevices(d.devices);
      setLoopback(d.system_audio_supported);
      if (announce) setMsg(`Found ${d.devices.length} input device${d.devices.length === 1 ? "" : "s"}.`);
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  useEffect(() => {
    refresh();
    api.voices().then(setVoices);
    return () => { api.stopTest().catch(() => {}); };
  }, []);

  useEffect(() => {
    if (testing === null) return;
    const t = setInterval(() => api.status().then((s) => setLevel(s.test_level ?? 0)), 150);
    return () => clearInterval(t);
  }, [testing]);

  const save = async (patch: Record<string, unknown>) => {
    try {
      onSaved(await api.saveSettings(patch));
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const toggleTest = async (id: string) => {
    if (testing === id) {
      await api.stopTest();
      setTesting(null);
      setLevel(0);
    } else {
      try {
        await api.testMic(id);
        setTesting(id);
      } catch (e) {
        setMsg((e as Error).message);
      }
    }
  };

  const a = settings.audio;
  const e = settings.engines;
  const usedFor = (id: string) =>
    [a.online_mic === id && "Online meetings", a.in_person_mic === id && "In-person meetings"].filter(Boolean).join(", ");

  const micSelect = (key: "online_mic" | "in_person_mic", label: string) => (
    <label className="col" style={{ flex: "1 1 260px", fontWeight: 600, fontSize: 13 }}>{label}
      <select value={a[key] ?? ""} onChange={(ev) => save({ audio: { [key]: ev.target.value || null } })} style={{ fontWeight: 400 }}>
        <option value="">System default</option>
        {devices.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
      </select>
    </label>
  );

  const toggle = (key: keyof Settings["audio"], label: string, help: string, disabled = false) => (
    <label className="row" style={{ alignItems: "flex-start", gap: 10 }}>
      <input type="checkbox" checked={Boolean(a[key])} disabled={disabled} onChange={(ev) => save({ audio: { [key]: ev.target.checked } })} />
      <span className="col" style={{ gap: 2 }}><b>{label}</b><span className="small muted">{help}</span></span>
    </label>
  );

  const engine = (key: keyof Settings["engines"], label: string, local: string, cloud: string, note: string) => (
    <div className="row" style={{ padding: "10px 0", borderTop: "1px solid #f0f0ec" }}>
      <b style={{ flex: "1 1 220px" }}>{label}</b>
      <select aria-label={label} value={e[key]} onChange={(ev) => save({ engines: { [key]: ev.target.value } })}>
        <option value="local">{local}</option>
        <option value="cloud">{cloud}</option>
      </select>
      <span className="small muted" style={{ flex: "1 1 100%" }}>{note}</span>
    </div>
  );

  return (
    <div className="col" style={{ gap: 20, maxWidth: 1040 }}>
      <h1>Settings</h1>
      {msg && <div className="banner" role="status" onClick={() => setMsg(null)}>{msg}</div>}

      <section className="card col" style={{ gap: 16 }} aria-labelledby="audio-h">
        <div className="row between">
          <div className="col" style={{ gap: 2 }}>
            <h2 id="audio-h" style={{ fontSize: 17 }}>Audio input</h2>
            <span className="small muted">Microphones Windows has detected. Plug in a webcam or USB mic, then refresh.</span>
          </div>
          <button className="btn" onClick={() => refresh(true)}>Refresh devices</button>
        </div>
        <div className="col" style={{ gap: 8 }}>
          {devices.length === 0 && <span className="muted">No microphones found.</span>}
          {devices.map((d) => (
            <div key={d.id} className="item">
              <span className="badge" style={{ minWidth: 76, textAlign: "center" }}>{d.kind}</span>
              <span className="grow" style={{ fontWeight: 500 }}>{d.name}{d.is_default ? " · Windows default" : ""}</span>
              <span className="small" style={{ color: "#0B5A54" }}>{usedFor(d.id) && `Used for: ${usedFor(d.id)}`}</span>
              <button className="btn small" onClick={() => toggleTest(d.id)}>{testing === d.id ? "Stop test" : "Test mic"}</button>
              {testing === d.id && (
                <div style={{ flex: "1 1 100%", height: 10, borderRadius: 5, background: "#f0f0ec", overflow: "hidden" }} role="meter"
                  aria-label="Input level" aria-valuenow={Math.round(level * 100)} aria-valuemin={0} aria-valuemax={100}>
                  <div style={{ width: `${Math.round(level * 100)}%`, height: "100%", background: "#0F766E", transition: "width .12s" }} />
                </div>
              )}
            </div>
          ))}
        </div>
        <div className="row" style={{ gap: 16 }}>
          {micSelect("online_mic", "Microphone for online meetings")}
          {micSelect("in_person_mic", "Microphone for in-person meetings")}
        </div>
        <div className="col" style={{ gap: 10 }}>
          {toggle("capture_system_audio", "Capture system audio in online meetings",
            loopback ? "Records the other participants from Teams, Zoom, Meet or any app." : "Available on Windows only.", !loopback)}
          {toggle("noise_suppression", "Noise suppression", "Removes low rumble and hum from the microphone before transcription.")}
          {toggle("auto_switch_new_mic", "Switch automatically when a new mic is plugged in", "For example, use the webcam mic as soon as it is connected.")}
        </div>
      </section>

      <section className="card col" style={{ gap: 12 }} aria-labelledby="meet-h">
        <h2 id="meet-h" style={{ fontSize: 17 }}>Default meeting type</h2>
        <div className="row" role="radiogroup" aria-label="Default meeting type">
          {([["online", "Online meeting", "Your mic plus system audio from the meeting app."],
            ["in_person", "In-person meeting", "One room mic picks up everyone at the table."]] as const).map(([v, l, h]) => (
            <button key={v} role="radio" aria-checked={a.default_meeting_type === v} onClick={() => save({ audio: { default_meeting_type: v } })}
              className="col" style={{ flex: "1 1 260px", textAlign: "left", padding: "14px 16px", borderRadius: 10, gap: 4,
                border: `2px solid ${a.default_meeting_type === v ? "#0F766E" : "#E3E4E0"}`, background: a.default_meeting_type === v ? "#F3FAF8" : "#fff" }}>
              <b style={{ fontSize: 15 }}>{l}</b><span className="small muted">{h}</span>
            </button>
          ))}
        </div>
      </section>

      <section className="card col" style={{ gap: 6 }} aria-labelledby="ai-h">
        <h2 id="ai-h" style={{ fontSize: 17 }}>AI engines</h2>
        {engine("stt", "Transcription", `Local · Whisper (${settings.local.refine_model})`, "Cloud · Deepgram",
          "Local keeps audio on this PC. The live preview always runs locally.")}
        {engine("diarization", "Speaker recognition", "Local · pyannote", "Cloud · Deepgram",
          "Voice profiles are always stored on this PC.")}
        {engine("report", "Report (summary, actions, decisions, topics)", `Local · Ollama (${settings.local.ollama_model})`,
          `Cloud · Claude (${settings.cloud.anthropic_model})`, "With cloud, only the transcript text is sent.")}
        <div className="col" style={{ gap: 10, paddingTop: 10, borderTop: "1px solid #f0f0ec" }}>
          <b>API keys and tokens</b>
          <span className="small muted">Stored in Windows Credential Manager, never in plain files.</span>
          {([["deepgram_api_key", "Deepgram API key (cloud transcription / speakers)"],
            ["anthropic_api_key", "Anthropic API key (cloud report)"],
            ["huggingface_token", "Hugging Face token (download local speaker models)"]] as const).map(([k, l]) => (
            <div key={k} className="row">
              <label className="col small" style={{ flex: "1 1 360px" }}>{l} {settings.secrets_set[k] && <span className="badge ready">Saved</span>}
                <input type="password" value={keys[k]} autoComplete="off" placeholder={settings.secrets_set[k] ? "•••••••• (leave empty to keep)" : "Paste key"}
                  onChange={(ev) => setKeys({ ...keys, [k]: ev.target.value })} />
              </label>
              <button className="btn" disabled={!keys[k]} onClick={async () => { await save({ secrets: { [k]: keys[k] } }); setKeys({ ...keys, [k]: "" }); setMsg("Key saved."); }}>Save</button>
              {settings.secrets_set[k] && <button className="btn" onClick={() => save({ secrets: { [k]: null } })}>Remove</button>}
            </div>
          ))}
        </div>
      </section>

      <section className="card col" style={{ gap: 10 }} aria-labelledby="voices-h">
        <h2 id="voices-h" style={{ fontSize: 17 }}>Voice profiles</h2>
        <span className="small muted">People whose voices NoteTaker recognizes. Only voice fingerprints are stored, never audio.</span>
        {voices.length === 0 && <span className="muted">No saved voices yet. Name a speaker in a meeting report to add one.</span>}
        {voices.map((v) => (
          <div key={v.id} className="item">
            <b className="grow">{v.display_name}</b>
            <span className="small muted">{v.samples ? `${v.samples} voice sample${v.samples === 1 ? "" : "s"}` : "No voice saved"} · {v.meetings} meeting{v.meetings === 1 ? "" : "s"}</span>
            {v.samples > 0 && <button className="btn small" onClick={async () => { await api.deleteVoice(v.id); setVoices(await api.voices()); }}>Forget voice</button>}
          </div>
        ))}
      </section>
    </div>
  );
}
