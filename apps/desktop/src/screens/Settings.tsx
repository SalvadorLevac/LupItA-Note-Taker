import { useEffect, useState } from "react";
import { api, type Device, type Settings } from "../api";
import TemplatePicker from "../components/TemplatePicker";

const PROVIDERS = [
  ["anthropic", "Claude (Anthropic)", "e.g. claude-haiku-5-5"],
  ["openai", "OpenAI", "e.g. a GPT model name"],
  ["groq", "Groq", "e.g. a Llama model on Groq"],
  ["openrouter", "OpenRouter", "e.g. provider/model-name"],
  ["custom", "Custom OpenAI-compatible (LM Studio, vLLM…)", "model name served by your endpoint"],
] as const;

type Voice = { id: string; display_name: string; samples: number; meetings: number };

export default function SettingsScreen({ settings, onSaved }: { settings: Settings; onSaved: (s: Settings) => void }) {
  const [devices, setDevices] = useState<Device[]>([]);
  const [loopback, setLoopback] = useState(false);
  const [testing, setTesting] = useState<string | null>(null);
  const [level, setLevel] = useState(0);
  const [voices, setVoices] = useState<Voice[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [keys, setKeys] = useState<Record<string, string>>({});
  const [templatesFolder, setTemplatesFolder] = useState("");
  const [ollamaModels, setOllamaModels] = useState<{ name: string; size_gb: number }[]>([]);
  const [ollamaError, setOllamaError] = useState<string | null>(null);
  const loadOllama = () =>
    api.ollamaModels()
      .then((r) => { setOllamaModels(r.models); setOllamaError(null); })
      .catch((err) => { setOllamaModels([]); setOllamaError((err as Error).message); });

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
    api.templates().then((r) => setTemplatesFolder(r.custom_folder)).catch(() => {});
    loadOllama();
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
  const provider = settings.cloud.report_provider || "anthropic";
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
      <div className="row between">
        <h1>Settings</h1>
        <button className="btn" title="Download models, add the speaker token or set up the report AI again"
          onClick={() => save({ setup: { completed: false } })}>Run setup again</button>
      </div>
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
        <div className="row" style={{ padding: "10px 0", borderTop: "1px solid #f0f0ec" }}>
          <b style={{ flex: "1 1 220px" }}>Meeting language</b>
          <select aria-label="Meeting language" value={settings.transcription?.language ?? "en"}
            onChange={(ev) => save({ transcription: { language: ev.target.value } })}>
            <option value="en">English (default)</option>
            <option value="es">Spanish</option>
            <option value="fr">French</option>
            <option value="auto">Detect automatically</option>
          </select>
          <span className="small muted" style={{ flex: "1 1 100%" }}>
            The language people speak in your meetings. The report is written in the same language.
            {(settings.transcription?.language ?? "en") !== "en" && " Non-English uses the multilingual speech model, which downloads once (about 0.5 GB)."}
          </span>
        </div>
        <div className="row" style={{ padding: "10px 0", borderTop: "1px solid #f0f0ec" }}>
          <b style={{ flex: "1 1 220px" }}>Transcript accuracy</b>
          <select aria-label="Transcript accuracy" value={settings.transcription?.accuracy ?? "balanced"}
            onChange={(ev) => save({ transcription: { accuracy: ev.target.value } })}>
            <option value="fast">Fast (base model)</option>
            <option value="balanced">Balanced (small model)</option>
            <option value="accurate">Accurate (large-v3-turbo, needs an NVIDIA GPU)</option>
            <option value="maximum">Maximum (large-v3, slowest, needs an NVIDIA GPU)</option>
          </select>
          <span className="small muted" style={{ flex: "1 1 100%" }}>
            Used for the final transcript after Stop. Accurate and Maximum download 1.6–3 GB once and are slow without a GPU.
          </span>
        </div>
        <div className="col" style={{ gap: 6, padding: "10px 0", borderTop: "1px solid #f0f0ec" }}>
          <label htmlFor="vocab"><b>Custom vocabulary</b></label>
          <span className="small muted">
            Names, companies and terms your meetings use, separated by commas or new lines (for example: SKU, ISO 9001, EOS,
            Loyalist College). They help both the transcript and the report spell them right.
          </span>
          <textarea id="vocab" rows={3} defaultValue={(settings.transcription?.vocabulary ?? []).join(", ")}
            key={(settings.transcription?.vocabulary ?? []).join("|")}
            style={{ font: "inherit", padding: 8, borderRadius: 8, border: "1px solid var(--field)", resize: "vertical" }}
            onBlur={(ev) => {
              const terms = ev.target.value.split(/[,\n]/).map((t) => t.trim()).filter(Boolean);
              save({ transcription: { vocabulary: [...new Set(terms)] } });
            }} />
        </div>
        {engine("diarization", "Speaker recognition", "Local · pyannote", "Cloud · Deepgram",
          "Voice profiles are always stored on this PC.")}
        {engine("report", "Report (summary, actions, decisions, topics)", `Local · Ollama (${settings.local.ollama_model})`,
          `Cloud · ${PROVIDERS.find((p) => p[0] === provider)?.[1] ?? "provider"}`, "With cloud, only the transcript text is sent.")}
        {e.report === "local" && (
          <div className="row" style={{ padding: "0 0 10px" }}>
            <label className="col small" style={{ flex: "1 1 320px" }}>Local report model (Ollama)
              <select value={settings.local.ollama_model} onChange={(ev) => save({ local: { ollama_model: ev.target.value } })}>
                {!ollamaModels.some((m) => m.name === settings.local.ollama_model) && (
                  <option value={settings.local.ollama_model}>{settings.local.ollama_model} (not installed)</option>
                )}
                {ollamaModels.map((m) => <option key={m.name} value={m.name}>{m.name} · {m.size_gb} GB</option>)}
              </select>
            </label>
            <button className="btn small" style={{ alignSelf: "flex-end" }} onClick={loadOllama}>Refresh</button>
            <span className="small muted" style={{ flex: "1 1 100%" }}>
              {ollamaError ?? "Recommended: qwen3:8b for 16 GB of RAM, qwen3:14b for 32 GB or more. Install one with “ollama pull qwen3:8b”."}
            </span>
          </div>
        )}
        {e.report === "cloud" && (
          <div className="row" style={{ padding: "0 0 10px" }}>
            <label className="col small" style={{ flex: "1 1 260px" }}>Cloud report provider
              <select value={provider} onChange={(ev) => save({ cloud: { report_provider: ev.target.value } })}>
                {PROVIDERS.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
              </select>
            </label>
            <label className="col small" style={{ flex: "1 1 220px" }}>Model
              <input type="text" defaultValue={settings.cloud[`${provider}_model`] ?? ""} key={provider}
                placeholder={PROVIDERS.find((p) => p[0] === provider)?.[2]}
                onBlur={(ev) => save({ cloud: { [`${provider}_model`]: ev.target.value.trim() } })} />
            </label>
            {provider === "custom" && (
              <label className="col small" style={{ flex: "1 1 260px" }}>Endpoint URL
                <input type="text" defaultValue={settings.cloud.custom_url ?? ""} placeholder="http://localhost:1234/v1"
                  onBlur={(ev) => save({ cloud: { custom_url: ev.target.value.trim() } })} />
              </label>
            )}
          </div>
        )}
        <div className="col" style={{ gap: 10, paddingTop: 10, borderTop: "1px solid #f0f0ec" }}>
          <b>API keys and tokens</b>
          <span className="small muted">Stored in Windows Credential Manager, never in plain files.</span>
          {([["deepgram_api_key", "Deepgram API key (cloud transcription / speakers)"],
            [`${provider}_api_key`, `${PROVIDERS.find((p) => p[0] === provider)?.[1]} API key (cloud report)${provider === "custom" ? " — optional" : ""}`],
            ["huggingface_token", "Hugging Face token (download local speaker models)"]] as const).map(([k, l]) => (
            <div key={k} className="row">
              <label className="col small" style={{ flex: "1 1 360px" }}>{l} {settings.secrets_set[k] && <span className="badge ready">Saved</span>}
                <input type="password" value={keys[k] ?? ""} autoComplete="off" placeholder={settings.secrets_set[k] ? "•••••••• (leave empty to keep)" : "Paste key"}
                  onChange={(ev) => setKeys({ ...keys, [k]: ev.target.value })} />
              </label>
              <button className="btn" disabled={!keys[k]} onClick={async () => { await save({ secrets: { [k]: keys[k] } }); setKeys({ ...keys, [k]: "" }); setMsg("Key saved."); }}>Save</button>
              {settings.secrets_set[k] && <button className="btn" onClick={() => save({ secrets: { [k]: null } })}>Remove</button>}
            </div>
          ))}
        </div>
      </section>

      <section className="card col" style={{ gap: 10 }} aria-labelledby="tpl-h">
        <h2 id="tpl-h" style={{ fontSize: 17 }}>Summary templates</h2>
        <span className="small muted">
          A template adds sections to the report for a type of meeting (for example Yesterday, Today and Blockers for a
          standup). Add your own as JSON files in <code>{templatesFolder || "the templates folder"}</code>.
        </span>
        <TemplatePicker value={settings.report?.default_template ?? "standard_meeting"} label="Default template for new meetings"
          onChange={(id) => save({ report: { default_template: id } })} />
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
