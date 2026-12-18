import { useEffect, useRef, useState } from "react";
import { api, fmt, type Meeting } from "../api";

interface Preview {
  format: string;
  speakers: string[];
  turns: number;
  estimated_times: boolean;
  start_ms: number;
  end_ms: number;
}

const FORMAT_NAMES: Record<string, string> = {
  "speaker blocks": "Teams / Otter style",
  captions: "captions (VTT / SRT)",
  "timed lines": "one line per turn with times",
  "name: text": "\"Name: text\" lines",
  "plain text": "plain text without speaker names",
};

/** Paste a meeting's text (Teams, Otter, Zoom, captions…) and get the same report as for a recording. */
export default function PasteTranscript({ template, onCreated, onClose }: {
  template: string; onCreated: (m: Meeting) => void; onClose: () => void;
}) {
  const [text, setText] = useState("");
  const [title, setTitle] = useState("");
  const [preview, setPreview] = useState<Preview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const box = useRef<HTMLTextAreaElement>(null);

  useEffect(() => { box.current?.focus(); }, []);

  useEffect(() => {
    if (!text.trim()) { setPreview(null); setProblem(null); return; }
    const t = setTimeout(() => {
      api.previewText(text).then((p) => { setPreview(p); setProblem(null); })
        .catch((e) => { setPreview(null); setProblem((e as Error).message); });
    }, 300);
    return () => clearTimeout(t);
  }, [text]);

  const openFile = async (f: File) => {
    setText(await f.text());
    if (!title) setTitle(f.name.replace(/\.[^.]+$/, ""));
  };

  const create = async () => {
    setBusy(true);
    setProblem(null);
    try {
      onCreated(await api.importText(text, title, template));
    } catch (e) {
      setProblem((e as Error).message);
      setBusy(false);
    }
  };

  return (
    <section className="card col" style={{ gap: 12 }} aria-labelledby="paste-h">
      <div className="row between">
        <h2 id="paste-h" style={{ fontSize: 17 }}>Paste a transcript</h2>
        <button className="btn small" onClick={onClose} aria-label="Close">Close</button>
      </div>
      <span className="small muted">
        Paste the text of a meeting from Teams, Otter, Zoom, Fellow or captions. Names and times are read from the text,
        and you get the same summary, action items, decisions and topics as for a recording. No audio is needed.
      </span>
      <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
        <label className="col small muted" style={{ flex: "1 1 320px" }}>
          Meeting title (optional)
          <input type="text" value={title} onChange={(e) => setTitle(e.target.value)} placeholder="e.g. Year-end call with Richard and Karen" />
        </label>
        <button className="btn" style={{ alignSelf: "flex-end" }} onClick={() => file.current?.click()}
          title="Open a .txt, .vtt, .srt or .md file instead of pasting">Open a text file…</button>
        <input ref={file} type="file" hidden accept=".txt,.vtt,.srt,.md,text/plain,text/vtt"
          onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) openFile(f); }} />
      </div>
      <textarea ref={box} value={text} onChange={(e) => setText(e.target.value)} rows={14} spellCheck={false}
        aria-label="Meeting transcript text"
        placeholder={"Richard Munro  1:33:39\nYeah, you may be a little bit more tan than the rest of us…\n\nMark Levac  1:33:40\nYeah, thank you."}
        style={{ width: "100%", boxSizing: "border-box", font: "13px/1.5 ui-monospace, Consolas, monospace", padding: 10,
          border: "1px solid var(--field)", borderRadius: 8, resize: "vertical" }} />

      <div aria-live="polite">
        {preview && (
          <div className="banner" style={{ whiteSpace: "normal" }}>
            Found <b>{preview.speakers.length} speaker{preview.speakers.length === 1 ? "" : "s"}</b> ({preview.speakers.join(", ")})
            {" "}and <b>{preview.turns} turns</b>, as {FORMAT_NAMES[preview.format] ?? preview.format}.{" "}
            {preview.estimated_times
              ? "The text has no times, so they will be estimated from its length."
              : <>Times {fmt(preview.start_ms)} – {fmt(preview.end_ms)}.</>}
            {preview.format === "plain text" && " Add names as \"Name: text\" to get speakers and suggested owners."}
          </div>
        )}
        {problem && <div className="banner warn">{problem}</div>}
      </div>

      <div className="row" style={{ gap: 8 }}>
        <button className="btn primary" style={{ minHeight: 40 }} disabled={!preview || busy} onClick={create}>
          {busy ? "Creating…" : "Create meeting notes"}
        </button>
        <span className="small muted">Uses the template chosen above.</span>
      </div>
    </section>
  );
}
