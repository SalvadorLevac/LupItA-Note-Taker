import { useCallback, useEffect, useRef, useState } from "react";
import { api, fmt, type Meeting } from "../api";
import type { Route } from "../App";
import { useLive } from "../live";
import TemplatePicker from "../components/TemplatePicker";
import PasteTranscript from "../components/PasteTranscript";

const FILTERS = [
  ["all", "All meetings"],
  ["in_person", "In-person"],
  ["online", "Online"],
  ["open_actions", "Has open actions"],
  ["unlabeled", "Unlabeled voices"],
] as const;

export function statusBadge(m: Pick<Meeting, "status" | "unlabeled" | "progress">) {
  if (m.status === "ready" && m.unlabeled) return <span className="badge warn">Unlabeled voices</span>;
  if (m.status === "ready") return <span className="badge ready">Ready</span>;
  if (m.status === "error") return <span className="badge err">Error</span>;
  if (m.status === "recording") return <span className="badge err">Recording</span>;
  return <span className="badge">{m.progress ?? "Processing"}</span>;
}

export default function Library({ go }: { go: (r: Route) => void }) {
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState("all");
  const [rows, setRows] = useState<Meeting[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [importTemplate, setImportTemplate] = useState("standard_meeting");
  const [people, setPeople] = useState<{ id: string; display_name: string; meetings: number }[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [match, setMatch] = useState<"any" | "all">("any");
  const [importing, setImporting] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const [pasting, setPasting] = useState(false);

  const importFile = async (file: File) => {
    setImporting(`Importing ${file.name}…`);
    setErr(null);
    try {
      const m = await api.importAudio(file, importTemplate);
      setImporting(null);
      go({ name: "report", id: m.id });
    } catch (e) {
      setImporting(null);
      setErr((e as Error).message);
    }
  };

  const load = useCallback(() => {
    api.meetings(q, filter, selected, match).then(setRows).catch((e) => setErr(e.message));
    api.voices().then((v) => setPeople(v.filter((p) => p.meetings > 0))).catch(() => {});
  }, [q, filter, selected, match]);

  const togglePerson = (id: string) =>
    setSelected((sel) => (sel.includes(id) ? sel.filter((x) => x !== id) : [...sel, id]));

  useEffect(() => {
    const t = setTimeout(load, 200); // debounce typing
    return () => clearTimeout(t);
  }, [load]);

  useLive((e) => {
    if (e.type === "meeting_updated" || e.type === "progress") load();
  }, [load]);

  return (
    <>
      <div className="row between" style={{ alignItems: "flex-end" }}>
        <div className="col">
          <h1>Meetings</h1>
          <span className="muted">{rows ? `${rows.length} meeting${rows.length === 1 ? "" : "s"}` : "Loading…"}</span>
        </div>
        <div className="row" style={{ alignItems: "flex-end" }}>
          <label className="col small muted">
            Search titles, transcripts and people
            <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search…" style={{ width: 300 }} />
          </label>
          <TemplatePicker value={importTemplate} onChange={setImportTemplate} label="Template for imports" />
          <button className="btn" disabled={!!importing} onClick={() => fileInput.current?.click()}
            title="Transcribe an existing recording (mp3, m4a, wav, mp4, …)">Import audio…</button>
          <button className="btn" aria-expanded={pasting} onClick={() => setPasting((p) => !p)}
            title="Paste the text of a meeting (Teams, Otter, Zoom, captions…) to get notes without audio">Paste transcript…</button>
          <input ref={fileInput} type="file" hidden accept="audio/*,video/*,.mp3,.m4a,.wav,.flac,.ogg,.opus,.aac,.wma,.webm,.mp4,.mkv,.mov"
            onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) importFile(f); }} />
        </div>
      </div>
      {people.length > 0 && (
        <div className="row" role="group" aria-label="Filter by speakers">
          <span className="small muted" style={{ fontWeight: 600 }}>Speakers:</span>
          {people.map((p) => (
            <button key={p.id} className={`chip ${selected.includes(p.id) ? "on" : ""}`} aria-pressed={selected.includes(p.id)}
              onClick={() => togglePerson(p.id)}>{p.display_name}</button>
          ))}
          {selected.length > 1 && (
            <div className="seg" role="group" aria-label="Match">
              <button className={match === "any" ? "on" : ""} aria-pressed={match === "any"} onClick={() => setMatch("any")}
                title="Meetings with at least one of the selected people">Any of them</button>
              <button className={match === "all" ? "on" : ""} aria-pressed={match === "all"} onClick={() => setMatch("all")}
                title="Meetings where all selected people spoke">All of them</button>
            </div>
          )}
          {selected.length > 0 && <button className="btn small" onClick={() => setSelected([])}>Clear</button>}
        </div>
      )}
      {pasting && <PasteTranscript template={importTemplate} onClose={() => setPasting(false)}
        onCreated={(m) => { setPasting(false); go({ name: "report", id: m.id }); }} />}
      {importing && <div className="banner">{importing}</div>}
      <div className="row">
        {FILTERS.map(([id, label]) => (
          <button key={id} className={`chip ${filter === id ? "on" : ""}`} onClick={() => setFilter(id)}>{label}</button>
        ))}
      </div>
      {err && <div className="banner warn">{err}</div>}
      <div className="card" style={{ padding: 0, overflowX: "auto" }}>
        <table className="list" style={{ minWidth: 860 }}>
          <thead>
            <tr><th>Meeting</th><th>Type</th><th>Date</th><th>Length</th><th>Speakers</th><th>Open actions</th><th>Status</th></tr>
          </thead>
          <tbody>
            {rows?.map((m) => (
              <tr key={m.id} className="click" onClick={() => go(m.status === "recording" ? { name: "record" } : { name: "report", id: m.id })}>
                <td>
                  <div style={{ fontWeight: 600 }}>{m.title}</div>
                  <div className="small muted">{m.topic_names || (m.status === "ready" ? "" : m.progress ?? "")}</div>
                </td>
                <td>{m.source === "imported" ? "Imported" : m.source === "pasted" ? "Pasted text" : m.type === "in_person" ? "In-person" : "Online"}</td>
                <td style={{ whiteSpace: "nowrap" }}>{new Date(m.started_at * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" })}</td>
                <td style={{ fontVariantNumeric: "tabular-nums" }}>{m.duration_ms ? fmt(m.duration_ms) : "—"}</td>
                <td>{m.people || "—"}</td>
                <td>{m.status === "ready" ? m.open_actions : "—"}</td>
                <td>{statusBadge(m)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {rows && rows.length === 0 && (
          <div className="empty">{q || filter !== "all" || selected.length ? "No meetings match your search." : "No meetings yet. Start a new recording."}</div>
        )}
      </div>
    </>
  );
}
