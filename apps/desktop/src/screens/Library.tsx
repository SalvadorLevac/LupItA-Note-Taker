import { useCallback, useEffect, useState } from "react";
import { api, fmt, type Meeting } from "../api";
import type { Route } from "../App";
import { useLive } from "../live";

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

  const load = useCallback(() => {
    api.meetings(q, filter).then(setRows).catch((e) => setErr(e.message));
  }, [q, filter]);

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
        <label className="col small muted">
          Search titles, transcripts and people
          <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search…" style={{ width: 320 }} />
        </label>
      </div>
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
                <td>{m.type === "in_person" ? "In-person" : "Online"}</td>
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
          <div className="empty">{q || filter !== "all" ? "No meetings match your search." : "No meetings yet. Start a new recording."}</div>
        )}
      </div>
    </>
  );
}
