import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, fmt, SPEAKER_COLORS, type MeetingDetail, type Speaker } from "../api";
import type { Route } from "../App";
import { PauseIcon, PlayIcon } from "../components/Icons";
import { useLive } from "../live";
import TemplatePicker, { useTemplates } from "../components/TemplatePicker";

/** Renders **key facts** from the report in bold (and nothing else: no HTML is interpreted). */
function Rich({ text }: { text: string }) {
  const parts = text.split(/\*\*(.+?)\*\*/g);
  return <>{parts.map((p, i) => (i % 2 === 1 ? <strong key={i}>{p}</strong> : <span key={i}>{p}</span>))}</>;
}

function SectionBody({ text }: { text: string }) {
  const lines = text.split("\n").filter((l) => l.trim());
  const bullets = lines.filter((l) => l.startsWith("- "));
  if (bullets.length && bullets.length === lines.length) {
    return <ul style={{ margin: 0, paddingLeft: 20 }}>{bullets.map((b, i) => <li key={i}><Rich text={b.slice(2)} /></li>)}</ul>;
  }
  return <>{lines.map((l, i) => <p key={i} style={{ margin: 0 }}><Rich text={l} /></p>)}</>;
}

type Tab = "summary" | "actions" | "decisions" | "topics";

const LANG_NAMES: Record<string, string> = { en: "English", es: "Spanish", fr: "French", de: "German", it: "Italian", pt: "Portuguese" };

async function openExternal(url: string) {
  const w = window as unknown as { __TAURI_INTERNALS__?: unknown };
  if (w.__TAURI_INTERNALS__) {
    const { open } = await import("@tauri-apps/plugin-shell");
    await open(url); // the default browser downloads the file
  } else {
    window.open(url, "_blank");
  }
}

export default function Report({ id, go }: { id: string; go: (r: Route) => void }) {
  const [d, setD] = useState<MeetingDetail | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("summary");
  const [exportOpen, setExportOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [pos, setPos] = useState(0);
  const [dur, setDur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const audio = useRef<HTMLAudioElement>(null);
  const [rerunTemplate, setRerunTemplate] = useState<string | null>(null);
  const [openTopics, setOpenTopics] = useState<Set<string> | null>(null); // null = default (first topic open)
  const sampleTimer = useRef<number | null>(null);
  const [sampling, setSampling] = useState<string | null>(null); // "<speakerId>:<ms>" while a sample plays
  const templates = useTemplates();

  const load = useCallback(() => api.meeting(id).then(setD).catch((e) => setErr(e.message)), [id]);
  useEffect(() => { load(); }, [load]);
  const topicKey = d?.topics.map((t) => t.id).join(",") ?? "";
  useEffect(() => { setOpenTopics(null); }, [topicKey]); // new report (e.g. after Re-run AI): first topic open again
  useLive((e) => {
    if ((e.type === "meeting_updated" || e.type === "progress") && e.meeting_id === id) load();
  }, [id, load]);

  const speakerById = useMemo(() => new Map((d?.speakers ?? []).map((s) => [s.id, s])), [d]);
  const nameOf = (sid: string | null, fallback?: string | null) => {
    const s = sid ? speakerById.get(sid) : undefined;
    return s ? s.name || s.label : fallback || "Unknown";
  };
  const colorOf = (sid: string | null) => SPEAKER_COLORS[((sid && speakerById.get(sid)?.color_index) || 0) % SPEAKER_COLORS.length];

  if (err) return <div className="banner warn">{err}</div>;
  if (!d) return <div className="muted">Loading…</div>;

  const m = d.meeting;
  const total = dur || m.duration_ms / 1000 || 1;
  /** Play 5 seconds from a moment where an unknown speaker talks, so the user can recognize the voice. */
  const playSample = (speakerId: string, ms: number) => {
    const a = audio.current;
    if (!a) return;
    if (sampleTimer.current) window.clearTimeout(sampleTimer.current);
    a.currentTime = ms / 1000;
    setPos(ms / 1000);
    setSampling(`${speakerId}:${ms}`);
    a.play().catch(() => setSampling(null));
    sampleTimer.current = window.setTimeout(() => {
      a.pause();
      setSampling(null);
      sampleTimer.current = null;
    }, 5000);
  };

  const stopSample = () => {
    if (sampleTimer.current) window.clearTimeout(sampleTimer.current);
    sampleTimer.current = null;
    audio.current?.pause();
    setSampling(null);
  };

  const seek = (ms: number | null) => {
    if (sampleTimer.current) {
      window.clearTimeout(sampleTimer.current);
      sampleTimer.current = null;
      setSampling(null);
    }
    if (ms == null) return;
    if (!audio.current) {
      // no audio (pasted transcript): jump to that moment in the transcript instead
      setPos(ms / 1000);
      const idx = d.segments.findLastIndex((s) => s.start_ms <= ms);
      requestAnimationFrame(() => document.querySelector(`[data-seg="${Math.max(0, idx)}"]`)
        ?.scrollIntoView({ block: "center", behavior: "smooth" }));
      return;
    }
    audio.current.currentTime = ms / 1000;
    setPos(ms / 1000);
    audio.current.play().catch(() => {});
  };
  const playLabel = d.has_audio ? "Play from" : "Show transcript at";
  const playIcon = d.has_audio ? "▶ " : "";
  const activeIdx = d.segments.findLastIndex((s) => s.start_ms / 1000 <= pos);
  const processing = m.status === "queued" || m.status === "processing";

  const rename = async (s: Speaker, name: string) => {
    if ((s.name ?? "") === name.trim()) return;
    const r = await api.updateSpeaker(s.id, { name: name.trim() });
    setToast(r.voice_saved ? `Saved. ${name.trim()}'s voice will be recognized in future meetings.` : "Saved.");
    load();
  };

  return (
    <>
      <header className="row between" style={{ alignItems: "flex-start" }}>
        <div className="col">
          <button className="ts" style={{ alignSelf: "flex-start", fontSize: 13 }} onClick={() => go({ name: "library" })}>← All meetings</button>
          <h1 contentEditable suppressContentEditableWarning spellCheck={false}
            onBlur={(e) => { const t = e.currentTarget.textContent ?? ""; if (t.trim() && t !== m.title) api.renameMeeting(id, t).then(setD); }}>
            {m.title}
          </h1>
          <span className="muted">
            {new Date(m.started_at * 1000).toLocaleString(undefined, { weekday: "short", month: "short", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit" })}
            {" · "}{m.source === "imported" ? "Imported recording" : m.source === "pasted" ? "Pasted transcript" : `${m.type === "in_person" ? "In-person" : "Online"} meeting`}
            {" · "}{templates.find((t) => t.id === (m.template ?? "standard_meeting"))?.name ?? "Standard meeting"}
            {m.language && m.language !== "en" ? ` · ${LANG_NAMES[m.language] ?? m.language.toUpperCase()}` : ""} · {m.duration_ms < 60000 ? "under 1 min" : `${Math.round(m.duration_ms / 60000)} min`} · {d.speakers.length} speakers
          </span>
        </div>
        <div className="row" style={{ position: "relative" }}>
          {(m.status === "ready" || m.status === "error") && (
            <div className="row" style={{ alignItems: "flex-end" }}>
              <TemplatePicker value={rerunTemplate ?? m.template ?? "standard_meeting"} onChange={setRerunTemplate} label="Template" />
              <button className="btn" onClick={() => api.reprocess(id, rerunTemplate ?? m.template ?? undefined).then(load)}
                title="Transcribe, identify speakers and write the report again">Re-run AI</button>
            </div>
          )}
          <button className="btn" onClick={() => setExportOpen(!exportOpen)} disabled={processing} style={{ alignSelf: "flex-end" }}>Export ▾</button>
          {exportOpen && (
            <div className="card col" style={{ position: "absolute", right: 0, top: "100%", marginTop: 6, zIndex: 5, padding: 6, gap: 0, boxShadow: "0 8px 24px rgba(0,0,0,.12)" }}>
              {([["pdf", "PDF"], ["docx", "Word (.docx)"], ["md", "Markdown (.md)"]] as const).map(([f, l]) => (
                <button key={f} className="btn" style={{ border: 0, textAlign: "left" }}
                  onClick={() => { openExternal(api.exportUrl(id, f)); setExportOpen(false); setToast(`Exporting ${l}…`); }}>{l}</button>
              ))}
              <button className="btn" style={{ border: 0, textAlign: "left", color: "#991b1b" }}
                onClick={async () => { if (confirm("Delete this meeting and its recording?")) { await api.deleteMeeting(id); go({ name: "library" }); } }}>
                Delete meeting
              </button>
            </div>
          )}
        </div>
      </header>

      {toast && <div className="banner" role="status" onClick={() => setToast(null)}>{toast}</div>}
      {processing && d.progress === "Paused" && (
        <div className="banner row between">
          <span>AI is paused. This meeting will continue processing when you resume.</span>
          <button className="btn small" onClick={() => api.pauseAI(false).then(load)}>▶ Resume AI</button>
        </div>
      )}
      {processing && d.progress !== "Paused" && <div className="banner">{d.progress ?? "Queued"}… The refined transcript, speakers and report will appear here when ready.</div>}
      {m.error && <div className="banner warn">{m.error}</div>}

      {d.has_audio && (
        <section className="card player" aria-label="Audio player">
          <audio ref={audio} src={api.audioUrl(id)} preload="metadata"
            onTimeUpdate={(e) => setPos(e.currentTarget.currentTime)} onLoadedMetadata={(e) => setDur(e.currentTarget.duration || 0)}
            onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} />
          <button className="round" aria-label="Back 15 seconds" onClick={() => audio.current && (audio.current.currentTime -= 15)}>−15</button>
          <button className="round play" aria-label={playing ? "Pause" : "Play"}
            onClick={() => (playing ? audio.current?.pause() : audio.current?.play())}>{playing ? <PauseIcon /> : <PlayIcon />}</button>
          <button className="round" aria-label="Forward 15 seconds" onClick={() => audio.current && (audio.current.currentTime += 15)}>+15</button>
          <span style={{ fontVariantNumeric: "tabular-nums", minWidth: 110 }}>{fmt(pos * 1000)} / {fmt(total * 1000)}</span>
          <div className="track">
            <input type="range" min={0} max={total} step={0.1} value={pos} aria-label="Seek in recording"
              onChange={(e) => { const v = Number(e.target.value); setPos(v); if (audio.current) audio.current.currentTime = v; }} />
            <div className="strip" aria-hidden="true">
              {d.segments.map((s) => (
                <div key={s.id} style={{ left: `${(s.start_ms / 1000 / total) * 100}%`, width: `${((s.end_ms - s.start_ms) / 1000 / total) * 100}%`, background: colorOf(s.speaker_id) }} />
              ))}
            </div>
          </div>
          <button className="chip" aria-label="Playback speed" onClick={() => {
            const next = speed === 1 ? 1.5 : speed === 1.5 ? 2 : 1;
            setSpeed(next);
            if (audio.current) audio.current.playbackRate = next;
          }}>{speed}x</button>
        </section>
      )}

      <div className="grid2">
        <section className="card wide" aria-label="AI report">
          <div className="tabs" role="tablist">
            {([["summary", "Summary"], ["actions", `Action items (${d.action_items.length})`], ["decisions", `Decisions (${d.decisions.length})`], ["topics", `Topics (${d.topics.length})`]] as const).map(([t, l]) => (
              <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{l}</button>
            ))}
          </div>

          {tab === "summary" && (
            <div className="col" style={{ gap: 12, fontSize: 15, lineHeight: 1.6 }}>
              {d.summary ? d.summary.text.split(/\n\s*\n/).map((p, i) => <p key={i} style={{ margin: 0 }}><Rich text={p} /></p>)
                : <p className="muted" style={{ margin: 0 }}>{processing ? "The summary is being written…" : "No summary yet."}</p>}
              {d.summary?.sections?.map((sec) => (
                <div key={sec.title} className="col" style={{ gap: 6, marginTop: 6 }}>
                  <h2>{sec.title}</h2>
                  <SectionBody text={sec.content} />
                </div>
              ))}
              {d.bookmarks.length > 0 && (
                <div className="col" style={{ marginTop: 8 }}>
                  <h2>Your bookmarks</h2>
                  {d.bookmarks.map((b) => (
                    <div key={b.id} className="row" style={{ gap: 6 }}><button className="ts" onClick={() => seek(b.at_ms)}>{fmt(b.at_ms)}</button>{b.note}</div>
                  ))}
                </div>
              )}
              {d.summary?.engine && <span className="small muted">Written by {d.summary.model ?? d.summary.engine}</span>}
            </div>
          )}

          {tab === "actions" && (
            <div className="col" style={{ gap: 10 }}>
              <span className="small muted">Suggested owners come from who committed to each task. Change any owner below.</span>
              {d.action_items.length === 0 && <span className="muted">No action items found.</span>}
              {d.action_items.map((a) => (
                <div key={a.id} className="item">
                  <input type="checkbox" id={`a-${a.id}`} checked={a.status === "done"} onChange={(e) => api.updateAction(a.id, { done: e.target.checked }).then(load)} />
                  <label htmlFor={`a-${a.id}`} className={`grow ${a.status === "done" ? "done" : ""}`} style={{ fontSize: 15 }}>{a.text}</label>
                  <label className="row small muted" style={{ gap: 6 }}>Owner
                    <select value={a.owner_id ?? ""} onChange={(e) => api.updateAction(a.id, { owner_id: e.target.value || null }).then(load)}>
                      <option value="">Unassigned</option>
                      {d.speakers.map((s) => <option key={s.id} value={s.id}>{s.name || s.label}{s.id === a.suggested_owner_id ? " (suggested)" : ""}</option>)}
                    </select>
                  </label>
                  {a.due && <span className="small muted">Due {a.due}</span>}
                  {a.source_ms != null && <button className="btn small" onClick={() => seek(a.source_ms)}>{playIcon}{fmt(a.source_ms)}</button>}
                </div>
              ))}
            </div>
          )}

          {tab === "decisions" && (
            <ol className="col" style={{ margin: 0, paddingLeft: 20, gap: 12, fontSize: 15 }}>
              {d.decisions.length === 0 && <span className="muted">No decisions recorded.</span>}
              {d.decisions.map((x) => (
                <li key={x.id}>
                  {x.status === "pending" && <span className="badge warn" style={{ marginRight: 8 }}>Pending</span>}
                  <Rich text={x.text} />{" "}
                  {x.source_ms != null && <button className="btn small" onClick={() => seek(x.source_ms)}>{playIcon}{fmt(x.source_ms)}</button>}
                </li>
              ))}
            </ol>
          )}

          {tab === "topics" && (
            <div className="col" style={{ gap: 4 }}>
              {d.topics.length === 0 && <span className="muted">No topics yet.</span>}
              {d.topics.map((t, idx) => {
                const isOpen = openTopics ? openTopics.has(t.id) : idx === 0; // first topic open by default
                const toggle = () => {
                  const next = new Set(openTopics ?? (d.topics[0] ? [d.topics[0].id] : []));
                  if (isOpen) next.delete(t.id);
                  else next.add(t.id);
                  setOpenTopics(next);
                };
                return (
                  <div key={t.id} className="col" style={{ gap: 0 }}>
                    <button className="topic-head" aria-expanded={isOpen} onClick={toggle}>
                      <span>{t.name}</span>
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
                        strokeLinecap="round" aria-hidden="true" style={{ transform: isOpen ? "rotate(90deg)" : "none", transition: "transform .15s" }}>
                        <path d="M9 6l6 6-6 6" />
                      </svg>
                    </button>
                    {isOpen && t.summary && <p className="topic-summary"><Rich text={t.summary} /></p>}
                    {isOpen && (t.points?.length ? (
                      <ul className="topic-points">
                        {t.points.map((p, i) => (
                          <li key={i}>
                            <Rich text={p.text} />
                            {p.source_ms != null && " "}
                            {p.source_ms != null && (
                              <button className="ts topic-ts" onClick={() => seek(p.source_ms)}
                                aria-label={`${playLabel} ${fmt(p.source_ms)}`}>{fmt(p.source_ms)}</button>
                            )}
                          </li>
                        ))}
                      </ul>
                    ) : !t.summary && (
                      <div className="small muted" style={{ padding: "2px 0 10px 4px" }}>
                        <button className="ts topic-ts" onClick={() => seek(t.start_ms)}>{fmt(t.start_ms)}</button> – {fmt(t.end_ms)}
                      </div>
                    ))}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <div className="narrow">
          <section className="card col" aria-label="Speakers" style={{ gap: 12 }}>
            <h2>Speakers</h2>
            {d.speakers.length === 0 && <span className="muted small">{processing ? "Identifying speakers…" : "No speakers found."}</span>}
            {d.speakers.map((s) => (
              <div key={s.id} className="row" style={{ gap: 10 }}>
                <span className="dot" style={{ background: SPEAKER_COLORS[s.color_index % SPEAKER_COLORS.length] }} />
                <input type="text" defaultValue={s.name ?? ""} placeholder={`Name this voice (${s.label})`} aria-label={`Name for ${s.name || s.label}`}
                  key={`${s.id}-${s.name}`} style={{ flex: "1 1 140px" }}
                  onBlur={(e) => rename(s, e.target.value)} onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />
                <span className="small" style={{ color: s.recognized ? "#0B5A54" : "#B45309" }}>
                  {s.recognized ? `Recognized${s.confidence ? ` (${Math.round(s.confidence * 100)}%)` : ""}` : s.name ? (d.has_audio ? "Named" : "From the text") : "Unknown voice"}
                </span>
                {d.has_audio && (
                  <label className="row small" style={{ gap: 6 }} title={s.has_voice ? "" : "No voice sample available for this speaker"}>
                    <input type="checkbox" checked={!!s.remember} disabled={!s.has_voice}
                      onChange={(e) => api.updateSpeaker(s.id, { remember: e.target.checked }).then(load)} />Remember voice
                  </label>
                )}
                {!s.name && d.has_audio && s.samples_ms?.length > 0 && (
                  <div className="row small" style={{ flex: "1 1 100%", gap: 6, paddingLeft: 22 }}>
                    <span className="muted">Listen (5 s):</span>
                    {s.samples_ms.map((ms) => {
                      const on = sampling === `${s.id}:${ms}`;
                      return (
                        <button key={ms} className="btn small" aria-label={`Play 5 seconds of ${s.label} from ${fmt(ms)}`}
                          style={on ? { background: "#E6F4F1", borderColor: "#0F766E", color: "#0B5A54" } : undefined}
                          onClick={() => (on ? stopSample() : playSample(s.id, ms))}>
                          {on ? "♪" : "▶"} {fmt(ms)}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            ))}
          </section>

          <section className="card col" aria-label="Transcript" style={{ gap: 2, maxHeight: 620, overflowY: "auto" }}>
            <h2 style={{ marginBottom: 8 }}>Transcript</h2>
            {d.segments.length === 0 && <span className="muted small">{processing ? "Transcribing…" : "No speech detected."}</span>}
            {d.segments.map((s, i) => (
              <div key={s.id} data-seg={i} className={`line ${i === activeIdx ? "active" : ""}`}>
                <button className="ts" style={{ alignSelf: "flex-start" }} aria-label={`${playLabel} ${fmt(s.start_ms)}`} onClick={() => seek(s.start_ms)}>{fmt(s.start_ms)}</button>
                <div className="col" style={{ gap: 2, minWidth: 0 }}>
                  <span className="who" style={{ color: colorOf(s.speaker_id) }}>{nameOf(s.speaker_id, s.live_label)}{s.is_live ? " · live" : ""}</span>
                  <span className="txt">{s.text}</span>
                </div>
              </div>
            ))}
          </section>
        </div>
      </div>
    </>
  );
}
