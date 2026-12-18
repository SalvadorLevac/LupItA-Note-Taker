// Typed client for the local Python AI service.

export type MeetingType = "online" | "in_person";
export type Status = "recording" | "queued" | "processing" | "ready" | "error";

export interface Meeting {
  id: string;
  title: string;
  type: MeetingType;
  started_at: number;
  duration_ms: number;
  status: Status;
  error: string | null;
  open_actions?: number;
  unlabeled?: number;
  people?: string | null;
  topic_names?: string | null;
  progress?: string | null;
  template?: string | null;
  source?: "recorded" | "imported" | "pasted";
  language?: string | null;
}

export interface Template {
  id: string;
  name: string;
  description: string;
  sections: { title: string; instruction: string; format: string }[];
  custom: boolean;
}

export interface Speaker {
  id: string;
  label: string;
  name: string | null;
  person_id: string | null;
  recognized: number;
  confidence: number | null;
  remember: number;
  color_index: number;
  has_voice: number;
  samples_ms: number[];
}

export interface Segment {
  id: string;
  speaker_id: string | null;
  live_label: string | null;
  start_ms: number;
  end_ms: number;
  text: string;
  is_live: number;
}

export interface ActionItem {
  id: string;
  text: string;
  suggested_owner_id: string | null;
  owner_id: string | null;
  due: string | null;
  status: "open" | "done";
  source_ms: number | null;
}

export interface MeetingDetail {
  meeting: Meeting;
  speakers: Speaker[];
  segments: Segment[];
  summary: { text: string; engine: string | null; model: string | null; sections: { title: string; content: string }[] } | null;
  action_items: ActionItem[];
  decisions: { id: string; text: string; source_ms: number | null; status?: "decided" | "pending" }[];
  topics: { id: string; name: string; start_ms: number | null; end_ms: number | null; summary?: string | null;
            points: { text: string; source_ms: number | null }[] }[];
  bookmarks: { id: string; at_ms: number; note: string }[];
  progress: string | null;
  has_audio: boolean;
}

export interface Device {
  id: string;
  name: string;
  kind: "Built-in" | "USB" | "Bluetooth" | "External";
  is_default: boolean;
}

export interface RecordingStatus {
  recording: boolean;
  meeting_id?: string;
  title?: string;
  mode?: MeetingType;
  paused?: boolean;
  elapsed_ms?: number;
  levels?: Record<string, number>;
  live_transcription?: boolean;
  warnings?: string[];
  device_id?: string | null;
  test_level?: number | null;
  ai_paused?: boolean;
}

export interface Settings {
  audio: {
    online_mic: string | null;
    in_person_mic: string | null;
    capture_system_audio: boolean;
    noise_suppression: boolean;
    auto_switch_new_mic: boolean;
    default_meeting_type: MeetingType;
  };
  engines: { stt: "local" | "cloud"; diarization: "local" | "cloud"; report: "local" | "cloud" };
  local: Record<string, string>;
  cloud: Record<string, string>;
  voices: { match_threshold: number };
  setup?: { completed: boolean };
  report: { default_template: string };
  transcription: { language: "en" | "es" | "fr" | "auto"; accuracy: "fast" | "balanced" | "accurate" | "maximum"; vocabulary: string[] };
  secrets_set: Record<string, boolean>;
}

export type LiveEvent =
  | ({ type: "status" } & RecordingStatus)
  | { type: "live_segment"; meeting_id: string; id: string; start_ms: number; end_ms: number; text: string; live_label: string }
  | { type: "progress"; meeting_id: string; stage: string }
  | { type: "meeting_updated"; meeting_id: string; status: string }
  | { type: "ai_paused"; paused: boolean };

let base = "";
let token = "";

export const isTauri = () => Boolean((window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__);

export async function invoke<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const core = await import("@tauri-apps/api/core");
  return core.invoke<T>(cmd, args);
}

/** Connects to the AI service. Returns "needs_runtime" when the desktop app must install the AI engine first. */
export async function connect(): Promise<"ready" | "needs_runtime"> {
  if (isTauri()) {
    const b = await invoke<{ url: string; token: string; service: "running" | "needs_runtime" }>("backend");
    base = b.url;
    token = b.token;
    if (b.service === "needs_runtime") return "needs_runtime";
  } else {
    base = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8765";
    token = import.meta.env.VITE_API_TOKEN ?? "";
  }
  // wait for the sidecar to come up (first start can take a few seconds)
  for (let i = 0; i < 120; i++) {
    try {
      const r = await fetch(`${base}/health`);
      if (r.ok) return "ready";
    } catch {
      /* not up yet */
    }
    await new Promise((res) => setTimeout(res, 500));
  }
  throw new Error("The NoteTaker AI service did not start. Check service.log in the app data folder.");
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await fetch(`${base}${path}`, {
    method,
    headers: { "Content-Type": "application/json", "X-NoteTaker-Token": token },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = `${r.status}`;
    try {
      msg = (await r.json()).detail ?? msg;
    } catch {
      /* not json */
    }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  settings: () => call<Settings>("GET", "/settings"),
  saveSettings: (patch: Record<string, unknown>) => call<Settings>("PUT", "/settings", patch),
  devices: () => call<{ devices: Device[]; system_audio_supported: boolean }>("GET", "/devices"),
  testMic: (device_id: string | null) => call("POST", "/devices/test", { device_id }),
  stopTest: () => call("DELETE", "/devices/test"),
  status: () => call<RecordingStatus>("GET", "/recording"),
  start: (b: { title: string; mode: MeetingType; device_id: string | null; capture_system: boolean; template: string }) =>
    call<RecordingStatus>("POST", "/recording", b),
  switchMic: (device_id: string | null) => call<RecordingStatus>("POST", "/recording/microphone", { device_id }),
  templates: () => call<{ templates: Template[]; custom_folder: string }>("GET", "/templates"),
  importAudio: async (file: File, template: string) => {
    const r = await fetch(
      `${base}/meetings/import?filename=${encodeURIComponent(file.name)}&template=${encodeURIComponent(template)}`,
      { method: "POST", headers: { "X-NoteTaker-Token": token, "Content-Type": "application/octet-stream" }, body: file },
    );
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `${r.status}`);
    return (await r.json()) as Meeting;
  },
  previewText: (text: string) =>
    call<{ format: string; speakers: string[]; turns: number; estimated_times: boolean; start_ms: number; end_ms: number }>(
      "POST", "/meetings/preview-text", { text }),
  importText: (text: string, title: string, template: string) =>
    call<Meeting>("POST", "/meetings/import-text", { text, title: title || null, template }),
  pause: (paused: boolean) => call<RecordingStatus>("POST", "/recording/pause", { paused }),
  bookmark: (note: string) => call<{ at_ms: number; note: string }>("POST", "/recording/bookmarks", { note }),
  stop: () => call<Meeting>("POST", "/recording/stop"),
  meetings: (q: string, filter: string, people: string[] = [], match: "any" | "all" = "any") =>
    call<Meeting[]>("GET", `/meetings?q=${encodeURIComponent(q)}&filter=${encodeURIComponent(filter)}` +
      `&people=${encodeURIComponent(people.join(","))}&match=${match}`),
  ollamaModels: () => call<{ models: { name: string; size_gb: number }[]; current: string }>("GET", "/ollama/models"),
  pauseAI: (paused: boolean) => call<{ ai_paused: boolean }>("POST", "/ai/pause", { paused }),
  meeting: (id: string) => call<MeetingDetail>("GET", `/meetings/${id}`),
  renameMeeting: (id: string, title: string) => call<MeetingDetail>("PATCH", `/meetings/${id}`, { title }),
  deleteMeeting: (id: string) => call("DELETE", `/meetings/${id}`),
  reprocess: (id: string, template?: string) => call("POST", `/meetings/${id}/reprocess`, { template: template ?? null }),
  updateSpeaker: (id: string, patch: { name?: string; remember?: boolean }) =>
    call<{ voice_saved: boolean }>("PATCH", `/speakers/${id}`, patch),
  updateAction: (id: string, patch: { owner_id?: string | null; done?: boolean; text?: string; due?: string }) =>
    call<ActionItem>("PATCH", `/action-items/${id}`, patch),
  voices: () => call<{ id: string; display_name: string; samples: number; meetings: number }[]>("GET", "/voices"),
  deleteVoice: (personId: string) => call("DELETE", `/voices/${personId}`),
  audioUrl: (id: string) => `${base}/meetings/${id}/audio?token=${encodeURIComponent(token)}`,
  exportUrl: (id: string, format: "pdf" | "docx" | "md") =>
    `${base}/meetings/${id}/export?format=${format}&token=${encodeURIComponent(token)}`,
};

export function subscribe(onEvent: (e: LiveEvent) => void): () => void {
  let ws: WebSocket | null = null;
  let closed = false;
  const open = () => {
    ws = new WebSocket(`${base.replace(/^http/, "ws")}/ws?token=${encodeURIComponent(token)}`);
    ws.onmessage = (m) => onEvent(JSON.parse(m.data));
    ws.onclose = () => {
      if (!closed) setTimeout(open, 1000);
    };
  };
  open();
  return () => {
    closed = true;
    ws?.close();
  };
}

export interface SystemInfo {
  ram_gb: number;
  gpu: { name: string; vram_gb: number | null } | null;
  gpu_usable: boolean;
  recommended_ollama_model: string;
  recommended_accuracy: "fast" | "balanced" | "accurate" | "maximum";
}

export interface DownloadItem {
  id: string; label: string; state: "pending" | "downloading" | "done" | "error" | "skipped";
  bytes: number; total: number; error?: string; note?: string | null;
}

export const setupApi = {
  system: () => call<SystemInfo>("GET", "/setup/system"),
  startDownloads: () => call<{ running: boolean; done: boolean; items: DownloadItem[] }>("POST", "/setup/models", {}),
  downloads: () => call<{ running: boolean; done: boolean; items: DownloadItem[] }>("GET", "/setup/models"),
  checkHfToken: (token: string) =>
    call<{ ok: boolean; repos: Record<string, { ok: boolean; error?: string }> }>("POST", "/setup/hf-token", { token }),
  ollama: () => call<{ running: boolean; installed: boolean; version: string | null; models: string[] }>("GET", "/ollama/status"),
  pull: (model: string) => call<PullState>("POST", "/ollama/pull", { model }),
  pullStatus: () => call<PullState>("GET", "/ollama/pull"),
};

export interface PullState { model: string | null; status: string; completed: number; total: number; error: string | null }

export const fmt = (ms: number | null | undefined) => {
  const s = Math.max(0, Math.floor((ms ?? 0) / 1000));
  const h = Math.floor(s / 3600);
  const mm = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
};

export const SPEAKER_COLORS = ["#0F766E", "#B45309", "#6D28D9", "#BE185D", "#1D4ED8", "#4D7C0F", "#9A3412", "#0E7490"];
