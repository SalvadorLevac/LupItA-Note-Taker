import { useEffect, useState } from "react";
import { api, type Template } from "../api";

let cache: Template[] | null = null;

export function useTemplates(): Template[] {
  const [list, setList] = useState<Template[]>(cache ?? []);
  useEffect(() => {
    api.templates().then((r) => {
      cache = r.templates;
      setList(r.templates);
    }).catch(() => {});
  }, []);
  return list;
}

/** Summary template choice (Standard meeting, Daily standup, ...). Idea adapted from Meetily. */
export default function TemplatePicker({ value, onChange, disabled, label = "Summary template", dark = false }: {
  value: string; onChange: (id: string) => void; disabled?: boolean; label?: string; dark?: boolean;
}) {
  const templates = useTemplates();
  const current = templates.find((t) => t.id === value);
  return (
    <label className="col small" style={{ color: dark ? "#b9bcc0" : "var(--muted)", gap: 4 }}>
      {label}
      <select value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}
        title={current?.description} style={{ minWidth: 220, color: "var(--ink)" }}>
        {templates.map((t) => <option key={t.id} value={t.id}>{t.name}{t.custom ? " (custom)" : ""}</option>)}
      </select>
    </label>
  );
}
