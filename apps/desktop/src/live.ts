// Tiny event bus so every screen can listen to the service's WebSocket events.
import { useEffect } from "react";
import type { LiveEvent } from "./api";

const listeners = new Set<(e: LiveEvent) => void>();

export const emit = (e: LiveEvent) => listeners.forEach((fn) => fn(e));

export function useLive(fn: (e: LiveEvent) => void, deps: unknown[] = []) {
  useEffect(() => {
    listeners.add(fn);
    return () => {
      listeners.delete(fn);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}
