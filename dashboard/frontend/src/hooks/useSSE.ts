import { useEffect, useRef, useState } from "react";
import type { BotState } from "../types/bot";

export function useSSE(): { bots: BotState[]; connected: boolean } {
  const [bots, setBots] = useState<BotState[]>([]);
  const [connected, setConnected] = useState(false);
  const esRef = useRef<EventSource | null>(null);
  const retryRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    function connect() {
      if (retryRef.current) {
        clearTimeout(retryRef.current);
        retryRef.current = null;
      }

      const es = new EventSource("/events");
      esRef.current = es;

      es.onopen = () => setConnected(true);

      es.addEventListener("state_update", (e) => {
        try {
          setBots(JSON.parse(e.data) as BotState[]);
          setConnected(true);
        } catch {
          // ignore malformed frames
        }
      });

      es.onerror = () => {
        setConnected(false);
        es.close();
        // Reconnect with listener properly re-attached
        retryRef.current = setTimeout(connect, 3000);
      };
    }

    connect();

    return () => {
      esRef.current?.close();
      if (retryRef.current) clearTimeout(retryRef.current);
    };
  }, []);

  return { bots, connected };
}
