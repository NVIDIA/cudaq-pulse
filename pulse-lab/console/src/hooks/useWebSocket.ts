import { useCallback, useEffect, useRef, useState } from "react";

export type WSStatus = "disconnected" | "connecting" | "connected" | "error";

interface UseWebSocketOptions {
  url: string;
  onMessage?: (data: unknown) => void;
}

/**
 * Hook that manages a WebSocket connection and message handling.
 *
 * @param options - WebSocket configuration options.
 * @returns WebSocket connection controls and status.
 */
export const useWebSocket = ({ url, onMessage }: UseWebSocketOptions) => {
  const [status, setStatus] = useState<WSStatus>("disconnected");
  const socketRef = useRef<WebSocket | null>(null);

  const connect = useCallback(() => {
    // Don't attempt connection if URL is empty (demo mode)
    if (!url || socketRef.current) {
      return;
    }
    setStatus("connecting");
    try {
      const socket = new WebSocket(url);
      socketRef.current = socket;

      socket.onopen = () => setStatus("connected");
      socket.onerror = () => setStatus("error");
      socket.onclose = () => {
        socketRef.current = null;
        setStatus("disconnected");
      };
      socket.onmessage = (event) => {
        const payload =
          typeof event.data === "string" ? safeJsonParse(event.data) : event.data;
        onMessage?.(payload);
      };
    } catch (e) {
      // WebSocket creation can fail when the document cannot open the URL.
      console.warn("WebSocket connection failed:", e);
      setStatus("error");
    }
  }, [url, onMessage]);

  const disconnect = useCallback(() => {
    socketRef.current?.close();
    socketRef.current = null;
  }, []);

  const sendJson = useCallback((data: unknown) => {
    if (!socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) {
      return;
    }
    socketRef.current.send(JSON.stringify(data));
  }, []);

  useEffect(() => {
    return () => disconnect();
  }, [disconnect]);

  return { status, connect, disconnect, sendJson };
};

const safeJsonParse = (raw: string) => {
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
};
