import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useWebSocket } from "../../hooks/useWebSocket";

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  static OPEN = 1;
  static CLOSED = 3;

  url: string;
  readyState = MockWebSocket.OPEN;
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  send = vi.fn();
  close = vi.fn();

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  triggerOpen() {
    this.onopen?.();
  }

  triggerMessage(data: string) {
    this.onmessage?.({ data } as MessageEvent);
  }
}

describe("useWebSocket", () => {
  const originalWebSocket = globalThis.WebSocket;

  beforeEach(() => {
    MockWebSocket.instances = [];
    globalThis.WebSocket = MockWebSocket as unknown as typeof WebSocket;
  });

  afterEach(() => {
    globalThis.WebSocket = originalWebSocket;
  });

  it("connects and receives messages", () => {
    const onMessage = vi.fn();
    const { result } = renderHook(() =>
      useWebSocket({ url: "ws://example.test", onMessage })
    );

    act(() => {
      result.current.connect();
    });

    const socket = MockWebSocket.instances[0];
    expect(socket.url).toBe("ws://example.test");

    act(() => {
      socket.triggerOpen();
      socket.triggerMessage(JSON.stringify({ hello: "world" }));
    });

    expect(result.current.status).toBe("connected");
    expect(onMessage).toHaveBeenCalledWith({ hello: "world" });
  });
});
