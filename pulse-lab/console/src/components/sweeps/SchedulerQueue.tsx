import { useEffect, useMemo, useState } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";

type QueueStatus = "queued" | "running" | "completed" | "paused" | "failed";

interface QueueItem {
  id: number;
  name: string;
  scheduledFor: string;
  priority: number;
  repeats: number;
  status: QueueStatus;
  lastRun?: string;
}

const TEMPLATE_NAMES = [
  "T1 Relaxation",
  "T2 Ramsey",
  "Rabi Oscillation",
  "Frequency Sweep",
  "DRAG Optimization",
  "QEC Cycle Timing",
];

const formatLocalDateTime = (date: Date) => {
  const tzOffset = date.getTimezoneOffset() * 60000;
  return new Date(date.getTime() - tzOffset).toISOString().slice(0, 16);
};

/**
 * Job queue panel for scheduled sweep runs.
 *
 * @returns Scheduler queue panel.
 */
const SchedulerQueue = () => {
  const [queue, setQueue] = useState<QueueItem[]>([
    {
      id: 1,
      name: "Rabi Oscillation",
      scheduledFor: formatLocalDateTime(new Date(Date.now() + 2 * 60 * 1000)),
      priority: 3,
      repeats: 1,
      status: "queued",
    },
    {
      id: 2,
      name: "T1 Relaxation",
      scheduledFor: formatLocalDateTime(new Date(Date.now() + 8 * 60 * 1000)),
      priority: 4,
      repeats: 2,
      status: "queued",
    },
  ]);
  const [selectedTemplate, setSelectedTemplate] = useState(TEMPLATE_NAMES[0]);
  const [scheduleTime, setScheduleTime] = useState(formatLocalDateTime(new Date()));
  const [priority, setPriority] = useState(3);
  const [repeatCount, setRepeatCount] = useState(1);
  const [separateProcess, setSeparateProcess] = useState(true);
  const [autoRun, setAutoRun] = useState(false);
  const [maxConcurrency, setMaxConcurrency] = useState(1);

  useEffect(() => {
    if (!autoRun) return;
    const interval = setInterval(() => {
      setQueue((prev) => {
        const runningIndex = prev.findIndex((item) => item.status === "running");
        if (runningIndex !== -1) {
          const updated = [...prev];
          updated[runningIndex] = {
            ...updated[runningIndex],
            status: "completed",
            lastRun: new Date().toLocaleTimeString(),
          };
          return updated;
        }
        const nextIndex = prev.findIndex((item) => item.status === "queued");
        if (nextIndex === -1) {
          return prev;
        }
        const updated = [...prev];
        updated[nextIndex] = {
          ...updated[nextIndex],
          status: "running",
        };
        return updated;
      });
    }, 2200);
    return () => clearInterval(interval);
  }, [autoRun]);

  const queueDepth = queue.filter((item) => item.status === "queued").length;
  const runningCount = queue.filter((item) => item.status === "running").length;

  const addToQueue = () => {
    setQueue((prev) => [
      ...prev,
      {
        id: Date.now(),
        name: selectedTemplate,
        scheduledFor: scheduleTime,
        priority,
        repeats: repeatCount,
        status: "queued",
      },
    ]);
  };

  const clearCompleted = () => {
    setQueue((prev) => prev.filter((item) => item.status !== "completed"));
  };

  const togglePause = (id: number) => {
    setQueue((prev) =>
      prev.map((item) =>
        item.id === id
          ? {
              ...item,
              status: item.status === "paused" ? "queued" : "paused",
            }
          : item
      )
    );
  };

  const statusBadge = (status: QueueStatus) => {
    switch (status) {
      case "running":
        return "bg-[var(--accent)] text-black";
      case "completed":
        return "bg-emerald-500/20 text-emerald-400";
      case "paused":
        return "bg-amber-500/20 text-amber-400";
      case "failed":
        return "bg-rose-500/20 text-rose-400";
      default:
        return "bg-[var(--panel)] text-[var(--muted)]";
    }
  };

  const summary = useMemo(
    () => ({
      queueDepth,
      runningCount,
      maxConcurrency,
    }),
    [queueDepth, runningCount, maxConcurrency]
  );

  return (
    <Panel title="Scheduler & Queue" synthetic actions={<LearnButton topic="parameter_sweep" />}>
      <div className="space-y-4 text-xs">
        <div className="rounded-md border border-[var(--border)] p-3 space-y-3">
          <div className="flex items-center justify-between">
            <div className="text-[var(--text)] font-semibold">Queue Settings</div>
            <label className="flex items-center gap-2 text-[10px] text-[var(--muted)]">
              <input
                type="checkbox"
                checked={separateProcess}
                onChange={(e) => setSeparateProcess(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              Run in separate process
            </label>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1">
              <span className="text-[10px] text-[var(--muted)]">Max concurrency</span>
              <input
                type="number"
                min={1}
                max={4}
                value={maxConcurrency}
                onChange={(e) => setMaxConcurrency(Number(e.target.value))}
                className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[10px] text-[var(--muted)]">Schedule time</span>
              <input
                type="datetime-local"
                value={scheduleTime}
                onChange={(e) => setScheduleTime(e.target.value)}
                className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[10px] text-[var(--muted)]">Priority</span>
              <input
                type="number"
                min={1}
                max={5}
                value={priority}
                onChange={(e) => setPriority(Number(e.target.value))}
                className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[10px] text-[var(--muted)]">Repeats</span>
              <input
                type="number"
                min={1}
                max={10}
                value={repeatCount}
                onChange={(e) => setRepeatCount(Number(e.target.value))}
                className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1"
              />
            </label>
          </div>
          <div className="flex gap-2">
            <select
              value={selectedTemplate}
              onChange={(e) => setSelectedTemplate(e.target.value)}
              className="flex-1 rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1"
            >
              {TEMPLATE_NAMES.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
            <button
              onClick={addToQueue}
              className="rounded-md bg-[var(--accent)] px-3 py-2 text-black font-bold"
            >
              Add to Queue
            </button>
          </div>
          <div className="flex items-center gap-3 text-[10px] text-[var(--muted)]">
            <span>Queued: {summary.queueDepth}</span>
            <span>Running: {summary.runningCount}</span>
            <span>Concurrency: {summary.maxConcurrency}</span>
          </div>
        </div>

        <div className="rounded-md border border-[var(--border)] p-3">
          <div className="flex items-center justify-between mb-2">
            <div className="text-[var(--text)] font-semibold">Queue</div>
            <div className="flex gap-2">
              <button
                onClick={() => setAutoRun((prev) => !prev)}
                className="rounded-md border border-[var(--border)] px-2 py-1 text-[10px] text-[var(--muted)] hover:text-[var(--text)]"
              >
                {autoRun ? "Pause Queue" : "Start Queue"}
              </button>
              <button
                onClick={clearCompleted}
                className="rounded-md border border-[var(--border)] px-2 py-1 text-[10px] text-[var(--muted)] hover:text-[var(--text)]"
              >
                Clear Completed
              </button>
            </div>
          </div>
          <div className="space-y-2">
            {queue.map((item) => (
              <div
                key={item.id}
                className="flex items-center justify-between rounded-md border border-[var(--border)] bg-[var(--panel)]/60 px-3 py-2"
              >
                <div>
                  <div className="text-[var(--text)] font-semibold">{item.name}</div>
                  <div className="text-[10px] text-[var(--muted)]">
                    Scheduled: {item.scheduledFor} · Priority {item.priority} · Repeat {item.repeats}
                  </div>
                  {item.lastRun && (
                    <div className="text-[10px] text-[var(--muted)]">
                      Last run: {item.lastRun}
                    </div>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <span className={`text-[10px] px-2 py-0.5 rounded-full ${statusBadge(item.status)}`}>
                    {item.status.toUpperCase()}
                  </span>
                  <button
                    onClick={() => togglePause(item.id)}
                    className="text-[10px] text-[var(--muted)] hover:text-[var(--text)]"
                  >
                    {item.status === "paused" ? "Resume" : "Pause"}
                  </button>
                </div>
              </div>
            ))}
            {queue.length === 0 && (
              <div className="text-center text-[10px] text-[var(--muted)] py-6">
                Queue is empty
              </div>
            )}
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default SchedulerQueue;
