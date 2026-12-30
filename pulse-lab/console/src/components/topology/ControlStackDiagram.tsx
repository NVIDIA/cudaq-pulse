import { useMemo, useState } from "react";
import Panel from "../common/Panel";
import { useExperimentStore } from "../../stores/experimentStore";
import { getControlStack, type Device, type DeviceType } from "../../config/controlStacks";
import LearnButton from "../common/LearnButton";

const deviceColors: Record<DeviceType, string> = {
  host: "#4a90d9",
  fpga: "#9b59b6",
  dac: "#3498db",
  adc: "#3498db",
  mixer: "#e67e22",
  amplifier: "#27ae60",
  attenuator: "#95a5a6",
  fridge: "#1abc9c",
  qpu: "#76b900",
  laser: "#ef4444",
  aom: "#f59e0b",
  rf: "#8b5cf6",
  vacuum: "#0ea5e9",
  camera: "#22d3ee",
  optics: "#f97316",
  tweezer: "#a855f7",
  detector: "#84cc16",
  source: "#eab308",
  waveguide: "#64748b",
};

interface DeviceNodeProps {
  device: Device;
  isSelected: boolean;
  onClick: () => void;
}

const DeviceNode = ({ device, isSelected, onClick }: DeviceNodeProps) => {
  const statusColor = {
    online: "#22c55e",
    offline: "#ef4444",
    warning: "#f59e0b",
  }[device.status];

  return (
    <div
      onClick={onClick}
      className={`relative cursor-pointer rounded-lg border-2 p-3 transition-all hover:scale-105 ${
        isSelected ? "ring-2 ring-[var(--accent)] ring-offset-2 ring-offset-[var(--bg)]" : ""
      }`}
      style={{
        borderColor: deviceColors[device.type],
        backgroundColor: `${deviceColors[device.type]}15`,
        minWidth: "140px",
      }}
    >
      {/* Status indicator */}
      <div
        className="absolute -right-1 -top-1 h-3 w-3 rounded-full border-2 border-[var(--bg)]"
        style={{ backgroundColor: statusColor }}
        title={device.status}
      />

      <div className="text-xs font-bold" style={{ color: deviceColors[device.type] }}>
        {device.name}
      </div>
      <div className="mt-1 text-[10px] text-[var(--muted)] leading-tight">
        {device.description}
      </div>
    </div>
  );
};

/**
 * Rectilinear control stack diagram with device details.
 *
 * @returns Control stack diagram panel.
 */
const ControlStackDiagram = () => {
  const architecture = useExperimentStore((state) => state.architecture);
  const [selectedDevice, setSelectedDevice] = useState<string | null>(null);
  const { title, devices, connections } = getControlStack(architecture);

  // Group devices by row
  const rows = useMemo(() => {
    const grouped: Record<number, Device[]> = {};
    for (const device of devices) {
      if (!grouped[device.row]) grouped[device.row] = [];
      grouped[device.row].push(device);
    }
    // Sort each row by column
    for (const row of Object.values(grouped)) {
      row.sort((a, b) => a.col - b.col);
    }
    return grouped;
  }, [devices]);

  const selectedDeviceData = selectedDevice
    ? devices.find((d) => d.id === selectedDevice)
    : null;

  // Find connections for selected device
  const selectedConnections = selectedDevice
    ? connections.filter((c) => c.from === selectedDevice || c.to === selectedDevice)
    : [];

  return (
    <Panel title={title} actions={<LearnButton topic="control_stack" />}>
      {/* Network diagram */}
      <div className="space-y-3 mb-4">
        {Object.entries(rows)
          .sort(([a], [b]) => Number(a) - Number(b))
          .map(([rowNum, rowDevices]) => (
            <div key={rowNum} className="flex flex-wrap justify-center gap-4">
              {rowDevices.map((device) => (
                <DeviceNode
                  key={device.id}
                  device={device}
                  isSelected={selectedDevice === device.id}
                  onClick={() => setSelectedDevice(selectedDevice === device.id ? null : device.id)}
                />
              ))}
            </div>
          ))}
      </div>

      {/* Connection lines legend */}
      <div className="flex items-center justify-center gap-4 text-[10px] text-[var(--muted)] mb-4 py-2 border-y border-[var(--border)]">
        <span>↓ Drive path</span>
        <span>↑ Readout path</span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-2 h-2 rounded-full bg-green-500" /> Online
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-2 h-2 rounded-full bg-red-500" /> Offline
        </span>
      </div>

      {/* Device details panel */}
      {selectedDeviceData && (
        <div className="rounded-lg border border-[var(--border)] p-3 bg-[var(--bg)]">
          <div className="flex items-center justify-between mb-2">
            <span className="font-bold text-sm" style={{ color: deviceColors[selectedDeviceData.type] }}>
              {selectedDeviceData.name}
            </span>
            <span
              className="text-xs px-2 py-0.5 rounded"
              style={{
                backgroundColor: selectedDeviceData.status === "online" ? "#22c55e20" : "#ef444420",
                color: selectedDeviceData.status === "online" ? "#22c55e" : "#ef4444",
              }}
            >
              {selectedDeviceData.status.toUpperCase()}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="bg-[var(--panel)] rounded p-2">
              <div className="text-[var(--muted)]">Total Calls</div>
              <div className="font-mono text-[var(--text)]">
                {selectedDeviceData.metrics.calls.toLocaleString()}
              </div>
            </div>
            <div className="bg-[var(--panel)] rounded p-2">
              <div className="text-[var(--muted)]">Avg Latency</div>
              <div className="font-mono text-[var(--text)]">
                {selectedDeviceData.metrics.avgLatencyUs > 0
                  ? `${selectedDeviceData.metrics.avgLatencyUs} μs`
                  : "N/A"}
              </div>
            </div>
            <div className="bg-[var(--panel)] rounded p-2">
              <div className="text-[var(--muted)]">Packet Size</div>
              <div className="font-mono text-[var(--text)]">
                {selectedDeviceData.metrics.packetSizeBytes > 0
                  ? `${selectedDeviceData.metrics.packetSizeBytes} B`
                  : "N/A"}
              </div>
            </div>
            <div className="bg-[var(--panel)] rounded p-2">
              <div className="text-[var(--muted)]">Last Call</div>
              <div className="font-mono text-[var(--text)]">
                {selectedDeviceData.metrics.lastCall}
              </div>
            </div>
          </div>

          {/* Connected devices */}
          {selectedConnections.length > 0 && (
            <div className="mt-3 pt-2 border-t border-[var(--border)]">
              <div className="text-xs text-[var(--muted)] mb-1">Connections:</div>
              <div className="flex flex-wrap gap-1">
                {selectedConnections.map((conn, i) => {
                  const otherDevice = conn.from === selectedDevice ? conn.to : conn.from;
                  const otherData = devices.find((d) => d.id === otherDevice);
                  return (
                    <span
                      key={i}
                      className="text-[10px] px-2 py-0.5 rounded bg-[var(--panel)]"
                    >
                      {conn.direction === "down" ? "→" : conn.direction === "up" ? "←" : "↔"}{" "}
                      {otherData?.name} ({conn.protocol})
                    </span>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {!selectedDevice && (
        <div className="text-center text-xs text-[var(--muted)]">
          Click a device to view analytics
        </div>
      )}
    </Panel>
  );
};

export default ControlStackDiagram;
