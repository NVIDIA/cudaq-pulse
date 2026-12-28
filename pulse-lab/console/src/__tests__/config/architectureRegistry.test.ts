import { describe, expect, it } from "vitest";
import { ARCHITECTURES, ARCHITECTURE_MAP, getArchitectureInfo, CORE_ARCHITECTURES, ADVANCED_ARCHITECTURES } from "../../config/architectureRegistry";

describe("architectureRegistry", () => {
  it("has all 10 architectures", () => {
    expect(ARCHITECTURES).toHaveLength(10);
  });

  it("has 3 core and 7 advanced", () => {
    expect(CORE_ARCHITECTURES).toHaveLength(3);
    expect(ADVANCED_ARCHITECTURES).toHaveLength(7);
  });

  it("provides lookup by id", () => {
    const info = getArchitectureInfo("superconducting");
    expect(info.label).toBe("Superconducting (Transmon)");
    expect(info.group).toBe("core");
  });

  it("falls back to superconducting for unknown", () => {
    const info = getArchitectureInfo("unknown" as any);
    expect(info.id).toBe("superconducting");
  });

  it("includes channel labels for spin-qubit", () => {
    const info = getArchitectureInfo("spin-qubit");
    expect(info.channelLabels).toEqual(["P1", "P2", "B1", "Sensor"]);
  });
});
