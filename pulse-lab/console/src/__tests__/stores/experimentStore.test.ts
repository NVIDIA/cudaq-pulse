import { describe, expect, it } from "vitest";
import { useExperimentStore } from "../../stores/experimentStore";

describe("experimentStore", () => {
  it("applies state_update messages and updates status", () => {
    useExperimentStore.setState({
      status: "idle",
      timeNs: 0,
      populations: [],
      populationHistory: [],
      activeDrives: [],
    });

    const { applyWSMessage } = useExperimentStore.getState();
    applyWSMessage({
      type: "state_update",
      time_ns: 10,
      populations: [0.4, 0.6],
      active_drives: [],
    });

    const state = useExperimentStore.getState();
    expect(state.status).toBe("running");
    expect(state.timeNs).toBe(10);
    expect(state.populations).toEqual([0.4, 0.6]);
    expect(state.populationHistory.length).toBeGreaterThan(0);
  });

  it("increments shots on measurement", () => {
    useExperimentStore.setState({
      shotsCompleted: 0,
      iqPoints: [],
    });

    const { applyWSMessage } = useExperimentStore.getState();
    applyWSMessage({
      type: "measurement",
      qubit: 0,
      result: 1,
      iq: { i: 0.2, q: -0.1 },
      time_ns: 5,
    });

    const state = useExperimentStore.getState();
    expect(state.shotsCompleted).toBe(1);
    expect(state.iqPoints.length).toBe(1);
  });

  it("supports learnerMode toggle", () => {
    const store = useExperimentStore.getState();
    expect(store.learnerMode).toBe("learner");
    store.setLearnerMode("research");
    expect(useExperimentStore.getState().learnerMode).toBe("research");
    store.setLearnerMode("learner");
  });
});
