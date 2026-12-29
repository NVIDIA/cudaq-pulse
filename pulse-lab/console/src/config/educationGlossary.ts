export interface GlossaryEntry {
  term: string;
  shortDefinition: string;
  deepDefinition: string;
  relatedConcepts: string[];
  labContext?: string;
  keyEquations?: string[];
  typicalValues?: string;
  commonPitfalls?: string;
  references?: Array<{ label: string; url?: string }>;
}

export const GLOSSARY: Record<string, GlossaryEntry> = {
  t1: {
    term: "T1",
    shortDefinition: "Energy relaxation time",
    deepDefinition:
      "T1 (energy relaxation time) measures how long a qubit maintains its excited state before decaying to ground state via spontaneous emission. It sets the fundamental timescale for quantum computation — all gate operations must complete within a fraction of T1. Typical values: 50–200 μs for transmons, 0.1–100 s for trapped ions.",
    relatedConcepts: ["t2", "decoherence", "fidelity"],
    labContext:
      `To measure $T_1$ in the lab, **prepare the qubit in the excited state $|1\\rangle$** using a calibrated $\\pi$-pulse, then introduce a variable wait time before readout. You will observe an exponential decay of the excited-state population.

* **Plot $P(|1\\rangle)$** against the delay and fit it to a decaying exponential.
* If $T_1$ suddenly drops, check for TLS defects by detuning the qubit slightly (e.g., $\\pm 50$ MHz).
* Verify that the dilution refrigerator temperature is stable, as a noisy, fluctuating $T_1$ is a classic hallmark of TLS interactions.`,
    keyEquations: [
      "P(|1\\rangle, t) = e^{-t/T_1}",
      "\\Gamma_1 = 1/T_1",
      "T_2 \\leq 2 T_1",
    ],
    typicalValues:
      `These values depend heavily on the hardware modality. For superconducting transmons, $T_1$ typically ranges between 50 and 500 $\\mu$s. In contrast, trapped ion systems exhibit far longer relaxation times, often spanning from 0.1 to 100 seconds due to their excellent isolation. Silicon spin qubits typically show 1 to 30 seconds, while NV centers achieve 1 to 10 ms even at room temperature.`,
    commonPitfalls:
      `**Common pitfalls** include temporal fluctuations—$T_1$ can vary by a factor of 2 to 5 over several hours due to coupling with strongly interacting **two-level-system (TLS) defects**. Furthermore, readout-induced transitions can masquerade as a short $T_1$, so it is crucial to measure with readout power well below the Quantum Non-Demolition (QND) limit. Finally, insufficient thermalization after cycling a dilution refrigerator can artificially suppress $T_1$ for days.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Müller et al., Rep. Prog. Phys. (2019)", url: "https://doi.org/10.1088/1361-6633/ab3a7e" },
      { label: "Wang et al., npj Quantum Information (2022)", url: "https://doi.org/10.1038/s41534-022-00527-1" },
    ],
  },
  t2: {
    term: "T2",
    shortDefinition: "Dephasing time",
    deepDefinition:
      "T2 (dephasing time) measures how long a qubit maintains phase coherence between |0⟩ and |1⟩. T2 ≤ 2·T1 by definition. Ramsey experiments measure T2*, while echo experiments measure T2 (echo). Dephasing is caused by fluctuating fields, charge noise, or flux noise.",
    relatedConcepts: ["t1", "ramsey", "decoherence"],
    labContext:
      `**Measuring $T_2^*$** is done via a Ramsey experiment: apply a $\\pi/2$ pulse, wait a delay $\\tau$, apply another $\\pi/2$ pulse, and sweep $\\tau$. The resulting decay envelope directly yields $T_2^*$.

* To measure $T_2^{(\\text{echo})}$, insert a refocusing $\\pi$-pulse at the midpoint (a Hahn echo).
* If $T_2^*$ is vastly shorter than $2 T_1$, investigate significant low-frequency noise sources by checking flux line filtering and magnetic shielding.
* A clean Ramsey fringe should oscillate; a Gaussian rather than exponential envelope strongly indicates $1/f$ noise.`,
    keyEquations: [
      "P(|1\\rangle, \\tau) = \\frac{1}{2}[1 + \\cos(\\delta\\omega \\tau) e^{-(\\tau/T_2^*)^n}]",
      "1/T_2 = 1/(2T_1) + 1/T_\\phi",
      "T_2 \\leq 2 T_1",
    ],
    typicalValues:
      `For fixed-frequency transmons, both $T_2^*$ and $T_2$ are typically bounded between 50 and 200 $\\mu$s. Tunable transmons suffer more from flux noise, bringing $T_2^*$ down to 5–50 $\\mu$s, though $T_2^{(\\text{echo})}$ can recover to 50–200 $\\mu$s. Trapped ions are highly coherent with $T_2$ extending from 0.1 to 10 seconds. Spin qubits in $^{28}$Si range broadly from 10 $\\mu$s to 10 ms.`,
    commonPitfalls:
      `A frequent error is **confusing $T_2^*$ with $T_2^{(\\text{echo})}$**—always specify the experimental protocol used. Low-frequency flux noise typically manifests as a Gaussian decay in $T_2^*$ but is effectively refocused by a spin echo, yielding echo times up to $10\\times$ longer. Additionally, beware of **photon shot noise**: residual photon population in the readout resonator severely causes dephasing. Ensure all tones are off and the resonator rings down before starting a Ramsey sequence.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Ithier et al., Phys. Rev. B (2005)", url: "https://doi.org/10.1103/PhysRevB.72.134519" },
    ],
  },
  rabi_frequency: {
    term: "Rabi Frequency",
    shortDefinition: "Qubit drive strength",
    deepDefinition:
      "The Rabi frequency Ω characterizes the rate at which a qubit oscillates between |0⟩ and |1⟩ under a resonant drive. A π-pulse (duration = π/Ω) performs a complete bit flip. Calibrating the Rabi frequency is the first step in single-qubit gate calibration.",
    relatedConcepts: ["pi_pulse", "amplitude", "rabi_oscillation"],
    labContext:
      `To calibrate the Rabi frequency:

1. **Drive the qubit at resonance** and sweep either the pulse amplitude (power Rabi) or the pulse duration (time Rabi).
2. **Measure $P(|1\\rangle)$**—you should observe clean, sinusoidal oscillations where the first maximum precisely identifies the $\\pi$-pulse.
3. **Troubleshoot rapid decay**: If the oscillations damp out quickly, verify you are strictly on resonance. Even a 1 MHz detuning will induce a visible tilt.
4. For a power Rabi, confirm a strict linear relationship between the DAC amplitude and the extracted Rabi frequency to guarantee the drive chain remains in its linear regime.`,
    keyEquations: [
      "\\Omega_R = \\sqrt{\\Omega^2 + \\delta^2}",
      "P(|1\\rangle, t) = (\\Omega/\\Omega_R)^2 \\sin^2(\\Omega_R t/2)",
      "t_\\pi = \\pi/\\Omega",
    ],
    typicalValues:
      `In superconducting transmons, Rabi frequencies typically range from **10 to 200 MHz**, translating to $\\pi$-pulses completed in a brisk 10–50 ns. Trapped ions are slower, with Rabi frequencies of 10–500 kHz, yielding $\\pi$-pulses in 1–50 $\\mu$s. Spin qubits lie in the middle, generally operating between 1 and 50 MHz.`,
    commonPitfalls:
      `A common mistake is **driving the qubit too hard**, which induces leakage into the non-computational $|2\\rangle$ state. If the Rabi oscillation appears distorted or exhibits a beat frequency, immediately reduce the drive amplitude or introduce **DRAG** corrections. Furthermore, non-linearities in the microwave mixer or amplifier chain can cause the Rabi frequency to saturate at high DAC amplitudes. Always manually verify the $\\pi$-pulse amplitude by directly measuring $P(|1\\rangle)$ at the empirical peak rather than blindly trusting the fit.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Koch et al., Phys. Rev. A (2007)", url: "https://doi.org/10.1103/PhysRevA.76.042319" },
    ],
  },
  anharmonicity: {
    term: "Anharmonicity",
    shortDefinition: "Energy level spacing asymmetry",
    deepDefinition:
      "Anharmonicity α is the difference between the 0→1 and 1→2 transition frequencies: α = ω₁₂ − ω₀₁. For transmons, α ≈ −200 to −300 MHz. Sufficient anharmonicity is needed to avoid leakage to non-computational states during fast gates.",
    relatedConcepts: ["transmon", "leakage", "drag"],
    labContext:
      `To measure anharmonicity in the lab:

* **Locate $\\omega_{01}$** using standard single-tone spectroscopy.
* **Execute a two-tone experiment**: Prepare the qubit in the $|1\\rangle$ state using a $\\pi$-pulse, then sweep a second microwave tone to pinpoint the $|1\\rangle \\rightarrow |2\\rangle$ transition at $\\omega_{12}$.
* The anharmonicity is then simply $\\alpha = \\omega_{12} - \\omega_{01}$ (which is negative for a transmon).
* Alternatively, $\\alpha$ can be extracted by analyzing the distortion in high-power Rabi oscillations. Beware: if $|\\alpha|$ is below 150 MHz, fast gate operations will inevitably suffer from severe leakage.`,
    keyEquations: [
      "\\alpha = \\omega_{12} - \\omega_{01} \\approx -E_C/\\hbar",
      "E_C = e^2/(2C_\\Sigma)",
      "\\omega_{01} \\approx \\sqrt{8 E_J E_C}/\\hbar - E_C/\\hbar",
    ],
    typicalValues:
      `For standard transmons, the anharmonicity is characteristically negative, ranging from **$-200$ to $-300$ MHz**. Xmon geometries share a similar negative profile ($-200$ to $-250$ MHz). In contrast, Fluxonium qubits exhibit a positive anharmonicity, typically spanning **$+100$ to $+500$ MHz**.`,
    commonPitfalls:
      `A major trap is **underestimating state leakage**. Researchers often assume anharmonicity is 'large enough,' but for rapid 20 ns gates, one strictly needs $|\\alpha| > 200$ MHz to suppress leakage below 0.1%. Additionally, temperature-dependent frequency shifts triggered by quasiparticle poisoning can falsely mimic drifts in anharmonicity. When running two-tone spectroscopy, if the signal is weak, ensure your initial $|1\\rangle$ state preparation fidelity is near perfect; a flawed $\\pi$-pulse will severely dilute the transition signal.`,
    references: [
      { label: "Koch et al., Phys. Rev. A (2007)", url: "https://doi.org/10.1103/PhysRevA.76.042319" },
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
    ],
  },
  drag: {
    term: "DRAG",
    shortDefinition: "Derivative Removal by Adiabatic Gate",
    deepDefinition:
      "DRAG is a pulse-shaping technique that adds a derivative component to the quadrature (Q) channel to suppress leakage to the |2⟩ state during single-qubit gates. The DRAG parameter β controls the strength of the correction. Optimal β is found via calibration sweeps.",
    relatedConcepts: ["anharmonicity", "leakage", "pulse_shaping"],
    labContext:
      `To implement DRAG in practice:

1. **Calibrate a basic Gaussian $\\pi$-pulse** first.
2. **Sweep the DRAG coefficient $\\beta$** from $-2$ to $+2$ while measuring the $|1\\rangle$ population after applying leakage-sensitive pulse pairs (such as an $X$ gate followed immediately by another $X$ gate).
3. **Use the AllXY sequence** as a rapid diagnostic tool; uncalibrated DRAG errors will manifest as distinct, recognizable deviations from the ideal AllXY staircase pattern.
4. If the optimal $\\beta$ appears to drift over time, immediately check for drifts in the fundamental qubit frequency or the $|1\\rangle \\rightarrow |2\\rangle$ transition.`,
    keyEquations: [
      "Q(t) = -\\beta \\frac{dI(t)}{dt} (\\alpha_q \\Delta t)^{-1}",
      "\\beta_{opt} \\approx -\\lambda_1/(\\alpha \\sigma^2)",
      "I(t) = A e^{-t^2/(2\\sigma^2)}",
    ],
    typicalValues:
      `The optimal DRAG coefficient $\\beta$ is a dimensionless parameter that typically falls between **0.2 and 2.0**, heavily dependent on the chosen mathematical convention. Applying DRAG dramatically improves gate fidelity; for instance, a 20 ns Gaussian gate might see its leakage plummet from an unacceptable $\\sim 0.5\\%$ down to **$<0.05\\%$**.`,
    commonPitfalls:
      `Be incredibly cautious with the **sign and normalization convention for $\\beta$**, as it varies between different quantum control frameworks. Furthermore, over-optimizing $\\beta$ at a specific detuning is fragile; if the qubit frequency drifts, the DRAG tuning becomes invalid. Remember that DRAG only suppresses **first-order leakage**. If you are pushing gates faster than 15 ns, higher-order derivative corrections or fully numerical optimal control algorithms will be necessary.`,
    references: [
      { label: "Motzoi et al., Phys. Rev. Lett. (2009)", url: "https://doi.org/10.1103/PhysRevLett.103.110501" },
      { label: "Gambetta et al., Phys. Rev. A (2011)", url: "https://doi.org/10.1103/PhysRevA.83.012308" },
    ],
  },
  dispersive_readout: {
    term: "Dispersive Readout",
    shortDefinition: "Qubit state measurement via resonator",
    deepDefinition:
      "In dispersive readout, a qubit is coupled to a resonator whose frequency shifts by ±χ depending on the qubit state. Probing the resonator at its bare frequency produces distinct I/Q signals for |0⟩ and |1⟩, enabling state discrimination without directly measuring the qubit.",
    relatedConcepts: ["iq_plane", "fidelity", "resonator"],
    labContext:
      `To configure dispersive readout:

* **Perform resonator spectroscopy** to locate the bare resonator frequency.
* **Measure the dispersive shift $2\\chi$** by repeating the spectroscopy with the qubit prepared sequentially in $|0\\rangle$ and $|1\\rangle$. This will yield two distinct transmission dips.
* **Select a readout frequency** positioned strategically between these two dips to maximize phase contrast.
* **Optimize readout power** by maximizing I/Q blob separation. Sweep the power and verify that assignment fidelity plateaus; if fidelity drops at higher powers, you are likely driving unwanted qubit transitions.`,
    keyEquations: [
      "\\chi = g^2/\\Delta",
      "\\omega_r^{|0\\rangle} = \\omega_r - \\chi, \\quad \\omega_r^{|1\\rangle} = \\omega_r + \\chi",
      "\\bar{n}_{crit} \\approx \\Delta^2/(4g^2)",
    ],
    typicalValues:
      `Typical dispersive shifts ($2\\chi$) range from **0.5 to 10 MHz**. Readout resonators generally operate in the **6 to 8 GHz** microwave band, requiring an integration time of roughly **300 to 2000 ns**. When fully optimized, standard assignment fidelities achieve between **95% and 99.5%**.`,
    commonPitfalls:
      `A critical failure mode is **driving the readout above the critical photon number $\\bar{n}_{crit}$**, which forces the dispersive approximation to violently break down and causes state mixing mid-measurement. Additionally, strong coupling can induce **Purcell decay**, where the qubit loses energy through the resonator, artificially lowering $T_1$; this often necessitates a dedicated Purcell filter if the resonator bandwidth $\\kappa$ is large. Finally, a weak dispersive shift ($\\chi < \\kappa/2$) will cause the $|0\\rangle$ and $|1\\rangle$ responses to overlap, fundamentally capping your maximum readout fidelity.`,
    references: [
      { label: "Blais et al., Phys. Rev. A (2004)", url: "https://doi.org/10.1103/PhysRevA.69.062320" },
      { label: "Walter et al., PRApplied 7, 054020 (2017)", url: "https://doi.org/10.1103/PhysRevApplied.7.054020" },
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
    ],
  },
  fidelity: {
    term: "Fidelity",
    shortDefinition: "Gate or measurement accuracy",
    deepDefinition:
      "Fidelity quantifies how close an operation is to ideal. Gate fidelity F = 1 − ε, where ε is the error rate. Measured via randomized benchmarking (single-qubit) or interleaved RB (two-qubit). State-of-the-art: >99.9% for single-qubit, >99.5% for two-qubit gates.",
    relatedConcepts: ["randomized_benchmarking", "error_rate"],
    labContext:
      `To rigorously measure fidelity in the lab:

1. **Run single-qubit RB** using sequence lengths spanning from 1 to roughly 1000 Cliffords. Aim for 50–100 distinct random sequences at each length.
2. **Fit the exponential decay** of the ground-state survival probability to extract the average error per Clifford.
3. **For two-qubit gates**, employ interleaved RB by strategically inserting the target gate between completely random Cliffords.
4. If the resulting decay curve is non-exponential or excessively noisy, either increase your shot count or actively check for leakage to $|2\\rangle$, which manifests as a rapid, separate decay component.`,
    keyEquations: [
      "F = 1 - \\varepsilon_{avg}",
      "P(m) = A p^m + B",
      "\\varepsilon_{avg} = (1 - p) \\frac{d - 1}{d}",
      "F_{interleaved} = 1 - (1 - p_{int}/p_{ref}) \\frac{d - 1}{d}",
    ],
    typicalValues:
      `State-of-the-art single-qubit gate fidelities reliably reach **99.9% to 99.99%**. Two-qubit gates are more challenging, generally achieving **99.0% to 99.8%** in transmons and **>99.5%** in trapped ions. Measurement fidelity typically lags slightly behind, clustering in the **95% to 99.5%** range.`,
    commonPitfalls:
      `It is crucial to remember that **Randomized Benchmarking (RB) only reports an average error rate**, often masking severe coherent errors that will devastate specific algorithmic circuits. While State Preparation and Measurement (SPAM) errors do not skew the RB decay rate, they do alter the fit offsets ($A$ and $B$).

If you observe a distinct bump or kink in your RB decay curve, you are likely suffering from **state leakage or non-Markovian noise**. Furthermore, interleaved RB can dangerously underestimate gate errors if the target gate introduces different noise correlations than the surrounding reference Cliffords.`,
    references: [
      { label: "Magesan et al., Phys. Rev. Lett. (2012)", url: "https://doi.org/10.1103/PhysRevLett.109.080505" },
      { label: "Knill et al., Phys. Rev. A (2008)", url: "https://doi.org/10.1103/PhysRevA.77.012307" },
    ],
  },
  iq_plane: {
    term: "I/Q Plane",
    shortDefinition: "Measurement signal space",
    deepDefinition:
      "The I/Q plane represents the two quadratures (in-phase and quadrature) of a microwave measurement signal. Qubit states |0⟩ and |1⟩ map to distinct clusters in this plane. The separation between clusters determines measurement fidelity.",
    relatedConcepts: ["dispersive_readout", "fidelity"],
    labContext:
      `To calibrate and analyze the I/Q plane:

* **Gather Data**: Collect thousands of single-shot I/Q points by preparing the qubit strictly in $|0\rangle$, followed by preparing it in $|1\rangle$ using a calibrated $\pi$-pulse.
* **Plot and Fit**: Plot the raw demodulated signals as a 2D scatter plot. Fit each state's distinct blob to a 2D Gaussian distribution.
* **Discriminate**: Calculate and draw the optimal linear discriminator boundary (or utilize an SVM/neural network for multi-state readout).
* **Optimize**: The geometrical separation-to-width ratio (SNR) directly dictates your fidelity. If the Gaussian tails overlap excessively, carefully increase the readout power or lengthen the integration time, but monitor closely for QND limit violations.`,
    keyEquations: [
      "\\text{SNR} = \\frac{|\\mu_1 - \\mu_0|}{\\sqrt{\\sigma_0^2 + \\sigma_1^2}}",
      "F_{assign} = 1 - P(0|1)/2 - P(1|0)/2",
      "I + iQ = \\int_0^T s(t) e^{-i\\omega_r t} dt",
    ],
    typicalValues:
      `At optimal calibration, the I/Q plane exhibits a clean cluster separation of **2 to 10 standard deviations ($\sigma$)**. This spatial separation drives single-shot assignment fidelities of **95% to 99.5%**. The readout integration time typically spans 300 to 2000 ns, while the dispersive phase shift yields an effective rotation angle in the IQ plane of 30 to 180 degrees between the $|0\rangle$ and $|1\rangle$ states.`,
    commonPitfalls:
      `A highly disruptive pitfall is the appearance of a **third cluster** in the I/Q plane caused by $|2\rangle$ state leakage or anomalous thermal population. If unaccounted for, this cluster will heavily bias your linear discriminator; always inspect your scatter plots and exclude severe outliers. Because optimal readout frequency and power drift directly with the bare qubit frequency, you must immediately re-optimize readout after any frequency tune-up. Finally, remember that raw assignment fidelity artificially convolutes pure measurement errors with mid-readout $T_1$ decay events.`,
    references: [
      { label: "Walter et al., PRApplied 7, 054020 (2017)", url: "https://doi.org/10.1103/PhysRevApplied.7.054020" },
      { label: "Magesan et al., Phys. Rev. Lett. (2015)", url: "https://doi.org/10.1103/PhysRevLett.114.200501" },
    ],
  },
  pi_pulse: {
    term: "π-Pulse",
    shortDefinition: "Single-qubit bit flip",
    deepDefinition:
      "A π-pulse rotates the qubit state by 180° on the Bloch sphere, implementing a bit flip (|0⟩ → |1⟩). Its duration and amplitude are determined by the Rabi frequency: t_\\pi = \\pi/\\Omega. Precise calibration of the π-pulse is essential for all quantum gate operations.",
    relatedConcepts: ["rabi_frequency", "bloch_sphere"],
    labContext:
      `To achieve high-precision $\pi$-pulse calibration:

1. **Coarse Tune**: Execute a standard Rabi sequence, sweeping the microwave amplitude at a fixed duration. Locate the first absolute population inversion peak to find the rough $\pi$-amplitude.
2. **Verification**: Prepare $|0\rangle$, apply the new pulse, and instantly verify that $P(|1\rangle)$ exceeds 99%.
3. **Error Amplification**: For fine-tuning, apply a sequence of $N$ consecutive $\pi$-pulses ($N=1, 3, 5, 7\dots$). Small rotational errors will accumulate linearly with $N$.
4. **Optimization**: Plot $P(|1\rangle)$ against $N$. Fine-tune the DAC amplitude until the state oscillates immaculately between $|0\rangle$ and $|1\rangle$ with zero visible amplitude decay across deep sequences.`,
    keyEquations: [
      "t_\\pi = \\pi/\\Omega",
      "A_\\pi = \\pi\\hbar\\Omega/(\\mu V_{rms})",
      "\\varepsilon_N \\approx N \\frac{\\delta\\Omega}{\\Omega}",
    ],
    typicalValues:
      `For superconducting transmons, a standard $\pi$-pulse operates at a brisk **20 to 50 ns** duration, requiring a DAC amplitude of roughly 50 to 200 mV. Trapped ions are considerably slower, executing $\pi$-pulses in 1 to 50 $\mu$s, while spin qubits fall in the 50 to 500 ns range. Across all modalities, high-fidelity operations require an exceptionally tight calibration precision of $\Delta\Omega/\Omega < 0.1\%$.`,
    commonPitfalls:
      `Experimentalists often forget that $\pi$-pulse amplitudes drift significantly over a matter of hours due to analog mixer gain fluctuations or DAC thermal cycling—**recalibrate at least daily**. Furthermore, amplitude errors and detuning errors are perfectly degenerate in a simple Rabi experiment. You must utilize a Ramsey sequence to lock in the exact frequency *before* sweeping the Rabi amplitude. Even a microscopic over- or under-rotation constitutes a systematic coherent error that will disastrously compound across deep multi-gate circuits.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Rol et al., Phys. Rev. A (2017)", url: "https://doi.org/10.1103/PhysRevA.96.022330" },
    ],
  },
  bloch_sphere: {
    term: "Bloch Sphere",
    shortDefinition: "Qubit state visualization",
    deepDefinition:
      "The Bloch sphere is a geometric representation of a single qubit state. The north pole is |0⟩, south pole is |1⟩, and points on the equator are superposition states. Rotations on the Bloch sphere correspond to single-qubit gates.",
    relatedConcepts: ["pi_pulse", "rabi_frequency"],
    labContext:
      `To visualize a state via the Bloch sphere:

* **Run Quantum State Tomography (QST)**: Systematically measure the expectation values of the $X$, $Y$, and $Z$ Pauli operators by applying specific pre-readout rotations (e.g., $Y/2$ to measure $X$).
* **Reconstruct the Vector**: Assemble the coordinates $(\langle X \rangle, \langle Y \rangle, \langle Z \rangle)$. This vector perfectly defines the $2\times 2$ density matrix.
* **Diagnose Errors**: Use the visualization to hunt down specific calibration flaws. For instance, a perfect $\pi/2$ pulse must terminate exactly on the equator. A Ramsey experiment should trace a beautiful, spiraling great circle that slowly decays inward toward the $Z$-axis.`,
    keyEquations: [
      "|\\psi\\rangle = \\cos(\\theta/2)|0\\rangle + e^{i\\phi}\\sin(\\theta/2)|1\\rangle",
      "\\vec{r} = (\\sin\\theta\\cos\\phi, \\sin\\theta\\sin\\phi, \\cos\\theta)",
      "\\rho = \\frac{I + \\vec{r}\\cdot\\vec{\\sigma}}{2}",
    ],
    typicalValues:
      `On the Bloch sphere, a perfectly pure quantum state possesses a radius vector length of **$|r| = 1$**, resting exactly on the surface. A fully mixed, completely classical state collapses to the origin ($|r| = 0$). Driven by environmental noise, $T_1$ energy decay forcefully drags the state vector toward the north pole: $\vec{r} \rightarrow (0, 0, +1)$. Conversely, pure $T_2$ dephasing shrinks the equatorial components ($r_x, r_y \rightarrow 0$) while leaving the longitudinal $r_z$ component entirely untouched.`,
    commonPitfalls:
      `A common conceptual trap is trying to apply the Bloch sphere to multi-qubit systems. **The Bloch sphere strictly represents single, unentangled qubits**; it possesses zero mathematical capacity to visualize entanglement or non-local correlations. If experimental tomography places your state deep inside the sphere ($|r| < 1$), it could be a genuinely mixed state, *or* it could simply reflect severe readout infidelity. Always vigorously correct for SPAM (State Preparation and Measurement) errors before attempting to interpret reconstructed Bloch vectors.`,
    references: [
      { label: "Nielsen & Chuang, Quantum Computation and Quantum Information (2010)", url: "https://doi.org/10.1017/CBO9780511976667" },
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
    ],
  },
  decoherence: {
    term: "Decoherence",
    shortDefinition: "Loss of quantum information",
    deepDefinition:
      "Decoherence is the process by which a qubit loses its quantum properties through interaction with the environment. It encompasses both energy relaxation (T1) and dephasing (T2). Minimizing decoherence is the central challenge in building quantum computers.",
    relatedConcepts: ["t1", "t2"],
    labContext:
      `To build a comprehensive decoherence profile:

1. **Measure Both Axes**: Continuously run $T_1$ (relaxation) and Ramsey/echo $T_2$ (dephasing) sequences back-to-back over a multi-hour window.
2. **Analyze the Ratio**: If your measured $T_2$ is dramatically shorter than $2 T_1$, pure dephasing is your dominant error source. Immediately investigate local flux noise, charge noise, or resonator photon shot noise.
3. **Statistical Tracking**: Plot the extracted coherence times as long-term histograms rather than single point-estimates.
4. **Identify Defects**: A distinctly bimodal $T_1$ histogram strongly suggests the qubit is interacting with a fluctuating Two-Level System (TLS) defect.`,
    keyEquations: [
      "1/T_2 = 1/(2T_1) + 1/T_\\phi",
      "\\Gamma_\\phi = 1/T_\\phi",
      "\\rho_{10}(t) = \\rho_{10}(0) e^{-t/T_2}",
    ],
    typicalValues:
      `Decoherence profiles are highly platform specific. Modern transmons exhibit $T_1$ times of 50–500 $\mu$s and $T_2$ times of 50–200 $\mu$s. Trapped ions are vastly more isolated, with $T_1 > 1$ s and $T_2$ ranging from 0.1 to 10 seconds. Isotopically pure silicon spin qubits show immense $T_1$ times (1–30 s) with broad $T_2^*$ distributions (10 $\mu$s to 10 ms). Remarkably, NV centers maintain macroscopic coherence at room temperature, with $T_1 \approx 6$ ms and $T_2 \approx 1$ ms.`,
    commonPitfalls:
      `Never treat 'decoherence' as a singular, monolithic metric. **$T_1$, $T_2^*$, $T_2^{(\text{echo})}$, and $T_2^{(\text{CPMG})}$ probe completely different frequency bands of the environmental noise spectrum.** Furthermore, simple exponential decay models fail spectacularly in the presence of strong non-Markovian effects like $1/f$ charge noise; you must utilize stretched exponentials or Gaussian fits instead. Finally, if you observe a sudden, massive drop in coherence that spontaneously recovers hours later, you are almost certainly witnessing a TLS defect thermally coupling and decoupling from your qubit.`,
    references: [
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Müller et al., Rep. Prog. Phys. (2019)", url: "https://doi.org/10.1088/1361-6633/ab3a7e" },
      { label: "Bylander et al., Nature Physics (2011)", url: "https://doi.org/10.1038/nphys1994" },
    ],
  },
  pulse_shaping: {
    term: "Pulse Shaping",
    shortDefinition: "Waveform engineering",
    deepDefinition:
      "Pulse shaping tailors the time-domain envelope of control signals to optimize gate fidelity, minimize leakage, and reduce spectral bandwidth. Common shapes: Gaussian, DRAG, flat-top with cosine edges, Slepian sequences. The choice of pulse shape affects both speed and accuracy.",
    relatedConcepts: ["drag", "gaussian", "bandwidth"],
    labContext:
      `To engineer high-fidelity waveforms:

* **A/B Testing**: Directly substitute different digital envelopes (square, Gaussian, cosine-edge) into the exact same gate schedule, then benchmark fidelity changes using RB or AllXY.
* **Leakage Control**: Rely on pure Gaussian pulses for tight spectral containment, but immediately apply DRAG derivative corrections to nullify the resulting $|1\rangle \rightarrow |2\rangle$ leakage.
* **Two-Qubit Optimization**: For slow entangling gates, deploy flat-top pulses with gentle cosine-squared edges to fiercely minimize spectral splatter onto neighboring, spectator qubits.
* **Hardware Verification**: Never trust the Python array. Always verify the actual physical output on an analog oscilloscope to check for severe DAC quantization or filter distortion.`,
    keyEquations: [
      "\\text{Gaussian: } A e^{-t^2/(2\\sigma^2)}",
      "\\text{Cosine edge: } A \\frac{1 - \\cos(\\pi t/t_{rise})}{2}",
      "\\Delta f \\approx 1/(2\\pi\\sigma)",
      "\\text{DRAG: } I(t) + i\\beta \\frac{dI(t)}{dt}",
    ],
    typicalValues:
      `For Gaussian single-qubit pulses, the standard deviation $\sigma$ is usually set to **4 to 10 ns** within a total gate envelope of 20 to 40 ns. For square flat-top pulses used in two-qubit gates, cosine-edge rise times are smoothed to **4 to 8 ns** to prevent high-frequency transients, enclosing a flat plateau of 20 to 100 ns. This careful shaping restricts the spectral bandwidth to a clean 30–80 MHz.`,
    commonPitfalls:
      `A common mistake is programming perfectly square pulses. **Infinitely sharp pulse edges generate massive high-frequency spectral splatter**, forcefully driving leakage to $|2\rangle$ and bleeding crosstalk into adjacent qubits. Furthermore, your DAC's sample rate places a hard limit on waveform fidelity—at 1 GS/s, a 4 ns rise time is constructed from a pitiful 4 digital samples. Be intensely aware that physical cable reflections and cryogenic filter roll-off will violently distort the wave before it hits the chip; advanced digital **predistortion calibration** is mandatory.`,
    references: [
      { label: "Motzoi et al., Phys. Rev. Lett. (2009)", url: "https://doi.org/10.1103/PhysRevLett.103.110501" },
      { label: "Krantz et al., Applied Physics Reviews (2019)", url: "https://doi.org/10.1063/1.5089550" },
      { label: "Werninghaus et al., npj Quantum Information (2021)", url: "https://doi.org/10.1038/s41534-020-00346-2" },
    ],
  },
  randomized_benchmarking: {
    term: "Randomized Benchmarking",
    shortDefinition: "Gate error characterization",
    deepDefinition:
      "Randomized benchmarking (RB) measures average gate error rates by applying random sequences of Clifford gates and measuring the decay of the ground state population. It is insensitive to state preparation and measurement errors, providing a robust fidelity estimate.",
    relatedConcepts: ["fidelity", "clifford"],
    labContext:
      `To execute a rigorous RB protocol:

1. **Sequence Compilation**: Generate arrays of purely random Clifford gates at logarithmically spaced sequence lengths $m$. Pre-calculate and append a final inverse Clifford gate to deterministically map the ideal sequence back to $|0\rangle$.
2. **Execution**: Run 30 to 100 uniquely seeded random sequences for every length $m$, executing at least 1000 shots per sequence to suppress shot noise.
3. **Fitting**: Plot the ground state survival $P(|0\rangle)$ against $m$, fitting the data to the decay model $A \cdot p^m + B$. Extract the average error using $\varepsilon = (1-p)(d-1)/d$.
4. **Interleaved RB**: To benchmark a specific two-qubit gate, strictly interleave it between every single random Clifford and compare the new decay parameter to the reference curve.`,
    keyEquations: [
      "P(|0⟩, m) = A · p^m + B",
      "\\varepsilon_{avg} = (1 - p)\\frac{d - 1}{d} \\quad (d = 2^n)",
      "\\varepsilon_{gate} = (1 - p_{int}/p_{ref})\\frac{d - 1}{d}",
    ],
    typicalValues:
      `In highly calibrated systems, single-qubit RB yields a depolarizing parameter $p \approx 0.9999$, corresponding to an average gate error $\varepsilon \approx 0.01\%$. Two-qubit interleaved RB is tougher, generally achieving $p \approx 0.995$ ($\varepsilon \approx 0.3\%$). Standard experimental protocols sweep sequence lengths $m$ from 1 to 1000 for single-qubit, and 1 to 200 for two-qubit operations, utilizing $\geq 50$ randomized sequences per length.`,
    commonPitfalls:
      `It is vital to understand that **RB intrinsically averages errors across the entire Clifford group**, effectively masking specific, highly destructive gate-dependent coherent errors. If your qubit is leaking into the $|2\rangle$ state, the RB decay will exhibit a severe non-exponential initial drop, completely biasing standard fits. Furthermore, non-Markovian noise (like slow TLS fluctuators) induces deep context-dependent errors. Always mandate the calculation of fit uncertainty on $\varepsilon$; if you execute too few random seeds, the statistical error bars will dwarf any physical calibration improvements.`,
    references: [
      { label: "Magesan et al., Phys. Rev. Lett. (2012)", url: "https://doi.org/10.1103/PhysRevLett.109.080505" },
      { label: "Knill et al., Phys. Rev. A (2008)", url: "https://doi.org/10.1103/PhysRevA.77.012307" },
      { label: "Epstein et al., Phys. Rev. A (2014)", url: "https://doi.org/10.1103/PhysRevA.89.062321" },
    ],
  },
  resonator: {
    term: "Resonator",
    shortDefinition: "Microwave cavity for readout",
    deepDefinition:
      "A superconducting resonator is a microwave cavity coupled to the qubit for readout. In the dispersive regime, the resonator frequency shifts depending on the qubit state. Resonator spectroscopy — sweeping the probe frequency — is a standard calibration step.",
    relatedConcepts: ["dispersive_readout", "spectroscopy"],
    labContext:
      `To characterize a microwave readout resonator:

* **Room Temperature Screen**: Perform a wideband $S_{21}$ VNA sweep at 300 K to confirm the fabricated resonance frequency roughly aligns with CAD predictions, though the $Q$ will be abysmal.
* **Cryogenic Sweep**: After reaching base temperature (10 mK), repeat the sweep. The superconducting transition will cause the $Q$ to improve by orders of magnitude.
* **Parameter Extraction**: Identify the sharp transmission dip. The exact center defines $\omega_r$, and the Full-Width Half-Maximum (FWHM) dictates $\kappa$ (and thus $Q$).
* **Power Discipline**: Strictly attenuate the VNA output to deliver $-30$ to $-50$ dBm at the chip plane to strictly prevent power broadening.`,
    keyEquations: [
      "\\omega_r = \\frac{1}{\\sqrt{LC}}",
      "Q = \\frac{\\omega_r}{\\Delta\\omega}",
      "\\chi = \\frac{g^2}{\\Delta}",
    ],
    typicalValues:
      `Superconducting coplanar waveguide resonators typically target a bare resonance between **5 and 8 GHz**. For fast readout, they are engineered with a low loaded quality factor ($Q$) of **1,000 to 10,000**, resulting in a broad linewidth $\kappa/2\pi$ of 0.5–10 MHz. Conversely, memory storage resonators require extreme isolation, pushing $Q$ to $10^5\text{--}10^6$. The engineered dispersive shift $\chi/2\pi$ generally falls between 0.5 and 5 MHz.`,
    commonPitfalls:
      `The most frequent calibration error is **probing the resonator with excessive microwave power**. High power fundamentally non-linearizes the system, aggressively dressing the resonator states and causing the transmission profile to artificially bifurcate. This provides highly misleading bare frequency estimates. You must rigorously verify that your VNA probe power remains strictly in the single-photon regime; drop the power in 5 dB steps and ensure the resonance frequency and lineshape remain completely invariant.`,
    references: [
      {
        label:
          "Göppl et al., 'Coplanar waveguide resonators for cQED', J. Appl. Phys. 104, 113904 (2008)",
        url: "https://doi.org/10.1063/1.3010859",
      },
      { label: "Pozar, Microwave Engineering, 4th ed., Wiley (2011)" },
    ],
  },
  leakage: {
    term: "Leakage",
    shortDefinition: "Population outside qubit subspace",
    deepDefinition:
      "Leakage occurs when population transfers from the computational subspace {|0⟩, |1⟩} to higher energy levels (|2⟩, |3⟩, ...). It is a major error source for fast gates in weakly anharmonic systems like transmons. DRAG pulses and optimal control help mitigate leakage.",
    relatedConcepts: ["anharmonicity", "drag"],
    labContext:
      `To actively detect and mitigate leakage:

1. **Calibrate 3-Level Readout**: Configure your discriminator to uniquely identify the $|2\rangle$ state. This often requires two-frequency multiplexed probing or an specific $e\rightarrow f$ sideband readout.
2. **Leakage Benchmarking**: Run 'Leakage RB'—a modified benchmarking protocol that tracks the total non-computational population as a function of sequence depth—in parallel with standard RB.
3. **Speed Limits**: Understand the fundamental speed limits of your hardware. Leakage exponentially worsens the moment you push gate durations faster than $4\times$ the inverse anharmonicity period ($4/\alpha$).`,
    keyEquations: [
      "L_1 = P(|2\\rangle | \\text{start in } \\{|0\\rangle,|1\\rangle\\})",
      "\\Gamma_{leak} \\propto (\\Omega/\\alpha)^2",
      "\\beta = -\\alpha/(4\\Delta)",
    ],
    typicalValues:
      `In state-of-the-art transmons driven at 20–40 ns speeds, the leakage per gate typically hovers between $10^{-4}$ and $10^{-3}$. This limitation is hard-coded by the relatively weak transmon anharmonicity ($|\alpha|/2\pi \approx 200\text{--}300$ MHz). Once a qubit leaks into $|2\rangle$, passively waiting for $T_1$ decay is too slow; modern architectures require active reset protocols, successfully flushing leakage in 0.5 to 5 $\mu$s.`,
    commonPitfalls:
      `Leakage is arguably the most insidious error in quantum computing because **it silently accumulates over circuit depth** and is entirely invisible to standard binary $|0\rangle$/$|1\rangle$ measurements. To quantify it, you must deploy a custom three-state discriminator targeting $|2\rangle$. Ignoring leakage dangerously inflates your apparent algorithmic fidelity, as high-energy leaked population can sporadically and randomly relax back into the 'correct' computational state right before readout, creating false positives.`,
    references: [
      {
        label:
          "Wood & Gambetta, 'Quantification and characterization of leakage errors', PRA 97, 032306 (2018)",
        url: "https://doi.org/10.1103/PhysRevA.97.032306",
      },
      {
        label:
          "Motzoi et al., 'Simple pulses for elimination of leakage', PRL 103, 110501 (2009)",
        url: "https://doi.org/10.1103/PhysRevLett.103.110501",
      },
    ],
  },
  spectroscopy: {
    term: "Spectroscopy",
    shortDefinition: "Frequency characterization",
    deepDefinition:
      "Spectroscopy sweeps the drive or readout frequency to locate resonances. Qubit spectroscopy finds the qubit transition frequency; resonator spectroscopy finds the readout cavity frequency. Two-tone spectroscopy uses a fixed readout tone while sweeping the qubit drive.",
    relatedConcepts: ["resonator", "frequency"],
    labContext:
      `To execute a full spectroscopic chip tune-up:

1. **Resonator Mapping**: Initiate a coarse, wide-range VNA sweep (4–8 GHz) to identify and index all multiplexed readout resonators.
2. **Two-Tone Setup**: Park a continuous readout tone exactly on the center of a identified resonator dip.
3. **Qubit Hunting**: Sweep a second, independent microwave tone across the 3–6 GHz range to hunt for the qubit.
4. **Detection**: The qubit resonance will physically manifest as a sudden dispersive shift in the fixed readout tone's transmission amplitude or phase.
5. **Refinement**: Maintain absolute minimal qubit drive power to ensure the extracted linewidth $\Delta\omega$ is not artificially widened by power broadening.`,
    keyEquations: [
      "\\omega_{probe} = \\omega_r \\pm \\chi",
      "\\Delta\\omega \\approx \\frac{1}{\\pi T_2}",
      "\\Delta\\omega_{eff} = \\Delta\\omega \\sqrt{1 + \\Omega^2 T_1 T_2}",
    ],
    typicalValues:
      `Wideband resonator spectroscopy typically sweeps across the entire **4 to 8 GHz** microwave band, whereas targeted qubit spectroscopy narrows in on the **3 to 6 GHz** regime. Depending on the desired precision, frequency step resolution ranges from a coarse 1 MHz down to a hyper-fine 10 kHz. Probe powers are kept exceedingly low, arriving at the chip between $-40$ and $-20$ dBm.`,
    commonPitfalls:
      `The cardinal sin of spectroscopy is **deploying excessive drive power**. Over-driving aggressively power-broadens the spectral line, smearing out the precise resonance and completely obscuring critical nearby transitions (such as the two-photon $|0\rangle \rightarrow |2\rangle$ dip). Always initiate sweeps at the noise floor and increase power in small increments. If a qubit is entirely 'missing,' it is highly probable that your readout tone has drifted off resonance, or a trapped magnetic flux vortex has violently shifted the qubit out of your sweep window.`,
    references: [
      {
        label:
          "Wallraff et al., 'Strong coupling of a single photon to a superconducting qubit', Nature 431, 162 (2004)",
        url: "https://doi.org/10.1038/nature02851",
      },
      {
        label:
          "Blais et al., 'Circuit quantum electrodynamics', RMP 93, 025005 (2021)",
        url: "https://doi.org/10.1103/RevModPhys.93.025005",
      },
    ],
  },
  ramsey: {
    term: "Ramsey",
    shortDefinition: "Dephasing measurement protocol",
    deepDefinition:
      "A Ramsey experiment applies two π/2 pulses separated by a variable delay, measuring the decay of coherence (T2*). Ramsey fringes appear when the drive is slightly detuned from the qubit frequency, enabling precise frequency calibration.",
    relatedConcepts: ["t2", "decoherence", "frequency"],
    labContext:
      `To execute a high-precision Ramsey calibration:

* **Apply Detuning**: Deliberately offset your microwave drive by exactly $1.0$ MHz from the rough qubit frequency previously identified via spectroscopy.
* **Execute the Pulse Sequence**: Apply a sharp $\pi/2$ pulse, idle for a variable wait time $\tau$, and apply a final $\pi/2$ pulse. Sweep $\tau$ from 0 out to roughly $5\times T_2^*$.
* **Fit the Data**: Extract the resulting oscillating population data and fit it to a decaying sinusoid. The decay envelope directly yields $T_2^*$, while the fitted oscillation frequency $\Delta f$ represents your exact detuning.
* **Feedback**: Subtract the mathematical difference between your programmed detuning and $\Delta f$ to permanently correct the baseline qubit frequency for all subsequent gate operations.`,
    keyEquations: [
      "P(|1\\rangle) = \\frac{1}{2}[1 - \\cos(2\\pi\\Delta f \\tau) e^{-\\tau/T_2^*}]",
      "\\Delta f = f_{drive} - f_{qubit}",
      "T_2^* \\leq T_2^{\\text{echo}} \\leq 2T_1",
    ],
    typicalValues:
      `In a standard Ramsey sequence, the intentional artificial detuning is usually set between **0.5 and 5 MHz**. The idle delay range $\tau$ is swept from 0 to $\sim 20$ $\mu$s to fully capture the envelope. With transmon $T_2^*$ times typically ranging from 10 to 100 $\mu$s, fitting the resulting oscillatory fringes using just 1000 shots routinely yields an exceptional frequency calibration precision of $\sim 10$ kHz.`,
    commonPitfalls:
      `Ramsey experiments require a 'Goldilocks' detuning. **If your artificial detuning is too large**, the high-frequency fringes will oscillate faster than your discrete delay step $\Delta\tau$, triggering severe digital aliasing. **If the detuning is too small**, the fringe period becomes so long that the entire signal completely decays via $T_2^*$ before a single oscillation completes. Always engineer your detuning to guarantee exactly 3 to 10 clean oscillation periods within the bounds of the expected $T_2^*$ envelope.`,
    references: [
      {
        label:
          "Ramsey, 'A molecular beam resonance method with separated oscillating fields', Phys. Rev. 78, 695 (1950)",
        url: "https://doi.org/10.1103/PhysRev.78.695",
      },
      {
        label:
          "Krantz et al., 'A quantum engineer's guide to superconducting qubits', Appl. Phys. Rev. 6, 021318 (2019)",
        url: "https://doi.org/10.1063/1.5089550",
      },
    ],
  },
  qubit_frequency: {
    term: "Qubit Frequency",
    shortDefinition: "Transition frequency between |0⟩ and |1⟩",
    deepDefinition:
      "The qubit frequency ω₀₁ is the energy splitting between the ground and first excited states, typically 4–6 GHz for transmons. It is determined by the Josephson energy and charging energy, and can be tuned in situ via a flux line for frequency-tunable designs. Accurate knowledge of ω₀₁ is essential for resonant control.",
    relatedConcepts: ["spectroscopy", "anharmonicity", "transmon"],
    labContext:
      `To precisely locate and lock a qubit's frequency:

* **Coarse Search**: Perform standard two-tone continuous-wave spectroscopy. Park a probe tone rigidly on the readout resonator and forcefully sweep a second, naked drive tone across the 3–6 GHz spectrum to find the rough transition.
* **Flux Mapping**: If the device is tunable, systematically sweep the external DC magnetic flux bias while repeating the spectroscopy to trace out the complete, parabolic flux-to-frequency tuning arc.
* **Fine Tuning**: Switch from CW to time-domain pulsed control. Execute a Ramsey fringe experiment with an intentional 1 MHz detuning, then mathematically fit the resulting oscillations to extract the true frequency down to sub-kHz precision.`,
    keyEquations: [
      "\\omega_{01} \\approx \\sqrt{8E_J E_C} - E_C",
      "E_J(\\Phi) = E_{J,max} |\\cos(\\pi\\Phi/\\Phi_0)|",
      "\\nu_{01} = (E_1 - E_0)/h",
    ],
    typicalValues:
      `Superconducting qubits operate in vastly different frequency regimes. A standard transmon sits cleanly in the **4 to 6 GHz** band, whereas a flux-tunable variant can be dynamically swept across a massive $\pm 0.5\text{--}1.5$ GHz range. Charge qubits reside higher up (5–10 GHz), while heavy Fluxonium devices operate down in the 0.5–1.5 GHz range. For high-fidelity algorithms, the frequency must remain absolutely rock solid, demanding a total drift of **$< 50$ kHz** over multi-hour runs.`,
    commonPitfalls:
      `The central paradox of tunable architectures is that **tuning introduces vulnerability**. When parked at their upper 'sweet spot' (an integer flux quantum $\Phi_0$), qubits are first-order insensitive to ambient $1/f$ flux noise. However, the moment you detune them away from the sweet spot to execute a gate, they become violently sensitive to environmental magnetic fluctuations. Furthermore, cooling a chip too rapidly through the superconducting transition temperature $T_c$ frequently traps stray magnetic flux vortices, randomly shifting the baseline qubit frequency by tens of MHz.`,
    references: [
      {
        label:
          "Koch et al., 'Charge-insensitive qubit design derived from the Cooper pair box', PRA 76, 042319 (2007)",
        url: "https://doi.org/10.1103/PhysRevA.76.042319",
      },
      {
        label:
          "Krantz et al., 'A quantum engineer's guide to superconducting qubits', Appl. Phys. Rev. 6, 021318 (2019)",
        url: "https://doi.org/10.1063/1.5089550",
      },
    ],
  },
  transmon: {
    term: "Transmon",
    shortDefinition: "Charge-insensitive superconducting qubit",
    deepDefinition:
      "The transmon is a superconducting qubit design that operates in the regime E_J/E_C ≫ 1, making it exponentially insensitive to charge noise at the cost of reduced anharmonicity (~−200 to −300 MHz). It is the dominant qubit modality for superconducting quantum processors due to long coherence times (50–500 μs T1) and established fabrication.",
    relatedConcepts: ["anharmonicity", "qubit_frequency", "dispersive_readout"],
    labContext:
      `Transmons are generally fabricated using **electron-beam lithography** followed by double-angle shadow evaporation (the Dolan bridge technique) to form Al/AlO$_x$/Al Josephson junctions.

* **Room Temperature Check**: Characterize the junction's normal-state resistance to ensure it hits the target $R_n \\approx 5\\text{--}15$ k$\\Omega$.
* **Cryogenic Calibration**: After cooling down to $\\sim 10$ mK, verify the precise qubit frequency via standard single-tone spectroscopy.
* **Performance Mapping**: Sequentially measure $T_1$ (energy decay), $T_2$ (Ramsey fringes), and directly extract the anharmonicity using two-tone spectroscopy on the $|1\\rangle \\rightarrow |2\\rangle$ transition.`,
    keyEquations: [
      `\\text{E}_J/\\text{E}_C \\approx 50\\text{--}100 \\quad \\text{(transmon regime)}`,
      `\\alpha \\approx -E_C \\quad \\text{(anharmonicity)}`,
      `\\omega_{01} \\approx \\sqrt{8E_J E_C} - E_C`,
    ],
    typicalValues:
      `Superconducting transmons typically operate with a transition frequency $\\omega_{01}/2\\pi$ between **4 and 6 GHz** and an anharmonicity $\\alpha/2\\pi$ ranging from **$-200$ to $-300$ MHz**. The crucial $E_J/E_C$ ratio is kept high (30–100) to ensure charge insensitivity. State-of-the-art $T_1$ times span 50–500 $\\mu$s, with $T_2$ following closely at 20–300 $\\mu$s. The typical Josephson junction normal-state resistance ($R_n$) is 5–15 k$\\Omega$, and full chip dimensions span 5–10 mm.`,
    commonPitfalls:
      `A notorious issue is **junction aging**, where exposure to ambient conditions slowly increases $R_n$. This inherently reduces $E_J$ and shifts the qubit frequency downwards—always re-characterize chips after extended storage. Furthermore, strongly coupled **Two-Level System (TLS) defects** embedded in the junction oxide or substrate cause sporadic, day-to-day $T_1$ fluctuations. If you accidentally park the transmon on a resonant TLS, coherence will be decimated; slightly retune the flux bias to avoid it.`,
    references: [
      {
        label:
          "Koch et al., 'Charge-insensitive qubit design derived from the Cooper pair box', PRA 76, 042319 (2007)",
        url: "https://doi.org/10.1103/PhysRevA.76.042319",
      },
      {
        label:
          "Place et al., 'New material platform for superconducting transmon qubits with coherence times exceeding 0.3 ms', Nature Comm. 12, 1779 (2021)",
        url: "https://doi.org/10.1038/s41467-021-22030-5",
      },
    ],
  },
  rabi_oscillation: {
    term: "Rabi Oscillation",
    shortDefinition: "Oscillation between |0⟩ and |1⟩ under resonant drive",
    deepDefinition:
      "Rabi oscillations are the periodic exchange of population between |0⟩ and |1⟩ as a function of drive amplitude or pulse duration at the qubit resonance frequency. The oscillation period yields the Rabi frequency Ω, from which the π-pulse amplitude and duration are extracted. Decay of the oscillation envelope reveals driven-decoherence rates.",
    relatedConcepts: ["rabi_frequency", "pi_pulse", "pulse_shaping"],
    labContext:
      `To execute a rigorous Rabi calibration:

1. **Configure the Drive**: Ensure the microwave generator is locked strictly on resonance with the target qubit.
2. **Execute the Sweep**: Systematically sweep the digital amplitude of the drive pulse (Power Rabi) while holding the duration rigidly fixed, or sweep the temporal duration (Time Rabi) at a constant amplitude.
3. **Analyze the Curve**: Plot the averaged $P(|1\rangle)$ outcome against the swept variable. The curve must trace a mathematically pure sinusoid.
4. **Extract the Pulse**: The precise x-coordinate of the first maximum entirely defines your optimal $\pi$-pulse. The first minimum defines the $2\pi$-pulse.
5. **Troubleshoot**: If the oscillations damp out rapidly after only a few periods, strongly suspect heavy detuning or aggressive amplitude noise from the room-temperature amplifiers.`,
    keyEquations: [
      `P(|1\\rangle) = \\sin^2(\\Omega t/2) \\quad \\text{(resonant drive)}`,
      `\\Omega = dE/\\hbar \\quad \\text{(drive amplitude } \\times \\text{ dipole moment)}`,
      "t_\\pi = \\pi/\\Omega, \\quad t_{\\pi/2} = \\pi/(2\\Omega)",
    ],
    typicalValues:
      `Driving a quantum state yields classic Rabi oscillations. The drive strength, parameterized by $\Omega/2\pi$, typically operates between **5 and 100 MHz**, locking the precise $\pi$-pulse duration between 10 and 100 ns. A standard tune-up sweep involves collecting 50 to 200 granular amplitude points, averaging 1000 shots each. A healthy, well-thermalized qubit will exhibit a crisp oscillation visibility strictly exceeding **95%**.`,
    commonPitfalls:
      `A classic symptom of a poorly tuned setup is a **crushed Rabi envelope**. If the microwave drive is even fractionally off-resonance, the physical rotation axis tilts away from the equator; mathematically, the population $P(|1\rangle)$ will physically never reach 1.0, flattening the curve. Always lock the frequency via Ramsey first. Additionally, violently fast drives (where $\Omega > |\alpha|/4$) forcibly excite the $|1\rangle \rightarrow |2\rangle$ transition. This severe leakage warps the pristine sinusoid into a chaotic, beating waveform.`,
    references: [
      {
        label:
          "Krantz et al., 'A quantum engineer's guide to superconducting qubits', Appl. Phys. Rev. 6, 021318 (2019)",
        url: "https://doi.org/10.1063/1.5089550",
      },
      {
        label:
          "Rabi, 'Space quantization in a gyrating magnetic field', Phys. Rev. 51, 652 (1937)",
        url: "https://doi.org/10.1103/PhysRev.51.652",
      },
    ],
  },
  ramsey_fringe: {
    term: "Ramsey Fringe",
    shortDefinition: "Interference pattern measuring qubit frequency and T2*",
    deepDefinition:
      "Ramsey fringes are oscillatory signals in a Ramsey experiment caused by a deliberate detuning between the drive and qubit frequencies. Fitting the fringe frequency gives the detuning, and the exponential decay envelope yields T2*. This is the standard method for fine-tuning qubit frequency calibration after initial spectroscopy.",
    relatedConcepts: ["ramsey", "t2", "qubit_frequency"],
    labContext:
      `To orchestrate a Ramsey frequency tune-up:

* **Preparation**: Relying on a previously calibrated $\pi/2$ pulse, intentionally program the microwave generator to be off-resonance by exactly $1.0$ MHz.
* **The Sequence**: Fire the first $\pi/2$ pulse to drop the state onto the equator. Allow it to precess freely for a swept duration $\tau$. Fire the second $\pi/2$ pulse to project the accumulated phase onto the Z-axis for readout.
* **Curve Fitting**: Fit the resulting data to a decaying cosine function. The exponential decay envelope mathematically defines $T_2^*$.
* **Frequency Lock**: Subtract the fitted oscillation frequency from your deliberate 1.0 MHz offset. The difference is exactly how far your baseline frequency drifted, allowing for a permanent, sub-kHz software correction.`,
    keyEquations: [
      "P(|1\\rangle) = \\frac{1}{2}[1 - \\cos(2\\pi\\Delta f \\tau) e^{-\\tau/T_2^*}]",
      `f_{qubit} = f_{drive} - \\Delta f_{measured}`,
      `T_2^* = \\frac{1}{\\pi\\Delta\\nu} \\quad \\text{where } \\Delta\\nu \\text{ is FWHM Lorentzian dephasing linewidth}`,
    ],
    typicalValues:
      `Ramsey fringe experiments demand highly specific parameterization. The deliberate software detuning is typically bounded between **0.5 and 5 MHz**. The idle delay $\tau$ is swept from zero out to roughly **$5 \times T_2^*$**. Because transmon $T_2^*$ times hover between 10 and 100 $\mu$s, fitting the resulting 3 to 20 discrete oscillation fringes reliably yields a remarkable frequency estimation precision of 10 to 100 kHz.`,
    commonPitfalls:
      `Failure to adhere to the Nyquist theorem ruins Ramsey data. **Severe digital aliasing occurs** if the programmed detuning $\Delta f$ oscillates faster than the discrete delay step $1/(2\Delta\tau)$. Always mandate a bare minimum of 4 to 5 data points per single oscillation period. Furthermore, if the extracted $T_2^*$ is catastrophically shorter than the $T_1$ limit, the qubit is being hammered by severe low-frequency $1/f$ noise. You must instantly run a spin-echo sequence to quantify how much of that dephasing is actually reversible.`,
    references: [
      {
        label:
          "Ramsey, 'A molecular beam resonance method with separated oscillating fields', Phys. Rev. 78, 695 (1950)",
        url: "https://doi.org/10.1103/PhysRev.78.695",
      },
      {
        label:
          "Bylander et al., 'Noise spectroscopy through dynamical decoupling with a superconducting flux qubit', Nature Physics 7, 565 (2011)",
        url: "https://doi.org/10.1038/nphys1994",
      },
    ],
  },
  parameter_sweep: {
    term: "Parameter Sweep",
    shortDefinition: "Systematic variation of experimental parameters",
    deepDefinition:
      "A parameter sweep systematically varies one or more experimental parameters (e.g., pulse amplitude, frequency, delay) across a defined grid while recording a figure of merit at each point. Sweeps are the primary tool for calibration, characterization, and landscape exploration. Multi-dimensional sweeps grow exponentially in cost, motivating adaptive and Bayesian optimization strategies.",
    relatedConcepts: ["cost_function", "rabi_oscillation", "ramsey_fringe"],
    labContext:
      `To execute an efficient multi-parameter scan:

1. **Grid Definition**: In your control software, strictly define the swept parameters (e.g., DAC amplitude vs. frequency), the absolute boundaries, and the specific observable (e.g., $P(|1\rangle)$).
2. **Spacing Logic**: Utilize linear arrays for simple responses, but heavily lean on logarithmic spacing for parameters spanning multiple orders of magnitude (like $T_1$ delays).
3. **Iterative Zooming**: Never start with a $200\times 200$ high-resolution grid. Run a rapid $20\times 20$ coarse scan to roughly identify the region of interest, then violently narrow the boundaries and increase the density.
4. **Decorrelation**: Always program the sequencer to evaluate the coordinates in a totally random order, ensuring low-frequency thermal drifts are evenly distributed as white noise across the entire dataset.`,
    keyEquations: [
      `\\text{Grid points: } N = \\prod \\frac{\\text{stop}_i - \\text{start}_i}{\\text{step}_i} \\quad \\text{(each dimension } i \\text{)}`,
      `\\text{Total shots: } N_{total} = N_{points} \\times \\text{shots\\_per\\_point}`,
      `\\text{Measurement time: } T = N_{total} \\times (\\text{circuit\\_time} + \\text{overhead})`,
    ],
    typicalValues:
      `Calibration relies entirely on sweeping parameters across wide landscapes. A typical 1D optimization sweep evaluates **50 to 500 discrete points**, while a comprehensive 2D sweep requires a massive grid spanning $50\times 50$ to $200\times 200$ pixels. At 500 to 5000 shots per coordinate, a 1D sweep typically resolves in roughly 1 minute, whereas a dense 2D sweep can easily lock up the hardware for over an hour.`,
    commonPitfalls:
      `Choosing the wrong sweep resolution is a ubiquitous failure mode. **Sweeping too coarsely** guarantees you will entirely step over ultra-narrow quantum features, such as sharp avoided crossings or localized TLS resonances. Conversely, **sweeping too finely** across massive flat plateaus wastes hours of expensive cryostat time. More critically, slow environmental drift during a 2-hour 2D sweep ensures that data recorded at the beginning is fundamentally inconsistent with data at the end. You must combat this by aggressively randomizing the sweep order or injecting periodic, drift-tracking reference pulses.`,
    references: [
      {
        label:
          "Kelly et al., 'Optimal quantum control using randomized benchmarking', PRL 112, 240504 (2014)",
        url: "https://doi.org/10.1103/PhysRevLett.112.240504",
      },
      {
        label:
          "Wittler et al., 'Integrated tool set for control, calibration, and characterization of quantum devices', PRA 104, 032612 (2021)",
        url: "https://doi.org/10.1103/PhysRevA.104.032612",
      },
    ],
  },
  cost_function: {
    term: "Cost Function",
    shortDefinition: "Scalar metric being optimized in a sweep",
    deepDefinition:
      "A cost function maps experimental outcomes to a single scalar value that an optimizer seeks to minimize (or maximize). Common examples: gate infidelity (1 − F), leakage population, or residual ZZ coupling strength. The choice of cost function and its noise properties determine which optimization algorithm (Nelder-Mead, COBYLA, Bayesian) is most effective.",
    relatedConcepts: ["parameter_sweep", "fidelity", "leakage"],
    labContext:
      `To engineer an unbreakable automated optimization loop:

* **Metric Alignment**: Ensure the cost function mathematically mirrors your actual physical goal. For single-qubit gates, the objective must be the strict $\varepsilon$ extracted from RB. For measurement, it must be $(1 - \text{Assignment Fidelity})$.
* **Noise Suppression**: Actively smooth the cost function landscape. If the topology is jagged due to finite sampling, standard gradient-descent will instantly fail; you must pivot to gradient-free methods like COBYLA or advanced Bayesian optimization.
* **Sanity Checks**: Never blindly trust the optimizer's final report. Always execute an entirely independent, deep algorithmic benchmark to physically verify that minimizing the artificial cost function actually improved the real-world quantum performance.`,
    keyEquations: [
      `\\text{Gate infidelity: } C = 1 - F_{RB}`,
      `\\text{Leakage cost: } C = L_1 \\quad \\text{(leakage per gate)}`,
      `\\text{Composite: } C = w_1(1-F) + w_2 L_1 + w_3 |ZZ| \\quad \\text{(weighted sum)}`,
    ],
    typicalValues:
      `Automated calibration algorithms chase highly specific numeric targets. An acceptable cost function minimum for single-qubit gate infidelity is strictly **$< 10^{-3}$**, while two-qubit gates aim for $< 10^{-2}$. The inherent statistical noise floor of the cost evaluation is strictly bounded by $1/\sqrt{N_{\text{shots}}}$. To navigate this noisy terrain, optimization loops typically require 20 to 200 physical iterations, heavily relying on resilient algorithms like Nelder-Mead, CMA-ES, or Gaussian Process-based Bayesian optimizers.`,
    commonPitfalls:
      `The most dangerous aspect of automated tune-up is a **poorly designed cost function**. If your mathematical objective relies purely on standard $|0\rangle$/$|1\rangle$ benchmarking without explicitly penalizing leakage, the optimizer will 'succeed' by violently driving the qubit into the $|2\rangle$ state, declaring a false victory. Always forcefully append a weighted leakage penalty term. Furthermore, feeding an optimizer highly stochastic, low-shot data causes it to catastrophically overshoot local minima. It is far better to run fewer iterations with massive shot counts than to let an optimizer wander blindly through shot noise.`,
    references: [
      {
        label:
          "Kelly et al., 'Optimal quantum control using randomized benchmarking', PRL 112, 240504 (2014)",
        url: "https://doi.org/10.1103/PhysRevLett.112.240504",
      },
      {
        label:
          "Werninghaus et al., 'Leakage reduction in fast superconducting qubit gates via optimal control', npj Quantum Inf 7, 14 (2021)",
        url: "https://doi.org/10.1038/s41534-020-00346-2",
      },
    ],
  },
};

export function getGlossaryEntry(term: string): GlossaryEntry | undefined {
  const key = term.toLowerCase().replace(/[^a-z0-9]/g, "_");
  return GLOSSARY[key];
}
