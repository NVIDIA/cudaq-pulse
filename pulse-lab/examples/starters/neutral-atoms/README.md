# Neutral Atoms

**Rydberg Rabi sweep · Python** drives one trapped atom and records its Rydberg population across laser amplitude and detuning. The 250 ns pulse puts most of the population in the excited state at full amplitude on resonance. **Rydberg Ramsey · Python** sweeps the relative phase between two 125 ns pulses separated by 200 ns.

**Rydberg two-axis drive · Python** sweeps the amplitude of two perpendicular rotations. **Rydberg spin echo · Python** adds an inversion between the waits and sweeps the phase of the final rotation.

The `atom_array:16` device has sixteen optical tweezer sites in a line, 5 µm apart. The SDK-generated system file includes the ⁸⁷Rb 70S van der Waals model, fluorescence readout, and X and X90 drive calibrations at each site.

These sweeps use the two-level subspace of site `A0`. Both recipes have Rust counterparts in Compiler Explorer that use the full array’s target export. The visual Rabi graph also targets `A0`. Choose **Open in Run** to execute the selected recipe and **Calibration** to inspect the resulting sweep.
