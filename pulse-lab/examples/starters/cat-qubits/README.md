# Cat Qubits

**Storage-mode displacement · Python** applies a 32 ns resonant pulse to storage mode `C0` and sweeps its amplitude. **Displacement cancellation · Python** applies a second drive and sweeps its relative phase. The `population` metric reports the probability of finding the storage mode in vacuum, which peaks near π in the cancellation experiment.

**Storage-mode spectroscopy · Python** sweeps drive frequency. **Storage phase-space loop · Python** sweeps the angle of the final displacement in a four-drive loop. **Storage two-photon population · Python** records the occupation of the two-photon number state while sweeping drive amplitude.

The `cat_chain:5` device has five storage modes, five lossy buffers and four dispersive parity ancillas. Its SDK-generated system file includes a pump calibration for each storage–buffer pair and eight 1 MHz ancilla–storage shifts. The ancilla X and X90 calibrations use Gaussian envelopes whose areas follow the SDK drive rates. These model values describe an illustrative device.

Both direct-drive sweeps use the 20-level subspace of storage mode `C0`. The Python and Rust versions are available in Compiler Explorer, and Rust compiles against the matching full-device target export. The visual displacement graph also targets `C0`. Select a recipe, choose **Open in Run**, and open **Calibration** to inspect its sweep.
