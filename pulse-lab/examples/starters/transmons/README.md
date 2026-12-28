# Surface-17 Transmons

**Surface-17 D1 Rabi · Python** is the default experiment. It sweeps a 24 ns Gaussian drive on D1, physical carrier 0. **Surface-17 D1 Ramsey · Python** applies two approximately π/2 pulses with a 60 ns wait and sweeps the second pulse's phase. Both have Rust counterparts, and the Rabi graph can lower to Python or Rust. Choose **Open in Run** after selecting a recipe, then open **Calibration** for the recorded curve.

**Transmon Hahn echo · Python** inserts a π pulse between two 40 ns waits and sweeps the closing rotation's phase.

Device uses `devices/surface17-system.json` for the full Surface-17 inventory of 17 calibrated carriers and 24 couplings. The matching Rust target export is `devices/surface17-target.json`. Both come from the pinned CUDA-Q Pulse `transmon_surface17` model. [SDK revision](https://github.com/NVIDIA/cudaq-pulse/tree/98cdf3f08ef8fbb21e19bcbe4aacea1c91d33d5a)

The bundled sweeps use the isolated D1 profiles `devices/surface17-d1-system.json` and `devices/surface17-d1-target.json`. Simulation uses three levels of physical carrier 0, a 3.885 GHz bare drive frequency, −184 MHz anharmonicity, 29.1 μs T1, 35 μs T2*, and 0.021 thermal population. The isolated system omits the couplings to neighboring carriers. The selected compiler uses the same 2 GHz program clock in both languages.
