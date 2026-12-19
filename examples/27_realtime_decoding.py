# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real-time QEC decoding with a deadline and a fallback.

Builds on ``19_classical_calls.py``. One round of a distance-3 repetition
code extracts its syndrome with cross-resonance pulses, reads it out, sends
it to a CUDA-Q QEC decoder, ``nv-qldpc-decoder`` on the GPU (belief
propagation with ordered-statistics post-processing, BP+OSD), and asks for
the corrections with a deadline. If the answer arrives in time,
the correction comes from the decoder; if not, from a lookup table on the
controller. The deadline is a kernel parameter, so trading waiting against
falling back needs no change to the program.

The decoder is configured in CUDA-Q QEC, as decoder 0, and the kernel calls
it with CUDA-Q QEC's own functions, ``cudaq_qec.qec.enqueue_syndromes`` and
``get_corrections``: on hardware the requests are the messages of CUDA-Q
QEC's decoding server, here with a latency budget of 62 us typical and 75 us
at most. Those budgets are round trips measured from a host process to the
decoding server on the same workstation's GPU, over UDP loopback; they are
not a quantum controller's latencies. Over NVQLink, FPGA-to-GPU round trips
take a few microseconds. ``benchmarks/classical/decoder_round_trip.py``
measures a host's round trip.

This example shows:

1. The syndrome the pulses extract for no error and for a flip of each data
   qubit, from the readouts' outcomes.
2. The compile-time report: when each call is due, for an 80 us deadline.
3. The configured decoder's correction for every syndrome, called from the
   host.
4. Simulation of the round with a 1 us deadline, for no error and for a flip
   of each data qubit, a quarter of the shots each. Against the 62/75 us
   budget, nearly every shot misses the deadline and takes the table (the
   answer is in time on about 2 shots in 10,000); with the same decoder
   given 500 ns, every shot uses the decoder. Both restore the data qubits
   equally, and far better than no correction.

What is simulated: every pulse of the round on a chain of five coupled
transmons, data and ancillas alternating, with decay and dephasing and two
levels per transmon, so without leakage out of the qubit levels. The error
is a pi pulse on a data qubit. Each data qubit is then driven at its
neighbouring ancilla's frequency (cross-resonance), which turns the ancilla
one way or the other with the data qubit's state: two equal neighbours
cancel and two different ones flip the ancilla, so its readout is their
parity. The configured decoder answers in this process, through CUDA-Q
QEC's simulation library, as it answers a CUDA-Q kernel on a simulator. The
80 us deadline is compiled and reported here and not simulated; the
tutorial simulates deadlines from 1 to 80 us.

Requires cudaq-qec (``pip install cudaq-qec-cu12``, or ``cudaq-qec-cu13``
next to ``cudaq-pulse[cu13]``; Linux, Python 3.12 or 3.13)
and a CUDA-Q compatible NVIDIA GPU for ``nv-qldpc-decoder``.
"""

import itertools

import cudaq_pulse as pulse
import cudaq_qec
from cudaq_pulse.quantum_systems import Coupling, DragPulse, PhysicalQudit

# [start decoder]
# Decoder 0: BP+OSD for a distance-3 repetition code.
cudaq_qec.configure_decoders_from_str("""
decoders:
  - id: 0
    type: nv-qldpc-decoder
    block_size: 3
    syndrome_size: 2
    H_sparse: [0, 1, -1, 1, 2, -1]
    O_sparse: [0, -1, 1, -1, 2, -1]
    D_sparse: [0, -1, 1, -1]
    decoder_custom_args:
      error_rate_vec: [0.1, 0.1, 0.1]
      use_sparsity: true
      max_iterations: 50
      use_osd: true
      osd_method: 3
      osd_order: 7
""")
# [end decoder]

# [start calls]
# Its real-time calls, sent to the decoding server over the GPU link.
enqueue_syndromes = pulse.classical(
    cudaq_qec.qec.enqueue_syndromes,
    link="gpu",
)
get_corrections = pulse.classical(
    cudaq_qec.qec.get_corrections,
    link="gpu",
    nominal_latency_ns=62_000,
    max_latency_ns=75_000,
)
reset_decoder = pulse.classical(
    cudaq_qec.qec.reset_decoder,
    link="gpu",
)
# [end calls]


# The data qubit to flip is a kernel argument; this value flips none.
NO_ERROR = -1


@pulse.kernel
def extract(data, ancillas):
    """Turn each ancilla by the parity of its two data neighbours."""
    cross = gaussian_square(190 * pulse.ns, 0.12, 10 * pulse.ns, 150 * pulse.ns)
    for step in range(2):
        # Step 0: data 0 turns ancilla 0, and data 1 turns ancilla 1.
        # Step 1: data 1 turns ancilla 0, and data 2 turns ancilla 1.
        for check in range(2):
            line = get_drive_line(data[check + step])
            ancilla_tone = get_drive_line(ancillas[check]).tone
            drive(line, cross, tone=ancilla_tone)
        sync(
            get_drive_line(data[0]),
            get_drive_line(data[1]),
            get_drive_line(data[2]),
        )


@pulse.kernel
def read_syndrome(data, ancillas, error: int):
    measurement = square(400 * pulse.ns, 0.05)

    if error != NO_ERROR:
        line = get_drive_line(data[error])
        drive(line, line.get_calibration(pulse.gates.X))

    extract(data, ancillas)
    sync(
        get_drive_line(data[0]),
        get_readout_line(ancillas[0]),
        get_readout_line(ancillas[1]),
    )
    readout(get_readout_line(ancillas[0]), measurement)
    readout(get_readout_line(ancillas[1]), measurement)


# [start round]
@pulse.kernel
def qec_round(data, ancillas, error: int, deadline_ns: int):
    measurement = square(400 * pulse.ns, 0.05)

    # The error: a pi pulse on one data qubit, or none.
    if error != NO_ERROR:
        line = get_drive_line(data[error])
        drive(line, line.get_calibration(pulse.gates.X))

    # Syndrome extraction, then the ancillas' readouts.
    extract(data, ancillas)
    sync(
        get_drive_line(data[0]),
        get_readout_line(ancillas[0]),
        get_readout_line(ancillas[1]),
    )
    s0 = readout(get_readout_line(ancillas[0]), measurement)
    s1 = readout(get_readout_line(ancillas[1]), measurement)

    # Decoder 0, round 0.
    enqueue_syndromes.submit(0, [s0, s1], 0)
    request = get_corrections.submit(0, 3, False)
    in_time, fix = request.result(timeout=deadline_ns * pulse.ns)
    # [end round syndromes]
    # [start round corrections]

    # The decoder's answer, or the local table if it is late.
    table = [s0 and not s1, s0 and s1, s1 and not s0]
    for i in range(3):
        flip = fix[i] if in_time else table[i]
        if flip:
            line = get_drive_line(data[i])
            drive(line, line.get_calibration(pulse.gates.X))


# [end round]


@pulse.kernel
def no_correction(data, ancillas, error: int):
    measurement = square(400 * pulse.ns, 0.05)
    if error != NO_ERROR:
        line = get_drive_line(data[error])
        drive(line, line.get_calibration(pulse.gates.X))
    extract(data, ancillas)
    sync(
        get_drive_line(data[0]),
        get_readout_line(ancillas[0]),
        get_readout_line(ancillas[1]),
    )
    readout(get_readout_line(ancillas[0]), measurement)
    readout(get_readout_line(ancillas[1]), measurement)
    for qudit in data:
        wait(get_drive_line(qudit), 1_000 * pulse.ns)


def repetition_chain():
    """Five coupled transmons: data 0, ancilla 0, data 1, ancilla 1, data 2
    along the chain, 50 MHz apart, with data qudits 0 to 2 and ancillas 3
    and 4."""
    chain = [0, 3, 1, 4, 2]
    x_pulse = {pulse.gates.X: DragPulse(duration_ns=40.0, sigma_ns=10.0)}
    qudits = {}
    for position, index in enumerate(chain):
        qudits[index] = PhysicalQudit(
            index=index,
            frequency_hz=5.0e9 + position * 50e6,
            t1_us=60.0,
            t2_star_us=40.0,
            anharmonicity_hz=-330e6,
            calibrations=x_pulse,
        )
    couplings = [Coupling(pair, strength_hz=4.0e6) for pair in itertools.pairwise(chain)]
    return pulse.quantum_system(name="repetition_chain", qudits=qudits, couplings=couplings)


ERRORS = (NO_ERROR, 0, 1, 2)


def simulate(compiled, label, data, ancillas, *args):
    """The round for no error and each single flip, a quarter of the shots
    each: the share that used the decoder's answer, and the share whose data
    qubits end back in 000."""
    used = 0.0
    restored = 0.0
    for error in ERRORS:
        result = pulse.simulate(
            compiled.lower(data, ancillas, error, *args),
            levels=2,
            latency_branching=True,
            dt_ns=1.0,
        )
        for branch in result.branches:
            if branch.calls and branch.calls[-1].in_time:
                used += branch.probability / len(ERRORS)
        for index in range(32):
            # The data qubits are the three lowest bits.
            if index & 0b111 == 0:
                restored += result.density_matrix[index, index].real / len(ERRORS)
    print(f"   {label:44} decoder answer used {used:.4f}   P(data back in 000) {restored:.4f}")
    return restored


if __name__ == "__main__":
    system = repetition_chain()
    gpu_link = pulse.Link(feedback_ns=50)
    control_system = pulse.ControlSystem(links={"gpu": gpu_link})
    data = system.qudits[0:3]
    ancillas = system.qudits[3:5]

    print("1. Syndromes extracted with pulses")
    for error in ERRORS:
        result = pulse.simulate(read_syndrome, data, ancillas, error, levels=2, dt_ns=1.0)
        likeliest = max(result.branches, key=lambda branch: branch.probability)
        where = "none" if error == NO_ERROR else f"data {error}"
        print(
            f"   error on {where:6} -> syndrome {tuple(likeliest.levels)} "
            f"on {likeliest.probability:.3f} of shots"
        )
        want = {NO_ERROR: (0, 0), 0: (1, 0), 1: (1, 1), 2: (0, 1)}[error]
        assert tuple(likeliest.levels) == want and likeliest.probability > 0.9

    print("2. Compile-time report, 80 us deadline")
    compiled = pulse.compile(
        qec_round,
        quantum_system=system,
        control_system=control_system,
    )
    scheduled = compiled.lower(data, ancillas, NO_ERROR, deadline_ns=80_000)
    for call in scheduled.classical_report():
        due_us = call.due_cycles / system.clock_ghz / 1e3
        print(f"   {call.function}: due at {due_us:.1f} us")

    print("3. Decoder corrections, asked from the host")
    expected = {
        (0, 0): [0, 0, 0],
        (1, 0): [1, 0, 0],
        (1, 1): [0, 1, 0],
        (0, 1): [0, 0, 1],
    }
    for syndrome, want in expected.items():
        reset_decoder(0)
        enqueue_syndromes(0, list(syndrome), 0)
        got = get_corrections(0, 3, False)
        print(f"   syndrome {syndrome} -> {got}")
        assert got == want, (syndrome, got)

    print("4. Simulation, 1 us deadline")
    late = simulate(compiled, "62/75 us budget (answers late)", data, ancillas, 1_000)

    get_corrections = pulse.classical(
        cudaq_qec.qec.get_corrections,
        link="gpu",
        max_latency_ns=500,
    )
    fast = pulse.compile(
        qec_round,
        quantum_system=system,
        control_system=control_system,
    )
    in_time = simulate(fast, "500 ns budget (answers in time)", data, ancillas, 1_000)

    uncorrected = pulse.compile(no_correction, quantum_system=system)
    none = simulate(uncorrected, "no correction", data, ancillas)
    assert abs(late - in_time) < 1e-3
    assert late > none + 0.5
    cudaq_qec.finalize_decoders()
