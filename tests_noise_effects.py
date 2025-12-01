"""
Noise tests for your QX-IR SDK.

This script:
- builds some standard circuits,
- computes ideal deterministic counts (from statevector),
- applies per-qubit bit-flip noise,
- prints BOTH: ideal + noisy counts.

Run:
    python tests_noise_effects.py
"""

import numpy as np
from qx_ir import Circuit, Op
from qx_ir.simulator import StatevectorSimulator


# -----------------------------------------
# Deterministic counts from your simulator
# -----------------------------------------
def deterministic_counts_from_circuit(circuit: Circuit, shots: int = 1024):
    sim = StatevectorSimulator()

    # robust statevector extraction (same style as before)
    if hasattr(sim, "compute_statevector"):
        state = sim.compute_statevector(circuit)
    elif hasattr(sim, "_simulate_statevector"):
        state = sim._simulate_statevector(circuit)
    else:
        raise AttributeError("StatevectorSimulator me statevector method nahi mila.")

    n_amplitudes = len(state)
    n_qubits = int(round(np.log2(n_amplitudes)))

    counts = {}
    total_counts = 0

    for idx, amp in enumerate(state):
        prob = abs(amp) ** 2
        if prob < 1e-12:
            continue

        bitstring = format(idx, f"0{n_qubits}b")
        c = int(round(prob * shots))
        counts[bitstring] = c
        total_counts += c

    # rounding adjust
    if total_counts != shots and len(counts) > 0:
        max_state = max(counts, key=counts.get)
        diff = shots - total_counts
        counts[max_state] += diff

    # ensure all basis states appear (even with 0)
    for i in range(2 ** n_qubits):
        bit = format(i, f"0{n_qubits}b")
        if bit not in counts:
            counts[bit] = 0

    return counts


# -----------------------------------------
# Bit-flip noise model
# -----------------------------------------
def apply_noise(counts, noise_probs, shots):
    """
    Bit-flip noise per qubit.

    noise_probs: list of p for each qubit index:
                 p_i = probability to flip that qubit in one shot.
    """
    if not counts:
        return counts

    n_qubits = len(next(iter(counts.keys())))

    # expand counts into a list of bitstrings (length = shots)
    outcomes = []
    for bitstring, c in counts.items():
        outcomes.extend([bitstring] * c)

    outcomes = np.array(outcomes)
    noisy_outcomes = []

    for bitstring in outcomes:
        bits = list(bitstring)
        for i in range(min(len(noise_probs), n_qubits)):
            p = noise_probs[i]
            if p > 0 and np.random.rand() < p:
                bits[i] = '1' if bits[i] == '0' else '0'
        noisy_outcomes.append(''.join(bits))

    noisy_counts = {}
    for b in noisy_outcomes:
        noisy_counts[b] = noisy_counts.get(b, 0) + 1

    # ensure all basis states in final dict
    for i in range(2 ** n_qubits):
        bit = format(i, f"0{n_qubits}b")
        if bit not in noisy_counts:
            noisy_counts[bit] = 0

    return noisy_counts


# -----------------------------------------
# Circuit builders
# -----------------------------------------
def build_single_h():
    """
    1-qubit: H on |0>.
    Ideal: 50/50 superposition.
    """
    circuit = Circuit(n_qubits=1)
    circuit.add_op(Op('h', qubits=[0]))
    return circuit


def build_bell_state():
    """
    2-qubit Bell: H on q0, CX q0->q1.
    Ideal: 50% |00>, 50% |11>.
    """
    circuit = Circuit(n_qubits=2)
    circuit.add_op(Op('h', qubits=[0]))
    circuit.add_op(Op('cx', qubits=[0, 1]))
    return circuit


def build_ghz_3():
    """
    3-qubit GHZ: H on q0, CX q0->q1, CX q1->q2.
    Ideal: 50% |000>, 50% |111>.
    """
    circuit = Circuit(n_qubits=3)
    circuit.add_op(Op('h', qubits=[0]))
    circuit.add_op(Op('cx', qubits=[0, 1]))
    circuit.add_op(Op('cx', qubits=[1, 2]))
    return circuit


# -----------------------------------------
# Test runner
# -----------------------------------------
def run_noise_test(test_name, build_fn, noise_probs, shots=1024):
    print(f"\n==============================")
    print(f"{test_name}")
    print(f"Noise probs (per qubit): {noise_probs}")
    print(f"Shots: {shots}")
    print(f"==============================")

    circuit = build_fn()

    # ideal (no noise)
    ideal_counts = deterministic_counts_from_circuit(circuit, shots=shots)
    print("\nIdeal deterministic counts:")
    print(ideal_counts)

    # noisy
    noisy_counts = apply_noise(ideal_counts, noise_probs, shots=shots)
    print("\nNoisy counts (after bit-flip noise):")
    print(noisy_counts)


if __name__ == "__main__":
    SHOTS = 1024

    # 1) Single H test
    #   - no noise
    run_noise_test(
        "Test-1: Single-qubit H – no noise",
        build_single_h,
        noise_probs=[0.0],   # q0
        shots=SHOTS
    )

    #   - with noise on q0
    run_noise_test(
        "Test-1: Single-qubit H – 20% noise on q0",
        build_single_h,
        noise_probs=[0.2],   # q0 noise = 0.2
        shots=SHOTS
    )

    # 2) Bell state test
    #   - no noise
    run_noise_test(
        "Test-2: Bell state – no noise",
        build_bell_state,
        noise_probs=[0.0, 0.0],
        shots=SHOTS
    )

    #   - noise only on q1
    run_noise_test(
        "Test-2: Bell state – 10% noise on q1",
        build_bell_state,
        noise_probs=[0.0, 0.1],
        shots=SHOTS
    )

    # 3) 3-qubit GHZ test
    #   - no noise
    run_noise_test(
        "Test-3: GHZ(3) – no noise",
        build_ghz_3,
        noise_probs=[0.0, 0.0, 0.0],
        shots=SHOTS
    )

    #   - noise on all 3 qubits
    run_noise_test(
        "Test-3: GHZ(3) – 5%, 10%, 15% noise",
        build_ghz_3,
        noise_probs=[0.05, 0.10, 0.15],
        shots=SHOTS
    )
