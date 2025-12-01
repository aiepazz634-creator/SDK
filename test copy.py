import numpy as np
from qx_ir import Circuit, Op
from qx_ir.simulator import StatevectorSimulator
from qx_ir.backend import LocalBackend


def build_circuit():
    """
    Yahan tum apna circuit banate ho.
    Is example me: 3 qubits, q2 = X, q0 = X, q1 = H
    """
    circuit = Circuit(n_qubits=1)

    # circuit.add_op(Op('x', qubits=[2]))  # q2: |0> -> |1>
    circuit.add_op(Op('h', qubits=[0]))  # q0: |0> -> |1>
    # circuit.add_op(Op('h', qubits=[1]))  # q1: |0> -> (|0>+|1>)/sqrt(2)

    return circuit


def get_statevector(circuit: Circuit):
    """
    Statevector nikalne ka generic tareeqa (tumhare qx_ir version ke hisaab se).
    """
    backend = LocalBackend()
    if hasattr(backend, "get_statevector"):
        return backend.get_statevector(circuit)

    sim = StatevectorSimulator()
    if hasattr(sim, "compute_statevector"):
        return sim.compute_statevector(circuit)
    elif hasattr(sim, "_simulate_statevector"):
        return sim._simulate_statevector(circuit)
    else:
        raise AttributeError("StatevectorSimulator me statevector method nahi mila.")


def run_circuit_deterministic(shots: int = 1024):
    circuit = build_circuit()

    # 1) Full statevector
    state = get_statevector(circuit)  # array of complex amplitudes

    # 2) Qubits count = log2(len(state))
    n_amplitudes = len(state)
    n_qubits = int(round(np.log2(n_amplitudes)))

    counts = {}
    total_counts = 0

    # 3) Har basis state ke liye probability & counts
    for idx, amp in enumerate(state):
        prob = abs(amp) ** 2
        if prob < 1e-12:
            # very small ~0 probabilities skip kar sakte ho
            continue

        bitstring = format(idx, f"0{n_qubits}b")  # e.g. 3 -> "011" (for 3 qubits)
        c = int(round(prob * shots))
        counts[bitstring] = c
        total_counts += c

    # OPTIONAL: agar rounding se total mismatch ho jaye, adjust kar sakte ho
    if total_counts != shots and len(counts) > 0:
        # jis state ki prob max hai, us par difference adjust kar do
        max_state = max(counts, key=counts.get)
        diff = shots - total_counts
        counts[max_state] += diff

    print("===================================")
    # print(f"n_qubits = {n_qubits}")
    # print(f"len(statevector) = {n_amplitudes}")
    # print(f"Shots (logical) = {shots}")
    # print("Deterministic counts (all basis states):")
    print(counts)
    print("===================================")


if __name__ == "__main__":
    run_circuit_deterministic(shots=1024)
