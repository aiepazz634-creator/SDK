"""
Simple consistency tests for:
- StatevectorSimulator (simulator.py)
- CircuitDrawer (visualization.py)

Goal:
- Ensure the SAME `circuit` object is used for both:
  - statevector -> deterministic counts
  - visualization (draw_mpl)
- And that simulator outputs match expected counts.
"""

import numpy as np

from qx_ir import Circuit, Op
from qx_ir.simulator import StatevectorSimulator
from qx_ir.visualization import CircuitDrawer


# --------------- Helper: deterministic counts from your simulator ---------------

def deterministic_counts_from_circuit(circuit: Circuit, shots: int = 1024):
    """
    Use your StatevectorSimulator to compute the statevector,
    then convert to deterministic counts (no randomness).
    """
    sim = StatevectorSimulator()

    # Try to get statevector in a robust way
    if hasattr(sim, "compute_statevector"):
        state = sim.compute_statevector(circuit)
    elif hasattr(sim, "_simulate_statevector"):
        state = sim._simulate_statevector(circuit)
    else:
        raise AttributeError("StatevectorSimulator has no statevector method.")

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

    # rounding adjustment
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


# --------------- Helper: run single test ---------------

def run_test(test_name, circuit_builder_fn, expected_counts, shots=1024):
    """
    Build circuit, draw diagram, run simulator, compare counts.
    """
    print(f"\n=== {test_name} ===")

    # 1) build circuit
    circuit = circuit_builder_fn()

    # 2) draw circuit (ensure no crash, same circuit used for both)
    try:
        fig = CircuitDrawer.draw_mpl(circuit, show=False)
        print("Diagram: OK (draw_mpl succeeded)")
    except Exception as e:
        print(f"Diagram: FAILED with error: {e}")
        return

    # 3) run simulator deterministically
    counts = deterministic_counts_from_circuit(circuit, shots=shots)
    print("Simulator counts:", counts)

    # 4) compare with expected counts
    #    we compare only non-zero expected entries strictly;
    #    and check that others are 0.
    passed = True

    for bit, exp_val in expected_counts.items():
        got_val = counts.get(bit, 0)
        if got_val != exp_val:
            print(f"  MISMATCH for state {bit}: expected {exp_val}, got {got_val}")
            passed = False

    # also check no unexpected non-zero states
    for bit, got_val in counts.items():
        if bit not in expected_counts and got_val != 0:
            print(f"  EXTRA non-zero state {bit}: got {got_val}, expected 0")
            passed = False

    if passed:
        print(f"{test_name}: ✅ PASS")
    else:
        print(f"{test_name}: ❌ FAIL")


# --------------- Test builders ---------------

def build_test1_single_qubit():
    """
    Test-1: Single-qubit H-Rz(π)-H == X
    Final state should be |1>.
    """
    circuit = Circuit(n_qubits=1)
    circuit.add_op(Op('h', qubits=[0]))
    circuit.add_op(Op('rz', qubits=[0], params=[3.14159]))  # ~π
    circuit.add_op(Op('h', qubits=[0]))
    return circuit


def build_test2_bell_with_phases():
    """
    Test-2: 2-qubit Bell + Z + CZ phase, should still be |00>, |11> 50/50.
    """
    circuit = Circuit(n_qubits=2)
    circuit.add_op(Op('h', qubits=[0]))
    circuit.add_op(Op('cx', qubits=[0, 1]))
    circuit.add_op(Op('z', qubits=[0]))
    circuit.add_op(Op('cz', qubits=[0, 1]))
    return circuit


def build_test3_three_qubit_mesh():
    """
    Test-3: 3-qubit mesh using X, H, swap, cx, cy, cz.
    Final state should have only |110> and |111> with 50/50.
    """
    circuit = Circuit(n_qubits=3)

    # |000> -> |001>
    circuit.add_op(Op('x', qubits=[2]))
    # H on q0: (|001> + |101>)/√2
    circuit.add_op(Op('h', qubits=[0]))
    # swap q0 <-> q2: (|100> + |101>)/√2
    circuit.add_op(Op('swap', qubits=[0, 2]))
    # cx q0->q1: (|110> + |111>)/√2
    circuit.add_op(Op('cx', qubits=[0, 1]))
    # cy q1->q2, cz q0->q2: only phases on |110>, |111>, probs same
    circuit.add_op(Op('cy', qubits=[1, 2]))
    circuit.add_op(Op('cz', qubits=[0, 2]))

    return circuit


if __name__ == "__main__":
    SHOTS = 1024

    # Test 1: Single-qubit H-Rz(π)-H == X → |1>
    expected_1 = {
        "1": SHOTS,
        "0": 0,
    }
    run_test("Test-1: Single-qubit H-Rz-H == X", build_test1_single_qubit, expected_1, shots=SHOTS)

    # Test 2: Bell + phases → |00>, |11> only
    expected_2 = {
        "00": SHOTS // 2,
        "11": SHOTS // 2,
        "01": 0,
        "10": 0,
    }
    run_test("Test-2: Bell + Z + CZ phases", build_test2_bell_with_phases, expected_2, shots=SHOTS)

    # Test 3: 3-qubit mesh → |110>, |111> only
    expected_3 = {
        "110": SHOTS // 2,
        "111": SHOTS // 2,
        "000": 0,
        "001": 0,
        "010": 0,
        "011": 0,
        "100": 0,
        "101": 0,
    }
    run_test("Test-3: 3-qubit mesh (swap, cx, cy, cz)", build_test3_three_qubit_mesh, expected_3, shots=SHOTS)
