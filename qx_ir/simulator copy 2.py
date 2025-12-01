import numpy as np
from collections import Counter
from .core import Circuit, Program

class StatevectorSimulator:
    """
    Minimal state-vector simulator for QX-IR circuits.
    """
    GATE_MAP = {
        'h': np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        'x': np.array([[0, 1], [1, 0]]),
        'y':  np.array([[0, -1j],[1j, 0]]),
        'z':  np.array([[1, 0],[0, -1]]),
        't': np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]]),
        'tdg': np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]]),
        'sx': 0.5 * np.array([
            [1 + 1j, 1 - 1j],
            [1 - 1j, 1 + 1j]
        ]),
    }

    def run(self, program: Program, noise_model=None):
        """Run a program and return measurement counts."""
        if not program.circuits:
            return {}
        circuit = program.circuits[0]
        shots = program.config.get('shots', 1024)

        final_state = self._simulate_statevector(circuit)

        probabilities = np.abs(final_state)**2
        basis_states = [format(i, f'0{circuit.n_qubits}b') for i in range(2**circuit.n_qubits)]
        measured_outcomes = np.random.choice(basis_states, size=shots, p=probabilities)
        counts = Counter(measured_outcomes)

        if noise_model:
            pass

        return dict(counts)

    def _simulate_statevector(self, circuit: Circuit):
        """Simulate the circuit and return the final state vector."""
        n_qubits = circuit.n_qubits
        state = np.zeros(2**n_qubits, dtype=complex)
        state[0] = 1

        for op in circuit.instructions:
            name = op.name

            match name:
                # 1-qubit gates from GATE_MAP (h, x, t, tdg, sx, ...)
                case gate_name if gate_name in self.GATE_MAP:
                    gate_matrix = self.GATE_MAP[gate_name]
                    target_qubit = op.qubits[0]
                    op_matrix = self._construct_operator(gate_matrix, target_qubit, n_qubits)
                    state = op_matrix @ state

                # CNOT
                case 'cx':
                    control_qubit, target_qubit = op.qubits
                    op_matrix = self._construct_cnot(control_qubit, target_qubit, n_qubits)
                    state = op_matrix @ state

                # CY (controlled-Y)
                case 'cy':
                    control_qubit, target_qubit = op.qubits
                    op_matrix = self._construct_cy(control_qubit, target_qubit, n_qubits)
                    state = op_matrix @ state

                # CZ (controlled-Z)
                case 'cz':
                    control_qubit, target_qubit = op.qubits
                    op_matrix = self._construct_cz(control_qubit, target_qubit, n_qubits)
                    state = op_matrix @ state

                # SWAP
                case 'swap':
                    q0, q1 = op.qubits
                    op_matrix = self._construct_swap(q0, q1, n_qubits)
                    state = op_matrix @ state

                # Rz(θ)
                case 'rz':
                    theta = op.params[0]
                    gate_matrix = np.array([
                        [1, 0],
                        [0, np.exp(1j * theta)]
                    ])
                    target_qubit = op.qubits[0]
                    op_matrix = self._construct_operator(gate_matrix, target_qubit, n_qubits)
                    state = op_matrix @ state

                # measure: ignore here, handled in run()
                case 'measure':
                    pass

                # unsupported
                case _:
                    print(f"Warning: Operation '{op.name}' is not supported by the simulator and will be ignored.")

        return state

    def _construct_operator(self, gate_matrix, target_qubit, n_qubits):
        """Construct the n-qubit operator for a single-qubit gate."""
        op_matrix = np.identity(1)
        for qubit in range(n_qubits):
            if qubit == target_qubit:
                op_matrix = np.kron(op_matrix, gate_matrix)
            else:
                op_matrix = np.kron(op_matrix, np.identity(2))
        return op_matrix

    def _construct_cnot(self, control_qubit, target_qubit, n_qubits):
        """Construct the n-qubit CNOT operator."""
        cnot = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)
        for i in range(2**n_qubits):
            binary_i = format(i, f'0{n_qubits}b')
            if binary_i[control_qubit] == '1':
                binary_j_list = list(binary_i)
                binary_j_list[target_qubit] = '0' if binary_i[target_qubit] == '1' else '1'
                j = int("".join(binary_j_list), 2)
                cnot[j, i] = 1
            else:
                cnot[i, i] = 1
        return cnot

    def _construct_cy(self, control_qubit, target_qubit, n_qubits):
        """
        Construct the n-qubit controlled-Y operator.

        If control = 0 -> identity
        If control = 1 -> apply Y on target:
            Y|0> =  i|1>
            Y|1> = -i|0>
        """
        dim = 2 ** n_qubits
        cy = np.zeros((dim, dim), dtype=complex)

        for i in range(dim):
            bits = list(format(i, f'0{n_qubits}b'))
            c = bits[control_qubit]
            t = bits[target_qubit]

            if c == '0':
                # control 0 -> no change
                cy[i, i] = 1
            else:
                # control 1 -> apply Y on target
                bits_flipped = bits.copy()
                if t == '0':
                    # |... c=1, t=0 ...> -> i * |... c=1, t=1 ...>
                    bits_flipped[target_qubit] = '1'
                    j = int("".join(bits_flipped), 2)
                    cy[j, i] = 1j
                else:
                    # |... c=1, t=1 ...> -> -i * |... c=1, t=0 ...>
                    bits_flipped[target_qubit] = '0'
                    j = int("".join(bits_flipped), 2)
                    cy[j, i] = -1j

        return cy

    def _construct_cz(self, control_qubit, target_qubit, n_qubits):
        """
        Construct the n-qubit controlled-Z operator.

        If control = 0 or target = 0 -> identity
        If control = 1 and target = 1 -> phase -1
        """
        dim = 2 ** n_qubits
        cz = np.identity(dim, dtype=complex)

        for i in range(dim):
            bits = list(format(i, f'0{n_qubits}b'))
            c = bits[control_qubit]
            t = bits[target_qubit]

            if c == '1' and t == '1':
                cz[i, i] = -1

        return cz

    def _construct_swap(self, q0, q1, n_qubits):
        """Construct full SWAP operator for the 2-qubit SWAP gate."""
        dim = 2 ** n_qubits
        swap_matrix = np.zeros((dim, dim), dtype=complex)

        for i in range(dim):
            bits = list(format(i, f'0{n_qubits}b'))
            bits_swapped = bits.copy()
            bits_swapped[q0], bits_swapped[q1] = bits_swapped[q1], bits_swapped[q0]
            j = int("".join(bits_swapped), 2)
            swap_matrix[j, i] = 1

        return swap_matrix
