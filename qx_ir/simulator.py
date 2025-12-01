import numpy as np
from collections import Counter
from .core import Circuit, Program

class StatevectorSimulator:
    """
    Minimal state-vector simulator for QX-IR circuits.

    - Agar circuit me koi 'measure' gate NA ho:
        -> ek dafa final statevector nikalta hai
        -> us se probabilities bana ke shots sample karta hai
        -> fast, collapse-free behavior (jaise pehle tha)

    - Agar circuit me 'measure' gate ho:
        -> per-shot simulation chalti hai
        -> gate-by-gate apply hota hai
        -> 'measure' par sampling + collapse hota hai
        -> next gates collapsed state par run hote hain
    """

    GATE_MAP = {
        'h': np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        'x': np.array([[0, 1], [1, 0]]),
        'y': np.array([[0, -1j], [1j, 0]]),
        'z': np.array([[1, 0], [0, -1]]),
        't': np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]]),
        'tdg': np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]]),
        'sx': 0.5 * np.array([
            [1 + 1j, 1 - 1j],
            [1 - 1j, 1 + 1j]
        ]),
        'id': np.eye(2, dtype=complex),
    }

    def run(self, program: Program, noise_model=None):
        """Run a program and return measurement counts."""
        if not program.circuits:
            return {}

        circuit = program.circuits[0]
        shots = program.config.get('shots', 1024)

        # check: is there any explicit measure in circuit?
        has_measure = any(op.name == 'measure' for op in circuit.instructions)

        if has_measure:
            # full collapse-based per-shot simulation
            counts = self._run_with_measurement(circuit, shots)
        else:
            # OLD behavior: single statevector + sampling
            final_state = self._simulate_statevector(circuit)
            probabilities = np.abs(final_state) ** 2
            n_qubits = circuit.n_qubits
            basis_states = [format(i, f'0{n_qubits}b') for i in range(2**n_qubits)]
            measured_outcomes = np.random.choice(
                basis_states, size=shots, p=probabilities
            )
            counts = Counter(measured_outcomes)

        if noise_model:
            # future: noise model apply karna ho to yahan karein
            pass

        return dict(counts)

    def _run_with_measurement(self, circuit: Circuit, shots: int):
        """
        Agar circuit me 'measure' gate ho, to yeh per-shot
        collapse-based simulation run karta hai.

        - Har shot:
            state = |0...0>
            har op apply karo:
                gate -> unitary apply
                measure -> sampling + collapse, last_meas update
        - Shot ke end par last_meas ko counts me add karte hain.
        """
        n_qubits = circuit.n_qubits
        dim = 2 ** n_qubits
        counts = Counter()

        for _ in range(shots):
            # start from |00...0>
            state = np.zeros(dim, dtype=complex)
            state[0] = 1.0
            last_meas = None

            for op in circuit.instructions:
                name = op.name

                # measurement op: collapse full register
                if name == 'measure':
                    state, bitstring = self._measure_all_qubits(state, n_qubits)
                    last_meas = bitstring
                    # NOTE: agar tum partial-qubit measurement chaho,
                    # to advanced collapse logic likhna padega.
                    continue

                # otherwise, same gate logic as _simulate_statevector (without measure)
                match name:
                    # 1-qubit gates from GATE_MAP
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

                    # CY
                    case 'cy':
                        control_qubit, target_qubit = op.qubits
                        op_matrix = self._construct_cy(control_qubit, target_qubit, n_qubits)
                        state = op_matrix @ state

                    # CZ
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

                    case _:
                        print(f"Warning: Operation '{name}' is not supported by the simulator and will be ignored.")

            # agar circuit me measure tha, par kisi reason se last_meas None raha
            # (e.g. measure end me na ho) to fallback: final state ko measure kar lo
            if last_meas is None:
                state, last_meas = self._measure_all_qubits(state, n_qubits)

            counts[last_meas] += 1

        return counts

    def _measure_all_qubits(self, state: np.ndarray, n_qubits: int):
        """
        Full-register measurement:
        - probs = |amp|^2
        - ek index sample karo
        - collapse state: sirf us index par 1, baqi 0
        - bitstring return karo
        """
        probs = np.abs(state) ** 2
        probs = probs / np.sum(probs)  # normalize just in case

        dim = 2 ** n_qubits
        if len(probs) != dim:
            raise ValueError("State dimension does not match number of qubits in measurement.")

        # sample one outcome
        idx = np.random.choice(np.arange(dim), p=probs)
        bitstring = format(idx, f'0{n_qubits}b')

        # collapse
        new_state = np.zeros_like(state)
        new_state[idx] = 1.0 + 0j

        return new_state, bitstring

    def _simulate_statevector(self, circuit: Circuit):
        """Simulate the circuit and return the final state vector (no collapse)."""
        n_qubits = circuit.n_qubits
        state = np.zeros(2**n_qubits, dtype=complex)
        state[0] = 1

        for op in circuit.instructions:
            name = op.name

            match name:
                # 1-qubit gates from GATE_MAP (h, x, y, z, t, tdg, sx, id...)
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

                # CY
                case 'cy':
                    control_qubit, target_qubit = op.qubits
                    op_matrix = self._construct_cy(control_qubit, target_qubit, n_qubits)
                    state = op_matrix @ state

                # CZ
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

                # measure: yahan ignore, kyunki collapse-based path _run_with_measurement me handle hota hai
                case 'measure':
                    pass

                case _:
                    print(f"Warning: Operation '{name}' is not supported by the simulator and will be ignored.")

        return state

    def _construct_operator(self, gate_matrix, target_qubit, n_qubits):
        """Construct the n-qubit operator for a single-qubit gate."""
        op_matrix = np.identity(1, dtype=complex)
        for qubit in range(n_qubits):
            if qubit == target_qubit:
                op_matrix = np.kron(op_matrix, gate_matrix)
            else:
                op_matrix = np.kron(op_matrix, np.identity(2, dtype=complex))
        return op_matrix

    def _construct_cnot(self, control_qubit, target_qubit, n_qubits):
        """Construct the n-qubit CNOT operator."""
        dim = 2 ** n_qubits
        cnot = np.zeros((dim, dim), dtype=complex)
        for i in range(dim):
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
        """Construct the n-qubit controlled-Y operator."""
        dim = 2 ** n_qubits
        cy = np.zeros((dim, dim), dtype=complex)
        for i in range(dim):
            binary_i = format(i, f'0{n_qubits}b')
            if binary_i[control_qubit] == '1':
                # Y on target
                binary_list = list(binary_i)
                tgt_val = binary_i[target_qubit]
                if tgt_val == '0':
                    # |0> -> i|1>
                    binary_list[target_qubit] = '1'
                    j = int("".join(binary_list), 2)
                    cy[j, i] = 1j
                else:
                    # |1> -> -i|0>
                    binary_list[target_qubit] = '0'
                    j = int("".join(binary_list), 2)
                    cy[j, i] = -1j
            else:
                cy[i, i] = 1
        return cy

    def _construct_cz(self, control_qubit, target_qubit, n_qubits):
        """Construct the n-qubit controlled-Z operator."""
        dim = 2 ** n_qubits
        cz = np.zeros((dim, dim), dtype=complex)
        for i in range(dim):
            binary_i = format(i, f'0{n_qubits}b')
            if binary_i[control_qubit] == '1' and binary_i[target_qubit] == '1':
                cz[i, i] = -1
            else:
                cz[i, i] = 1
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
