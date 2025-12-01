from qx_ir.core import Circuit, Op, Program
from qx_ir.simulator import StatevectorSimulator
from qx_ir.backend import LocalBackend

# Create circuit with 4 qubits
circuit = Circuit(n_qubits=4)

# Step 1: make |1⟩
circuit.add_op(Op('x', [2]))      # |0⟩ → |1⟩

# Step 2: apply Y gate on |1⟩  
circuit.add_op(Op('y', [2]))      # |1⟩ → -i|0⟩

# Step 3: apply H gate on |1⟩
circuit.add_op(Op('h', [2]))       

# Create a program with the circuit
program = Program()
program.add_circuit(circuit)

# Backend setup
backend = LocalBackend()

# Run the circuit
job = backend.submit(program)
result = job.result()

print("Quantum Circuit Results:")
counts = result.get_counts()
print(f"Counts: {counts}")

# Show detailed results
if counts:
    total_shots = sum(counts.values())
    print(f"\nTotal shots: {total_shots}")
    print("\nMeasurement probabilities:")
    for state, count in counts.items():
        probability = (count / total_shots) * 100
        print(f"State |{state}⟩: {count} shots ({probability:.2f}%)")
else:
    print("No results obtained")
