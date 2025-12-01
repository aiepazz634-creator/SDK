from qx_ir.core import Circuit, Op, Program
from qx_ir.simulator import StatevectorSimulator
from qx_ir.backend import LocalBackend

def run_quantum_circuit(num_shots=1024):
    """
    Run a quantum circuit with 4 qubits
    Step 1: Initialize qubit 2 to |1⟩ using X gate
    Step 2: Apply Y gate on qubit 2
    Step 3: Apply H gate on qubit 2
    """
    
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
    
    return result.get_counts()

if __name__ == "__main__":
    # Test with different shot counts
    shot_counts = [100, 500, 1024, 2048]
    
    for shots in shot_counts:
        print(f"\nRunning with {shots} shots:")
        results = run_quantum_circuit(shots)
        print(f"Results: {results}")
        
        # Show the most frequent result
        if results:
            most_common = max(results.items(), key=lambda x: x[1])
            percentage = (most_common[1] / shots) * 100
            print(f"Most common state: {most_common[0]} ({percentage:.2f}%)")
        else:
            print("No results obtained")
