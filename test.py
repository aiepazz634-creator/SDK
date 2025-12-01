# === UPDATED UI CODE WITH PER-QUBIT NOISE SUPPORT ===
import streamlit as st
import numpy as np
from qx_ir import Circuit, Op
from qx_ir.simulator import StatevectorSimulator
from qx_ir.backend import LocalBackend
from qx_ir.visualization import CircuitDrawer
from qx_ir import Program  
# -------------------------------
# Helper: get statevector safely
# -------------------------------
def get_statevector(circuit: Circuit):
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

# -----------------------------------------
# Deterministic ideal counts
# -----------------------------------------
def deterministic_counts_from_circuit(circuit: Circuit, shots: int = 1024):
    state = get_statevector(circuit)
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

    if total_counts != shots and len(counts) > 0:
        max_state = max(counts, key=counts.get)
        diff = shots - total_counts
        counts[max_state] += diff

    for i in range(2 ** n_qubits):
        bit = format(i, f"0{n_qubits}b")
        if bit not in counts:
            counts[bit] = 0

    return counts, state

# -----------------------------------------
# Apply bit-flip noise per qubit
# -----------------------------------------
def apply_noise(counts, noise_probs, shots):
    if not counts:
        return counts

    n_qubits = len(next(iter(counts.keys())))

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

    return noisy_counts

# --------------------
# Streamlit UI
# --------------------
st.set_page_config(page_title="ZenaQuantum – Deterministic Simulator", page_icon="⚛️", layout="wide")

st.markdown("""
<style>
.run-btn {
    background-color: #3b82f6 !important;
    color: white !important;
    padding: 0.7rem 1.2rem !important;
    border: none !important;
    border-radius: 6px !important;
    font-size: 16px !important;
    width: 100% !important;
    cursor: pointer !important;
}
.run-btn:hover {
    background-color: #2563eb !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

left, center, right = st.columns([1, 2, 1])

with center:
    st.markdown("""
        <h1 style='text-align: center; color: #3b82f6;'>ZenaQuantum – SDK</h1>
        <hr style='height: 2px; background-color: #3b82f6; border: none;'>
    """, unsafe_allow_html=True)

    sample_code = """from qx_ir import Circuit, Op

circuit = Circuit(n_qubits=1)
circuit.add_op(Op('h', qubits=[0]))
"""

    st.subheader("✏️ Circuit Code (Add Your Circuit Here For Testing....)")
    user_code = st.text_area("Edit your circuit code here:", value=sample_code, height=260, label_visibility="collapsed")

    shots = st.number_input("Number of Shots", min_value=1, max_value=100000, value=1024, step=1)

    backend_choice = st.selectbox("Select Backend", ["LocalBackend", "ZenaQuantum"], index=0)

    # ---------------- Noise sliders ----------------
    st.subheader("🎛️ Add Noise Per Qubit")
    noise_probs = []

    try:
        preview_env = {"Circuit": Circuit, "Op": Op}
        exec(user_code, {}, preview_env)
        n_qubits_preview = preview_env["circuit"].n_qubits if "circuit" in preview_env else 1
    except:
        n_qubits_preview = 1

    max_slider_qubits = min(n_qubits_preview, 5)

    for i in range(max_slider_qubits):
        p = st.slider(f"Noise on qubit q{i}", 0.0, 0.5, 0.0, 0.01)
        noise_probs.append(p)

    clicked = st.button("▶️ Run Circuit (Deterministic)", key="runbtn")

    st.markdown("""
        <script>
        var btn = window.parent.document.querySelector('button[kind="primary"]');
        if(btn){ btn.classList.add('run-btn'); }
        </script>
    """, unsafe_allow_html=True)

    st.markdown("---")

    if clicked:
        try:
            local_env = {"Circuit": Circuit, "Op": Op}
            exec(user_code, {}, local_env)

            if "circuit" not in local_env:
                st.error("Please Enter Your Circuit Code In Above Box")
            else:
                circuit = local_env["circuit"]

                fig = CircuitDrawer.draw_mpl(circuit, show=False)
                if fig is not None:
                    st.pyplot(fig, clear_figure=True)

                counts, state = deterministic_counts_from_circuit(circuit, shots=int(shots))

                noisy_counts = apply_noise(counts, noise_probs, shots=int(shots))

                st.success("Circuit successfully executed.")

                st.subheader("📊 Results (After Noise)")
                st.write(f"**Shots:** {int(shots)}")
                st.json(noisy_counts)

                # sim = StatevectorSimulator()
                # prog = Program(circuits=[circuit], config={"shots": int(shots)})

                # counts = sim.run(prog)   # 👈 yahan naya collapse-based code chalega
                # noisy_counts = apply_noise(counts, noise_probs, shots=int(shots))

                # st.success("Circuit successfully executed (with measurement support).")

                # st.subheader("📊 Results")
                # st.write(f"**Shots:** {int(shots)}")
                # st.json(counts)


                import pandas as pd
                import altair as alt
                df = pd.DataFrame({"state": list(noisy_counts.keys()), "count": list(noisy_counts.values())})
                chart = alt.Chart(df).mark_bar(color="#3b82f6").encode(x=alt.X("state:N", title="State"), y=alt.Y("count:Q", title="Counts")).properties(width=500, height=350)
                st.altair_chart(chart, use_container_width=True)

        except Exception as e:
            st.error(f"Error while running circuit: {e}")

# ---------------- RIGHT COLUMN: SUPPORTED GATES (MODIFIED) ----------------
with right:
    st.markdown(
        """
        <h3 style='text-align: left; color: #3b82f6; margin-top: 80px;'>
            🧩 Supported Gates
        </h3>
        """,
        unsafe_allow_html=True
    )
    
    # Gates Classification
    # single_qubit_gates = ["id", "rz", "sx", "x", "h", "t", "tdg"]
    single_qubit_gates = ["id", "h", "x", "y", "z", "t","rz","sx","tdg"]
    two_qubit_gates = ["swap", "cx","cy","cz"]

    def display_gate_list(title, gates):
        st.markdown(f"#### {title}")
        st.markdown(
            "<div style='padding: 10px; border: 2px solid #e5e7eb; "
            "border-radius: 8px; background-color: #f8fafc; margin-bottom: 15px;'>",
            unsafe_allow_html=True
        )

        for g in gates:
            st.markdown(
                f"<div style='font-size: 16px; padding: 4px 0;'>🔹 <b>{g}</b></div>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # Display separated lists
    display_gate_list("1-Qubit Gates ", single_qubit_gates)
    display_gate_list("2-Qubit Gates ", two_qubit_gates)