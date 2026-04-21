import stim
import numpy as np
import pymatching
import matplotlib.pyplot as plt
from empirical_storm_estimator import estimate_p_storm_marginal


def simulate_surface_code(d, a, b, theta, num_shots, p_base=0.001):
    rounds = 3 * d
    
    # Generate baseline circuit
    baseline_circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x", 
        distance=d, 
        rounds=rounds, 
        after_clifford_depolarization=p_base, 
        before_measure_flip_probability=p_base, 
        after_reset_flip_probability=p_base, 
        before_round_data_depolarization=p_base
    )
    p_marginal = estimate_p_storm_marginal(d=d, a=a, b=b, theta=theta)
    decoder_circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x", 
        distance=d, 
        rounds=rounds, 
        after_clifford_depolarization=p_base,         # Keep at baseline
        before_measure_flip_probability=p_base,       # Keep at baseline
        after_reset_flip_probability=p_base,          # Keep at baseline
        before_round_data_depolarization=p_base + p_marginal # Inflate here!
    )
    
    dem = decoder_circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    instructions = list(baseline_circuit.flattened())

    # Calculate ticks per round from the repeat block
    ticks_per_round = 1
    for inst in baseline_circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            ticks_per_round = max(1, sum(1 for inner_inst in inst.body_copy() if inner_inst.name == "TICK"))
            break

    sim = stim.FlipSimulator(batch_size=num_shots)
    hmm_states = np.zeros((num_shots, baseline_circuit.num_qubits), dtype=int)

    # ==========================================
    # SPATIAL PREP: Adjacency Matrix & Coloring
    # ==========================================
    coords = baseline_circuit.get_final_qubit_coordinates()
    num_q = baseline_circuit.num_qubits

    # 1. Build Adjacency Matrix
    adj_matrix = np.zeros((num_q, num_q), dtype=int)
    for i in range(num_q):
        p1 = coords.get(i, (0, 0))
        for j in range(i + 1, num_q):
            p2 = coords.get(j, (0, 0))
            if 0.5 < np.hypot(p1[0]-p2[0], p1[1]-p2[1]) < 1.5:
                adj_matrix[i, j] = 1
                adj_matrix[j, i] = 1

    # 2. Paint Checkerboard (0=Red, 1=Black)
    colors = np.full(num_q, -1)
    for start_node in range(num_q):
        if colors[start_node] == -1:
            queue = [start_node]
            colors[start_node] = 0
            for node in queue:  # Python dynamically evaluates this growing list
                for neighbor in np.where(adj_matrix[node] == 1)[0]:
                    if colors[neighbor] == -1:
                        colors[neighbor] = 1 - colors[node]
                        queue.append(neighbor)

    red_mask = (colors == 0)
    black_mask = (colors == 1)
    # ==========================================

    tick_counter = 0
    for inst in instructions:
        sim.do(inst)
        if inst.name == "TICK":
            tick_counter += 1
            if tick_counter % ticks_per_round == 0:
                rands = np.random.random((num_shots, baseline_circuit.num_qubits))
                to_storm = (hmm_states == 0) & (rands < a)
                to_calm = (hmm_states == 1) & (rands < b)
                hmm_states[to_storm] = 1
                hmm_states[to_calm] = 0
                
                # ==========================================
                # SPATIAL EXECUTION: QCA / PCA Update
                # ==========================================
                
                # 1. PCA Half-Step (Black)
                # Dot product counts neighbors for ALL universes and ALL qubits instantly
                k_all = hmm_states.dot(adj_matrix) 
                
                # Roll dice against sin^2(k * theta)
                flip_mask = np.random.random((num_shots, num_q)) < np.sin(k_all * theta)**2
                
                # Apply flips ONLY to the black columns
                hmm_states[:, black_mask] ^= flip_mask[:, black_mask]

                # 2. PCA Half-Step (Red)
                # Recalculate neighbors (it will now see the updated black qubits)
                k_all = hmm_states.dot(adj_matrix) 
                
                flip_mask = np.random.random((num_shots, num_q)) < np.sin(k_all * theta)**2
                
                # Apply flips ONLY to the red columns
                hmm_states[:, red_mask] ^= flip_mask[:, red_mask]
                # ==========================================

                for q in range(baseline_circuit.num_qubits):
                    storm_indices = np.where(hmm_states[:, q] == 1)[0]
                    if len(storm_indices) > 0:
                        paulis = np.random.choice(["X", "Y", "Z"], size=len(storm_indices))
                        for pt, inst_idx in zip(paulis, storm_indices):
                            sim.set_pauli_flip(pt, qubit_index=q, instance_index=int(inst_idx))

    
        _, _, _, ds, os = sim.to_numpy(
        transpose=False,
        bit_packed=False,
        output_measure_flips=True,
        output_detector_flips=True,
        output_observable_flips=True
    )

    if ds.shape[0] != num_shots:
        ds = ds.T
        os = os.T
    
    predictions = matching.decode_batch(ds)
    return predictions, os


if __name__ == "__main__":
    distances = [3, 5, 7, 9]
    thetas = np.array([0.15, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34]) * np.pi
    num_shots = 20000
    a, b = 0.0001, 0.5

    results = np.zeros((len(distances), len(thetas)))

    # 2. Run Simulations
    print(f"Simulating {len(distances) * len(thetas)} points...")
    for i, d in enumerate(distances):
        for j, theta in enumerate(thetas):
            preds, obs = simulate_surface_code(d, a, b, theta, num_shots, p_base=0.005)
            logical_errors = np.sum(preds.flatten() != obs.flatten())
            # Normalize: Probability of error / number of rounds
            results[i, j] = (logical_errors / num_shots) / (3 * d)
        print(f"Finished distance d={d}")

    # 3. Create Plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Plot (a): Error rate vs Theta
    colors_d = plt.cm.tab10(np.linspace(0, 1, len(distances)))
    for i, d in enumerate(distances):
        ax1.plot(thetas/np.pi, results[i, :], 'o-', color=colors_d[i], label=f'$d = {d}$')

    ax1.set_yscale('log')
    ax1.set_xlabel(r'Controlled-rotation angle, $\theta$')
    ax1.set_ylabel('Logical error rate (per round)')
    ax1.set_xticks([0.2, 0.3, 0.4, 0.5])
    ax1.set_xticklabels([r'$0.2\pi$', r'$0.3\pi$', r'$0.4\pi$', r'$0.5\pi$'])
    ax1.legend(loc='lower right')
    ax1.set_title("(a)", loc='left', fontweight='bold')

    # Plot (b): Error rate vs Distance
    colors_theta = plt.cm.turbo(np.linspace(0, 1, len(thetas)))
    for j, theta in enumerate(thetas):
        label = rf"$\theta = {theta/np.pi:.2f}\pi$"
        ax2.plot(distances, results[:, j], 'o--', color=colors_theta[j], label=label)

    ax2.set_yscale('log')
    ax2.set_xlabel('Code distance, $d$')
    ax2.set_xticks(distances)
    ax2.legend(fontsize='x-small', ncol=2, loc='lower left')
    ax2.set_title("(b)", loc='left', fontweight='bold')

    plt.tight_layout()
    plt.savefig("logical_error_plots.png", dpi=300)
    plt.show()