import stim
import numpy as np

def estimate_p_storm_marginal(d, a, b, theta, burn_in_cycles=10000, sample_cycles=5000, num_shots=100):
    """
    Empirically estimates the average marginal storm probability for the 2D QCA model.
    
    Args:
        d: Surface code distance.
        a: Probability of Calm -> Storm (e.g., 1e-4).
        b: Probability of Storm -> Calm (e.g., 0.5).
        theta: Spatial coupling parameter (e.g., 0.35 * np.pi).
        burn_in_cycles: Number of cycles to run before taking measurements.
        sample_cycles: Number of cycles to average over after burn-in.
        num_shots: Number of parallel universes to average across for faster convergence.
        
    Returns:
        p_marginal: The empirical average probability that a qubit is in a storm.
    """
    print(f"Estimating marginal error rate for d={d}, theta={theta/np.pi:.3f}π...")
    
    # ==========================================
    # 1. SPATIAL PREP: Map the 2D Grid
    # ==========================================
    # We only need 1 round to generate the grid map
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=1)
    coords = circuit.get_final_qubit_coordinates()
    num_q = circuit.num_qubits

    adj_matrix = np.zeros((num_q, num_q), dtype=int)
    for i in range(num_q):
        p1 = coords.get(i, (0, 0))
        for j in range(i + 1, num_q):
            p2 = coords.get(j, (0, 0))
            if 0.5 < np.hypot(p1[0]-p2[0], p1[1]-p2[1]) < 1.5:
                adj_matrix[i, j] = 1
                adj_matrix[j, i] = 1

    colors = np.full(num_q, -1)
    for start_node in range(num_q):
        if colors[start_node] == -1:
            queue = [start_node]
            colors[start_node] = 0
            for node in queue: 
                for neighbor in np.where(adj_matrix[node] == 1)[0]:
                    if colors[neighbor] == -1:
                        colors[neighbor] = 1 - colors[node]
                        queue.append(neighbor)

    red_mask = (colors == 0)
    black_mask = (colors == 1)

    # ==========================================
    # 2. RUN THE CELLULAR AUTOMATON
    # ==========================================
    # The paper explicitly states the bath is initialized in all-zeros (Calm)
    hmm_states = np.zeros((num_shots, num_q), dtype=int)
    
    total_density = 0.0
    total_samples = 0

    total_cycles = burn_in_cycles + sample_cycles
    
    for cycle in range(total_cycles):
        # --- 1. Storm Update (Temporal) ---
        rands = np.random.random((num_shots, num_q))
        to_storm = (hmm_states == 0) & (rands < a)
        to_calm = (hmm_states == 1) & (rands < b)
        hmm_states[to_storm] = 1
        hmm_states[to_calm] = 0

        # --- 2. PCA Half-Step (Black) ---
        k_all = hmm_states.dot(adj_matrix) 
        flip_mask = np.random.random((num_shots, num_q)) < np.sin(k_all * theta)**2
        hmm_states[:, black_mask] ^= flip_mask[:, black_mask]

        # --- 3. PCA Half-Step (Red) ---
        k_all = hmm_states.dot(adj_matrix) 
        flip_mask = np.random.random((num_shots, num_q)) < np.sin(k_all * theta)**2
        hmm_states[:, red_mask] ^= flip_mask[:, red_mask]

        # --- Collect Data (Post Burn-in) ---
        if cycle >= burn_in_cycles:
            # np.mean(hmm_states) gives the exact fraction of 1s across the entire matrix
            total_density += np.mean(hmm_states)
            total_samples += 1
            
        # Optional progress tracker
        if cycle > 0 and cycle % 5000 == 0:
            print(f"  ... completed {cycle}/{total_cycles} cycles")

    # Calculate final average marginal probability
    p_marginal = total_density / total_samples
    print(f"Finished. Estimated p_storm_marginal: {p_marginal:.6f}\n")
    
    return p_marginal

if __name__ == "__main__":
    # Example usage based on Section 7 of the paper
    d = 9
    a = 1e-4
    b = 0.5
    
    # Test for a "Calm" regime (theta = 0.2 pi)
    theta_calm = 0.2 * np.pi
    p_calm = estimate_p_storm_marginal(d, a, b, theta_calm)
    
    # Test near the "Critical" regime (theta = 0.39 pi)
    # Note: Near criticality, avalanches take longer to settle. The paper used 
    # a burn-in of 200,000 cycles for their plots here! We use 20,000 for speed.
    theta_crit = 0.39 * np.pi
    p_crit = estimate_p_storm_marginal(d, a, b, theta_crit, burn_in_cycles=20000)