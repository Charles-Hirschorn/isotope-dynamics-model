import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. Define the core mathematical engine as a reusable function
def run_decay_simulation(decay_rates, initial_state, total_time):
    """
    Simulates a 3-isotope linear decay chain (A -> B -> C) dynamically.

    Parameters:
    decay_rates (list): [lambda_A, lambda_B] decay constants
    initial_state (list): [N_A, N_B, N_C] starting atom counts
    total_time (float): Upper time bound for the simulation in seconds
    """
    lambda_A, lambda_B = decay_rates

    def differential_engine(t, state):
        N_A, N_B, N_C = state
        dN_A_dt = - lambda_A * N_A
        dN_B_dt = (lambda_A * N_A) - (lambda_B * N_B)
        dN_C_dt = lambda_B * N_B
        return [dN_A_dt, dN_B_dt, dN_C_dt]

    # Generate 300 evaluation points smoothly across the time span
    t_evaluation = np.linspace(0, total_time, 300)

    # Solve numerically
    solution = solve_ivp(
        differential_engine,
        (0, total_time),
        initial_state,
        t_eval=t_evaluation
    )
    return solution

# ==========================================
# RUNNING TRANSIENT SIMULATIONS BACK-TO-BACK
# ==========================================

# Setup a clean figure with two subplots side-by-side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Experiment 1: Fast parent decay, slow intermediate decay
exp1_rates = [0.5, 0.1]
exp1_start = [1000, 0, 0]
exp1_time = 20

sim1 = run_decay_simulation(exp1_rates, exp1_start, exp1_time)

ax1.plot(sim1.t, sim1.y[0], label="Isotope A (Parent)", color='crimson', lw=2)
ax1.plot(sim1.t, sim1.y[1], label="Isotope B (Intermediate)", color='orange', lw=2)
ax1.plot(sim1.t, sim1.y[2], label="Isotope C (Stable Daughter)", color='navy', lw=2)
# Added 'r' before the string to handle the LaTeX backslash safely
ax1.set_title(rf"Exp 1: Fast A, Slow B" + "\n" + rf"(Rates: $\lambda_A$={exp1_rates[0]}, $\lambda_B$={exp1_rates[1]})")
ax1.set_xlabel("Time (seconds)")
ax1.set_ylabel("Number of Atoms")
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend()

# Experiment 2: Slow parent decay, fast intermediate decay
exp2_rates = [0.05, 0.8]
exp2_start = [800, 200, 0]  # Starting with some B atoms mixed in too
exp2_time = 100

sim2 = run_decay_simulation(exp2_rates, exp2_start, exp2_time)

ax2.plot(sim2.t, sim2.y[0], label="Isotope A (Parent)", color='crimson', lw=2)
ax2.plot(sim2.t, sim2.y[1], label="Isotope B (Intermediate)", color='orange', lw=2)
ax2.plot(sim2.t, sim2.y[2], label="Isotope C (Stable Daughter)", color='navy', lw=2)
# Added 'r' before the string to handle the LaTeX backslash safely
ax2.set_title(rf"Exp 2: Slow A, Fast B" + "\n" + rf"(Rates: $\lambda_A$={exp2_rates[0]}, $\lambda_B$={exp2_rates[1]})")
ax2.set_xlabel("Time (seconds)")
ax2.set_ylabel("Number of Atoms")
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend()

plt.tight_layout()
plt.show()
