"""
by Cyriacus
check readme
formulas are referenced in comments
"""
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import os

# -------------------------
# params
# -------------------------
# using linearized inverted pendulum on cart at upright equilibrium
# readme matrix source section for where these come from

A = np.array([[0.0, 1.0, 0.0, 0.0],
              [0.0,-0.2,-2.0, 0.0],
              [0.0, 0.0, 0.0, 1.0],
              [0.0,-0.1, 6.0, 0.0]])
B = np.array([[0.0],[0.2],[0.0],[0.1]])

total_time = 5.0     # finite horizon T in seconds
num_steps = 1000     # integration resolution, bump this up if A has fast dynamics
use_infinite_if_stable = False  # set True to use Lyapunov sol instead of integrating (readme line 56)

# -------------------------
# helper functions
# -------------------------
def compute_finite_horizon_gramian(A, B, T, N=1000):
    """compute Wc(T) via trapezoid integration (readme line 32)"""
    n = A.shape[0]
    dt = T / float(N)
    Ws = np.zeros((n, n))
    
    # precompute B @ B^T once
    BBt = B.dot(B.T)
    
    # trapezoid integration of e^(At) B B^T e^(A^T t) from 0 to T (readme line 32)
    for k in range(N+1):
        t = k * dt
        Phi = la.expm(A * t)  # matrix exponential
        integrand = Phi.dot(BBt).dot(Phi.T)
        
        # trapezoid rule: half weight at endpoints
        weight = 0.5 if (k == 0 or k == N) else 1.0
        Ws += weight * integrand
    
    Ws *= dt
    return Ws

def compute_infinite_gramian(A, B):
    """solves Lyapunov eqn for infinite-horizon gramian (readme line 56, only works if A stable)"""
    BBt = B.dot(B.T)
    # solves: A W + W A^T + B B^T = 0 (readme line 56)
    W = la.solve_continuous_lyapunov(A, -BBt)
    return W

def energy_to_reach(W, x):
    """computes min energy to reach state x from zero: x^T W^{-1} x (readme line 40)"""
    # using pseudoinverse cus W can be poorly conditioned
    Wpinv = la.pinv(W)
    return float(x.T.dot(Wpinv).dot(x))

# -------------------------
# main
# -------------------------
def main():
    os.makedirs('results', exist_ok=True)
    n = A.shape[0]
    
    print(f"system size: n = {n}")
    print("computing controllability gramian...")

    # decide: finite-horizon integral or infinite-horizon Lyapunov sol?
    if use_infinite_if_stable:
        eigs = la.eigvals(A)
        if np.all(np.real(eigs) < 0):
            print("A is stable, using Lyapunov sol for W_inf (readme line 56)")
            W = compute_infinite_gramian(A, B)
        else:
            print(" A not stable, using finite-horizon integral (readme line 32)")
            W = compute_finite_horizon_gramian(A, B, total_time, num_steps)
    else:
        W = compute_finite_horizon_gramian(A, B, total_time, num_steps)

    # symmetrize (fixes tiny numerical asymmetry from integration)
    W = 0.5 * (W + W.T)

    # decompose via SVD and eigendecomp (readme line 48)
    U, svals, Vh = la.svd(W) 
    eigvals, eigvecs = la.eigh(W)  # eigenvalues in ascending order

    print("\nsingular values (descending):")
    print(np.sort(svals)[::-1])
    print("\neigenvalues (ascending):")
    print(eigvals)

    # energies for basis vectors (pure position, velocity, angle, angular velocity)
    # using energy formula from readme line 40
    print("\nmin energy to reach basis vectors e_i:")
    for i in range(n):
        ei = np.zeros((n,))
        ei[i] = 1.0
        e = energy_to_reach(W, ei)
        print(f"  e_{i+1}: {e:.4e}")

    # energies for principal directions (columns of U from SVD, readme line 48)
    print("\nprincipal controllability directions:")
    for k in range(min(n, 4)):
        uk = U[:, k]
        sv = svals[k]
        e = energy_to_reach(W, uk)
        print(f"  mode {k+1}: σ={sv:.4e}, energy={e:.4e}")

    # example state: pendulum angle = 0.1 rad, everything else zero
    x_theta = np.array([0.0, 0.0, 0.1, 0.0])
    e_theta = energy_to_reach(W, x_theta)
    print(f"\nenergy to reach θ=0.1 rad: {e_theta:.4e}")

    # ---- plots ----
    
    # singular values on log scale (from SVD, readme line 48)
    plt.figure(figsize=(8, 4))
    plt.semilogy(np.arange(1, len(svals)+1), np.sort(svals)[::-1], 'o-')
    plt.xlabel('mode index')
    plt.ylabel('singular value (log)')
    plt.title(f'singular values of W_c(T={total_time}s)')
    plt.grid(True)
    sv_path = f'results/gramian_svals_T{total_time:.2f}.png'
    plt.savefig(sv_path, dpi=200)
    print(f"\nsaved: {sv_path}")

    # bar plots of principal directions (U columns)
    m = min(4, n)
    fig, axes = plt.subplots(m, 1, figsize=(6, 2.2*m))
    for k in range(m):
        vec = U[:, k]
        axes[k].bar(np.arange(1, n+1) - 0.2, vec, width=0.4)
        axes[k].set_ylabel(f'U[:,{k+1}]')
        axes[k].grid(True)
    axes[-1].set_xlabel('state index')
    modes_path = f'results/gramian_modes_T{total_time:.2f}.png'
    plt.tight_layout()
    plt.savefig(modes_path, dpi=200)
    print(f"saved: {modes_path}")

    # heatmap of gramian matrix
    plt.figure(figsize=(4, 4))
    plt.imshow(W, cmap='viridis', interpolation='nearest')
    plt.colorbar()
    plt.title('controllability gramian W_c(T)')
    heatmap_path = f'results/gramian_matrix_T{total_time:.2f}.png'
    plt.savefig(heatmap_path, dpi=200)
    print(f"saved: {heatmap_path}")

    print("\ndone. check results/ for plots")
    print("interpretation:")
    print("  - large σ = easy to control (low energy)")
    print("  - small σ = hard to control (high energy)")

if __name__ == "__main__":
    main()
