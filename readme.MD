# controllability gramian & svd

compute finite-horizon Gramian $W_c(T)$, run SVD, check singular values and U columns. energy metric $x^\top W^+ x$ shows how much control effort you need to reach a state.

rank tests tell you _if_ something's reachable. gramian/SVD tells you _how hard_ it is to reach (energy cost).

---

## what I'm doing

- computing the controllability Gramian $W_c(T)$ via numerical integration
- running SVD to find principal controllability directions
- calculating minimum control energies for different states
- visualizing which directions are easy vs hard to control

matters for control design, actuator sizing, and figuring out if your system is actually usable in practice (some directions might be technically reachable but need absurd amounts of energy).

---

## math

system: continuous-time LTI

$$
\dot x(t) = A x(t) + B u(t),\qquad x\in\mathbb{R}^n,\; u\in\mathbb{R}^m.
$$

controllability gramian: tells us how much control authority we have over different state directions in time horizon $T$

$$
W_c(T) \;=\; \int_{0}^{T} e^{A t}\, B B^\top \, e^{A^\top t}\, dt.
$$

compute this numerically with trapezoid integration. could also solve the Lyapunov equation for infinite horizon if $A$ is stable, but finite-horizon works for everything (even unstable systems).

minimum energy: least control effort needed to reach state $x_f$ from zero in time $T$

$$
E_{\min}(x_f) \;=\; x_f^\top W_c(T)^{-1} x_f.
$$

use pseudoinverse instead of regular inverse cus $W_c$ can be numerically unstable (tiny eigenvalues explode when inverted).

SVD breakdown: decompose gramian to find principal controllability directions

$$
W_c = U \Sigma U^\top.
$$

singular values $\sigma_i$ show energy scaling: big $\sigma_i$ → direction $u_i$ is easy to control (low energy), small $\sigma_i$ → hard to control (high energy).

infinite-horizon: if $A$ stable and you want $T \to \infty$, just solve Lyapunov directly

$$
A W_\infty + W_\infty A^\top + B B^\top = 0.
$$

---

## matrix source

using the linearized inverted pendulum on a cart at upright equilibrium ($\theta=\pi$).

matrices (numerical values):

$$
A =
\begin{bmatrix}
0 & 1 & 0 & 0\\[4pt]
0 & -0.2 & -2.0 & 0\\[4pt]
0 & 0 & 0 & 1\\[4pt]
0 & -0.1 & 6.0 & 0
\end{bmatrix},
\qquad
B = \begin{bmatrix}0 \\ 0.2 \\ 0 \\ 0.1\end{bmatrix}.
$$

from linearizing Brunton & Kutz pendulum-on-cart model at upright with params $m=1,\, M=5,\, L=2,\, g=-10,\, \delta=1$. (check nonlinear-pendulum-lqr project for the full nonlinear version)

---

## outputs

saved to `results/`:

- `gramian_svals_T{T}.png` — singular values vs index on log scale, sorted descending
- `gramian_modes_T{T}.png` — bar plots of principal directions (first few U columns)
- `gramian_matrix_T{T}.png` — heatmap showing gramian structure

also prints energies for basis vectors, principal modes, and example states

---

## interpreting results

singular values plot: steep drop-off means most directions are hard to control, only a few are easy. flat values = everything's equally controllable (pretty rare).

principal directions (U columns): each bar plot is one controllability mode. if U[:,1] is mostly θ, the easiest direction to control is angle motion.

gramian heatmap: bright diagonal = direct control on those states. bright off-diagonal = coupling (controlling one state affects another).

printed energies: small $E$ = easy to reach. huge $E$ or NaN = basically unreachable in time $T$.

---

## numerical notes

integration accuracy: using trapezoid rule for $W_c(T)$. if $A$ has fast dynamics or $T$ is large, bump up `num_steps` for better accuracy.

numerical stability: $W_c$ can be poorly conditioned (tiny eigenvalues). that's why we use pseudoinverse when computing $x^\top W^{-1} x$. if still getting weird results, add tiny regularization $\epsilon I$ where $\epsilon \approx 10^{-12}$.

infinite horizon: for stable $A$ and large $T$, skip the integral and solve Lyapunov $A W_\infty + W_\infty A^\top + B B^\top = 0$ directly. way faster.

horizons to try: run with $T \in \{0.5, 1, 2, 5, 10\}$ and see how singular values change.

---

## reference

pendulum matrices from: Brunton & Kutz, _Data-Driven Science & Engineering_, sec. 8.7

---
