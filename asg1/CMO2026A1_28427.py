from oracle_2026A1 import oq2f, oq2g, oq2A, oq2B, oq3, oq3A, oq3At, oq4
from oracle_2026A1 import oracle_calls, reset_calls

import numpy as np
import matplotlib.pyplot as plt

# make plots dir if not there
import os
if not os.path.exists("plots"):
    os.makedirs("plots")

# val = oq2f(28427, x) returns f(x), a float
# grad = oq2g(28427, x) returns grad f(x), a 5 element NumPy array.
# In both, x is a 5 element NumPy array.

# val, grad = oq2A(28427, theta) returns the scalar function value, a float,
# and its gradient vector, a 2 element NumPy array.
# `theta` is a 2 element NumPy array.

# val, grad, hess = oq2B(28427, theta) returns the scalar function value, a float,
# the gradient vector, a 2 element NumPy array,
# and the Hessian matrix, a 2*2 NumPy array.

# oq3(28427) returns the noiseless measurement, a 256*256*3 NumPy array.

# oq3A(28427,x) returns Ax, where x is a 1024*1024*3 NumPy array.

# oq3At(28427,z) returns AT z, where z is a 256*256*3 NumPy array.

# oq4(28427) returns the noisy measurement, a 256*256*3 NumPy array.

ROLL_NO: int = 28427


####### QUESTION 1 #######

# def q1_A(alpha: float):
#     """
#     Uses constant alpha

#     Converges at K when:
#     - ||grad f(x)|| < 10^-6
#     - K = 20000
#     Diverges if:
#     - ||x|| > 10^10
#     - any of the entries blows up to infinity

#     Returns:
#     (is_converged, x_final, f_final, iterations)
#     """
#     # shorthand
#     f = lambda x: oq2f(ROLL_NO, x)
#     grad = lambda x: oq2g(ROLL_NO, x)

#     x = np.zeros(5)

#     for k in range(1, 20001):
#         d = - grad(x)
#         neg_phi_0 = np.dot(d, d)
#         # convergence check:
#         # checking agianst 1e-12
#         # to save one square root operation
#         if neg_phi_0 < 1e-12:
#             return (True, x, f(x), k)
#         # new x value
#         x = x + alpha * d
#         # divergence check:
#         if np.isinf(x).any() or np.linalg.norm(x) > 10e10:
#             return (False, None, None, k)

#     # if max number of iteration is reached
#     return (True, x, f(x), k)


# print("\nQUESTION 1: A ===================")
# for a in [1, .1, .05, .01]:
#     reset_calls()

#     print(f"alpha={a}")
#     is_conv, x, f, k = q1_A(a)
#     print(f"Converged: {is_conv}")
#     if is_conv:
#         print(f"K: {k}")
#         print(f"x^K: {x}, f(x^K): {f:.6e}")
#     print(f"Total calls: {oracle_calls()}\n")


# def q1_BC(alpha: float, rho: float = .5, c1: float = 1.e-4, track_history: bool = False):
#     """
#     Finds new alpha using armijo conditions

#     Converges at K when:
#     - ||grad f(x)|| < 10^-6
#     - K = 20000
#     Diverges if:
#     - ||x|| > 10^10
#     - any of the entries blows up to infinity

#     Returns:
#     if track_history:
#         (is_converged, x_final, f_final, iterations, f_history, alphas, mean_trials)
#     else:
#         (is_converged, x_final, f_final, iterations)
#     """
#     # shorthand
#     f = lambda x: oq2f(ROLL_NO, x)
#     grad = lambda x: oq2g(ROLL_NO, x)

#     def backtrack(x, d, alpha, rho, c1):
#         """
#         reduce alpha till armijo condition
#         is satisfied
#         """
#         phi_0 = - np.dot(d, d)
#         f_0 = f(x)
#         trials = 1
#         while f(x + alpha*d) > f_0 + c1*alpha*phi_0:
#             alpha = rho * alpha
#             trials += 1
#         return (alpha, trials)

#     x = np.zeros(5)
#     # function history
#     f_hist = [f(x)]
#     # alpha history
#     alphas = []
#     total_trials = 0

#     #return values of x and f(x)
#     ret_x = None
#     ret_f = None

#     for k in range(1, 20001):
#         d = - grad(x)
#         neg_phi_0 = np.dot(d, d)
#         # convergence check:
#         # checking agianst 1e-12
#         # to save one square root operation
#         if neg_phi_0 < 1e-12:
#             ret_x = x
#             ret_f = f(x)
#             break
#         # new alpha values:
#         alpha_step, trials = backtrack(x, d, alpha, rho, c1)
#         total_trials += trials
#         if len(alphas) < 4:
#             alphas.append(alpha_step)
#         # new x value
#         x = x + alpha_step * d
#         f_hist.append(f(x))
#         # divergence check:
#         if np.isinf(x).any() or np.linalg.norm(x) > 1e10:
#             break

#     else: # max iteration reached
#         ret_x = x
#         ret_f = f(x)


#     if track_history:
#         mean_trials = total_trials / k
#         return (True, ret_x, ret_f, k, f_hist, alphas, mean_trials)
#     else:
#         return (True, ret_x, ret_f, k)

# print("\nQUESTION 1: B ===================")

# reset_calls()

# res_B = q1_BC(1, track_history=True)
# print(f"alpha=1")
# print(f"Converged: {res_B[0]}")
# if res_B[0]:
#     print(f"K: {res_B[3]}")
#     print(f"x^K: {res_B[1]}, f(x^K): {res_B[2]:.6e}")
# print(f"First 4 alpha steps: {res_B[5][:4]}")
# print(f"Total calls: {oracle_calls()}\n")

# print("\nQUESTION 1: C ===================")

# reset_calls()

# res_C = q1_BC(1e-3, track_history=True)
# print(f"alpha=1e-3, {res_C[:4]}")
# print(f"Converged: {res_C[0]}")
# if res_C[0]:
#     print(f"K: {res_C[3]}")
#     print(f"x^K: {res_C[1]}, f(x^K): {res_C[2]:.6e}")
# print(f"First 4 alpha steps: {res_C[5][:4]}")
# print(f"Mean trials: {res_C[6]:.4f}")
# print(f"Total calls: {oracle_calls()}\n")

# # 1.C convergence comparison plot
# # heuristically, we can take f* as the minimum of the two final function values
# f_star = min(res_B[2], res_C[2])
# plt.figure(figsize=(7, 4.5))
# plt.loglog(range(len(res_B[4])), np.array(res_B[4]) - f_star, label=r"Armijo ($\alpha_0 = 1$)")
# plt.loglog(range(len(res_C[4])), np.array(res_C[4]) - f_star, label=r"Armijo ($\alpha_0 = 10^{-3}$)")
# plt.xlabel("Iteration $k$")
# plt.ylabel(r"$f(x^{(k)}) - f^*$")
# plt.title("1.C: Convergence Comparison (Armijo Line Search)")
# plt.grid(True, which="both", ls="--", alpha=0.5)
# plt.legend()
# plt.tight_layout()
# plt.savefig(f"plots/q1_c_convergence_{ROLL_NO}.png", dpi=300)
# plt.show()

# def q1_D(alpha_init: float, c: float = 0.25, log_backtrack: bool = False):
#     """
#     Finds new alpha using Goldstein conditions

#     Converges at K when:
#     - ||grad f(x)|| < 10^-6
#     - K = 20000
#     Diverges if:
#     - ||x|| > 10^10
#     - any of the entries blows up to infinity

#     Returns:
#     (is_converged, x_final, f_final, iterations)
#     """
#     # shorthand
#     f = lambda x: oq2f(ROLL_NO, x)
#     grad = lambda x: oq2g(ROLL_NO, x)

#     def goldstein(x, d, alpha, c):
#         """
#         Adjusts alpha using Goldstein conditions:
#         - Right inequality rejects steps that are too long (Armijo)
#         - Left inequality rejects steps that are too short
#         """
#         phi_0 = - np.dot(d, d)
#         f_0 = f(x)
#         lo = 0.0
#         hi = float('inf')
#         for _ in range(100):
#             f_a = f(x + alpha * d)
#             if f_a > f_0 + c * alpha * phi_0:
#                 hi = alpha
#                 alpha = (lo + hi) / 2.0
#             elif f_a < f_0 + (1 - c) * alpha * phi_0:
#                 lo = alpha
#                 alpha = 2.0 * alpha if hi == float('inf') else (lo + hi) / 2.0
#             else:
#                 break
#             if log_backtrack:
#                 print(f"low: {lo}, high: {hi}, alpha: {alpha}")
#         return alpha

#     x = np.zeros(5)

#     for k in range(1, 20001):
#         d = - grad(x)
#         neg_phi_0 = np.dot(d, d)
#         # convergence check: ||grad f(x)||^2 < 1e-12
#         if neg_phi_0 < 1e-12:
#             return (True, x, f(x), k)
#         # find step size starting each iteration from alpha_init
#         alpha = goldstein(x, d, alpha_init, c)
#         # update x
#         x = x + alpha * d
#         # divergence check
#         if np.isinf(x).any() or np.linalg.norm(x) > 1e10:
#             return (False, None, None, k)

#     return (True, x, f(x), k)

# print("\nQUESTION 1: D ===================")

# reset_calls()

# res_D_1 = q1_D(1.0, log_backtrack=True)
# print(f"alpha=1.0")
# print(f"Converged: {res_D_1[0]}")
# if res_D_1[0]:
#     print(f"K: {res_D_1[3]}")
#     print(f"x^K: {res_D_1[1]}, f(x^K): {res_D_1[2]:.6e}")
# print(f"Total calls: {oracle_calls()}\n")

# reset_calls()

# res_D_1e3 = q1_D(1e-3)
# print(f"alpha=1e-3")
# if res_D_1e3[0]:
#     print(f"K: {res_D_1e3[3]}")
#     print(f"x^K: {res_D_1e3[1]}, f(x^K): {res_D_1e3[2]:.6e}")
# print(f"Total calls: {oracle_calls()}\n")


####### QUESTION 2 #######

### PART I ###

def grad_des_1(x: np.ndarray, alpha: float, track: bool = False):
    """
    Simple Gradient descent with constant step size.

    `x` is 2-dim vector.

    Stopping criteria:
    - ||grad f(x)|| < 10^-5
    - total iterations T = 200
    """
    # shorthand
    f_grad = lambda x: oq2A(ROLL_NO, x)

    x = x.astype(float).copy()
    traj = [x.copy()]

    for k in range(1, 201):
        val, grad = f_grad(x)
        # convergence check
        if np.dot(grad, grad) < 1e-10:
            break
        # update x
        x = x - alpha * grad
        if track:
            traj.append(x.copy())

    return (x, val, grad, k, np.array(traj)) if track else (x, val, grad, k)

print("\nQUESTION 2.I: A =================")

init_vectors = [np.array((0., 0.)), np.array((0., 2.)), np.array((1.e-4, 0.)), np.array((-1.e-4, 0.))]

# all possible initial vectors stated in question
for x_i in init_vectors:
    reset_calls()
    print(f"x^0={x_i}, alpha={0.05}:")
    x, val, grad, k = grad_des_1(x_i, 0.05)
    print(f"K: {k}")
    print(f"x^K: {x}, f(x^K): {val:.6e}")
    print(f"Total calls: {oracle_calls()}\n")

# 2.I B: contour plot with trajectories
X_grid = np.linspace(-2.1, 2.1, 100)
Y_grid = np.linspace(-2.1, 2.1, 100)
X_mesh, Y_mesh = np.meshgrid(X_grid, Y_grid)
Z_grid = np.zeros_like(X_mesh)
for i in range(X_mesh.shape[0]):
    for j in range(X_mesh.shape[1]):
        Z_grid[i, j], _ = oq2A(ROLL_NO, np.array([X_mesh[i, j], Y_mesh[i, j]]))

plt.figure(figsize=(8, 6))
cs = plt.contour(X_mesh, Y_mesh, Z_grid)
plt.clabel(cs, inline=1, fontsize=8)

# adding the trajactories for each initial vector
colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:orange']
for idx, x0 in enumerate(init_vectors):
    _, _, _, _, traj = grad_des_1(x0, 0.05, track=True)
    plt.plot(traj[:, 0], traj[:, 1], color=colors[idx], label=rf"$\theta^{(0)} = {x0}$", lw=1.5)
    plt.scatter(traj[0, 0], traj[0, 1], color=colors[idx], marker='o', s=45, zorder=5)
    plt.scatter(traj[-1, 0], traj[-1, 1], color=colors[idx], marker='x', s=65, zorder=5)
    # direction arrows
    for step in range(0, len(traj) - 1, max(1, len(traj) // 4)):
        plt.annotate('', xy=traj[step + 1], xytext=traj[step],
                     arrowprops=dict(arrowstyle="->", color=colors[idx], lw=1.2))

plt.xlabel(r"$\theta_1$")
plt.ylabel(r"$\theta_2$")
plt.title(r"Q2.I.B: Gradient Descent Trajectories (Constant Step Size $\alpha=0.05$)")
plt.legend(loc='upper right')
plt.grid(True, ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/contour_plot1_{ROLL_NO}.png", dpi=300)
plt.show()


### PART II ###

def grad_des_2a(x: np.ndarray, alpha: float, decay: bool = False, track: bool = False):
    """
    Standard gradient descent (constant or decaying step size).

    `x` is 2-dim vector.
    `decay` sets step size alpha_k = 0.0005 / sqrt(k + 1).

    Stopping criteria:
    - ||grad f(x)|| < 10^-6
    - total iterations T = 5000
    """
    # shorthand
    f_grad_hess = lambda x: oq2B(ROLL_NO, x)

    x = x.astype(float).copy()
    traj = [x.copy()]
    cond_hist = []

    for k in range(1, 5001):
        val, grad, hess = f_grad_hess(x)
        if track:
            cond_hist.append(np.linalg.cond(hess))
        # convergence check
        if np.dot(grad, grad) < 1e-12:
            break
        # update alpha
        step_alpha = (0.0005 / np.sqrt(k)) if decay else alpha
        # update x
        x = x - step_alpha * grad
        if track:
            traj.append(x.copy())

    return (x, val, grad, k, np.array(traj), cond_hist) if track else (x, val, grad, k)

print("\nQUESTION 2.II: D ================")

init_vec_2 = np.array([-3., 1.])

reset_calls()
print(f"x^0={init_vec_2}, alpha=0.001:")
res_2a_const = grad_des_2a(init_vec_2, 0.001, decay=False, track=True)
print(f"K: {res_2a_const[3]}")
print(f"x^K: {res_2a_const[0]}, f(x^K): {res_2a_const[1]:.6e}")
print(f"Total calls: {oracle_calls()}\n")

reset_calls()
print(f"x^0={init_vec_2}, alpha=0.0005, with decay:")
res_2a_decay = grad_des_2a(init_vec_2, 0.0005, decay=True, track=True)
print(f"K: {res_2a_decay[3]}")
print(f"x^K: {res_2a_decay[0]}, f(x^K): {res_2a_decay[1]:.6e}")
print(f"Total calls: {oracle_calls()}\n")


def grad_des_2b(x: np.ndarray, alpha: float, decay: bool = False, track: bool = False):
    """
    Boosted gradient descent in valley.

    `x` is 2-dim vector.
    Boost triggers when ||alpha_k * grad|| < 2e-4.

    Stopping criteria:
    - ||grad f(x)|| < 10^-6
    - total iterations T = 5000
    """
    # shorthand
    f_grad_hess = lambda x: oq2B(ROLL_NO, x)

    x = x.astype(float).copy()
    traj = [x.copy()]
    cond_hist = []
    in_valley = False
    valley_k = None
    valley_coord = None

    for k in range(1, 5001):
        val, grad, hess = f_grad_hess(x)
        # track condition number of hessian
        if track:
            cond_hist.append(np.linalg.cond(hess))
        # convergence check
        grad_sq = np.dot(grad, grad)
        if grad_sq < 1e-12:
            break
        # current step size before valley boost
        if decay:
            alpha *= np.sqrt(max(k - 1, 1) / k)
        # valley boost
        alpha_grad = (alpha ** 2) * grad_sq
        if alpha_grad < 4e-8 and not in_valley:
            in_valley = True
            valley_k = k
            valley_coord = x.copy()
            alpha = 100 * alpha if decay else 25 * alpha
        # update x
        x = x - alpha * grad
        if track:
            traj.append(x.copy())

    if track:
        return (x, val, grad, k, np.array(traj), cond_hist, valley_k, valley_coord)
    return (x, val, grad, k, valley_k)

print("\nQUESTION 2.II: E ================")

reset_calls()
print(f"x^0={init_vec_2}, alpha=0.001:")
res_2b_const = grad_des_2b(init_vec_2, 0.001, decay=False, track=True)
print(f"K: {res_2b_const[3]}, boosted K = {res_2b_const[6]}")
print(f"x^K: {res_2b_const[0]}, f(x^K): {res_2b_const[1]:.6e}")
print(f"Total calls: {oracle_calls()}\n")

reset_calls()
print(f"x^0={init_vec_2}, alpha=0.0005, with decay:")
res_2b_decay = grad_des_2b(init_vec_2, 0.0005, decay=True, track=True)
print(f"K: {res_2b_decay[3]}, boosted K = {res_2b_decay[6]}")
print(f"x^K: {res_2b_decay[0]}, f(x^K): {res_2b_decay[1]:.6e}")
print(f"Total calls: {oracle_calls()}\n")

# 2.II F: Condition Number Plots

# const step size condition number plot
# condition number = kappa(hassian) = ||H|| * ||H^-1||
plt.figure(figsize=(7, 4.5))
plt.plot(range(1, len(res_2a_const[5]) + 1), res_2a_const[5], label=r"Standard Constant ($\alpha=0.001$)", color="tab:blue")
plt.plot(range(1, len(res_2b_const[5]) + 1), res_2b_const[5], label=r"Boosted Constant ($\alpha=0.025$)", color="tab:orange", ls="--")
if res_2b_const[6]:
    plt.axvline(res_2b_const[6], color="tab:red", ls=":", label=f"Valley Entry ($k={res_2b_const[6]}$)")
plt.xlabel("Iteration $k$")
plt.ylabel(r"Condition Number $\kappa(\nabla^2 f)$")
plt.yscale("log")
plt.title("2.II.F Plot 1: Hessian condition number (const step size)")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/cond_plot1_constant_{ROLL_NO}.png", dpi=300)
plt.show()

# decay step size condition number plot
plt.figure(figsize=(7, 4.5))
plt.plot(range(1, len(res_2a_decay[5]) + 1), res_2a_decay[5], label=r"Standard Decaying ($\alpha_0=0.0005$)", color="tab:blue")
plt.plot(range(1, len(res_2b_decay[5]) + 1), res_2b_decay[5], label=r"Boosted Decaying ($\alpha_0=0.05$)", color="tab:orange", ls="--")
if res_2b_decay[6]:
    plt.axvline(res_2b_decay[6], color="tab:red", ls=":", label=f"Valley Entry ($k={res_2b_decay[6]}$)")
plt.xlabel("Iteration $k$")
plt.ylabel(r"Condition Number $\kappa(\nabla^2 f)$")
plt.yscale("log")
plt.title("2.II.F Plot 2: Hessian condition number (decaying step size)")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/cond_plot2_decaying_{ROLL_NO}.png", dpi=300)
plt.show()


# 2.II G: contour plots

X_grid_2 = np.linspace(-3.5, 4.0, 100)
Y_grid_2 = np.linspace(-1.0, 3.5, 100)
X_mesh_2, Y_mesh_2 = np.meshgrid(X_grid_2, Y_grid_2)
Z_grid_2 = np.zeros_like(X_mesh_2)
for i in range(X_mesh_2.shape[0]):
    for j in range(X_mesh_2.shape[1]):
        Z_grid_2[i, j], _, _ = oq2B(ROLL_NO, np.array([X_mesh_2[i, j], Y_mesh_2[i, j]]))

# constant step-size trajectories
plt.figure(figsize=(8, 6))
cs1 = plt.contour(X_mesh_2, Y_mesh_2, Z_grid_2, levels=40, cmap="viridis")
plt.clabel(cs1, inline=1, fontsize=8)
plt.plot(res_2a_const[4][:, 0], res_2a_const[4][:, 1], label="Standard Constant", color="tab:blue", lw=1.5)
plt.plot(res_2b_const[4][:, 0], res_2b_const[4][:, 1], label="Boosted Constant", color="tab:orange", lw=1.5, ls="--")
plt.scatter(init_vec_2[0], init_vec_2[1], color="black", marker="o", s=60, zorder=6, label=r"Start $\boldsymbol{\theta}^{(0)}$")
plt.scatter(res_2a_const[4][-1, 0], res_2a_const[4][-1, 1], color="tab:blue", marker="x", s=70, zorder=6, label="End (Standard)")
plt.scatter(res_2b_const[4][-1, 0], res_2b_const[4][-1, 1], color="tab:orange", marker="x", s=70, zorder=6, label="End (Boosted)")
if res_2b_const[7] is not None:
    plt.scatter(res_2b_const[7][0], res_2b_const[7][1], color="red", marker="*", s=140, zorder=7, label=f"Valley Boost ($k={res_2b_const[6]}$)")
plt.xlabel(r"$\theta_1$")
plt.ylabel(r"$\theta_2$")
plt.title("2.II.G Plot 1: Constant Step-Size Landscape & Trajectories")
plt.legend(loc="upper right")
plt.grid(True, ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/contour_plot2_constant_{ROLL_NO}.png", dpi=300)
plt.show()

# decaying step-size trajectories
plt.figure(figsize=(8, 6))
cs2 = plt.contour(X_mesh_2, Y_mesh_2, Z_grid_2, levels=40, cmap="viridis")
plt.clabel(cs2, inline=1, fontsize=8)
plt.plot(res_2a_decay[4][:, 0], res_2a_decay[4][:, 1], label="Standard Decaying", color="tab:blue", lw=1.5)
plt.plot(res_2b_decay[4][:, 0], res_2b_decay[4][:, 1], label="Boosted Decaying", color="tab:orange", lw=1.5, ls="--")
plt.scatter(init_vec_2[0], init_vec_2[1], color="black", marker="o", s=60, zorder=6, label=r"Start $\boldsymbol{\theta}^{(0)}$")
plt.scatter(res_2a_decay[4][-1, 0], res_2a_decay[4][-1, 1], color="tab:blue", marker="x", s=70, zorder=6, label="End (Standard)")
plt.scatter(res_2b_decay[4][-1, 0], res_2b_decay[4][-1, 1], color="tab:orange", marker="x", s=70, zorder=6, label="End (Boosted)")
if res_2b_decay[7] is not None:
    plt.scatter(res_2b_decay[7][0], res_2b_decay[7][1], color="red", marker="*", s=140, zorder=7, label=f"Valley Boost ($k={res_2b_decay[6]}$)")
plt.xlabel(r"$\theta_1$")
plt.ylabel(r"$\theta_2$")
plt.title("2.II.G Plot 2: Decaying Step-Size Landscape & Trajectories")
plt.legend(loc="upper right")
plt.grid(True, ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/contour_plot2_decaying_{ROLL_NO}.png", dpi=300)
plt.show()
