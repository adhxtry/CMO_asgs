from oracle_2026A1 import oq2f, oq2g, oq2A, oq2B, oq3, oq3A, oq3At, oq4
from oracle_2026A1 import oracle_calls, reset_calls

import numpy as np
import matplotlib.pyplot as plt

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

NAME: str = "Adheesh_Trivedi"
ROLL_NO: int = 28427


####### QUESTION 1 #######


def q1_A(alpha: float):
    """
    Uses constant alpha

    Converges at K when:
    - ||grad f(x)|| < 10^-6
    - K = 20000
    Diverges if:
    - ||x|| > 10^10
    - any of the entries blows up to infinity

    Returns:
    (is_converged, x_final, f_final, iterations)
    """
    # shorthand
    f = lambda x: oq2f(ROLL_NO, x)
    grad = lambda x: oq2g(ROLL_NO, x)

    x = np.zeros(5)

    for k in range(1, 20001):
        d = -grad(x)
        neg_phi_0 = np.dot(d, d)
        # convergence check:
        # checking agianst 1e-12
        # to save one square root operation
        if neg_phi_0 < 1e-12:
            return (True, x, f(x), k)
        # new x value
        x = x + alpha * d
        # divergence check:
        if np.isinf(x).any() or np.linalg.norm(x) > 10e10:
            return (False, None, None, k)

    # if max number of iteration is reached
    return (True, x, f(x), k)


print("\nQUESTION 1: A ===================")
for a in [1, 0.1, 0.05, 0.01]:
    reset_calls()

    print(f"alpha={a}")
    is_conv, x, f, k = q1_A(a)
    print(f"Converged: {is_conv}")
    if is_conv:
        print(f"K: {k}")
        print(f"x^K: {x}, f(x^K): {f:.6e}")
    print(f"Total calls: {oracle_calls()}\n")


def q1_BC(
    alpha: float, rho: float = 0.5, c1: float = 1.0e-4, track_history: bool = False
):
    """
    Finds new alpha using armijo conditions

    Converges at K when:
    - ||grad f(x)|| < 10^-6
    - K = 20000
    Diverges if:
    - ||x|| > 10^10
    - any of the entries blows up to infinity

    Returns:
    if track_history:
        (is_converged, x_final, f_final, iterations, f_history, alphas, mean_trials)
    else:
        (is_converged, x_final, f_final, iterations)
    """
    # shorthand
    f = lambda x: oq2f(ROLL_NO, x)
    grad = lambda x: oq2g(ROLL_NO, x)

    def backtrack(x, d, alpha, rho, c1):
        """
        reduce alpha till armijo condition
        is satisfied
        """
        phi_0 = -np.dot(d, d)
        f_0 = f(x)
        trials = 0
        while f(x + alpha * d) > f_0 + c1 * alpha * phi_0:
            alpha = rho * alpha
            trials += 1
        return (alpha, trials)

    x = np.zeros(5)
    # function history
    f_hist = [f(x)]
    # alpha history
    alphas = []
    total_trials = 0

    # return values of x and f(x)
    ret_x = None
    ret_f = None

    for k in range(1, 20001):
        d = -grad(x)
        neg_phi_0 = np.dot(d, d)
        # convergence check:
        # checking agianst 1e-12
        # to save one square root operation
        if neg_phi_0 < 1e-12:
            ret_x = x
            ret_f = f(x)
            break
        # new alpha values:
        alpha_step, trials = backtrack(x, d, alpha, rho, c1)
        total_trials += trials
        if len(alphas) < 4:
            alphas.append(alpha_step)
        # new x value
        x = x + alpha_step * d
        f_hist.append(f(x))
        # divergence check:
        if np.isinf(x).any() or np.linalg.norm(x) > 1e10:
            break

    else:  # max iteration reached
        ret_x = x
        ret_f = f(x)

    if track_history:
        mean_trials = total_trials / k
        return (True, ret_x, ret_f, k, f_hist, alphas, mean_trials)
    else:
        return (True, ret_x, ret_f, k)


print("\nQUESTION 1: B ===================")

reset_calls()

res_B = q1_BC(1, track_history=True)
print(f"alpha=1")
print(f"Converged: {res_B[0]}")
if res_B[0]:
    print(f"K: {res_B[3]}")
    print(f"x^K: {res_B[1]}, f(x^K): {res_B[2]:.6e}")
print(f"First 4 alpha steps: {res_B[5][:4]}")
print(f"Total calls: {oracle_calls()}\n")

print("\nQUESTION 1: C ===================")

reset_calls()

res_C = q1_BC(1e-3, track_history=True)
print(f"alpha=1e-3, {res_C[:4]}")
print(f"Converged: {res_C[0]}")
if res_C[0]:
    print(f"K: {res_C[3]}")
    print(f"x^K: {res_C[1]}, f(x^K): {res_C[2]:.6e}")
print(f"First 4 alpha steps: {res_C[5][:4]}")
print(f"Mean trials: {res_C[6]:.4f}")
print(f"Total calls: {oracle_calls()}\n")

# convergence comparison plot
# heuristically, we can take f* as the minimum of the two final function values
f_star = min(res_B[2], res_C[2])
plt.figure(figsize=(7, 4.5))
plt.loglog(
    range(len(res_B[4])), np.array(res_B[4]) - f_star, label=r"Armijo ($\alpha_0 = 1$)"
)
plt.loglog(
    range(len(res_C[4])),
    np.array(res_C[4]) - f_star,
    label=r"Armijo ($\alpha_0 = 10^{-3}$)",
)
plt.xlabel("Iteration $k$")
plt.ylabel(r"$f(x^{(k)}) - f^*$")
plt.title("1.C: Convergence comparison (Armijo condition)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(f"plots/q1_c_convergence_{NAME}_{ROLL_NO}.png")
plt.show()


def q1_D(alpha_init: float, c: float = 0.25, log_backtrack: bool = False):
    """
    Finds new alpha using Goldstein conditions

    Converges at K when:
    - ||grad f(x)|| < 10^-6
    - K = 20000
    Diverges if:
    - ||x|| > 10^10
    - any of the entries blows up to infinity

    Returns:
    (is_converged, x_final, f_final, iterations)
    """
    # shorthand
    f = lambda x: oq2f(ROLL_NO, x)
    grad = lambda x: oq2g(ROLL_NO, x)

    def goldstein(x, d, alpha, c):
        """
        Adjusts alpha using Goldstein conditions:
        - Right inequality rejects steps that are too long (Armijo)
        - Left inequality rejects steps that are too short
        """
        phi_0 = -np.dot(d, d)
        f_0 = f(x)
        lo = 0.0
        hi = float("inf")
        for _ in range(100):
            f_a = f(x + alpha * d)
            if f_a > f_0 + c * alpha * phi_0:
                hi = alpha
                alpha = (lo + hi) / 2.0
            elif f_a < f_0 + (1 - c) * alpha * phi_0:
                lo = alpha
                alpha = 2.0 * alpha if hi == float("inf") else (lo + hi) / 2.0
            else:
                break
            if log_backtrack:
                print(f"low: {lo}, high: {hi}, alpha: {alpha}")
        return alpha

    x = np.zeros(5)

    for k in range(1, 20001):
        d = -grad(x)
        neg_phi_0 = np.dot(d, d)
        # convergence check: ||grad f(x)||^2 < 1e-12
        if neg_phi_0 < 1e-12:
            return (True, x, f(x), k)
        # find step size starting each iteration from alpha_init
        alpha = goldstein(x, d, alpha_init, c)
        # update x
        x = x + alpha * d
        # divergence check
        if np.isinf(x).any() or np.linalg.norm(x) > 1e10:
            return (False, None, None, k)

    return (True, x, f(x), k)


print("\nQUESTION 1: D ===================")

reset_calls()

res_D_1 = q1_D(1.0, log_backtrack=True)
print(f"alpha=1.0")
print(f"Converged: {res_D_1[0]}")
if res_D_1[0]:
    print(f"K: {res_D_1[3]}")
    print(f"x^K: {res_D_1[1]}, f(x^K): {res_D_1[2]:.6e}")
print(f"Total calls: {oracle_calls()}\n")

reset_calls()

res_D_1e3 = q1_D(1e-3)
print(f"alpha=1e-3")
if res_D_1e3[0]:
    print(f"K: {res_D_1e3[3]}")
    print(f"x^K: {res_D_1e3[1]}, f(x^K): {res_D_1e3[2]:.6e}")
print(f"Total calls: {oracle_calls()}\n")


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

init_vectors = [
    np.array((0.0, 0.0)),
    np.array((0.0, 2.0)),
    np.array((1.0e-4, 0.0)),
    np.array((-1.0e-4, 0.0)),
]

# all possible initial vectors stated in question
for x_i in init_vectors:
    reset_calls()
    print(f"x^0={x_i}, alpha={0.05}:")
    x, val, grad, k = grad_des_1(x_i, 0.05)
    print(f"K: {k}")
    print(f"x^K: {x}, f(x^K): {val:.6e}")
    print(f"Total calls: {oracle_calls()}\n")

# contour plot with trajectories
X_grid = np.linspace(-2.1, 2.1, 100)
Y_grid = np.linspace(-2.1, 2.1, 100)
X_mesh, Y_mesh = np.meshgrid(X_grid, Y_grid)
Z_grid = np.zeros_like(X_mesh)
for i in range(X_mesh.shape[0]):
    for j in range(X_mesh.shape[1]):
        Z_grid[i, j], _ = oq2A(ROLL_NO, np.array([X_mesh[i, j], Y_mesh[i, j]]))

plt.figure(figsize=(8, 6))
cs = plt.contour(X_mesh, Y_mesh, Z_grid)
# plt.clabel(cs, inline=1, fontsize=8)

# adding the trajactories for each initial vector
colors = ["black", "blue", "green", "red"]
for idx, x0 in enumerate(init_vectors):
    _, _, _, _, traj = grad_des_1(x0, 0.05, track=True)
    plt.plot(
        traj[:, 0],
        traj[:, 1],
        color=colors[idx],
        label=rf"$\theta^{(0)} = {x0}$",
        lw=1.5,
    )
    # start points makred with o
    plt.scatter(traj[0, 0], traj[0, 1], color=colors[idx], marker="o", s=40)
    # end points marked with x
    plt.scatter(traj[-1, 0], traj[-1, 1], color=colors[idx], marker="x", s=60)
plt.xlabel(r"axis $\theta_1$")
plt.ylabel(r"axis $\theta_2$")
plt.grid(True, ls="--", alpha=0.5)
plt.title(r"Q2.I.B: Gradient descent trajactories (const step $\alpha=0.05$)")
plt.tight_layout()
plt.legend(loc="upper right")
plt.savefig(f"plots/contour_plot1_{NAME}_{ROLL_NO}.png")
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

init_vec_2 = np.array([-3.0, 1.0])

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
        alpha_grad = (alpha**2) * grad_sq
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


# const step size condition number plot
# condition number of hassian ||H|| * ||H^-1||
plt.figure(figsize=(7, 4.5))
plt.plot(
    range(1, len(res_2a_const[5]) + 1),
    res_2a_const[5],
    label=r"Standard constant ($\alpha=0.001$)",
    color="blue",
)
plt.plot(
    range(1, len(res_2b_const[5]) + 1),
    res_2b_const[5],
    label=r"Boosted constant ($\alpha=0.025$)",
    color="orange",
)
# plot the valley iteration
if res_2b_const[6]:
    plt.axvline(
        res_2b_const[6],
        color="red",
        ls=":",
        label=f"Valley ($k={res_2b_const[6]}$)",
    )
plt.xlabel("Iteration $k$")
plt.ylabel(r"Condition number")
plt.title("2.II.F Hessian condition number (const step size)")
plt.yscale("log")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/cond_plot2_constant_{NAME}_{ROLL_NO}.png")
plt.show()

# decay step size condition number plot
plt.figure(figsize=(7, 4.5))
plt.plot(
    range(1, len(res_2a_decay[5]) + 1),
    res_2a_decay[5],
    label=r"Standard decay ($\alpha_0=0.0005$)",
    color="blue",
)
plt.plot(
    range(1, len(res_2b_decay[5]) + 1),
    res_2b_decay[5],
    label=r"Boosted decay ($\alpha_0=0.05$)",
    color="orange",
)
if res_2b_decay[6]:
    plt.axvline(
        res_2b_decay[6],
        color="red",
        ls=":",
        label=f"Valley Entry ($k={res_2b_decay[6]}$)",
    )
plt.xlabel("Iteration $k$")
plt.ylabel(r"Condition number")
plt.yscale("log")
plt.title("2.II.F Hessian condition number (decay step size)")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/cond_plot2_decaying_{NAME}_{ROLL_NO}.png")
plt.show()


# contour plots

X_grid_2 = np.linspace(-3.5, 4.0, 100)
Y_grid_2 = np.linspace(-1.0, 3.5, 100)
X_mesh_2, Y_mesh_2 = np.meshgrid(X_grid_2, Y_grid_2)
Z_grid_2 = np.zeros_like(X_mesh_2)
for i in range(X_mesh_2.shape[0]):
    for j in range(X_mesh_2.shape[1]):
        Z_grid_2[i, j], _, _ = oq2B(ROLL_NO, np.array([X_mesh_2[i, j], Y_mesh_2[i, j]]))

# constant and decaying step-size trajectories
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
cs1 = ax1.contour(X_mesh_2, Y_mesh_2, Z_grid_2, levels=40)
ax1.plot(
    res_2a_const[4][:, 0],
    res_2a_const[4][:, 1],
    label="Standard constant",
    color="blue",
    lw=1.5,
)
ax1.plot(
    res_2b_const[4][:, 0],
    res_2b_const[4][:, 1],
    label="Boosted constant",
    color="orange",
    lw=1.5,
    ls="--",
)
ax1.scatter(
    init_vec_2[0],
    init_vec_2[1],
    color="black",
    marker="o",
    s=60,
    label=r"Start $\theta^{(0)}$",
)
ax1.scatter(
    res_2a_const[4][-1, 0],
    res_2a_const[4][-1, 1],
    color="blue",
    marker="x",
    s=70,
    label="End (standard)",
)
ax1.scatter(
    res_2b_const[4][-1, 0],
    res_2b_const[4][-1, 1],
    color="orange",
    marker="x",
    s=70,
    label="End (boosted)",
)
if res_2b_const[7] is not None:
    ax1.scatter(
        res_2b_const[7][0],
        res_2b_const[7][1],
        color="red",
        marker="*",
        s=140,
        label=f"Valley boost ($k={res_2b_const[6]}$)",
    )
ax1.set_xlabel(r"$\theta_1$")
ax1.set_ylabel(r"$\theta_2$")
ax1.set_title("Constant step size")
ax1.legend(loc="upper right")
ax1.grid(True, ls="--", alpha=0.5)

# decaying step-size trajectories
cs2 = ax2.contour(X_mesh_2, Y_mesh_2, Z_grid_2, levels=40)
ax2.plot(
    res_2a_decay[4][:, 0],
    res_2a_decay[4][:, 1],
    label="Standard decay",
    color="blue",
    lw=1.5,
)
ax2.plot(
    res_2b_decay[4][:, 0],
    res_2b_decay[4][:, 1],
    label="Boosted decay",
    color="orange",
    lw=1.5,
    ls="--",
)
ax2.scatter(
    init_vec_2[0],
    init_vec_2[1],
    color="black",
    marker="o",
    s=60,
    label=r"Start $\theta^{(0)}$",
)
ax2.scatter(
    res_2a_decay[4][-1, 0],
    res_2a_decay[4][-1, 1],
    color="blue",
    marker="x",
    s=70,
    label="End (Standard)",
)
ax2.scatter(
    res_2b_decay[4][-1, 0],
    res_2b_decay[4][-1, 1],
    color="orange",
    marker="x",
    s=70,
    label="End (Boosted)",
)
if res_2b_decay[7] is not None:
    ax2.scatter(
        res_2b_decay[7][0],
        res_2b_decay[7][1],
        color="red",
        marker="*",
        s=140,
        zorder=7,
        label=f"Valley Boost ($k={res_2b_decay[6]}$)",
    )
ax2.set_xlabel(r"$\theta_1$")
ax2.set_ylabel(r"$\theta_2$")
ax2.set_title("Decay step size")
ax2.legend(loc="upper right")
ax2.grid(True, ls="--", alpha=0.5)
fig.suptitle("2.II.G Contours & trajectories")
fig.tight_layout()
fig.savefig(f"plots/contour_plot2_{NAME}_{ROLL_NO}.png")
plt.show()


####### QUESTION 3 #######


def grad_des_3(y: np.ndarray, num_iters: int = 400, checkpoints: tuple[int] =(1, 5, 25, 100, 400)):
    """
    gradient descent exact line search.

    y is 256*256*3 array.
    x is 1024*1024*3 array.

    returns:
    (x, f_hist, rel_res_hist, norm_hist, saved_checkpoints)
    """
    # shorthand
    A = lambda x: oq3A(ROLL_NO, x)
    At = lambda z: oq3At(ROLL_NO, z)

    # init zero image
    x = np.zeros((1024, 1024, 3), dtype=np.float32)
    # residual r0 = -y
    r = -y.copy()
    norm_y = np.linalg.norm(y)

    f_hist = []
    rel_res_hist = []
    norm_hist = []
    saved_imgs = {}

    for k in range(1, num_iters + 1):
        # since the code is slow,
        # log every 5 iterations
        if k % 5 == 0:
            print(f"Iteration {k} / {num_iters}")
        # gradient
        g = At(r)
        # line search
        Ag = A(g)
        g_sq = np.sum(g * g)
        Ag_sq = np.sum(Ag * Ag)

        # from the derivation
        # of optimizmal step size
        alpha = g_sq / Ag_sq

        # update x and r
        x = x - alpha * g
        r = r - alpha * Ag

        # store the stats
        f_val = 0.5 * np.sum(r * r)
        rel_res = np.linalg.norm(r) / norm_y
        x_norm = np.linalg.norm(x)

        f_hist.append(f_val)
        rel_res_hist.append(rel_res)
        norm_hist.append(x_norm)

        if k in checkpoints:
            saved_imgs[k] = x.copy()

    return (x, f_hist, rel_res_hist, norm_hist, saved_imgs)


print("\nQUESTION 3: C ===================")

reset_calls()
y_clean = oq3(ROLL_NO)
x_clean, f_hist_c, res_hist_c, norm_hist_c, imgs_c = grad_des_3(y_clean, 400)
calls_c = oracle_calls()

print(f"final f(x): {f_hist_c[-1]:.6e}")
print(f"final rel res: {res_hist_c[-1]:.6e}")
print(f"final norm: {norm_hist_c[-1]:.4f}")
print(f"total calls: {calls_c}\n")

# 3.c plot: objective vs k (log scale)
plt.figure(figsize=(7, 4.5))
plt.semilogy(range(1, len(f_hist_c) + 1), f_hist_c, color="blue", lw=1.5)
plt.xlabel("iteration $k$")
plt.ylabel(r"$f(x^{(k)})$")
plt.title("3.C: objective trajectory (exact line search)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/q3_c_objective_{NAME}_{ROLL_NO}.png")
plt.show()


print("\nQUESTION 3: D ===================")

reset_calls()
y_noisy = oq4(ROLL_NO)
x_noisy, f_hist_d, res_hist_d, norm_hist_d, imgs_d = grad_des_3(y_noisy, 400)
calls_d = oracle_calls()

print(f"noisy final f(x): {f_hist_d[-1]:.6e}")
print(f"noisy final rel res: {res_hist_d[-1]:.6e}")
print(f"noisy final norm: {norm_hist_d[-1]:.4f}")
print(f"noisy total calls: {calls_d}\n")

# 3.d.i relative residual plot
plt.figure(figsize=(7, 4.5))
plt.semilogy(range(1, 401), res_hist_c, label="noiseless (oq3)", color="blue")
plt.semilogy(range(1, 401), res_hist_d, label="noisy (oq4)", color="red")
plt.xlabel("iteration $k$")
plt.ylabel("relative residual")
plt.title("3.D: relative measurement residual")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(f"plots/q3_d_residual_{NAME}_{ROLL_NO}.png")
plt.show()

# 3.d.ii norm plot
plt.figure(figsize=(7, 4.5))
plt.plot(range(1, 401), norm_hist_c, label="noiseless (oq3)", color="blue")
plt.plot(range(1, 401), norm_hist_d, label="noisy (oq4)", color="red")
plt.xlabel("iteration $k$")
plt.ylabel(r"$\|x^{(k)}\|_2$")
plt.title("3.D: iterate euclidean norm")
plt.grid(True, ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(f"plots/q3_d_norm_{NAME}_{ROLL_NO}.png")
plt.show()

# 3.d.c checkpoints image display
cps = [1, 5, 25, 100, 400]
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for idx, k in enumerate(cps):
    # clip for display only
    axes[0, idx].imshow(np.clip(imgs_c[k], 0, 1))
    axes[0, idx].set_title(f"clean k={k}")
    axes[0, idx].axis("off")

    axes[1, idx].imshow(np.clip(imgs_d[k], 0, 1))
    axes[1, idx].set_title(f"noisy k={k}")
    axes[1, idx].axis("off")
fig.suptitle("3.D: reconstruction checkpoints")
fig.tight_layout()
fig.savefig(f"plots/q3_d_checkpoints_{NAME}_{ROLL_NO}.png")
plt.show()


####### QUESTION 4 #######


def grad_des_4(y: np.ndarray, lam: float, tol: float = 1e-4, max_iters: int = 2000):
    """
    tikhonov regularized gradient descent with exact line search.

    stopping: ||grad f_lam(x)|| <= tol
    returns:
    (x, iters, rel_res, res_norm, x_norm)
    """
    # shorthand
    A = lambda x: oq3A(ROLL_NO, x)
    At = lambda z: oq3At(ROLL_NO, z)

    # init zero
    x = np.zeros((1024, 1024, 3), dtype=np.float32)
    r = -y.copy()
    norm_y = np.linalg.norm(y)

    for k in range(1, max_iters + 1):
        # grad = At(r) + lam * x
        g = At(r) + lam * x
        g_sq = np.sum(g * g)

        # convergence check
        if np.sqrt(g_sq) <= tol:
            break

        # line search
        Ag = A(g)
        Ag_sq = np.sum(Ag * Ag)
        alpha = g_sq / (Ag_sq + lam * g_sq)

        # update x and r
        x = x - alpha * g
        r = r - alpha * Ag

    rel_res = np.linalg.norm(r) / norm_y
    res_norm = np.linalg.norm(r)
    x_norm = np.linalg.norm(x)

    return (x, k, rel_res, res_norm, x_norm)


print("\nQUESTION 4: D ===================")

lambda_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
q4_results = {}

print(f"{'lambda':<10} | {'K_lambda':<10} | {'rel_residual':<16} | {'||x||_2':<10}")
print("-" * 55)

for lam in lambda_grid:
    reset_calls()
    x_l, k_l, rel_l, res_n_l, x_n_l = grad_des_4(y_noisy, lam, tol=1e-4)
    q4_results[lam] = (x_l, k_l, rel_l, res_n_l, x_n_l)
    print(f"{lam:<10.1e} | {k_l:<10} | {rel_l:<16.6e} | {x_n_l:<10.4f}")

# 4.e l-curve plot
x_norms = [q4_results[l][4] for l in lambda_grid]
discrepancies = [q4_results[l][3] for l in lambda_grid]

plt.figure(figsize=(7, 4.5))
plt.loglog(x_norms, discrepancies, "o-", color="purple", lw=1.5)
for i, l in enumerate(lambda_grid):
    plt.annotate(
        f"$\lambda={l}$",
        (x_norms[i], discrepancies[i]),
        textcoords="offset points",
        xytext=(6, 4),
        fontsize=8,
    )
plt.xlabel(r"solution norm $\|\hat{x}_\lambda\|_2$")
plt.ylabel(r"discrepancy $\|A\hat{x}_\lambda - y_{noisy}\|_2$")
plt.title("4.E: l-curve")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/q4_e_lcurve_{NAME}_{ROLL_NO}.png")
plt.show()

# 4.f best lambda pick and serialization
# select elbow from l-curve (typically 1e-2 or 1e-1)
# pick minimum discrepancy above noise floor or best visual
lam_star = 1e-2
x_opt = q4_results[lam_star][0]

# serialize unclipped float32 array
final_out = np.zeros((3, 1024, 1024, 3), dtype=np.float32)
final_out[0] = x_clean
final_out[1] = x_noisy
final_out[2] = x_opt
np.save(f"CMO2026A1_{ROLL_NO}.npy", final_out)
print(f"\nsaved CMO2026A1_{ROLL_NO}.npy with shape {final_out.shape}")

