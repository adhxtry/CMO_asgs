from oracle_2026A2 import oqQ, oq2y, oq2A, oq2At, oq3f, oq3g, oq3h
from oracle_2026A2 import oracle_calls, reset_calls

import numpy as np
import matplotlib.pyplot as plt

import os

if not os.path.exists("plots"):
    os.makedirs("plots")

# Initialize seeds based on name and roll number
NAME: str = "Adheesh_Trivedi"
ROLL_NO: int = 28427

# util base class
class Var:
    def __init__(self, value = None):
        self._val = value.copy() if hasattr(value, 'copy') else value
    @property
    def val(self):
        return self._val
    @val.setter
    def val(self, value):
        self._val = value.copy() if hasattr(value, 'copy') else value
# util class to store history of variable
class LoggedVar(Var):
    def __init__(self, value = None):
        super().__init__(value)
        self._history = [self._val] if value is not None else []
    @Var.val.setter
    def val(self, value):
        v = value.copy() if hasattr(value, 'copy') else value
        self._val = v
        self._history.append(v)
    def history(self):
        return [h.copy() if hasattr(h, 'copy') else h for h in self._history]

##### QUESTION 1 #####

def get_b():
    """
    Returns a vector b in R^100
    """
    rng = np.random.default_rng(ROLL_NO)
    return rng.standard_normal(100)

def CG_SOLVE(
        c, tol = 1e-6, max_iter = 10000,
        u: Var = None, norm_ratio: Var = None
    ):
    """
    Conjugate gradient method to solve quad func

    Parameters:
    - c: case A, B, C or D
    - tol: norm ratio stopping tolerance
    - max_iter: maximum iterations
    - u: optional to store direction history
    - norm_ratio: optional  to store norm ratio history
    Return:
    - number iterations
    - minimized value
    - gradient at the solution
    - norm ratio
    - convergence reached or not
    """
    if u is None:
        u = Var()
    if norm_ratio is None:
        norm_ratio = Var()

    x = np.zeros(100)
    b = get_b()
    Q = lambda v: oqQ(ROLL_NO, c, v)
    f = lambda v: 0.5 * np.dot(v, Q(v)) - np.dot(b, v)
    grad = lambda v: Q(v) - b
    # init dir
    g = grad(x)
    u.val = -g
    norm_g0 = np.linalg.norm(g)
    if norm_g0 == 0:
        return 0, f(x), g, 0.0, True
    norm_ratio.val = 1.0

    for k in range(max_iter):
        # compute step size
        Qu = Q(u.val)
        alpha = - np.dot(g, u.val) / np.dot(u.val, Qu)
        # update x
        x += alpha * u.val
        g = grad(x)
        norm_ratio.val = np.linalg.norm(g) / norm_g0
        # check convergence
        if norm_ratio.val <= tol:
            return k + 1, f(x), g, norm_ratio.val, True
        # update search direction
        if k < max_iter - 1:
            beta = np.dot(g, Qu) / np.dot(u.val, Qu)
            u.val = -g + beta * u.val

    return max_iter, f(x), g, norm_ratio.val, False

def SD_SOLVE(
        c, tol = 1e-6, max_iter = 10000,
        u: Var = None, norm_ratio: Var = None
    ):
    """
    Steepest descent method to sovle quad func

    Parameters:
    - c: case A, B, C or D
    - tol: norm ratio stopping tolerance
    - max_iter: maximum iterations
    - u: optional to store direction history
    - norm_ratio: optional to store norm ratio history
    Return:
    - number iterations
    - minimized value
    - gradient at the solution
    - norm ratio
    - convergence reached or not
    """
    if u is None:
        u = Var()
    if norm_ratio is None:
        norm_ratio = Var()

    x = np.zeros(100)
    b = get_b()
    Q = lambda v: oqQ(ROLL_NO, c, v)
    f = lambda v: 0.5 * np.dot(v, Q(v)) - np.dot(b, v)
    grad = lambda v: Q(v) - b
    # init dir
    g = grad(x)
    norm_g0 = np.linalg.norm(g)
    if norm_g0 == 0:
        return 0, f(x), g, 0.0, True
    norm_ratio.val = 1.0

    for k in range(max_iter):
        u.val = -g
        # compute step
        Qu = Q(u.val)
        alpha = - np.dot(g, u.val) / np.dot(u.val, Qu)
        # update x
        x += alpha * u.val
        g = grad(x)
        norm_ratio.val = np.linalg.norm(g) / norm_g0
        # check convergence
        if norm_ratio.val <= tol:
            return k + 1, f(x), g, norm_ratio.val, True

    return max_iter, f(x), g, norm_ratio.val, False

print("\nQUESTION 1.2: ============")

reset_calls()

results_table_1_2 = []
for c in ['A', 'B', 'C', 'D']:
    print(f"Case {c}:")
    cg_iter, cg_val, _, cg_nr, cg_converged = CG_SOLVE(c)
    sd_iter, sd_val, _, sd_nr, sd_converged = SD_SOLVE(c)
    print(f"\tCG: iters = {cg_iter}, min val = {cg_val:.6f}, norm ratio = {cg_nr:.6e}, converged = {cg_converged}")
    print(f"\tSD: iters = {sd_iter}, min val = {sd_val:.6f}, norm ratio = {sd_nr:.6e}, converged = {sd_converged}")
    results_table_1_2.append((c, sd_iter, sd_val, cg_iter, cg_val))

print(f"Total calls: {oracle_calls()}")

print("\nQUESTION 1.3: ============")

print("Generating plots...")

# plot 1: norm ratio of gradient for all four CG cases (log scaled)
plt.figure(figsize=(8, 5))
cases = ['A', 'B', 'C', 'D']

for c in cases:
    nr_cg = LoggedVar()
    cg_iter, cg_val, _, _, _ = CG_SOLVE(c, norm_ratio=nr_cg)
    plt.semilogy(
        range(cg_iter+1), nr_cg.history(),
        label=f"Case {c} ({cg_iter} iters)",
    )

plt.xlabel("Iteration $k$")
plt.ylabel(r"Norm ratio $\|g_k\| / \|g_0\|$")
plt.title("Q1 Plot 1: CG norm ratio on 4 cases (log scaled)")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig(f"plots/q1_plot1_cg_all_cases_{NAME}_{ROLL_NO}.png")
plt.show()

# plot 2: norm ratio against k for CG and SD on Case C (log scaled)
nr_cg_c = LoggedVar()
cg_iters,_,_,_,_ = CG_SOLVE('C', norm_ratio=nr_cg_c)
nr_sd_c = LoggedVar()
sd_iters,_,_,_,_ = SD_SOLVE('C', norm_ratio=nr_sd_c)

plt.figure()
plt.semilogy(
    range(len(nr_cg_c.history())),
    nr_cg_c.history(),
    label=f"CG ({cg_iters} iters)",
)
plt.semilogy(
    range(len(nr_sd_c.history())),
    nr_sd_c.history(),
    label=f"SD ({sd_iters} iters)",
)
plt.xlabel("Iteration $k$")
plt.ylabel(r"Norm ratio $\|g_k\| / \|g_0\|$")
plt.title("Q1 Plot 2: Norm ratio of CG vs SD on case C (log scaled)")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig(f"plots/q1_plot2_cgsd_case_c_{NAME}_{ROLL_NO}.png")
plt.show()

print("Plots saved!")

print("\nQUESTION 1.4: ============")

reset_calls()

u_var = LoggedVar()
iter_10, _, g10, _, _ = CG_SOLVE('C', max_iter=10, u=u_var)
U = u_var.history()[:10]

# creating the 10x10 matrix T
Qu_list = [oqQ(ROLL_NO, 'C', u) for u in U]
T = np.zeros((10, 10))
for i in range(10):
    for j in range(10):
        numerator = np.dot(U[i], Qu_list[j])
        denominator = np.sqrt(np.dot(U[i], Qu_list[i])) * np.sqrt(np.dot(U[j], Qu_list[j]))
        T[i, j] = numerator / denominator
# print max off-diagonal entry
max_off_diag_T = 0.0
for i in range(10):
    for j in range(10):
        if i != j:
            max_off_diag_T = max(max_off_diag_T, abs(T[i, j]))
print(f"(i) max absolute off-diagonal entry in T: {max_off_diag_T:.6e}")

norm_g10 = np.linalg.norm(g10)
orth_ratios = [
    np.abs(np.dot(u, g10)) / (np.linalg.norm(u) * norm_g10) for u in U
]
max_orth = np.max(orth_ratios)
print(f"(ii) max value: {max_orth:.6e}")

print("\nQUESTION 1.5: ============")

def CG_RESTART(
        c, m: int, tol: float = 1e-6, max_iter: int = 10000,
        u: Var = None, norm_ratio: Var = None
    ):
    """
    Restarted CG at every m stesp.
    Direction is reset u^{k+1} = -g_{k+1} whenever k+1 is a multiple of m.

    Parameters:
    - c: case 'A', 'B', 'C' or 'D'
    - m: restart in iterations?
    - tol: tolerance
    - max_iter: maximum iterations
    - u: optional to track histroy
    - norm_ratio: optional to track history
    Returns:
    - number of iterations
    - minimized function value f(x)
    - gradient at final iterate
    - final relative residual
    - converged flag (True/False)
    """
    if u is None:
        u = Var()
    if norm_ratio is None:
        norm_ratio = Var()

    x = np.zeros(100)
    b = get_b()
    Q = lambda v: oqQ(ROLL_NO, c, v)
    f = lambda v: 0.5 * np.dot(v, Q(v)) - np.dot(b, v)
    grad = lambda v: Q(v) - b
    g = grad(x)
    u.val = -g
    norm_g0 = np.linalg.norm(g)
    if norm_g0 == 0:
        return 0, f(x), g, 0.0, True
    norm_ratio.val = 1.0

    for k in range(max_iter):
        Qu = Q(u.val)
        alpha = - np.dot(g, u.val) / np.dot(u.val, Qu)
        x += alpha * u.val
        g = grad(x)
        norm_ratio.val = np.linalg.norm(g) / norm_g0
        if norm_ratio.val <= tol:
            return k + 1, f(x), g, norm_ratio.val, True
        if (k + 1) % m == 0:
            # Reset direction to steepest descent
            u.val = -g
        else:
            beta = np.dot(g, Qu) / np.dot(u.val, Qu)
            u.val = -g + beta * u.val

    return max_iter, f(x), g, norm_ratio.val, False

reset_calls()

restart_results = []

for m in range(3, 11):
    print(f"Restarting CG with m={m} and case D:")
    it, val, _, nr, conv = CG_RESTART('D', m=m)
    restart_results.append((m, it))
    print(f"\titers = {it:3d}, f(x^K) = {val:.6f}, norm ratio = {nr}, converged = {conv}")

# Plot of iterations against m
m_vals = [r[0] for r in restart_results]
iter_counts = [r[1] for r in restart_results]

plt.figure()
plt.plot(m_vals, iter_counts, marker='o')
plt.xlabel("Restart period $m$")
plt.ylabel("Iterations to convergence")
plt.title("Q1.5: Restarted CG on Case D (Iterations vs $m$)")
plt.xticks(m_vals)
plt.tight_layout()
plt.savefig(f"plots/q1_restarted_cg_case_d_{NAME}_{ROLL_NO}.png")
plt.show()

for m in range(3, 11):
    print(f"Restarting CG with m={m} and case C:")
    it, val, _, nr, conv = CG_RESTART('C', m=m)
    restart_results.append((m, it))
    print(f"\titers = {it:3d}, f(x^K) = {val:.6f}, norm ratio = {nr}, converged = {conv}")


##### QUESTION 2 #####

A = lambda x: oq2A(ROLL_NO, x)
At = lambda x: oq2At(ROLL_NO, x)
y = oq2y(ROLL_NO)
b = At(y)

print("\nQUESTION 2.A: ============")

# random x and z of size 2x150x136
x = np.random.rand(2, 150, 136) * 2
z = np.random.rand(2, 8, 150, 136) * 2
# compute the value to be reported
left = np.sum(A(x) * z)
right = np.sum(x * At(z))
numerator = np.abs(left - right)
val = numerator / np.abs(left)
print(f"Relative difference is: {val}")

print("\nQUESTION 2.B: ============")

def GD_SOLVE(
        tol = 1e-6, max_iter = 500,
        lam = 1e-3, x: Var = None, norm_ratio: Var = None
    ):
    """
    Gradient descent method to solve with exact line search

    Parameters:
    - tol: norm ratio stopping tolerance
    - max_iter: maximum iterations
    - lam: regularization parameter
    - x: optional to store iterate history
    - norm_ratio: optional to store norm ratio history
    Return:
    - number iterations
    - final iterate x
    - convergence reached or not
    """
    if x is None:
        x = Var()
    if norm_ratio is None:
        norm_ratio = Var()

    # initialize x and compute initial gradient and function value
    cur_x = np.zeros((2, 150, 136))
    x.val = np.copy(cur_x)
    norm_b = np.linalg.norm(b.ravel(), 2)
    r = np.copy(b)
    norm_ratio.val = 1.

    # gradient descent
    for k in range(max_iter):
        # compute Mr
        Ar = A(r)
        AtAr = At(Ar)
        Mr = AtAr + lam * r
        # exact LS step size
        rr = np.sum(r * r)
        rMr = np.sum(r * Mr)
        alpha = rr / rMr
        # update x and r
        x.val = x.val + alpha * r
        r -= alpha * Mr
        # check convergence
        norm_ratio.val = np.linalg.norm(r.ravel(), 2) / norm_b
        if norm_ratio.val <= tol:
            return k+1, np.copy(x.val), True

    return max_iter, np.copy(x.val), False

# run for tol = 1.e-3 and tol = 1.e-6
tol_values = [1.e-3, 1.e-6]
for tol in tol_values:

    reset_calls()
    norm_ratio_var = LoggedVar()
    iters, x_sol, converged = GD_SOLVE(tol=tol, norm_ratio=norm_ratio_var)
    print(f"tol = {tol:.1e}:")
    print(f"\titers = {iters}, converged = {converged}, total calls = {oracle_calls()}")

    # plot norm ratio history
    plt.figure()
    plt.semilogy(range(iters+1), norm_ratio_var.history())
    plt.xlabel("Iteration $k$")
    plt.ylabel(r"Norm ratio $\|r_k\| / \|b\|$")
    plt.title(f"Q2.B: GD norm ratio history (tol={tol:.1e})")
    plt.tight_layout()
    plt.savefig(f"plots/q2_gd_norm_ratio_tol_{tol:.1e}_{NAME}_{ROLL_NO}.png")
    plt.show()

    # plot the image sqrt(x_sol[0]**2 + x_sol[1]**2)
    x_img = x_sol[0] + 1j * x_sol[1]
    mag = np.abs(x_img)
    plt.figure()
    plt.title(f"Q2.B: GD recovered image (tol={tol:.1e})")
    plt.imshow(mag, cmap='gray')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"plots/q2_gd_recovered_image_tol_{tol:.1e}_{NAME}_{ROLL_NO}.png")
    plt.show()

    # norm of image
    norm_img = np.linalg.norm(mag.ravel(), 2)
    print(f"\tnorm of recovered iamge = {norm_img:.6f}")

print("\nQUESTION 2.C: ============")

def CG_SOLVE(
        tol = 1e-6, max_iter = 500,
        lam = 1e-3, x: Var = None, norm_ratio: Var = None
    ):
    """
    Conjugate gradient method to solve Mx = b

    Parameters:
    - tol: norm ratio stopping tolerance
    - max_iter: maximum iterations
    - lam: regularization parameter
    - x: optional to store iterate history
    - norm_ratio: optional to store norm ratio history
    Return:
    - number iters K
    - final iterate x
    - convergence reached or not
    """
    if x is None:
        x = Var()
    if norm_ratio is None:
        norm_ratio = Var()

    cur_x = np.zeros((2, 150, 136))
    x.val = np.copy(cur_x)
    norm_b = np.linalg.norm(b.ravel(), 2)
    r = np.copy(b)
    p = np.copy(r)
    rs_old = np.sum(r * r)
    norm_ratio.val = 1.0
    # run conj gradients
    for k in range(max_iter):
        Ap = A(p)
        AtAp = At(Ap)
        Mp = AtAp + lam * p
        # find step size
        pMp = np.sum(p * Mp)
        alpha = rs_old / pMp
        #update x and r
        x.val = x.val + alpha * p
        r -= alpha * Mp
        # check convergence
        norm_ratio.val = np.linalg.norm(r.ravel(), 2) / norm_b
        if norm_ratio.val <= tol:
            return k + 1, np.copy(x.val), True
        # gram scemadit update
        rs_new = np.sum(r * r)
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new

    return max_iter, np.copy(x.val), False

# ruin CG for tol = 1.e-3 and tol = 1.e-6
for tol in tol_values:
    reset_calls()
    norm_ratio_var = LoggedVar()
    iters, x_sol, converged = CG_SOLVE(
        tol=tol, norm_ratio=norm_ratio_var
    )
    status_str = str(iters) if converged else "not reached"
    print(f"CG tol = {tol:.1e}:")
    print(f"\titers = {status_str}, converged = {converged}, total calls = {oracle_calls()}")

    # plot norm ratio history
    plt.figure()
    plt.semilogy(range(iters+1), norm_ratio_var.history())
    plt.xlabel("Iteration $k$")
    plt.ylabel(r"Norm ratio $\|r_k\| / \|b\|$")
    plt.title(f"Q2.C: CG norm ratio history (tol={tol:.1e})")
    plt.tight_layout()
    plt.savefig(f"plots/q2_cg_norm_ratio_tol_{tol:.1e}_{NAME}_{ROLL_NO}.png")
    plt.show()

    # plot the image sqrt(x_sol[0]**2 + x_sol[1]**2)
    x_img = x_sol[0] + 1j * x_sol[1]
    mag = np.abs(x_img)
    plt.figure()
    plt.title(f"Q2.C: CG recovered image (tol={tol:.1e})")
    plt.imshow(mag, cmap='gray')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"plots/q2_cg_recovered_image_tol_{tol:.1e}_{NAME}_{ROLL_NO}.png")
    plt.show()

    # norm of image
    norm_img = np.linalg.norm(mag.ravel(), 2)
    print(f"\tnorm of recovered image = {norm_img:.6f}")

# Plot rho_k against k for both methods on one set of axes with log vertical axis (k = 0, ..., 500)
nr_gd_500 = LoggedVar()
GD_SOLVE(tol=0.0, max_iter=500, norm_ratio=nr_gd_500)

nr_cg_500 = LoggedVar()
CG_SOLVE(tol=0.0, max_iter=500, norm_ratio=nr_cg_500)

plt.figure(figsize=(8, 5))
plt.semilogy(range(len(nr_gd_500.history())), nr_gd_500.history(), label="Gradient Descent (GD)")
plt.semilogy(range(len(nr_cg_500.history())), nr_cg_500.history(), label="Conjugate Gradient (CG)")
plt.xlabel("Iteration $k$")
plt.ylabel(r"Relative residual $\rho_k = \|r_k\| / \|b\|$")
plt.title("Q2.C: Convergence Comparison of GD and CG (log scale)")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/q2_c_rho_gd_vs_cg_{NAME}_{ROLL_NO}.png")
plt.show()

# plt magnitude of x^25 for both method with b in comparison
_, x_gd_25, _ = GD_SOLVE(tol=0.0, max_iter=25)
_, x_cg_25, _ = CG_SOLVE(tol=0.0, max_iter=25)

mag_b = np.abs(b[0] + 1j * b[1])
mag_gd_25 = np.abs(x_gd_25[0] + 1j * x_gd_25[1])
mag_cg_25 = np.abs(x_cg_25[0] + 1j * x_cg_25[1])

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(mag_b, cmap='gray')
axes[0].set_title(r"Reference: $|b| = |A^T y|$")
axes[0].axis('off')

axes[1].imshow(mag_gd_25, cmap='gray')
axes[1].set_title(r"GD at $k=25$ ($|x_{\text{GD}}^{(25)}|$)")
axes[1].axis('off')

axes[2].imshow(mag_cg_25, cmap='gray')
axes[2].set_title(r"CG at $k=25$ ($|x_{\text{CG}}^{(25)}|$)")
axes[2].axis('off')

plt.suptitle("Q2.C: Magnitude comparison at $k=25$ with ref $b$")
plt.tight_layout()
plt.savefig(f"plots/q2_c_reconstructions_k25_{NAME}_{ROLL_NO}.png")
plt.show()

print("\nQUESTION 2.D: ============")

# (b) Compute x* as CG iterate once rho_k < 10^-10
k_star, x_star, conv_star = CG_SOLVE(tol=1e-10, max_iter=500)
print(f"Computed x* at CG iteration k = {k_star} (converged: {conv_star})")

# iterates x^(k) for k = 0, ..., 500 for both methods
x_gd_logged = LoggedVar()
x_cg_logged = LoggedVar()
GD_SOLVE(tol=0.0, max_iter=500, x=x_gd_logged)
CG_SOLVE(tol=0.0, max_iter=500, x=x_cg_logged)
gd_iterates = x_gd_logged.history()
cg_iterates = x_cg_logged.history()

# calc |e|_M = sqrt(e^T M e)
def compute_M_norm(e, lam=1e-3):
    Ae = A(e)
    AtAe = At(Ae)
    Me = AtAe + lam * e
    eMe = np.sum(e * Me)
    return np.sqrt(max(0., eMe))

e_M_gd = [compute_M_norm(x_k - x_star) for x_k in gd_iterates]
e_M_cg = [compute_M_norm(x_k - x_star) for x_k in cg_iterates]

# Plot ||e_GD^(k)||_M and ||e_CG^(k)||_M for k = 0, ..., 500
plt.figure(figsize=(8, 5))
plt.semilogy(range(len(e_M_gd)), e_M_gd, label=r"$\|e_{\text{GD}}^{(k)}\|_M$")
plt.semilogy(range(len(e_M_cg)), e_M_cg, label=r"$\|e_{\text{CG}}^{(k)}\|_M$")
plt.xlabel("Iteration $k$")
plt.ylabel(r"Energy norm $\|e^{(k)}\|_M$")
plt.title(r"Q2.D: Energy norm of error $\|e^{(k)}\|_M$ vs $k$")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"plots/q2_d_energy_norm_error_{NAME}_{ROLL_NO}.png")
plt.show()

# Verification printout of theoretical inequality ||e_CG^(k)||_M <= ||e_GD^(k)||_M
for k_check in [0, 1, 2, 3, 5, 10, 20, 50, 100, 200]:
    if k_check < len(e_M_gd):
        print(f"k = {k_check:3d}: ||e_GD||_M = {e_M_gd[k_check]:.4e}, ||e_CG||_M = {e_M_cg[k_check]:.4e}, CG <= GD: {e_M_cg[k_check] <= e_M_gd[k_check] + 1e-12}")


##### QUESTION 3 #####

# starting points
start_pts = [
    np.array([-2.0, 2.0]),
    np.array([2.0, 2.0]),
    np.array([0.0, 1.0]),
    np.array([-0.5, 1.0])
]

# newton method step size 1
def NEWTON_SOLVE(x0, tol=1e-8, max_iter=10000, x: Var = None):
    """
    newton step size 1
    """
    if x is None:
        x = Var()
    x.val = np.array(x0, dtype=float)
    for k in range(max_iter):
        g = oq3g(x.val)
        if np.linalg.norm(g, 2) <= tol:
            return k, np.copy(x.val), True
        h = oq3h(x.val)
        step = np.linalg.solve(h, g)
        x.val = x.val - step
    g = oq3g(x.val)
    return max_iter, np.copy(x.val), np.linalg.norm(g, 2) <= tol

# gd method step size 0.01
def GD3_SOLVE(x0, lr=0.01, tol=1e-8, max_iter=10000, x: Var = None):
    """
    gd step size 0.01
    """
    if x is None:
        x = Var()
    x.val = np.array(x0, dtype=float)
    for k in range(max_iter):
        g = oq3g(x.val)
        if np.linalg.norm(g, 2) <= tol:
            return k, np.copy(x.val), True
        x.val = x.val - lr * g
    g = oq3g(x.val)
    return max_iter, np.copy(x.val), np.linalg.norm(g, 2) <= tol

# classify stationary point with hessian eigenvalues
def classify_pt(pt):
    h = oq3h(pt)
    eig = np.linalg.eigvals(h)
    if np.all(eig > 1e-6):
        return "local minimiser"
    elif np.all(eig < -1e-6):
        return "local maximiser"
    elif np.any(eig > 1e-6) and np.any(eig < -1e-6):
        return "saddle point"
    return "undetermined"

print("\nQUESTION 3.1(a) & 3.2: run algorithms and count calls")

# store runs
newton_runs = []
gd_runs = []

for pt in start_pts:
    pt_str = f"({pt[0]}, {pt[1]})"

    # newton run
    reset_calls()
    x_newton_var = LoggedVar()
    n_iter, n_x, n_conv = NEWTON_SOLVE(pt, x=x_newton_var)
    n_type = classify_pt(n_x)
    newton_runs.append({
        'pt': pt,
        'iters': n_iter,
        'sol': n_x,
        'conv': n_conv,
        'calls': oracle_calls(),
        'hist': x_newton_var.history(),
        'type': n_type
    })
    print(f"Starting point: {pt_str}")
    print("\tNewton:")
    print(f"\titers: {n_iter}, converged: {n_conv}, x*: {np.array2string(n_x, precision=4):<25}, type: {n_type}")
    print("\ttotal calls:", oracle_calls())

    # gd run
    reset_calls()
    x_gd_var = LoggedVar()
    g_iter, g_x, g_conv = GD3_SOLVE(pt, x=x_gd_var)
    g_type = classify_pt(g_x)
    gd_runs.append({
        'pt': pt,
        'iters': g_iter,
        'sol': g_x,
        'conv': g_conv,
        'calls': oracle_calls(),
        'hist': x_gd_var.history(),
        'type': g_type
    })
    print("\tGD:")
    print(f"\titers: {g_iter}, converged: {g_conv}, x*: {np.array2string(g_x, precision=4):<25}, type: {g_type}")
    print("\ttotal calls:", oracle_calls())

print("\nQUESTION 3.1(b): convergence error plots")

# newton error plot
plt.figure(figsize=(8, 5))
for run in newton_runs:
    hist = run['hist']
    x_star = run['sol']
    errs = [np.linalg.norm(xk - x_star, 2) for xk in hist]
    errs = np.maximum(errs, 1e-16)
    pt_label = f"({run['pt'][0]}, {run['pt'][1]})"
    plt.semilogy(range(len(errs)), errs, marker='o', markersize=3, label=f"start {pt_label}")

plt.xlabel("iteration $k$")
plt.ylabel(r"error $\|x_k - x^*\|$")
plt.title("Q3.1(b): newton error vs iteration")
plt.legend()
plt.tight_layout()
plt.savefig(f"plots/q3_b_newton_error_{NAME}_{ROLL_NO}.png")
plt.show()

# gd error plot
plt.figure(figsize=(8, 5))
for run in gd_runs:
    hist = run['hist']
    x_star = run['sol']
    errs = [np.linalg.norm(xk - x_star, 2) for xk in hist]
    errs = np.maximum(errs, 1e-16)
    pt_label = f"({run['pt'][0]}, {run['pt'][1]})"
    plt.semilogy(range(len(errs)), errs, label=f"start {pt_label}")

plt.xlabel("iteration $k$")
plt.ylabel(r"error $\|x_k - x^*\|$")
plt.title("Q3.1(b): gd error vs iteration")
plt.legend()
plt.tight_layout()
plt.savefig(f"plots/q3_b_gd_error_{NAME}_{ROLL_NO}.png")
plt.show()

print("\nQUESTION 3.1(c): contour plots for newton")

# 4 separate contour plots
for idx, run in enumerate(newton_runs):
    pts = np.array(run['hist'])
    x_min, x_max = min(pts[:, 0].min(), -3.0) - 1.0, max(pts[:, 0].max(), 3.0) + 1.0
    y_min, y_max = min(pts[:, 1].min(), -1.0) - 1.0, max(pts[:, 1].max(), 3.0) + 1.0

    # grid for contour
    gx = np.linspace(x_min, x_max, 100)
    gy = np.linspace(y_min, y_max, 100)
    GX, GY = np.meshgrid(gx, gy)
    GZ = np.zeros_like(GX)
    for i in range(GX.shape[0]):
        for j in range(GX.shape[1]):
            GZ[i, j] = oq3f(np.array([GX[i, j], GY[i, j]]))

    plt.figure(figsize=(7, 6))
    cs = plt.contour(GX, GY, GZ, levels=40, cmap='viridis')
    plt.clabel(cs, inline=1, fontsize=8)
    plt.plot(pts[:, 0], pts[:, 1], 'r.-', linewidth=1.5, markersize=6, label="newton iterates")
    plt.plot(pts[0, 0], pts[0, 1], 'go', markersize=6, label=f"start ({run['pt'][0]}, {run['pt'][1]})")
    plt.plot(pts[-1, 0], pts[-1, 1], 'k*', markersize=10, label=f"end ({run['sol'][0]:.2f}, {run['sol'][1]:.2f})")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.title(f"Q3.1(c): contour with newton path from ({run['pt'][0]}, {run['pt'][1]})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"plots/q3_c_contour_pt{idx+1}_{NAME}_{ROLL_NO}.png")
    plt.show()

print("\nQUESTION 3.1(d): scipy minimize check")

# scipy optimize check
from scipy.optimize import minimize

print(f"{'start pt':<15} | {'method':<10} | {'success':<8} | {'scipy solution':<25} | {'f(x*)':<10}")
print("-" * 75)

for pt in start_pts:
    pt_str = f"({pt[0]}, {pt[1]})"
    res = minimize(oq3f, pt, jac=oq3g, method='BFGS')
    print(f"{pt_str:<15} | {'BFGS':<10} | {str(res.success):<8} | {np.array2string(res.x, precision=4):<25} | {res.fun:.4e}")