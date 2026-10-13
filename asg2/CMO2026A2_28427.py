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
        self._val = value
    @property
    def val(self):
        return self._val
    @val.setter
    def val(self, value):
        self._val = value
# util class to store history of variable
class LoggedVar(Var):
    def __init__(self, value = None):
        super().__init__(value)
        self._history = [value] if value is not None else []
    @Var.val.setter
    def val(self, value):
        self._val = value
        self._history.append(value)
    def history(self):
        return self._history.copy()

# ##### QUESTION 1 #####

# def get_b():
#     """
#     Returns a vector b in R^100
#     """
#     rng = np.random.default_rng(ROLL_NO)
#     return rng.standard_normal(100)

# def CG_SOLVE(
#         c, tol = 1e-6, max_iter = 10000,
#         u: Var = None, norm_ratio: Var = None
#     ):
#     """
#     Conjugate gradient method to solve quad func

#     Parameters:
#     - c: case A, B, C or D
#     - tol: norm ratio stopping tolerance
#     - max_iter: maximum iterations
#     - u: optional to store direction history
#     - norm_ratio: optional  to store norm ratio history
#     Return:
#     - number iterations
#     - minimized value
#     - gradient at the solution
#     - norm ratio
#     - convergence reached or not
#     """
#     if u is None:
#         u = Var()
#     if norm_ratio is None:
#         norm_ratio = Var()

#     x = np.zeros(100)
#     b = get_b()
#     Q = lambda v: oqQ(ROLL_NO, c, v)
#     f = lambda v: 0.5 * np.dot(v, Q(v)) - np.dot(b, v)
#     grad = lambda v: Q(v) - b
#     # init dir
#     g = grad(x)
#     u.val = -g
#     norm_g0 = np.linalg.norm(g)
#     if norm_g0 == 0:
#         return 0, f(x), g, 0.0, True
#     norm_ratio.val = 1.0

#     for k in range(max_iter):
#         # compute step size
#         Qu = Q(u.val)
#         alpha = - np.dot(g, u.val) / np.dot(u.val, Qu)
#         # update x
#         x += alpha * u.val
#         g = grad(x)
#         norm_ratio.val = np.linalg.norm(g) / norm_g0
#         # check convergence
#         if norm_ratio.val <= tol:
#             return k + 1, f(x), g, norm_ratio.val, True
#         # update search direction
#         if k < max_iter - 1:
#             beta = np.dot(g, Qu) / np.dot(u.val, Qu)
#             u.val = -g + beta * u.val

#     return max_iter, f(x), g, norm_ratio.val, False

# def SD_SOLVE(
#         c, tol = 1e-6, max_iter = 10000,
#         u: Var = None, norm_ratio: Var = None
#     ):
#     """
#     Steepest descent method to sovle quad func

#     Parameters:
#     - c: case A, B, C or D
#     - tol: norm ratio stopping tolerance
#     - max_iter: maximum iterations
#     - u: optional to store direction history
#     - norm_ratio: optional to store norm ratio history
#     Return:
#     - number iterations
#     - minimized value
#     - gradient at the solution
#     - norm ratio
#     - convergence reached or not
#     """
#     if u is None:
#         u = Var()
#     if norm_ratio is None:
#         norm_ratio = Var()

#     x = np.zeros(100)
#     b = get_b()
#     Q = lambda v: oqQ(ROLL_NO, c, v)
#     f = lambda v: 0.5 * np.dot(v, Q(v)) - np.dot(b, v)
#     grad = lambda v: Q(v) - b
#     # init dir
#     g = grad(x)
#     norm_g0 = np.linalg.norm(g)
#     if norm_g0 == 0:
#         return 0, f(x), g, 0.0, True
#     norm_ratio.val = 1.0

#     for k in range(max_iter):
#         u.val = -g
#         # compute step
#         Qu = Q(u.val)
#         alpha = - np.dot(g, u.val) / np.dot(u.val, Qu)
#         # update x
#         x += alpha * u.val
#         g = grad(x)
#         norm_ratio.val = np.linalg.norm(g) / norm_g0
#         # check convergence
#         if norm_ratio.val <= tol:
#             return k + 1, f(x), g, norm_ratio.val, True

#     return max_iter, f(x), g, norm_ratio.val, False

# print("\nQUESTION 1.2: ============")

# reset_calls()

# results_table_1_2 = []
# for c in ['A', 'B', 'C', 'D']:
#     print(f"Case {c}:")
#     cg_iter, cg_val, _, cg_nr, cg_converged = CG_SOLVE(c)
#     sd_iter, sd_val, _, sd_nr, sd_converged = SD_SOLVE(c)
#     print(f"\tCG: iters = {cg_iter}, min val = {cg_val:.6f}, norm ratio = {cg_nr:.6e}, converged = {cg_converged}")
#     print(f"\tSD: iters = {sd_iter}, min val = {sd_val:.6f}, norm ratio = {sd_nr:.6e}, converged = {sd_converged}")
#     results_table_1_2.append((c, sd_iter, sd_val, cg_iter, cg_val))

# print(f"Total calls: {oracle_calls()}")

# print("\nQUESTION 1.3: ============")

# print("Generating plots...")

# # plot 1: norm ratio of gradient for all four CG cases (log scaled)
# plt.figure(figsize=(8, 5))
# cases = ['A', 'B', 'C', 'D']

# for c in cases:
#     nr_cg = LoggedVar()
#     cg_iter, cg_val, _, _, _ = CG_SOLVE(c, norm_ratio=nr_cg)
#     plt.semilogy(
#         range(cg_iter+1), nr_cg.history(),
#         label=f"Case {c} ({cg_iter} iters)",
#     )

# plt.xlabel("Iteration $k$")
# plt.ylabel(r"Norm ratio $\|g_k\| / \|g_0\|$")
# plt.title("Q1 Plot 1: CG norm ratio on 4 cases (log scaled)")
# plt.legend(loc="upper right")
# plt.tight_layout()
# plt.savefig(f"plots/q1_plot1_cg_all_cases_{NAME}_{ROLL_NO}.png")
# plt.show()

# # plot 2: norm ratio against k for CG and SD on Case C (log scaled)
# nr_cg_c = LoggedVar()
# cg_iters,_,_,_,_ = CG_SOLVE('C', norm_ratio=nr_cg_c)
# nr_sd_c = LoggedVar()
# sd_iters,_,_,_,_ = SD_SOLVE('C', norm_ratio=nr_sd_c)

# plt.figure()
# plt.semilogy(
#     range(len(nr_cg_c.history())),
#     nr_cg_c.history(),
#     label=f"CG ({cg_iters} iters)",
# )
# plt.semilogy(
#     range(len(nr_sd_c.history())),
#     nr_sd_c.history(),
#     label=f"SD ({sd_iters} iters)",
# )
# plt.xlabel("Iteration $k$")
# plt.ylabel(r"Norm ratio $\|g_k\| / \|g_0\|$")
# plt.title("Q1 Plot 2: Norm ratio of CG vs SD on case C (log scaled)")
# plt.legend(loc="upper right")
# plt.tight_layout()
# plt.savefig(f"plots/q1_plot2_cgsd_case_c_{NAME}_{ROLL_NO}.png")
# plt.show()

# print("Plots saved!")

# print("\nQUESTION 1.4: ============")

# reset_calls()

# u_var = LoggedVar()
# iter_10, _, g10, _, _ = CG_SOLVE('C', max_iter=10, u=u_var)
# U = u_var.history()[:10]

# # creating the 10x10 matrix T
# Qu_list = [oqQ(ROLL_NO, 'C', u) for u in U]
# T = np.zeros((10, 10))
# for i in range(10):
#     for j in range(10):
#         numerator = np.dot(U[i], Qu_list[j])
#         denominator = np.sqrt(np.dot(U[i], Qu_list[i])) * np.sqrt(np.dot(U[j], Qu_list[j]))
#         T[i, j] = numerator / denominator
# # print max off-diagonal entry
# max_off_diag_T = 0.0
# for i in range(10):
#     for j in range(10):
#         if i != j:
#             max_off_diag_T = max(max_off_diag_T, abs(T[i, j]))
# print(f"(i) max absolute off-diagonal entry in T: {max_off_diag_T:.6e}")

# norm_g10 = np.linalg.norm(g10)
# orth_ratios = [
#     np.abs(np.dot(u, g10)) / (np.linalg.norm(u) * norm_g10) for u in U
# ]
# max_orth = np.max(orth_ratios)
# print(f"(ii) max value: {max_orth:.6e}")

# print("\nQUESTION 1.5: ============")

# def CG_RESTART(
#         c, m: int, tol: float = 1e-6, max_iter: int = 10000,
#         u: Var = None, norm_ratio: Var = None
#     ):
#     """
#     Restarted CG at every m stesp.
#     Direction is reset u^{k+1} = -g_{k+1} whenever k+1 is a multiple of m.

#     Parameters:
#     - c: case 'A', 'B', 'C' or 'D'
#     - m: restart in iterations?
#     - tol: tolerance
#     - max_iter: maximum iterations
#     - u: optional to track histroy
#     - norm_ratio: optional to track history
#     Returns:
#     - number of iterations
#     - minimized function value f(x)
#     - gradient at final iterate
#     - final relative residual
#     - converged flag (True/False)
#     """
#     if u is None:
#         u = Var()
#     if norm_ratio is None:
#         norm_ratio = Var()

#     x = np.zeros(100)
#     b = get_b()
#     Q = lambda v: oqQ(ROLL_NO, c, v)
#     f = lambda v: 0.5 * np.dot(v, Q(v)) - np.dot(b, v)
#     grad = lambda v: Q(v) - b
#     g = grad(x)
#     u.val = -g
#     norm_g0 = np.linalg.norm(g)
#     if norm_g0 == 0:
#         return 0, f(x), g, 0.0, True
#     norm_ratio.val = 1.0

#     for k in range(max_iter):
#         Qu = Q(u.val)
#         alpha = - np.dot(g, u.val) / np.dot(u.val, Qu)
#         x += alpha * u.val
#         g = grad(x)
#         norm_ratio.val = np.linalg.norm(g) / norm_g0
#         if norm_ratio.val <= tol:
#             return k + 1, f(x), g, norm_ratio.val, True
#         if (k + 1) % m == 0:
#             # Reset direction to steepest descent
#             u.val = -g
#         else:
#             beta = np.dot(g, Qu) / np.dot(u.val, Qu)
#             u.val = -g + beta * u.val

#     return max_iter, f(x), g, norm_ratio.val, False

# reset_calls()

# restart_results = []

# for m in range(3, 11):
#     print(f"Restarting CG with m={m} and case D:")
#     it, val, _, nr, conv = CG_RESTART('D', m=m)
#     restart_results.append((m, it))
#     print(f"\titers = {it:3d}, f(x^K) = {val:.6f}, norm ratio = {nr}, converged = {conv}")

# # Plot of iterations against m
# m_vals = [r[0] for r in restart_results]
# iter_counts = [r[1] for r in restart_results]

# plt.figure()
# plt.plot(m_vals, iter_counts, marker='o')
# plt.xlabel("Restart period $m$")
# plt.ylabel("Iterations to convergence")
# plt.title("Q1.5: Restarted CG on Case D (Iterations vs $m$)")
# plt.xticks(m_vals)
# plt.tight_layout()
# plt.savefig(f"plots/q1_restarted_cg_case_d_{NAME}_{ROLL_NO}.png")
# plt.show()

# for m in range(3, 11):
#     print(f"Restarting CG with m={m} and case C:")
#     it, val, _, nr, conv = CG_RESTART('C', m=m)
#     restart_results.append((m, it))
#     print(f"\titers = {it:3d}, f(x^K) = {val:.6f}, norm ratio = {nr}, converged = {conv}")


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
        lam = 1e-3, norm_ratio: Var = None
    ):
    """
    Gradient descent method to solve with exact line search

    Parameters:
    - tol: norm ratio stopping tolerance
    - max_iter: maximum iterations
    - lam: regularization parameter
    - x: optional to store iterate history
    - norm_ratio: optional  to store norm ratio history
    Return:
    - number iterations
    - minimized value
    - gradient at the solution
    - norm ratio
    - convergence reached or not
    """
    if norm_ratio is None:
        norm_ratio = Var()

    # initialize x and compute initial gradient and function value
    x = np.zeros((2, 150, 136))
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
        x += alpha * r
        r -= alpha * Mr
        # check convergence
        norm_ratio.val = np.linalg.norm(r.ravel(), 2) / norm_b
        if norm_ratio.val <= tol:
            return k+1, x, True

    return max_iter, x, False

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

def CG_SOLVE(
        tol = 1e-6, max_iter = 500,
        lam = 1e-3, norm_ratio: Var = None
    ):
    """
    Conjugate gradient method to solve with exact line search

    Parameters:
    - tol: norm ratio stopping tolerance
    - max_iter: maximum iterations
    - lam: regularization parameter
    - x: optional to store iterate history
    - norm_ratio: optional  to store norm ratio history
    Return:
    - number iterations
    - minimized value
    - gradient at the solution
    - norm ratio
    - convergence reached or not
    """
    pass