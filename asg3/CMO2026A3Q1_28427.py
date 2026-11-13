from oracle_2026A3 import oq1y,oq1A,oq1At,oracle_calls,reset_calls,oq2,report,M,GAMMA

import numpy as np
import matplotlib.pyplot as plt
import os

if not os.path.exists('plots'):
    os.makedirs('plots')

NAME: str = "Adheesh_Trivedi"
ROLL_NO: int = 28427

def save_plot(name: str):
    """
    plots saving helper
    """
    plt.savefig(f"plots/CMO2026A3_{ROLL_NO}_{name}.png", dpi=300)

def pageplots(x: list[np.ndarray], titles: list[str] = None):
    """
    plots list of page images using subplots
    """
    fig, axs = plt.subplots(1, len(x), figsize=(15, 5))
    for i in range(len(x)):
        axs[i].imshow(1 - x[i].reshape(256, 256), cmap='gray', vmin=0, vmax=1)
        axs[i].axis('off')
        if titles is not None:
            axs[i].set_title(titles[i])
    plt.tight_layout()

# util base vairiable class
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


# noisy image
y: np.ndarray = oq1y(ROLL_NO)
# shorthand functions for A and A^T
A = lambda x: oq1A(ROLL_NO, x)
At = lambda x: oq1At(ROLL_NO, x)
# computed once
b: np.ndarray = At(y)
norm_b: float = np.linalg.norm(b)
# projection function
Pc = lambda x: np.clip(x, 0, 1)

def f_lam(x: np.ndarray, lam: float = 1e-3) -> float:
    """the main objective"""
    return .5 * ( np.linalg.norm(A(x) - y)**2 + lam * np.linalg.norm(x)**2 )

###### Question 1.B ######

def grad_proj(
        x0: np.ndarray = None,
        tau: float = 1e-6,
        lam: float = 1e-3,
        max_iter: int = 10000,
        rho: Var = None,
        ext_count: Var = None,
    ):
    """
    Project gradients method for deblurring the image.
    Stops when:
    - rho(x) < tau
    - max_iter reached
    """
    if rho is None:
        rho = Var()
    if ext_count is None:
        ext_count = Var()
    if x0 is None:
        x = np.zeros_like(y, dtype = float)
    else:
        x = np.copy(x0)

    alpha = 1 / (1 + lam)

    for k in range(max_iter):
        res = A(x) - y
        # compute gradient
        grad = At(res) + lam * x
        # update x
        x_proj = Pc(x - alpha * grad)
        # compute rho
        rho.val = np.linalg.norm(x_proj - x) / norm_b
        # update x
        x = x_proj
        # update ext_count to number of boundary pixels
        ext_count.val = np.count_nonzero(x == 0) + np.count_nonzero(x == 1)
        # check convergence
        if rho.val < tau:
            return (x, k + 1, res, True)

    return (x, max_iter, res, False)

print(f"\nQUESTION 1.B: ============")

### part (b)

reset_calls()

rho = LoggedVar()
ext_cnt = LoggedVar()

x_final, k_conv, _, converged = grad_proj(rho = rho, ext_count = ext_cnt)

calls_b = oracle_calls()

print("(b) Gradient Projection:")
print(f"\tK = {k_conv}")
print(f"\toq1A calls = {calls_b['oq1A']}, oq1At calls = {calls_b['oq1At']}")
print(f"\tf_lambda(x_B) = {f_lam(x_final)}")
print(f"\tConverged = {converged}")

# rho vs k plot, log vertical axis
plt.figure()
plt.semilogy(range(1, k_conv+1), rho.history())
plt.xlabel("iter k")
plt.ylabel(r"$\rho(x^(k))$")
plt.tight_layout()
save_plot("q1_b_rho")

# ext_cnt vs k plot, log vertical axis
plt.figure()
plt.semilogy(range(1, k_conv+1), ext_cnt.history())
plt.xlabel("iter k")
plt.ylabel(r"extreme value counts")
plt.tight_layout()
save_plot("q1_b_ext_cnt")

### part (c)

M = lambda a: At(A(a)) + 1e-3 * a

def CG_SOLVE(
        tol = 1e-8, max_iter = 10000,
        lam = 1e-3, x: Var = None
    ):
    """
    Conjugate gradient method to solve Mx = b
    Stopping criteria:
    - ||r|| / ||b|| < tol
    - max_iter reached
    r = b - Mx = - grad f_lam(x)
    """
    if x is None:
        x = Var()

    cur_x = np.zeros_like(y, dtype = float)
    x.val = np.copy(cur_x)
    r = np.copy(b) # + Mx which is 0
    p = np.copy(r)
    rs_old = np.sum(r * r)
    # stping threshold
    thresh = tol * norm_b

    for k in range(max_iter):
        Mp = M(p)
        pMp = np.sum(p * Mp)
        # compute step size
        alpha = rs_old / pMp
        x.val = x.val + alpha * p
        r -= alpha * Mp
        rs_new = np.sum(r * r)
        # check convergence
        if rs_new < thresh:
            return k + 1, np.copy(x.val), True
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new

    return max_iter, np.copy(x.val), False

print(f"(c) Unconstrained Minimization:")
k_cg, x_conj, cg_conv = CG_SOLVE()
x_proj_conj = Pc(x_conj)

print(f"\tf_lam(x_T) = {f_lam(x_conj)}")
print(f"\tf_lam(x_C) = {f_lam(x_proj_conj)}")
print(f"\tf_lam(x_B) = {f_lam(x_final)}")

### part (f)

pageplots(
    [y, x_conj, x_proj_conj, x_final],
    titles=[
        "Blurred y", "Unconstrained x_T",
        "Projected x_C", "Constrained x_B"
    ]
)
save_plot("q1_b_side_by_side")
print("(f) Plots saved of side by side comparision")


###### Question 1.C ######

print(f"\nQUESTION 1.C: ============")

def kkt_stats(x_eval: np.ndarray, eps: float, lam: float = 1e-3):
    """
    Computes KKT statistics for an image iterate
    """
    grad = At(A(x_eval) - y) + lam * x_eval
    L = (x_eval == 0)
    U = (x_eval == 1)
    F = (x_eval > 0) & (x_eval < 1)

    n_L = int(np.sum(L))
    n_U = int(np.sum(U))
    n_F = int(np.sum(F))

    max_abs_g_F = float(np.max(np.abs(grad[F]))) if n_F > 0 else 0.0
    min_g_L = float(np.min(grad[L])) if n_L > 0 else 0.0
    max_g_U = float(np.max(grad[U])) if n_U > 0 else 0.0

    eps = 1e-4
    # gradients should be zero in inactive sets
    viol_F = int(np.sum(np.abs(grad[F]) > eps))
    # grad < 0 in L, grad > 0 in U
    viol_L = int(np.sum(grad[L] < -eps))
    viol_U = int(np.sum(grad[U] > eps))

    print(f"\t|L| = {n_L}, |U| = {n_U}, |F| = {n_F}")
    print(f"\tmax in F | |g_i| = {max_abs_g_F}")
    print(f"\tmin in L |  g_i  = {min_g_L}")
    print(f"\tmax in U |  g_i  = {max_g_U}")
    print(f"\tVioletions in F  : {viol_F}")
    print(f"\tVioletions in L  : {viol_L}")
    print(f"\tVioletions in U  : {viol_U}")

### part (b) and (c)

print("(b) KKT stats for x_B:")
kkt_stats(x_final, eps=1e-4)
print("(c) KKT stats for x_C:")
kkt_stats(x_proj_conj, eps=1e-4)


###### Question 1.D ######
print(f"\nQUESTION 1.D: ============")

DEL = 0.02 * 256 # 5.12

### part(a)
val = np.linalg.norm(A(x_final) - y) / DEL
print(f"||Ax_B - y|| / delta = {val}")

def bisect_lambda(
        a: float = -4.0, b: float = 0.0, tol: float = 1e-4,
        tau:float = 1e-6, m: Var = None, q: Var = None
    ):
    """
    Bisection on log10(lambda) to choose lambda* through duality
    """
    if m is None:
        m = Var()
    if q is None:
        q = Var()

    x = np.zeros_like(y, dtype=float)
    t = 0
    while (b - a) >= tol:
        m.val = 0.5 * (a + b)
        lam_t = 10 ** m.val
        # use previous x for next iteration
        x, _, _res, _ = grad_proj(x0=x, tau=tau, lam=lam_t)
        # Ax - y
        res_sq = np.sum(_res * _res)
        # compute dual function value
        f = 0.5 * ( res_sq + lam_t * np.sum(x * x) )
        q.val = (1.0 / lam_t) * (f - 0.5 * DEL**2)
        # update bounds
        if np.sqrt(res_sq) > DEL:
            b = m.val
        else:
            a = m.val
        t += 1

    lam_star = 10.0 ** (0.5 * (a + b))
    m_star = 0.5 * (a + b)
    return lam_star, m_star, t, x

### part (d)
reset_calls()
m_var = LoggedVar()
q_var = LoggedVar()

lam_star, m_star, T_bisect, x_last = bisect_lambda(m=m_var, q=q_var)

print(f"Bisection lambda search:")
print(f"\tT = {T_bisect}")
print(f"\tlambda* = {lam_star}")
print(f"\tlog10(lambda*) = {m_star}")

calls = oracle_calls()
print(f"\toq1A calls = {calls['oq1A']}, oq1At calls = {calls['oq1At']}")

x_D, _, res_D, _ = grad_proj(x0=x_last, tau=1e-6, lam=lam_star)
res_D_norm = np.linalg.norm(res_D)
print(f"\tr(x_D)/delta = {res_D_norm / DEL}")

p = 0.5 * np.sum(x_D * x_D)
f_lam_star = 0.5 * res_D_norm**2 + 0.5 * lam_star * np.sum(x_D * x_D)
q_star = (1.0 / lam_star) * (f_lam_star - 0.5 * DEL**2)
duality_gap = (p - q_star) / p

print(f"\tp* = {p}")
print(f"\tq(1/lambda*) = {q_star}")
print(f"\t(p - q)/p = {duality_gap}")

norm_xB = np.linalg.norm(x_final)
norm_xD = np.linalg.norm(x_D)
print(f"\t||x_B|| = {norm_xB}")
print(f"\t||x_D|| = {norm_xD}")

# plot of dual function vs -log10(lambda)
m_hist = np.array(m_var.history())
q_hist = np.array(q_var.history())

# Get x-values and sort them along with corresponding y-values
x_vals = -m_hist
sort_idx = np.argsort(x_vals)
x_sorted = x_vals[sort_idx]
q_sorted = q_hist[sort_idx]

plt.figure()
plt.plot(x_sorted, q_sorted, marker='.')
plt.scatter(
    -m_star, q_star, marker='*', color='r',
    label='q(1/lambda*)', zorder=5
)
plt.xlabel(r'$-\log_{10}(\lambda)$')
plt.ylabel(r'$q(1/\lambda)$')
plt.title('Dual Function vs -log10(lambda)')
plt.legend()
save_plot("q1_d_dual_plot")

# plot image side by side
pageplots(
    [x_final, x_D],
    titles=["x_B (Part B)", "x_D (Part D)"]
)
save_plot("q1_d_side_by_side")

# save npy file
npy_out = np.stack([x_final, x_D]).astype(np.float32)
np.save(f"CMO2026A3_{ROLL_NO}.npy", npy_out)
print("Saved npy file with x_B and x_D init.")