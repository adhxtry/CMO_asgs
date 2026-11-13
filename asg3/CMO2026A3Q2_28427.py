from oracle_2026A3 import oq1y,oq1A,oq1At,oracle_calls,reset_calls,oq2,report,M,GAMMA

import os
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp

if not os.path.exists("plots"):
    os.makedirs("plots")

NAME: str = "Adheesh_Trivedi"
ROLL_NO: int = 28427

def save_plot(name: str):
    plt.savefig(f"plots/CMO2026A3_{ROLL_NO}_{name}.png", dpi=300)

# optional comment
report(
    ROLL_NO, "q2_comment",
    text=(
        "I feel inspired by the level of complexity "
        "of CMO assignments. Whoever cooked them, "
        "have my utmost respect. o7 (salute emoji)"
    )
)

# get dataset
X, y, i_plus, i_minus = oq2(ROLL_NO)
y = np.asarray(y, dtype=float)
D = X[:, None, :] - X[None, :, :]
K = np.exp(-GAMMA * np.sum(D * D, axis=2))
Q = (y[:, None] * y[None, :]) * K
one = np.ones(M)

###### Question 2.A ######

eig = np.linalg.eigvalsh(K)
report(ROLL_NO, "q2_mercer", srno=ROLL_NO,
       lambda_min_K=float(eig[0]), lambda_max_K=float(eig[-1]))

###### Question 2.B ######

def active_set_step(Q, y, i_plus, i_minus):
    """One active-set step from alpha = 0."""
    F = np.array([i_plus, i_minus], dtype=int)
    W = np.setdiff1d(np.arange(len(y)), F)
    alpha0 = np.zeros(len(y))
    g = Q @ alpha0 - 1

    # solve the restricted KKT system
    H = np.block([[Q[np.ix_(F, F)], y[F, None]],
                  [y[None, F], np.zeros((1, 1))]])
    pnu = np.linalg.solve(H, np.r_[-g[F], 0.0])
    p = np.zeros(len(y))
    p[F] = pnu[:2]
    nu = pnu[2]

    # take the largest feasible step
    blocked = F[p[F] < 0]
    ratios = -alpha0[blocked] / p[blocked]
    t = min(1.0, np.min(ratios)) if len(blocked) else 1.0
    alpha = alpha0 + t * p

    if t < 1.0:
        # least index among those hitting zero
        hit = blocked[np.isclose(ratios, t)]
        event, j, lam_j = "add", int(np.min(hit)), None
    else:
        lam = Q @ alpha - 1 + nu * y
        bad = W[lam[W] < 0]
        if len(bad):
            j = int(bad[np.argmin(lam[bad])])
            event, lam_j = "release", float(lam[j])
        else:
            event, j, lam_j = "none", None, None

    return p, nu, t, alpha, event, j, lam_j

p, nu, t, alpha1, event, j, lam_j = active_set_step(Q, y, i_plus, i_minus)
report(ROLL_NO, "q2_iteration", srno=ROLL_NO,
       p_i_plus=float(p[i_plus]), p_i_minus=float(p[i_minus]), nu=float(nu),
       t=float(t), event=event, j=j, lam_j=lam_j,
       alpha_i_plus=float(alpha1[i_plus]), alpha_i_minus=float(alpha1[i_minus]))

###### Question 2.C ######

def solve_svm(Q, y):
    """Solve the dual with CVXPY and return alpha and objective."""
    a = cp.Variable(len(y))
    prob = cp.Problem(
        cp.Minimize(cp.quad_form(a, cp.psd_wrap(Q)) / 2 - np.ones(len(y)) @ a),
        [a >= 0, y @ a == 0]
    )
    prob.solve(solver=cp.OSQP)
    a = np.maximum(np.asarray(a.value).ravel(), 0)
    obj = float(.5 * a @ Q @ a - np.ones(len(y)) @ a)
    return a, obj


a, obj = solve_svm(Q, y)
sv = a > 1e-3 * np.max(a)
sv_i = np.flatnonzero(sv)[0]
b = float((K @ (a * y))[sv_i] - y[sv_i])

report(ROLL_NO, "q2_solution", srno=ROLL_NO, objective=obj,
       num_sv=int(np.sum(sv)), b=b)

xx, yy = np.meshgrid(
    np.linspace(X[:, 0].min()-.1, X[:, 0].max()+.1, 250),
    np.linspace(X[:, 1].min()-.1, X[:, 1].max()+.1, 250)
)
grid = np.c_[xx.ravel(), yy.ravel()]
Kg = np.exp(
    -GAMMA * np.sum((X[:, None, :] - grid[None, :, :])**2,
    axis=2)
)
z = np.sign((a * y) @ Kg - b).reshape(xx.shape)
plt.contourf(xx, yy, z, levels=[-1.5, 0, 1.5], alpha=.2, cmap="coolwarm")
plt.scatter(X[y > 0, 0], X[y > 0, 1], s=10, c="b")
plt.scatter(X[y < 0, 0], X[y < 0, 1], s=10, c="r")
plt.scatter(X[sv, 0], X[sv, 1], s=35, facecolors="none", edgecolors="k")
save_plot("q2_svm")

###### Question 2.C(b) ######

abs_y_alpha = float(abs(y @ a))
min_alpha = float(np.min(a))
# This equals sum_i alpha_i (Q alpha - 1 + nu y)_i since y^T alpha = 0.
gap = float(a @ Q @ a - one @ a)
report(ROLL_NO, "q2_verify", srno=ROLL_NO,
       abs_y_alpha=abs_y_alpha, min_alpha=min_alpha, gap=gap)

print(f"lambda min/max = {eig[0]:.3e}, {eig[-1]:.3f}")
print(f"active step = {p[i_plus]:.6f}, {p[i_minus]:.6f}, t = {t:.3g}, {event}")
print(f"objective = {obj:.6f}, sv = {np.sum(sv)}, b = {b:.6f}")
print(f"verify = {abs_y_alpha:.2e}, {min_alpha:.2e}, {gap:.2e}")
