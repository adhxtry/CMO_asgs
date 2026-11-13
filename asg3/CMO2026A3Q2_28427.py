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
X, y, i_pos, i_neg = oq2(ROLL_NO)
y = np.asarray(y, dtype=float)
# use newaxis to compute pairwise difference
D = X[:, np.newaxis] - X[np.newaxis, :]
K = np.exp(-GAMMA * np.sum(D * D, axis=2))
# kernel matrix
Q = (y[:, None] * y[None, :]) * K
one = np.ones(M)

###### Question 2.A ######

print(f"\nQUESTION 2.A: ============")

eig = np.linalg.eigvalsh(K)
report(
    ROLL_NO, "q2_mercer", srno=ROLL_NO,
    lambda_min_K=float(eig[0]), lambda_max_K=float(eig[-1])
)
print(f"lambda min = {eig[0]}")
print(f"lambda max = {eig[-1]}")

###### Question 2.B ######

print(f"\nQUESTION 2.B: ============")

### part (b)

# free set
F = [i_pos, i_neg]
alpha = np.zeros(M)

# compute the gradient at alpha
g = Q @ alpha - 1.0
# extract the submatrix of Q corresponding to the free set
Qff = Q[np.ix_(F, F)]
yf = y[F]
gf = g[F]

# build KKT condition system
KKT = np.block([
    [Qff,             yf[:, None]],
    [yf[None, :],     np.zeros((1, 1))]
])
rhs = np.concatenate([-gf, [0.0]])

# solve using numpy
sol = np.linalg.solve(KKT, rhs)
pf = sol[:2]
nu = sol[2]

print(f"(b) KKT system soltuions")
print(f"\tp_F = {pf}")
print(f"\tnu = {nu}")

### part (c)

# full step vector in R^M
p = np.zeros(M)
p[F] = pf

# find largest feasible step t in [0, 1]
blocking = [i for i in F if p[i] < 0]
if len(blocking) > 0:
    t = float(min([1.0] + [-alpha[i] / p[i] for i in blocking]))
else:
    t = 1.0

# update iterate
alpha_1 = alpha + t * p

event = "none"
j = None
lam_j = None

if t < 1.0:
    event = "add"

print(f"(c) step size and update")
print(f"\tt = {t}")
print(f"\talpha_i_pos = {alpha_1[i_pos]}")
print(f"\talpha_i_neg = {alpha_1[i_neg]}")

### part (d)

if t == 1.0:
    # working set
    W = [i for i in range(M) if i not in F]

    # compute KKT multipliers for alpha_i >= 0
    lam = Q @ alpha_1 - 1.0 + nu * y
    lam_w = lam[W]

    if np.all(lam_w >= 0):
        event = "none"
        j = None
        lam_j = None
    else:
        event = "release"
        min_idx = int(np.argmin(lam_w))
        j = int(W[min_idx])
        lam_j = float(lam_w[min_idx])

print(f"(d) optimality check on working set")
print(f"\tevent = {event}")
print(f"\tj = {j}")
print(f"\tlam_j = {lam_j}")

### part (e)

report(
    ROLL_NO, "q2_iteration", srno=ROLL_NO,
    p_i_plus=float(pf[0]), p_i_minus=float(pf[1]),
    nu=float(nu), t=float(t),
    event=event,
    j=j, lam_j=lam_j,
    alpha_i_plus=float(alpha_1[i_pos]),
    alpha_i_minus=float(alpha_1[i_neg])
)
print(f"(e) reported iteration data")


###### Question 2.C ######

print(f"\nQUESTION 2.C: ============")

### part (a)

# solve dual QP with CVXPY using OSQP
a = cp.Variable(M)
# define the objective and constraints
objective = cp.Minimize(
    0.5 * cp.quad_form(a, cp.psd_wrap(Q)) - one @ a
)
# help from: www.cvxpy.org/api_reference/cvxpy.constraints.html
constraints = [a >= 0, y @ a == 0]
prob = cp.Problem(objective, constraints)
prob.solve(solver=cp.OSQP)

# bound below to 0
alpha_opt = np.maximum(a.value, 0.0)

# get them dual objective
obj_val = float(0.5 * alpha_opt @ (Q @ alpha_opt) - one @ alpha_opt)

# identify support vectors and compute bias b
sv_mask = alpha_opt > 1e-3 * np.max(alpha_opt)
sv_idx = np.where(sv_mask)[0]
num_sv = int(len(sv_idx))
b = float(np.mean(K[sv_idx] @ (alpha_opt * y) - y[sv_idx]))

report(
    ROLL_NO, "q2_solution", srno=ROLL_NO,
    objective=obj_val,
    num_sv=num_sv,
    b=b
)

print(f"(a) cvxpy full solution")
print(f"\tobjective = {obj_val}")
print(f"\tnum_sv = {num_sv}")
print(f"\tb = {b}")

# plot predicted label sign(h(x)) over a grid and mark support vectors
xx, yy = np.meshgrid(
    np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200),
    np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 200)
)
# compute the decision function h(x) = sum_i alpha_i y_i K(x_i, x) - b
grid = np.c_[xx.ravel(), yy.ravel()]
D_grid = X[:, np.newaxis] - grid[np.newaxis, :]
K_grid = np.exp(-GAMMA * np.sum(D_grid * D_grid, axis=2))
h_grid = ((alpha_opt * y) @ K_grid - b).reshape(xx.shape)

plt.contourf(xx, yy, np.sign(h_grid), levels=[-1, 0, 1], alpha=0.3)
plt.scatter(X[:, 0], X[:, 1], c=y, s=15)
plt.scatter(
    X[sv_idx, 0], X[sv_idx, 1], facecolors="none",
    edgecolors="k", s=60, label="Support vector"
)
plt.legend()
save_plot("q2_decision_boundary")

### part (b)

abs_y_alpha = float(np.abs(y @ alpha_opt))
min_alpha = float(np.min(alpha_opt))
gap = float(alpha_opt @ (Q @ alpha_opt) - one @ alpha_opt)

report(
    ROLL_NO, "q2_verify", srno=ROLL_NO,
    abs_y_alpha=abs_y_alpha,
    min_alpha=min_alpha,
    gap=gap
)

print(f"(b) KKT optimality verification")
print(f"\tabs_y_alpha = {abs_y_alpha}")
print(f"\tmin_alpha = {min_alpha}")
print(f"\tgap = {gap}")