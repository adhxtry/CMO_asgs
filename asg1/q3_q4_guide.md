# Optimization Assignment: Question 3 & Question 4 Reference Guide

---

## Question 3: Unregularized Least-Squares Reconstruction

### Problem Setup
- Forward operator: $\mathbf{A} \in \mathbb{R}^{m \times n}$ accessible via:
  - $\text{oq3A}(\mathbf{x}) = \mathbf{A}\mathbf{x} \in \mathbb{R}^m$
  - $\text{oq3At}(\mathbf{z}) = \mathbf{A}^T\mathbf{z} \in \mathbb{R}^n$
- Dimensions:
  - $n = 1024 \times 1024 \times 3 = 3,145,728$ (vectorized high-res RGB image)
  - $m = 256 \times 256 \times 3 = 196,608$ (vectorized low-res observation)
- Objective:
  $$f(\mathbf{x}) = \frac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{y}\|_2^2$$
- Initialization: $\mathbf{x}^{(0)} = \mathbf{0} \in \mathbb{R}^n$.

---

### Task 3.A: Theoretical Foundations

#### (a) Uniqueness and Geometric Dimension of Solution Set $\mathcal{S}$
- **Uniqueness**: The solution is **not unique**.
- **Proof & Geometric Dimension**:
  - The solution set is an affine subspace: $\mathcal{S} = \mathbf{x}_p + \operatorname{null}(\mathbf{A})$, where $\mathbf{A}\mathbf{x}_p = \mathbf{y}$.
  - By the Rank-Nullity Theorem:
    $$\dim(\mathcal{S}) = \dim(\operatorname{null}(\mathbf{A})) = n - \operatorname{rank}(\mathbf{A})$$
  - Given $\operatorname{rank}(\mathbf{A}) = m = 196,608$:
    $$\dim(\mathcal{S}) = 3,145,728 - 196,608 = 2,949,120$$
  - Since $\dim(\mathcal{S}) = 2,949,120 > 0$, there are infinitely many solutions.

#### (b) Justification for Least-Squares Formulation vs Direct Matrix Inversion
1. **Rectangular Non-Invertibility**: $\mathbf{A} \in \mathbb{R}^{m \times n}$ has $m < n$; standard two-sided inverse $\mathbf{A}^{-1}$ does not exist.
2. **Computational & Memory Intractability**:
   - The Moore-Penrose pseudoinverse $\mathbf{A}^\dagger = \mathbf{A}^T(\mathbf{A}\mathbf{A}^T)^{-1}$ requires computing and inverting $\mathbf{A}\mathbf{A}^T \in \mathbb{R}^{m \times m}$ ($196,608 \times 196,608$), taking $\approx 154\text{ GB}$ of RAM in float32 and $O(m^3) \approx 7.6 \times 10^{15}$ FLOPs.
   - The normal equations matrix $\mathbf{A}^T\mathbf{A} \in \mathbb{R}^{n \times n}$ ($3.15\text{M} \times 3.15\text{M}$) requires $\approx 39.6\text{ TB}$ of RAM and is singular.
3. **Oracle (Matrix-Free) Access**: $\mathbf{A}$ is given only as an operator oracle, not an explicit matrix.
4. **Iterative Efficiency**: Least-squares allows matrix-free first-order methods (e.g., gradient descent) that require only $O(n)$ working memory ($< 50\text{ MB}$) and $O(1)$ oracle calls per iteration.

#### (c) Hessian Derivation and Convexity
- **Derivation**:
  $$f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^T \mathbf{A}^T\mathbf{A}\mathbf{x} - \mathbf{y}^T\mathbf{A}\mathbf{x} + \frac{1}{2}\|\mathbf{y}\|_2^2$$
  $$\nabla f(\mathbf{x}) = \mathbf{A}^T(\mathbf{A}\mathbf{x} - \mathbf{y})$$
  $$\nabla^2 f(\mathbf{x}) = \mathbf{A}^T\mathbf{A} \in \mathbb{R}^{n \times n}$$
- **Convexity Proof**:
  - For any $\mathbf{v} \in \mathbb{R}^n$:
    $$\mathbf{v}^T \nabla^2 f(\mathbf{x}) \mathbf{v} = \mathbf{v}^T \mathbf{A}^T\mathbf{A} \mathbf{v} = \|\mathbf{A}\mathbf{v}\|_2^2 \ge 0$$
  - Since $\nabla^2 f(\mathbf{x}) \succeq 0$ everywhere, $f(\mathbf{x})$ is **convex** over $\mathbb{R}^n$.
  - *(Note: It is not strictly convex because $\operatorname{null}(\mathbf{A}) \ne \{\mathbf{0}\}$, so zero eigenvalues exist).*

---

### Task 3.B: Gradient and Oracle Complexity

- **Gradient Expression**:
  $$\nabla f(\mathbf{x}) = \text{oq3At}(\text{oq3A}(\mathbf{x}) - \mathbf{y})$$
- **Invocations per evaluation**:
  - **(a) Single objective evaluation $f(\mathbf{x})$**:
    - `oq3A`: **1** (computes $\mathbf{A}\mathbf{x}$)
    - `oq3At`: **0**
    - Total: **1**
  - **(b) Single gradient evaluation $\nabla f(\mathbf{x})$**:
    - `oq3A`: **1** (computes $\mathbf{A}\mathbf{x}$)
    - `oq3At`: **1** (computes $\mathbf{A}^T(\mathbf{A}\mathbf{x} - \mathbf{y})$)
    - Total: **2**

---

### Task 3.C: Exact Line Search Gradient Descent

#### (a) Derivation of Closed-Form Step Size $\alpha_k$
- Direction $\mathbf{d}_k = -\mathbf{g}_k$, where $\mathbf{g}_k = \nabla f(\mathbf{x}^{(k)})$.
- Let $\mathbf{r}_k = \mathbf{A}\mathbf{x}^{(k)} - \mathbf{y}$. Along the ray:
  $$\phi(\alpha) = f(\mathbf{x}^{(k)} - \alpha \mathbf{g}_k) = \frac{1}{2}\|\mathbf{r}_k - \alpha \mathbf{A}\mathbf{g}_k\|_2^2$$
- Differentiating with respect to $\alpha$ and setting to 0:
  $$\phi'(\alpha) = -(\mathbf{A}\mathbf{g}_k)^T(\mathbf{r}_k - \alpha \mathbf{A}\mathbf{g}_k) = 0$$
  $$\alpha \|\mathbf{A}\mathbf{g}_k\|_2^2 = (\mathbf{A}\mathbf{g}_k)^T \mathbf{r}_k = \mathbf{g}_k^T (\mathbf{A}^T \mathbf{r}_k) = \mathbf{g}_k^T \mathbf{g}_k = \|\mathbf{g}_k\|_2^2$$
  $$\alpha_k = \frac{\|\mathbf{g}_k\|_2^2}{\|\mathbf{A}\mathbf{g}_k\|_2^2} = \frac{\|\nabla f(\mathbf{x}^{(k)})\|_2^2}{\|\mathbf{A}\nabla f(\mathbf{x}^{(k)})\|_2^2}$$

#### (b) Additional Oracle Cost for Line Search
- Evaluating $\alpha_k$ requires computing $\mathbf{A}\mathbf{g}_k$:
  - `oq3A`: **1** invocation (applied to $\mathbf{g}_k$).
  - `oq3At`: **0** invocations.
- *Implementation Hint*: Since $\mathbf{A}\mathbf{x}^{(k+1)} = \mathbf{A}\mathbf{x}^{(k)} - \alpha_k \mathbf{A}\mathbf{g}_k$, residual $\mathbf{r}_{k+1} = \mathbf{r}_k - \alpha_k \mathbf{A}\mathbf{g}_k$ is obtained **for free** without re-evaluating $\text{oq3A}(\mathbf{x}^{(k+1)})$. Thus, total oracle calls per iteration are strictly **1 `oq3A` + 1 `oq3At` = 2**.

---

### Task 3.D: Implementation & Experiments (Hints & Code)

```python
import numpy as np
import matplotlib.pyplot as plt

# Forward & Adjoint Oracles assumed imported from assignment environment
# from oracle_2026A1 import oq3, oq3A, oq3At, oq4

def run_gd_exact_line_search(y, oqA, oqAt, num_iters=400, checkpoints=(1, 5, 25, 100, 400)):
    n = 1024 * 1024 * 3
    x = np.zeros(n, dtype=np.float32)
    
    # Trackers
    f_hist = []
    rel_res_hist = []
    norm_hist = []
    saved_checkpoints = {}
    
    # Initial residual r0 = A*x0 - y = -y
    norm_y = np.linalg.norm(y)
    r = -y.copy()
    
    oracle_calls = 0
    
    for k in range(1, num_iters + 1):
        # 1. Gradient: g = A^T * r
        g = oqAt(r)
        oracle_calls += 1
        
        # 2. Line search: compute A*g
        Ag = oqA(g)
        oracle_calls += 1
        
        g_norm_sq = np.dot(g, g)
        Ag_norm_sq = np.dot(Ag, Ag)
        
        alpha = g_norm_sq / Ag_norm_sq
        
        # 3. Update iterate and residual
        x = x - alpha * g
        r = r - alpha * Ag
        
        # 4. Record statistics
        obj_val = 0.5 * np.dot(r, r)
        rel_res = np.linalg.norm(r) / norm_y
        x_norm = np.linalg.norm(x)
        
        f_hist.append(obj_val)
        rel_res_hist.append(rel_res)
        norm_hist.append(x_norm)
        
        if k in checkpoints:
            saved_checkpoints[k] = x.copy().reshape(1024, 1024, 3)
            
    return {
        'x_final': x,
        'f_hist': np.array(f_hist),
        'rel_res_hist': np.array(rel_res_hist),
        'norm_hist': np.array(norm_hist),
        'checkpoints': saved_checkpoints,
        'oracle_calls': oracle_calls
    }
```

---

## Question 4: Regularized Reconstruction ($\ell_2$ / Ridge)

### Problem Setup
- Objective:
  $$f_\lambda(\mathbf{x}) = \frac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{y}_{\text{noisy}}\|_2^2 + \frac{\lambda}{2}\|\mathbf{x}\|_2^2, \quad \lambda > 0$$
- Initial state: $\mathbf{x}^{(0)} = \mathbf{0} \in \mathbb{R}^n$.

---

### Task 4.A: Hessian and Strong Convexity

#### Hessian Derivation
$$\nabla^2 f_\lambda(\mathbf{x}) = \mathbf{A}^T\mathbf{A} + \lambda \mathbf{I}_n \in \mathbb{R}^{n \times n}$$

#### Strong Convexity Proof
- For any $\mathbf{v} \in \mathbb{R}^n \setminus \{\mathbf{0}\}$:
  $$\mathbf{v}^T \nabla^2 f_\lambda(\mathbf{x}) \mathbf{v} = \|\mathbf{A}\mathbf{v}\|_2^2 + \lambda \|\mathbf{v}\|_2^2 \ge \lambda \|\mathbf{v}\|_2^2$$
- The minimum eigenvalue satisfies $\lambda_{\min}(\nabla^2 f_\lambda(\mathbf{x})) \ge \lambda > 0$.
- Thus $\nabla^2 f_\lambda(\mathbf{x}) \succeq \lambda \mathbf{I}_n$, proving $f_\lambda$ is **$\lambda$-strongly convex** over $\mathbb{R}^n$ for any $\lambda > 0$.

#### Uniqueness of Global Minimizer
- **Yes, the global minimizer is strictly unique**.
- Strong convexity strictly guarantees uniqueness (no two distinct points can both be minimizers) and coercivity ($\lim_{\|\mathbf{x}\| \to \infty} f_\lambda(\mathbf{x}) = \infty$), guaranteeing existence.

#### What Changed from Question 3
- In Question 3 ($\lambda = 0$), $\nabla^2 f(\mathbf{x}) = \mathbf{A}^T\mathbf{A}$ was rank-deficient ($m < n$) with an $(n-m)$-dimensional nullspace (zero eigenvalues), making $f$ only weakly convex with infinitely many minimizers.
- In Question 4 ($\lambda > 0$), adding $\lambda \mathbf{I}$ shifts all eigenvalues upward by $\lambda$, eliminating the nullspace and making the Hessian strictly positive definite.

---

### Task 4.B: Gradient and Optimality System

- **Gradient**:
  $$\nabla f_\lambda(\mathbf{x}) = \mathbf{A}^T(\mathbf{A}\mathbf{x} - \mathbf{y}_{\text{noisy}}) + \lambda \mathbf{x} = \text{oq3At}(\text{oq3A}(\mathbf{x}) - \mathbf{y}_{\text{noisy}}) + \lambda \mathbf{x}$$
- **Optimality Condition**:
  $$\nabla f_\lambda(\mathbf{x}^*) = \mathbf{0} \iff (\mathbf{A}^T\mathbf{A} + \lambda \mathbf{I})\mathbf{x}^* = \mathbf{A}^T\mathbf{y}_{\text{noisy}}$$
- **Differences from Question 3, Part B**:
  1. Gradient includes an explicit regularization term $+\lambda \mathbf{x}$ that penalizes iterate energy.
  2. The normal equation matrix $(\mathbf{A}^T\mathbf{A} + \lambda \mathbf{I})$ is shifted by $\lambda \mathbf{I}$, making it strictly positive definite and invertible.

---

### Task 4.C: Intractability of Direct Solution

Even though the system $(\mathbf{A}^T\mathbf{A} + \lambda \mathbf{I})\mathbf{x} = \mathbf{A}^T\mathbf{y}_{\text{noisy}}$ is square and invertible:
1. **System Matrix Dimensions**: $n \times n = 3,145,728 \times 3,145,728$.
2. **Storage Requirements**:
   $$n^2 \times 4\text{ bytes} \approx (3.145728 \times 10^6)^2 \times 4 \approx 3.96 \times 10^{13}\text{ bytes} \approx 39.6\text{ TB RAM}$$
3. **Computational Inversion Complexity**:
   - Cholesky or LU decomposition requires $\frac{1}{3}n^3$ FLOPs:
     $$\frac{1}{3}(3.145728 \times 10^6)^3 \approx 1.04 \times 10^{19}\text{ FLOPs}$$
4. **Oracle Representation**: $\mathbf{A}$ is not stored explicitly; forming $\mathbf{A}^T\mathbf{A}$ directly would require $n \approx 3.15 \times 10^6$ separate oracle queries.

---

### Task 4.D: Regularized Exact Line Search & Grid Search

#### (a) Step Size $\alpha_\lambda^{(k)}$ Derivation
- Let $\mathbf{g}_k = \nabla f_\lambda(\mathbf{x}^{(k)}) = \mathbf{A}^T\mathbf{r}_k + \lambda \mathbf{x}^{(k)}$, with $\mathbf{r}_k = \mathbf{A}\mathbf{x}^{(k)} - \mathbf{y}_{\text{noisy}}$.
- Search direction $\mathbf{d}_k = -\mathbf{g}_k$:
  $$\phi(\alpha) = f_\lambda(\mathbf{x}^{(k)} - \alpha \mathbf{g}_k) = \frac{1}{2}\|\mathbf{r}_k - \alpha \mathbf{A}\mathbf{g}_k\|_2^2 + \frac{\lambda}{2}\|\mathbf{x}^{(k)} - \alpha \mathbf{g}_k\|_2^2$$
- Differentiating with respect to $\alpha$:
  $$\phi'(\alpha) = -(\mathbf{A}\mathbf{g}_k)^T(\mathbf{r}_k - \alpha \mathbf{A}\mathbf{g}_k) - \lambda \mathbf{g}_k^T(\mathbf{x}^{(k)} - \alpha \mathbf{g}_k) = 0$$
  $$\alpha \left(\|\mathbf{A}\mathbf{g}_k\|_2^2 + \lambda \|\mathbf{g}_k\|_2^2\right) = (\mathbf{A}\mathbf{g}_k)^T \mathbf{r}_k + \lambda \mathbf{g}_k^T \mathbf{x}^{(k)}$$
- Using the adjoint relation $(\mathbf{A}\mathbf{g}_k)^T \mathbf{r}_k = \mathbf{g}_k^T (\mathbf{A}^T\mathbf{r}_k)$:
  $$(\mathbf{A}\mathbf{g}_k)^T \mathbf{r}_k + \lambda \mathbf{g}_k^T \mathbf{x}^{(k)} = \mathbf{g}_k^T (\mathbf{A}^T\mathbf{r}_k + \lambda \mathbf{x}^{(k)}) = \mathbf{g}_k^T \mathbf{g}_k = \|\mathbf{g}_k\|_2^2$$
- Therefore:
  $$\alpha_\lambda^{(k)} = \frac{\|\mathbf{g}_k\|_2^2}{\|\mathbf{A}\mathbf{g}_k\|_2^2 + \lambda \|\mathbf{g}_k\|_2^2} = \frac{\|\nabla f_\lambda(\mathbf{x}^{(k)})\|_2^2}{\|\mathbf{A}\nabla f_\lambda(\mathbf{x}^{(k)})\|_2^2 + \lambda \|\nabla f_\lambda(\mathbf{x}^{(k)})\|_2^2}$$

#### New Term and Origin
- **New Term**: $+\lambda \|\mathbf{g}_k\|_2^2$ in the denominator.
- **Origin**: Arises from the second directional derivative of the penalty term $\frac{\lambda}{2}\|\mathbf{x}\|_2^2$ along direction $-\mathbf{g}_k$, accounting for the added curvature induced by the regularization.

---

### Task 4.D, 4.E, 4.F: Solver & L-Curve Code

```python
import numpy as np
import matplotlib.pyplot as plt

def solve_q4_tikhonov(y_noisy, oqA, oqAt, lambd, tol=1e-4, max_iters=2000):
    n = 1024 * 1024 * 3
    x = np.zeros(n, dtype=np.float32)
    norm_y = np.linalg.norm(y_noisy)
    
    # r0 = A*x0 - y_noisy = -y_noisy
    r = -y_noisy.copy()
    
    iters = 0
    while iters < max_iters:
        iters += 1
        # Gradient g = A^T * r + lambda * x
        g = oqAt(r) + lambd * x
        g_norm = np.linalg.norm(g)
        
        if g_norm <= tol:
            break
            
        Ag = oqA(g)
        g_norm_sq = g_norm ** 2
        denom = np.dot(Ag, Ag) + lambd * g_norm_sq
        alpha = g_norm_sq / denom
        
        x = x - alpha * g
        r = r - alpha * Ag
        
    rel_res = np.linalg.norm(r) / norm_y
    x_norm = np.linalg.norm(x)
    
    return {
        'x_hat': x,
        'iters': iters,
        'rel_res': rel_res,
        'residual_norm': np.linalg.norm(r),
        'x_norm': x_norm
    }

def run_grid_search(y_noisy, oqA, oqAt):
    Lambda_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    results = {}
    
    print(f"{'lambda':<10} | {'Iters (K_lambda)':<16} | {'Rel Residual':<16} | {'||x_hat||_2':<16}")
    print("-" * 65)
    
    for lam in Lambda_grid:
        res = solve_q4_tikhonov(y_noisy, oqA, oqAt, lam, tol=1e-4)
        results[lam] = res
        print(f"{lam:<10.1e} | {res['iters']:<16} | {res['rel_res']:<16.6e} | {res['x_norm']:<16.4f}")
        
    return results

def plot_l_curve(results):
    res_norms = [results[lam]['residual_norm'] for lam in results]
    x_norms = [results[lam]['x_norm'] for lam in results]
    lambdas = list(results.keys())
    
    plt.figure(figsize=(7, 5))
    plt.loglog(x_norms, res_norms, 'o-', color='crimson', lw=2)
    for i, lam in enumerate(lambdas):
        plt.annotate(f"$\\lambda={lam}$", (x_norms[i], res_norms[i]),
                     textcoords="offset points", xytext=(8, -4))
    plt.xlabel(r"Solution Norm $\|\hat{\mathbf{x}}_\lambda\|_2$")
    plt.ylabel(r"Discrepancy $\|\mathbf{A}\hat{\mathbf{x}}_\lambda - \mathbf{y}_{\mathrm{noisy}}\|_2$")
    plt.title("L-Curve: Regularization Parameter Trade-off")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("l_curve.png", dpi=300)
    plt.show()

# Final output array serialization:
def save_final_array(x_noiseless, x_noisy_q3, x_optimal_q4, filename="CMO2026A1_vwxyz.npy"):
    """
    Saves (3, 1024, 1024, 3) float32 unclipped array.
    """
    out = np.zeros((3, 1024, 1024, 3), dtype=np.float32)
    out[0] = x_noiseless.reshape(1024, 1024, 3)
    out[1] = x_noisy_q3.reshape(1024, 1024, 3)
    out[2] = x_optimal_q4.reshape(1024, 1024, 3)
    np.save(filename, out)
    print(f"Saved {filename} with shape {out.shape} and dtype {out.dtype}.")
```

---

## Quick Reference Summary Table

| Problem Part | Key Mathematical Result | Practical Tip |
| :--- | :--- | :--- |
| **3.A(a)** | Dimension = $n - m = 2,949,120$; Non-unique | Nullspace dimension is large ($n \gg m$). |
| **3.A(b)** | $\mathbf{A}$ not invertible; $\mathbf{A}\mathbf{A}^T$ is $154\text{ GB}$; matrix-free oracle | Direct inversion is mathematically and computationally impossible. |
| **3.A(c)** | $\nabla^2 f(\mathbf{x}) = \mathbf{A}^T\mathbf{A} \succeq 0$; Convex | Positive semidefinite because $\|\mathbf{A}\mathbf{v}\|_2^2 \ge 0$. |
| **3.B(a)** | $f(\mathbf{x})$: 1 $\text{oq3A}$, 0 $\text{oq3At}$ | Requires only forward projection. |
| **3.B(b)** | $\nabla f(\mathbf{x})$: 1 $\text{oq3A}$, 1 $\text{oq3At}$ | 1 forward pass to form residual, 1 adjoint pass. |
| **3.C(a)** | $\alpha_k = \frac{\|\mathbf{g}_k\|_2^2}{\|\mathbf{A}\mathbf{g}_k\|_2^2}$ | Derived via 1D quadratic minimization. |
| **3.C(b)** | Line search extra cost: 1 $\text{oq3A}$ | Evaluating $\mathbf{A}\mathbf{g}_k$; update $\mathbf{r}$ via $\mathbf{r} - \alpha \mathbf{A}\mathbf{g}$ to save next forward call. |
| **3.D** | Save raw unclipped iterates; 400 iterations | Stack into slices 0 and 1 of `CMO2026A1_vwxyz.npy`. |
| **4.A** | $\nabla^2 f_\lambda = \mathbf{A}^T\mathbf{A} + \lambda \mathbf{I} \succeq \lambda \mathbf{I}$; Unique | $\lambda$-strongly convex due to minimum eigenvalue $\ge \lambda > 0$. |
| **4.B** | $(\mathbf{A}^T\mathbf{A} + \lambda \mathbf{I})\mathbf{x}^* = \mathbf{A}^T\mathbf{y}_{\text{noisy}}$ | Shifted by $\lambda \mathbf{I}$; strictly positive definite. |
| **4.C** | Inverting size $n \times n$ ($39.6\text{ TB}$, $10^{19}$ FLOPs) | System is invertible in theory, impossible in practice. |
| **4.D** | $\alpha_\lambda^{(k)} = \frac{\|\mathbf{g}_k\|_2^2}{\|\mathbf{A}\mathbf{g}_k\|_2^2 + \lambda \|\mathbf{g}_k\|_2^2}$ | Extra term $+\lambda \|\mathbf{g}_k\|_2^2$ comes from regularizer curvature. |
| **4.E** | L-curve on log-log: discrepancy vs $\|\hat{\mathbf{x}}\|$_2$ | Corner/elbow balances data fidelity and noise amplification. |
| **4.F** | Slice 2 of `CMO2026A1_vwxyz.npy` | Reshape optimal $\hat{\mathbf{x}}_{\lambda^*}$ to $(1024, 1024, 3)$. |
