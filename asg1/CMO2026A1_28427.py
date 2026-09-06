from oracle_2026A1 import oq2f, oq2g, oq2A, oq2B, oq3, oq3A, oq3At, oq4
from oracle_2026A1 import oracle_calls, reset_calls

import numpy as np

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

ROLL_NO: int = 28832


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
        d = - grad(x)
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

reset_calls()

print("QUESTION 1: A ===================")
print('\n'.join([f"alpha={a}, {q1_A(a)}" for a in [1, .1, .05, .01]]))
print(f"Total calls: {oracle_calls()}\n")


def q1_BC(alpha: float, rho: float = .5, c1: float = 10.e-4):
    """
    Finds new alpha using armijo conditions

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

    def backtrack(x, d, alpha, rho, c1):
        """
        reduce alpha till armijo condition
        is satisfied
        """
        phi_0 = - np.dot(d, d)
        f_0 = f(x)
        trials = 1
        while f(x + alpha*d) > f_0 + c1*alpha*phi_0:
            alpha = rho * alpha
            trials += 1
        return (alpha, trials)

    x = np.zeros(5)

    for k in range(1, 20001):
        d = - grad(x)
        neg_phi_0 = np.dot(d, d)
        # convergence check:
        # checking agianst 1e-12
        # to save one square root operation
        if neg_phi_0 < 1e-12:
            return (True, x, f(x), k)
        # new alpha values:
        alpha, trials = backtrack(x, d, alpha, rho, c1)
        # new x value
        x = x + c1 * alpha * d
        # divergence check:
        if np.isinf(x).any() or np.linalg.norm(x) > 1e10:
            return (False, None, None, k)

    # if max number of iteration is reached
    return (True, x, f(x), k)

reset_calls()

print("QUESTION 1: B ===================")
print('\n'.join([f"alpha={a}, {q1_BC(a)}" for a in [1]]))
print(f"Total calls: {oracle_calls()}\n")

reset_calls()

# TODO: report trials mean
print("QUESTION 1: C ===================")
print('\n'.join([f"alpha={a}, {q1_BC(a)}" for a in [1e-3]]))
print(f"Total calls: {oracle_calls()}\n")

def q1_D(alpha: float, c: float = 0.25):
    """
    Finds new alpha using armijo and goldstein conditions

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
        reduce alpha till armijo condition
        is satisfied
        """
        phi_0 = - np.dot(d, d)
        f_0 = f(x)
        lo = 0
        hi = float('inf')
        for _ in range(100):
            f_a = f(x + alpha * d)
            if f_a > f_0 + c*alpha*phi_0:
                hi = alpha
                alpha = (lo+hi) / 2
            elif f_a < f_0 + (1-c)*alpha*phi_0:
                lo = alpha
                alpha = (lo+hi) / 2 if hi != float('inf') else 2*lo
            else:
                break
        return alpha

    x = np.zeros(5)

    for k in range(1, 20001):
        d = - grad(x)
        neg_phi_0 = np.dot(d, d)
        # convergence check:
        # checking agianst 1e-12
        # to save one square root operation
        if neg_phi_0 < 1e-12:
            return (True, x, f(x), k)
        # new alpha values:
        alpha= goldstein(x, d, alpha, c)
        # new x value
        x = x + alpha * d
        # divergence check:
        if np.isinf(x).any() or np.linalg.norm(x) > 1e10:
            return (False, None, None, k)

    # if max number of iteration is reached
    return (True, x, f(x), k)

reset_calls()

# TODO: make plots
print("QUESTION 1: D ===================")
print('\n'.join([f"alpha={a}, {q1_D(a)}" for a in [1, 1e-3]]))
print(f"Total calls: {oracle_calls()}\n")


####### QUESTION 2 #######

### PART I ###

def grad_des_1(x: np.ndarray, alpha: float):
    """
    Simple Gradient decent with constant step size.

    `x` is 2-dim vector.

    Stopping criteria:
    - ||grad f(x)|| < 10^-5
    - total iterations T = 200
    """

    # shorthand
    f_grad = lambda x: oq2A(28427, x)

    for k in range(1, 201):
        val, grad = f_grad(x)
        # convergence check
        if np.dot(grad, grad) < 1e-10:
            break
        # update x
        x = x - alpha * grad

    return (x, val, grad, k)

reset_calls()

# all possible initial vectors stated in question
init_vectors = np.array((0., 0.)), np.array((0., 2.)), np.array((1.e-4, 0.)), np.array((-1.e-4, 0.))

print("QUESTION 2.I: A =================")
print('\n'.join([f"x={x}, alpha={0.05}:\n\t{grad_des_1(x, 0.05)}" for x in init_vectors]))
print(f"Total calls: {oracle_calls()}\n")


# TODO: Contour plot with the trajactories of
# 4 points above
# TODO: Save the plot

def grad_des_2a(x: np.ndarray, alpha: float, decay: bool = False):
    """
    Simple Gradient decent with constant step size.

    `x` is 2-dim vector.

    `decay` decreases alpha be sqrt of step

    Stopping criteria:
    - ||grad f(x)|| < 10^-5
    - total iterations T = 200
    """

    # shorthand
    f_grad_hess = lambda x: oq2B(28427, x)

    for k in range(1, 5001):
        val, grad, hess = f_grad_hess(x)
        # convergence check
        if np.dot(grad, grad) < 1e-12:
            break
        # update alpha
        if decay:
            alpha *= np.sqrt(max(k - 1, 1) / k)
        # update x
        x = x - alpha * grad

    return (x, val, grad, k)

reset_calls()

# all possible initial vectors stated in question
init_vectors = np.array(((-3., 1.), ))

# TODO: Write better? Alpha in two separate places
print("QUESTION 2.I: D =================")
print('\n'.join([f"x={x}, alpha={0.001}, no-decay:\n\t{grad_des_2a(x, 0.001)}" for x in init_vectors]))
print('\n'.join([f"x={x}, alpha={0.0005}, decay  :\n\t{grad_des_2a(x, 0.0005, True)}" for x in init_vectors]))
print(f"Total calls: {oracle_calls()}\n")


def grad_des_2a_valley(x: np.ndarray, alpha: float, decay: bool = False):
    """
    Simple Gradient decent with constant step size.

    `x` is 2-dim vector.

    `decay` decreases alpha be sqrt of step

    Stopping criteria:
    - ||grad f(x)|| < 10^-5
    - total iterations T = 200
    """

    # shorthand
    f_grad_hess = lambda x: oq2B(28427, x)

    in_valley = False

    for k in range(1, 5001):
        val, grad, hess = f_grad_hess(x)
        # convergence check
        if np.dot(grad, grad) < 1e-12:
            break
        # update alpha
        if decay:
            alpha *= np.sqrt(max(k - 1, 1) / k)
        # check for valley condition
        alpha_grad = alpha * grad
        if np.dot(alpha_grad, alpha_grad) < 2e-4 and not in_valley:
            in_valley = True
            alpha = 100 * alpha if decay else 25 * alpha
            print(f"Hit valley in {k}")
        # update x
        x = x - alpha * grad

    return (x, val, grad, k)

reset_calls()

# all possible initial vectors stated in question
init_vectors = np.array(((-3., 1.), ))

# TODO: Write better? Alpha in two separate places
print("QUESTION 2.I: E =================")
print('\n'.join([f"x={x}, alpha={0.001}, no-decay:\n\t{grad_des_2a_valley(x, 0.001)}" for x in init_vectors]))
print('\n'.join([f"x={x}, alpha={0.0005}, decay  :\n\t{grad_des_2a_valley(x, 0.0005, True)}" for x in init_vectors]))
print(f"Total calls: {oracle_calls()}\n")


# TODO: Plot with condition number

# TODO: Plot contour


####### QUESTION 3 #######

