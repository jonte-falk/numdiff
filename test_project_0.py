from ivp import LTE
from solver import ExplicitEuler
from evaluator import Evaluator
import matplotlib.pyplot as plt
import numpy as np


def test_ee_solver() -> None:

    y0 = np.array([1, 2])
    A = np.array([[-1, 1], [1, -3]])

    # Plot the exact solution
    ivp_exact = LTE(t0 = 0, T = 1, y0=y0, A=A)
    ts = np.linspace(0,1)
    ys = [ivp_exact.exact(t) for t in ts]
    plt.plot(ts, ys)

    # Plot the numerical solution
    ivp = LTE(t0 = 0, T = 1, y0=y0, A=A)
    solver = ExplicitEuler(ivp, N = 100)
    solver.integrate()

    # Plot the approximations {u_n} vs. the temporal grid points {t_n}:
    plt.plot(solver.grid, solver.us)

    plt.show()
    
def test_evaluator() -> None:

    ivp = LTE(t0 = 0, T = 1, y0 = np.array([2]), A = np.array([[-1]]))
    evaluator = Evaluator(ivp, ExplicitEuler)

    # Compute the errors over the grid:
    [grid, errs] = evaluator.errvstime(N = 100, abs_errs=True)

    # Plot these errors with log-scale on the y-axis:
    plt.figure()
    plt.semilogy(grid, errs)

    # Compute the error at t = T for different h
    # corresponding to N = 2^3, 2^4, ..., 2^10:
    Ns = 2**np.arange(3, 11)
    [hs, errs] = evaluator.errvsh(Ns, abs_errs=True)

    # Plot these errors in a loglog-scale
    plt.figure()
    plt.loglog(hs, errs)

    # Plot a comparison line which is O(h)
    plt.loglog(hs, hs * 2 * errs[-1] / hs[-1])

    plt.show()

def test_errvsh() -> None:

    ivp = LTE(t0 = 0, T = 1, y0 = np.array([2]), A = np.array([[-1]]))
    evaluator = Evaluator(ivp, ExplicitEuler)

    # Compute the error at t = T for different h corresponding to N = 2^3, 2^4, ..., 2^10:
    Ns = 2**np.arange(3, 11)
    [hs, errs] = evaluator.errvsh(Ns, abs_errs=True)

    # Plot these errors in a loglog-scale
    plt.figure()
    plt.loglog(hs, errs, color="red")

    # Plot a comparison line which is O(h)
    plt.loglog(hs, hs * 2 * errs[-1] / hs[-1], color="teal")

    plt.show()

def test_errvstime() -> None:

    ivp = LTE(t0 = 0, T = 1, y0 = np.array([2]), A = np.array([[-1]]))
    evaluator = Evaluator(ivp, ExplicitEuler)

    # Compute the errors over the grid:
    [grid, errs] = evaluator.errvstime(N = 100, abs_errs=True)

    # Plot these errors with log-scale on the y-axis:
    plt.figure()
    plt.semilogy(grid, errs)
    plt.show()

def test_errvsh_matrix() -> None:

    A = np.array([[-1, 10], [0, -3]])
    y0 = np.array([1, 1])

    ivp = LTE(t0 = 0, T = 10, y0 = y0, A = A)
    evaluator = Evaluator(ivp, ExplicitEuler)

    # Compute the error at t = T for different h corresponding to N = 2^3, 2^4, ..., 2^10:
    Ns = 2**np.arange(3, 11)
    [hs, errs] = evaluator.errvsh(Ns, abs_errs=True)

    # Plot these errors in a loglog-scale
    plt.figure()
    plt.loglog(hs, errs, color="red")

    # Plot a comparison line which is O(h)
    plt.loglog(hs, hs * 2 * errs[-1] / hs[-1], color="teal")

    plt.show()

def test_errvstime_matrix() -> None:

    A = np.array([[-1, 10], [0, -3]])
    y0 = np.array([1, 1])

    ivp = LTE(t0 = 0, T = 1, y0 = y0, A = A)
    evaluator = Evaluator(ivp, ExplicitEuler)

    # Compute the errors over the grid:
    [grid, errs] = evaluator.errvstime(N = 100, abs_errs=True)

    # Plot these errors with log-scale on the y-axis:
    plt.figure()
    plt.semilogy(grid, errs)
    plt.show()
   

if __name__ == "__main__":
    #test_ee_solver()
    #test_evaluator()
    #test_errvsh()
    #test_errvstime()
    test_errvsh_matrix()
    #test_errvstime_matrix()