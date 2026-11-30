from solver import RK4, RK34
from evaluator import Evaluator
from ivp import LTE, VanDerPol
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

def test_RK4() -> None:

    ivp = LTE(
        t0=0.0,
        T=1.0,
        y0=np.array([1.0]),
        A=np.array([[-1.0]]),
    )

    evaluator = Evaluator(ivp, RK4)

    Ns = 2 ** np.arange(3, 11)
    hs, errs = evaluator.errvsh(Ns, abs_errs=True)
    reference = hs ** 4

    plt.figure()
    plt.loglog(hs, errs, "o-", label="RK4 global error")
    plt.loglog(hs, reference, "--", label=r"$O(h^4)$ reference")
    plt.xlabel("Step size h")
    plt.ylabel("Absolute error at T")
    plt.title("RK4")
    plt.legend()
    plt.show()

def test_errvsh() -> None:

    A = np.array([[-1, 10], [0, -3]])
    y0 = np.array([1, 1])

    ivp = LTE(t0 = 0, T = 10, y0 = y0, A = A)
    evaluator = Evaluator(ivp, RK4)

    # Compute the error at t = T for different h corresponding to N = 2^3, 2^4, ..., 2^10:
    Ns = 2**np.arange(3, 11)
    [hs, errs] = evaluator.errvsh(Ns, abs_errs=True)

    # Plot these errors in a loglog-scale
    plt.figure()
    plt.loglog(hs, errs, color="red")

    # Plot a comparison line which is O(h)
    plt.loglog(hs, hs ** 4 * 2 * errs[-1] / hs[-1] ** 4, color="teal")

    plt.show()

def test_vdp_RK34() -> None:

    mu = 100
    ivp = VanDerPol(t0=0.0, T=2 * mu, y0=np.array([2.0, 0.0]), mu=mu)

    solver = RK34(ivp, N=4000, adaptive=True)
    us = solver.integrate()

    plt.figure()
    plt.plot(solver.grid, us[:, 1], label="y2 vs time")
    plt.xlabel("t")
    plt.legend()

    plt.figure()
    plt.plot(us[:, 0], us[:, 1], label="y2 vs y1")
    plt.xlabel("y1")
    plt.legend()

    plt.figure()
    plt.semilogy(solver.grid[:-1], np.diff(solver.grid),
                 label="step size vs time")
    plt.xlabel("t")
    plt.ylabel("h")
    plt.legend()

    plt.show()

def test_vdp_stiffness() -> None:
    #mus = np.array([10, 15, 22, 33, 47, 68, 100, 150, 220, 330, 470, 680, 1000])
    mus = np.array([10, 15, 22, 33, 47, 68, 100, 150, 220, 330, 470])
    step_counts = []
    tol = 1e-6

    for mu in mus:
        ivp = VanDerPol(
            t0=0.0,
            T=0.7 * mu,
            y0=np.array([2.0, 0.0]),
            mu=mu,
        )

        solver = RK34(ivp, N=4000, tol=tol, adaptive=True)
        us = solver.integrate()

        step_counts.append(solver.N)
        print(f"mu={mu:4d}: N={solver.N}")

    plt.figure()
    plt.loglog(mus, step_counts, marker="o")
    plt.xlabel(r"log($\mu$)")
    plt.ylabel("log(N)")
    plt.title("Van der Pol stiffness with adaptive RK34")

    plt.loglog(mus, mus ** 2, c="red", label="reference")

    plt.legend()
    plt.show()

def test_dvp_stiffness_implicit() -> None:
    mus = np.array([10, 15, 22, 33, 47, 68, 100, 150, 220, 330, 470, 680, 1000])
    mus_high = np.array([10000, 12000, 14000])
    step_counts = []
    tol = 1e-6

    for mu in mus:
        ivp = VanDerPol(
            t0=0.0,
            T=0.7 * mu,
            y0=np.array([2.0, 0.0]),
            mu=mu,
        )

        t_span = [ivp.t0, ivp.T]
        us = solve_ivp(ivp.f, t_span, ivp.y0, method="BDF", rtol=tol, atol=tol)

        step_counts.append(len(us.t))
        print(f"mu={mu:4d}: N={len(us.t)}")

    plt.figure()
    plt.loglog(mus, step_counts, marker="o")
    plt.xlabel(r"log($\mu$)")
    plt.ylabel("log(N)")
    plt.title("Van der Pol stiffness with implicit method")

    #plt.loglog(mus, mus ** 2, c="red", label="reference")

    plt.legend()
    plt.show()

if __name__ == "__main__":
    #test_errvsh()
    #test_vdp_RK34()
    #test_vdp_stiffness()
    test_dvp_stiffness_implicit()
    #test_RK4()