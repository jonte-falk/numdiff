import scipy as sp
import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
from bvp import FDMd2dx2, FDMSturmLiouville, Dirichlet, Neumann, calc_eigenstates

def y_exact(x):
    return np.sin(np.pi * x / 3)

def f(x):
    return -(np.pi / 3)**2 * np.sin(np.pi * x / 3)

def q(x):
    return x

def V_0(x):
    return 0

def V_1(x):
    return 700 * (0.5 - np.abs(x - 0.5))

def V_2(x):
    return 800 * np.sin(np.pi * x)**2

def test_bvp_solver():
    N = 100
    L = 3.0
    dx, grid, A, BCcorr = FDMd2dx2(
        L,
        Dirichlet(0),
        Dirichlet(0),
        N=N
    )
    RHS = f(grid) - BCcorr
    u = np.linalg.solve(A, RHS)

    # Add boundary points to computational points for the plot
    xx = np.linspace(0, L, N + 2)
    u_full = np.concatenate(([BCcorr[0]], u, [BCcorr[-1]]))

    plt.plot(xx, u_full)
    plt.show()

def test_order_convergence():
    Ns = np.array([10, 20, 40, 80, 160, 320, 640])
    dxs = []
    errors = []

    for N in Ns:
        (dx, grid, A, BCcorr) = FDMd2dx2(
            3,
            Dirichlet(0),
            Dirichlet(0),
            N=N
        )
        RHS = f(grid) - BCcorr

        u = np.linalg.solve(A, RHS)

        err_rms = np.linalg.norm(u - y_exact(grid)) / np.sqrt(N)
        dxs.append(dx)
        errors.append(err_rms)

    dxs = np.array(dxs)
    errors = np.array(errors)

    plt.figure()
    plt.loglog(dxs, dxs ** 2, color = "red")
    plt.loglog(dxs, errors, color = "blue")
    plt.xlabel(r'Step size $\Delta x$')
    plt.ylabel('RMS Error')
    plt.title('RMS Error')
    plt.show()

def test_bvp_SL():
    L = 1.0
    Ns = [20, 40, 80, 160, 320, 499]
    fir_eigenval = []
    sec_eigenval = []
    thi_eigenval = []

    for N in Ns:
        dx, grid, A, BCcorr = FDMSturmLiouville(
            L,
            Dirichlet(0),
            Neumann(0),
            N=N,
            q=None
        )

        E, V = scipy.linalg.eig(A)
        ind = np.argsort(np.abs(E))
        E = E[ind]
        V = V[:,ind]

        fir_eigenval.append(E[0])
        sec_eigenval.append(E[1])
        thi_eigenval.append(E[2])

    fir_err = np.array(fir_eigenval) + np.ones(len(Ns)) * ((-np.pi) / 2)**2
    sec_err = np.array(sec_eigenval) + np.ones(len(Ns)) * ((-np.pi * 3) / 2)**2
    thi_err = np.array(thi_eigenval) + np.ones(len(Ns)) * ((-np.pi * 5) / 2)**2

    print(f"For N = 499, the first eigenvalue is {fir_eigenval[-1]:.8g}")
    print(f"For N = 499, the second eigenvalue is {sec_eigenval[-1]:.8g}")
    print(f"For N = 499, the third eigenvalue is {thi_eigenval[-1]:.8g}")

    plt.figure()
    plt.loglog(Ns, np.abs(fir_err),
               color = 'blue',
               label = r'Error $\lambda_1$'
               )
    plt.loglog(Ns, np.abs(sec_err),
               color = 'red',
               label = r'Error $\lambda_2$'
               )
    plt.loglog(Ns, np.abs(thi_err), 
               color = 'green',
               label = r'Error $\lambda_3$'
               )
    plt.loglog(Ns, np.array(Ns, dtype=float)**(-2),
               color='k',
               label=r'$O(N^{-2})$'
               )
    plt.legend()
    plt.show()

    xx = np.concatenate(([0.0], grid))
    plt.figure()
    for k in range(3):
        mode = np.concatenate(([0.0], V[:, k].real))
        plt.plot(xx, mode, label=rf'Mode {k+1}')
    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.title('First three eigenmodes for N = 499 solution')
    plt.legend()
    plt.grid(True)
    plt.show()


def test_schrödinger():
    L = 1.0
    N = 100
    nbr_eigen = 8
    
    dx, grid, A, BCcorr = FDMSturmLiouville(
        L,
        Dirichlet(0),
        Dirichlet(0),
        N=N,
        q=V_2
    )

    E, V = calc_eigenstates(A)
    E = -E.real # Since lambda = -E (energy)

    for k in range(nbr_eigen):
        print(f'Eigenvalue {k + 1} is {E[k].real:.6f}')

    xx = np.concatenate(([0.0], grid, [L]))
    modes = []

    # Plot 1: Wave functions psi(x)
    plt.figure()
    for k in range(nbr_eigen):
        psi = V[:, k].real
        psi = psi / np.sqrt(dx * np.sum(psi**2))
        mode = np.concatenate(([0.0], psi, [0.0]))
        modes.append(mode)
        plt.plot(xx, (k + 10) * mode + E[k], label=rf'$E_{k+1}={E[k]:.2f}$')
    plt.xlabel('x')
    plt.ylabel(r'$\psi(x)$')
    plt.title(f'Wave functions (N = {N})')
    plt.legend()

    # Plot 2: Probability densities |psi(x)|^2
    plt.figure()
    for k in range(nbr_eigen):
        E_array = np.ones(len(xx)) * E[k]
        plt.plot(xx, (k + 10) * modes[k]**2 + E[k], label=rf'$|\psi_{k+1}(x)|^2$')
        plt.plot(xx, E_array, 'grey')

    plt.plot(xx, V_2(xx), color='black', label=f'Potential V(x)')

    plt.xlabel('x')
    plt.ylabel(r'$|\psi(x)|^2$')
    plt.title(f'Probability densities (N = {N})')
    plt.legend()

    plt.show()


if __name__ == "__main__":
    #test_bvp_solver()
    #test_order_convergence()
    #test_bvp_SL()
    test_schrödinger()