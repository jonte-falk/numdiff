import numpy as np
import matplotlib.pyplot as plt
from ivp import AdvectionIVP, BurgersIVP
from solver import LaxWendroff, ViscousBurgersSolver

def g(x):
    return np.e**(-100*(x-0.5)**2)

def test_cfl_frac():

    a = -1
    T = 5 / np.abs(a)
    N = 100                                
    cfl = 0.9
    M = int(np.ceil(np.abs(a) * T * N / cfl))

    ivp = AdvectionIVP(t0=0, T=T, g=g, a=a, N=N)
    solver = LaxWendroff(ivp, M)
    us = solver.integrate()

    rms = np.linalg.norm(us, axis=1) / np.sqrt(N)
    plt.plot(solver.grid, rms, label='RMS vs time')
    plt.xlabel('t')
    plt.ylabel('RMS')

    U = us.T
    U = np.vstack((U, U[:1, :]))

    tt = solver.grid
    xx = np.linspace(0, 1, N + 1)
    TT, XX = np.meshgrid(tt, xx)

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
    ax.set_xlabel('t')
    ax.set_ylabel('x')
    ax.set_zlabel('u(t, x)')
    ax.set_title(f'Lax-Wendroff, a = {a}, N = {N}, M = {M}, '
                 rf'$a\Delta t/\Delta x$ = {solver.amu:.2f}')
    ax.view_init(90, 180, 0)

    plt.show()

def test_cfl_one():

    a = -1
    T = 5 / np.abs(a)
    N = 100                                
    cfl = 1.0
    M = int(np.ceil(np.abs(a) * T * N / cfl))

    ivp = AdvectionIVP(t0=0, T=T, g=g, a=a, N=N)
    solver = LaxWendroff(ivp, M)
    us = solver.integrate()

    rms = np.linalg.norm(us, axis=1) / np.sqrt(N)
    plt.plot(solver.grid, rms, label='RMS vs time')
    plt.xlabel('t')
    plt.ylabel('RMS')

    U = us.T
    U = np.vstack((U, U[:1, :]))

    tt = solver.grid
    xx = np.linspace(0, 1, N + 1)
    TT, XX = np.meshgrid(tt, xx)

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
    ax.set_xlabel('t')
    ax.set_ylabel('x')
    ax.set_zlabel('u(t, x)')
    ax.set_title(f'Lax-Wendroff, a = {a}, N = {N}, M = {M}, '
                 rf'$a\Delta t/\Delta x$ = {solver.amu:.2f}')
    ax.view_init(90, 180, 0)

    plt.show()

def test_55():

    d = 0.1
    T = 1
    N = 250
    M = 1000

    ivp = BurgersIVP(t0=0, T=T, g=g, d=d, N=N)
    solver = ViscousBurgersSolver(ivp, M)
    us = solver.integrate()

    xx = np.linspace(0, 1, N + 1)
    U = np.vstack((us.T, us.T[:1, :]))
    plt.figure()
    for t in [0, 0.05, 0.1, 0.2, 0.4]:
        i = int(round(t / solver.h))
        plt.plot(xx, U[:, i], label=f't = {t}')
    plt.xlabel('x'); plt.ylabel('u(t, x)')
    plt.title(f'Viscous Burgers, d = {d}')
    plt.legend(); plt.grid(True); plt.show()

def test_55_topdown():

    d = 0.01
    T = 1
    N = 250
    M = 1000

    ivp = BurgersIVP(t0=0, T=T, g=g, d=d, N=N)
    solver = ViscousBurgersSolver(ivp, M)
    us = solver.integrate()

    U = np.vstack((us.T, us.T[:1, :]))        # (N+1, M+1), periodic value at x = 1
    xx = np.linspace(0, 1, N + 1)
    TT, XX = np.meshgrid(solver.grid, xx)

    plt.figure()
    pc = plt.pcolormesh(XX, TT, U, cmap='viridis', shading='auto')
    plt.colorbar(pc, label='u(t, x)')
    plt.xlabel('x')
    plt.ylabel('t')
    plt.title(f'Viscous Burgers, top-down view, d = {d}, N = {N}, M = {M}')
    plt.show()


def test_55_diffusivities():

    T = 0.4
    N = 250
    M = 1000
    xx = np.linspace(0, 1, N + 1)

    plt.figure()
    plt.plot(xx, g(xx), 'k--', label='u(0, x)')
    for d in [0.1, 0.03, 0.01]:
        ivp = BurgersIVP(t0=0, T=T, g=g, d=d, N=N)
        solver = ViscousBurgersSolver(ivp, M)
        us = solver.integrate()
        u_end = np.append(us[-1], us[-1][0])   # add periodic value at x = 1
        plt.plot(xx, u_end, label=f'd = {d}')

    plt.xlabel('x')
    plt.ylabel(f'u({T}, x)')
    plt.title(f'Viscous Burgers at t = {T} for different diffusivities')
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    #test_cfl_frac()
    #test_cfl_one()
    test_55()
    #test_55_topdown()
    #test_55_diffusivities()