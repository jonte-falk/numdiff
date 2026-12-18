import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

class Solver:

    def __init__(self, ivp, N, tol=1e-6, adaptive=False):
        self.ivp = ivp
        self.u0 = ivp.y0
        self.N = N
        self.grid = np.linspace(ivp.t0, ivp.T, N + 1)
        self.h = (ivp.T- ivp.t0) / N
        self.us = np.empty((self.N + 1, len(self.u0)), dtype=float)
        self.tol = tol
        self.adaptive = adaptive

    def step(self, tn, un):
        raise NotImplementedError

    def newstep(self):
        fir_term = (self.tol / self.errest) ** (2 / (3 * self.k))
        sec_term = (self.tol / self.errestold) ** (-1 / (3 * self.k))
        self.h = fir_term * sec_term * self.h

    def integrate(self):

        if self.adaptive is False:

            self.us[0] = self.u0
            current_u = self.u0

            for i in range(1, self.N + 1):

                next_u = self.step(self.grid[i - 1], current_u)

                self.us[i] = next_u
                current_u = next_u

        else:

            self.h = (abs(self.ivp.T - self.ivp.t0)
                       * (self.tol ** (1 / self.k))) / (100 * (
                           1 + np.linalg.norm(
                               self.ivp.f(
                                   self.ivp.t0, self.u0)
                                            )))

            tn = self.ivp.t0
            current_u = self.u0
            ts = [tn]
            us = [current_u]

            while tn < self.ivp.T:

                if tn + self.h > self.ivp.T:
                    self.h = self.ivp.T - tn

                next_u = self.step(tn, current_u)
                tn += self.h

                ts.append(tn)
                us.append(next_u)
                current_u = next_u

                self.newstep()

            self.grid = np.array(ts)
            self.us = np.array(us)
            self.N = len(ts) - 1            

        return self.us

class ExplicitEuler(Solver):

    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        return un + self.h * self.ivp.f(tn, un)


class ImplicitEuler(Solver):

    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        A = self.ivp.A  # Assume LTE initial value problem
        m = np.eye(A.shape[0]) - self.h * A
        return np.linalg.solve(m, un)


class RK4(Solver):

    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        y1 = self.ivp.f(tn, un)
        y2 = self.ivp.f(tn + self.h / 2,
                        un + self.h * y1 / 2)
        y3 = self.ivp.f(tn + self.h / 2,
                        un + self.h * y2 / 2)
        y4 = self.ivp.f(tn + self.h,
                        un + self.h * y3)

        return un + (self.h / 6) * (y1 + 2 * y2 + 2 * y3 + y4)


class RK34(Solver):

    def __init__(self, ivp, N, tol=1e-6, adaptive=True):
        super().__init__(ivp, N, tol=tol, adaptive=adaptive)
        self.k = 4
        self.errest = self.tol
        self.errestold = self.tol

    def step(self, tn, un):
        y1 = self.ivp.f(tn, un)
        y2 = self.ivp.f(tn + self.h / 2,
                        un + self.h * y1 / 2)
        y3 = self.ivp.f(tn + self.h / 2,
                        un + self.h * y2 / 2)
        z3 = self.ivp.f(tn + self.h / 2,
                        un - self.h * y1
                        + 2 * self.h * y2)
        y4 = self.ivp.f(tn + self.h,
                        un + self.h * y3)

        self.errestold = self.errest

        err_vec = (self.h / 6) * (2 * y2 + z3 - 2 * y3 - y4)
        self.errest = np.linalg.norm(err_vec)

        return un + (self.h / 6) * (y1 + 2 * y2 + 2 * y3 + y4)


class LaxWendroff(Solver):

    def __init__(self, ivp, N):
        super().__init__(ivp, N)
        self.amu = ivp.a * self.h / ivp.dx

    def step(self, tn, un):
        return self.lax_wendroff_step(un, self.amu)

    def lax_wendroff_step(self, U, amu):
        U_minus = np.roll(U, 1)
        U_plus = np.roll(U, -1)
        return (amu/2)*(1+amu)*U_minus + (1-amu**2)*U - (amu/2)*(1-amu)*U_plus


class ViscousBurgersSolver(Solver):

    def __init__(self, ivp, N):
        super().__init__(ivp, N)

        Nx, self.dt, self.dx = ivp.N, self.h, ivp.dx

        T = (np.diag(-2 * np.ones(Nx))
             + np.diag(np.ones(Nx - 1), 1)
             + np.diag(np.ones(Nx - 1), -1))
        T[0, -1] = T[-1, 0] = 1
        T /= self.dx**2

        I = np.eye(Nx)
        self.A = I - (ivp.d*self.dt/2)*T
        self.B = I + (ivp.d*self.dt/2)*T

    def step(self, tn, un):
        C = self.LW(un, self.dt, self.dx)
        return np.linalg.solve(self.A, self.B @ C)

    def LW(self, U, dt, dx):
        Um = np.roll(U, -1) # k-1
        Up = np.roll(U, 1)  # k+1

        D = (Up - Um) / (2 * dx)
        D2 = (Up - 2*U + Um) / dx**2

        return U - dt*U*D + (dt**2/2)*(2*U*D**2 + U**2*D2)

