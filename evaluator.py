from ivp import IVP
from solver import Solver
import scipy as sp
import numpy as np

class Evaluator:

    def __init__(self, ivp: IVP, solver: Solver):
        self.ivp = ivp
        self.solver = solver # Gives the type of solver and not an instantiated class

    def errvstime(self, N, abs_errs: bool):
        errs = np.empty(N + 1, dtype=float)
        solver = self.solver(self.ivp, N)

        grid = solver.grid
        us = solver.integrate()

        for i in range(N + 1):
            tn = grid[i]
            y_exact = self.ivp.exact(tn)

            err = sp.linalg.norm(us[i] - y_exact)

            if abs_errs != True :
                y_norm = sp.linalg.norm(y_exact)
                errs[i] = err / y_norm

            else:
                errs[i] = err

        return grid, errs

    def errvsh(self, Ns, abs_errs: bool):
        final_errs = np.empty(len(Ns), dtype=float)
        hs = np.empty(len(Ns), dtype=float)

        T = self.ivp.T
        y_T = self.ivp.exact(T)
        y_norm = sp.linalg.norm(y_T)

        for i in range(len(Ns)):
            
            N = Ns[i]

            solver = self.solver(self.ivp, N)
            us = solver.integrate()

            final_err = sp.linalg.norm(us[-1] - y_T)

            if abs_errs != True :
                final_errs[i] = final_err / y_norm

            else:
                final_errs[i] = final_err

            h = T / N
            hs[i] = h

        return hs, final_errs


