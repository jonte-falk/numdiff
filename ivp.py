import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

class IVP:

    def __init__(self, t0: float, T: float, y0): # np.array for y and y0?
        self.t0 = t0
        self.T = T
        self.y0 = y0

    def f(self, t, y):
        raise NotImplementedError

    def exact(self, t):
        raise NotImplementedError

# Linear Test Equation class
class LTE(IVP):

    def __init__(self, t0: float, T: float, y0, A):
        super().__init__(t0, T, y0)
        self.A = A

    def f(self, t, y):
        return self.A @ y

    def exact(self, t):
        return scipy.linalg.expm(t * self.A) @ self.y0

class VanDerPol(IVP):
    def __init__(self, t0, T, y0, mu):
        super().__init__(t0, T, y0)
        self.mu = mu

    def f(self, t, y):
        y1, y2 = y # y is a vector containing both state variables
        return np.array([y2, self.mu * (1 - y1**2) * y2 - y1])