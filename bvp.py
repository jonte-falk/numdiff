import numpy as np
import scipy.linalg


class BC(object):

    def __init__(self, value):
        self.value = value


class Dirichlet(BC):

    def __init__(self, value):
        super().__init__(value)


class Neumann(BC):

    def __init__(self, value):
        super().__init__(value)


def FDMd2dx2(L, BCleft, BCright, N = 100):
    """
    Compute the FDM discretization
    u = Au + BCcorr
    of the differential operator y-bis on x in [0, L],
    given the boundary conditions BCleft at x = 0 and
    BCright at x = L, using N computational points.
    
    Inputs:
        L: float
        BCleft: BC object (e.g. Dirichlet, Neumann)
        BCright: BC object (e.g. Dirichlet, Neumann)
        N: integer > 0

    Outputs:
        dx: float, grid spacing
        grid: np.array with shape (N,), the computational points
        A: np.array or scipy.sparse matrix with shape (N,N)
        BCcorr: np.array with shape (N,1) or (N,), containing 
        boundary condition correction terms
    """

    sup = np.ones(N - 1)
    sub = np.ones(N - 1)
    main = (-2) * np.ones(N)
    A = np.diag(sub, -1) + np.diag(main, 0) + np.diag(sup, 1)

    # Dirichlet - Dirichlet boundary conditions
    # N + 2 grid points with N + 1 intervals
    if isinstance(BCleft, Dirichlet) and isinstance(BCright, Dirichlet):
        dx = L / (N + 1)
        A = A / dx ** 2
        grid = np.linspace(dx, L - dx, N) # Creates interior points

        BCcorr = np.zeros(N)
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = BCright.value / dx**2


    # Dirichlet - Neumann boundary conditions
    # Discretize the right boundary condtion using Approach 1
    # N + 1 grid points with N intervals
    elif isinstance(BCleft, Dirichlet) and isinstance(BCright, Neumann):
        dx = L / N
        A = A / dx**2
        grid = np.linspace(dx, L, N) # Creates interior points

        A[-1, -2] = 2 / dx**2

        BCcorr = np.zeros(N)
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = 2 * dx * BCright.value / dx**2

    return dx, grid, A, BCcorr


def FDMSturmLiouville(L, BCleft, BCright, N = 100, q = None):

    sup = np.ones(N - 1)
    sub = np.ones(N - 1)
    main = (-2) * np.ones(N)
    A = np.diag(sub, -1) + np.diag(main, 0) + np.diag(sup, 1)

    # Dirichlet - Dirichlet boundary conditions
    # N + 2 grid points with N + 1 intervals
    if isinstance(BCleft, Dirichlet) and isinstance(BCright, Dirichlet):
        dx = L / (N + 1)
        A = A / dx ** 2
        grid = np.linspace(dx, L - dx, N) # Creates interior points

        BCcorr = np.zeros(N) 
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = BCright.value / dx**2


    # Dirichlet - Neumann boundary conditions
    # Discretize the right boundary condtion using Approach 1
    # N + 1 grid points with N intervals
    elif isinstance(BCleft, Dirichlet) and isinstance(BCright, Neumann):
        dx = L / N
        A = A / dx**2
        grid = np.linspace(dx, L, N) # Creates interior points

        A[-1, -2] = 2 / dx**2

        BCcorr = np.zeros(N)
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = 2 * dx * BCright.value / dx**2

    if q is not None:
        A = A - np.diag(q(grid))

    return dx, grid, A, BCcorr

def calc_eigenstates(A):
    E, V = scipy.linalg.eig(A)
    ind = np.argsort(np.abs(E))
    E = E[ind]
    V = V[:,ind]

    return E, V



    

    