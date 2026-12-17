import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

def u_exact(x, y):
    return x**4 * y**5 - 17*np.sin(x*y)

def grad_u_exact(x, y):
    return np.array([4*x**3*y**5 - 17*y*np.cos(x*y),
                     5*x**4*y**4 - 17*x*np.cos(x*y)])

def f_rhs(x, y):
    return -(12*x**2*y**5 + 20*x**4*y**3 + 17*(x**2 + y**2)*np.sin(x*y))

def cell_data(P):
    (x1, y1), (x2, y2), (x3, y3) = P
    D = (x2-x1)*(y3-y1) - (x3-x1)*(y2-y1)
    grads = np.array([[y2-y3, x3-x2],
                      [y3-y1, x1-x3],
                      [y1-y2, x2-x1]]) / D
    return abs(D)/2, grads

PHI = np.array([[.5,.5,0], [0,.5,.5], [.5,0,.5]])

def solve(m):
    # mesh
    nodes = [(i, j) for j in range(1, m) for i in range(1, m)]
    n_inner = len(nodes)
    nodes += [(i, 0) for i in range(0, m)]
    nodes += [(m, j) for j in range(0, m)]
    nodes += [(i, m) for i in range(m, 0, -1)]
    nodes += [(0, j) for j in range(m, 0, -1)]
    number = {p: k for k, p in enumerate(nodes)}
    coords = np.array(nodes) / m

    cells = []
    for j in range(m):
        for i in range(m):
            a, b = number[i, j], number[i+1, j]
            c, d = number[i+1, j+1], number[i, j+1]
            cells.append([a, b, c])
            cells.append([a, c, d])

    # matris ve sag taraf
    N = len(nodes)
    A = sp.lil_matrix((N, N))
    F = np.zeros(N)
    for dofs in cells:
        P = coords[dofs]
        area, G = cell_data(P)
        mids = PHI @ P
        A_loc = area * G @ G.T
        F[dofs] += area/3 * PHI.T @ f_rhs(mids[:,0], mids[:,1])
        for i in range(3):
            for j in range(3):
                A[dofs[i], dofs[j]] += A_loc[i, j]

    # sinir kosulu
    for k in range(n_inner, N):
        A.rows[k] = [k]
        A.data[k] = [1.0]
        F[k] = u_exact(*coords[k])

    uh = spsolve(A.tocsr(), F)

    # hatalar
    L2 = 0
    H1 = 0
    for dofs in cells:
        P = coords[dofs]
        area, G = cell_data(P)
        mids = PHI @ P
        x, y = mids[:,0], mids[:,1]
        e = u_exact(x, y) - PHI @ uh[dofs]
        ge = grad_u_exact(x, y) - (G.T @ uh[dofs])[:, None]
        L2 += area/3 * np.sum(e**2)
        H1 += area/3 * np.sum(ge**2)
    return np.sqrt(L2), np.sqrt(H1)

for n in range(2, 9):
    L2, H1 = solve(2**n)
    print(n, L2, H1)