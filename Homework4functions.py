#imports

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, kron, eye


#function to gernerate the problem matrix
def Poisson2D(n):
    h = 1.0/ (n+1)

    e = np.ones(n)

    T = diags([-e,2*e, -e], offsets = [-1,0,1], shape = (n,n))

    I = eye(n) 

    A =  (kron(I,T) + kron(T,I)) / (h**2)
    return A.tocsr() 


#function to generate the problem vector
def bmaker(n, seed = 67):
    rng = np.random.default_rng(seed = seed)

    return rng.standard_normal(n**2)

#function to perform the smoothing iterations
def smoother(A,f,u, its, w = 2/3):
    #inverting d outisde of iteration loop for reduced overhead
    D1 = 1.0 / A.diagonal()

    for _ in range(its):
        r = f - A @ u
        u = u + w * D1 * r

    r = f - A @ u

    return u,r

#function to restrict the reisdual to a coarser grid
def restrictresidual(r,n):


    #reshaping the residual back into matrix form
    R = r.reshape((n,n))

    nc = (n-1) //2
    Rc = np.zeros((nc,nc))


    for i in range(nc):
        for j in range(nc):
            k = 2*i + 1
            l = 2*j + 1
            
            #tallying the contributions from the center edges and corners
            A = 4 * R[k,l]
            B = 2* (R[k-1, l] + R[k+1, l] + R[k, l-1] + R[k+1, l+1])
            C = (R[k-1, l-1] + R[k-1, l+1] + R[k+1, l-1] + R[k, l+1])


            Rc[i,j] = (A+B+C) / 16.0

    return Rc.reshape(nc*nc), nc

#function that brings the error estimate (or possibly true error) back up to the previous size
def prolongate(ec, nc):
    Ec = ec.reshape((nc, nc))

    #boundary padding
    Ecp = np.zeros((nc + 2, nc + 2))
    Ecp[1:-1, 1:-1] = Ec

    n = 2*nc + 1
    Ef = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            # fine physical indices are 1,...,n
            x = (i + 1) / 2.0
            y = (j + 1) / 2.0

            i0 = int(np.floor(x))
            j0 = int(np.floor(y))

            tx = x - i0
            ty = y - j0

            Ef[i, j] = (
                (1 - tx) * (1 - ty) * Ecp[i0,     j0]
                + tx   * (1 - ty) * Ecp[i0 + 1, j0]
                + (1 - tx) * ty   * Ecp[i0,     j0 + 1]
                + tx   * ty       * Ecp[i0 + 1, j0 + 1]
            )

    return Ef.reshape(n*n)