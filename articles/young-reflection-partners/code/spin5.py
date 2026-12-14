from young import *

u, v, a, b, c, d, e, f, p, q = sp.symbols("u v a b c d e f p q")
P = sym_mat(9, flip(3))
L = sp.Matrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
Q = L.reshape(9, 1)
Q = Q * Q.T
I = sp.eye(9)
E = sp.Matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]])


def R(x):
    return x * (x + 1) * I + 2 * (x + 1) * P - 2 * x * Q


def eq(K, H):
    B = sp.kronecker_product(K, sp.eye(3))
    D = sp.kronecker_product(sp.eye(3), H)
    X, Y = R(u - v), R(u + v)
    return X * B * Y * D - D * Y * B * X
