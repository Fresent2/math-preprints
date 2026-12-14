"""Quadratic and cubic straightening for skew adjoints in dimension six."""

from itertools import combinations
from math import comb
from tangent1 import echelon
from exterior import plus, scale


def polmul(x, y):
    z = {}
    for a, r in x.items():
        for b, s in y.items():
            c = tuple(sorted(a + b))
            z[c] = z.get(c, 0) + r * s
    return {a: r for a, r in z.items() if r}


def pmul(A, B):
    return [[plus(*(polmul(x, y) for x, y in zip(row, col))) for col in zip(*B)] for row in A]


def skewcheck():
    pairs = [(i, j) for i in range(4) for j in range(4) if i != 3 or j != 3]
    v = [{(i,): 1} for i in range(15)]
    Y = [
        [v[4 * i + j] if i + j != 6 else scale(-1, plus(*v[0:11:5])) for j in range(4)]
        for i in range(4)
    ]

    def lie(Y):
        def q(i, j, a, b):
            return plus(
                Y[i][a] if j == b else {},
                Y[j][b] if i == a else {},
                scale(-1, Y[i][b]) if j == a else {},
                scale(-1, Y[j][a]) if i == b else {},
            )

        return [
            [q(i, j, a, b) for a, b in combinations(range(4), 2)]
            for i, j in combinations(range(4), 2)
        ]

    A = lie(Y)
    Z = pmul(Y, Y)
    R = pmul(A, A)
    Q = plus(*(Z[i][i] for i in range(4)))  # 12 q
    P = [
        [plus(scale(4, Z[i][j]), scale(-int(i == j), Q)) for j in range(4)] for i in range(4)
    ]  # 8p
    p = [P[i][j] for i, j in pairs]
    Rflat = [plus(scale(3, R[i][j]), scale(-int(i == j), Q)) for i in range(6) for j in range(6)]
    U = [polmul(x, y) for x in v for y in Rflat if y]
    V = [
        plus(polmul(p[i], v[j]), scale(-1, polmul(p[j], v[i])))
        for i, j in combinations(range(15), 2)
    ]
    PQ = pmul(P, Y)
    T = plus(*(PQ[i][i] for i in range(4)))
    # tp=(pY)_0/2= qY, equivalently 3(4PY-I*trace(PY)) - 16 QY = 0
    V.extend(
        plus(scale(12, PQ[i][j]), scale(-3 * int(i == j), T), scale(-16, polmul(Q, Y[i][j])))
        for i, j in pairs
    )
    r2 = echelon(Rflat)[0]
    r3 = echelon(U)[0]
    r3b = echelon(U + V)[0]
    return dict(quadratic=r2, cubic=r3, cubic_extended=r3b, cubic_quotient=comb(17, 3) - r3)
