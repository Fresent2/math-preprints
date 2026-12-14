"""Finite bar identities for the multiplication rules inside the finite category.
A token spanning a class of pairs means one chosen null-homotopy. No assertion
about an associated graded algebra is used here.
"""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache


def inc(y, k, b):
    a = y.get(k, 0) + b
    if a:
        y[k] = a
    else:
        y.pop(k, None)


def plus(y, c, x):
    for j, a in x.items():
        inc(y, j, c * a)
    return y


class Graph:
    """Vertices 0 and 4 are hubs, 1 is O, and 2 (also 3 if big) carry loops."""

    def __init__(self, big=True):
        self.vertices = [0, 1, 2, 3, 4] if big else [0, 1, 2, 4]
        self.h = {0, 4}
        self.neigh = {
            i: [j for j in self.vertices if (i in self.h) != (j in self.h) or (i == j and i != 1)]
            for i in self.vertices
        }

    @lru_cache(None)
    def words(self, n):
        if not n:
            return [(i,) for i in self.vertices]
        return [w + (j,) for w in self.words(n - 1) for j in self.neigh[w[-1]]]

    @lru_cache(None)
    def classes(self, n):
        """Return the equivalence class of each word of length 2 or 3.
        R2 is spanned by the sums of the pair classes. The triple moves have
        the extra spectral-translation sum for the two walks via O.
        """
        assert n in [2, 3]
        adj = defaultdict(set)
        for w in self.words(n):
            for j in range(n - 1):
                a, b = w[j], w[j + 2]
                if a == b:
                    continue
                for m in self.neigh[a]:
                    if b in self.neigh[m]:
                        adj[w].add(w[: j + 1] + (m,) + w[j + 2 :])
            if n == 3 and w[0] == w[-1] and w[0] in self.h:
                i = w[0]
                if w[1:3] in [(i, 1), (1, i)]:
                    adj[w].update([(i, i, 1, i), (i, 1, i, i)])
        result = {}
        for w in self.words(n):
            if w in result:
                continue
            seen = {w}
            todo = [w]
            while todo:
                m = todo.pop()
                for a in adj[m]:
                    if a not in seen:
                        seen.add(a)
                        todo.append(a)
            t = min(seen)
            for u in seen:
                result[u] = t
        return result

    def token(self, w, i):
        """Single pair token, its class identified by minimal vertex word."""
        return (i,) + w[:i] + self.classes(2)[w[i : i + 3]] + w[i + 3 :]

    def columns(self, i, k, n=5):
        words = [w for w in self.words(n) if (w[0], w[n]) == (i, k)]
        entries = defaultdict(dict)
        rows = set()
        for w in words:
            for j in range(n - 2):
                # V^(j) Z(tau) V^(2-j).
                key = (0, j) + w[:j] + self.classes(3)[w[j : j + 4]] + w[j + 4 :]
                entries[key][self.token(w, j)] = 1
                entries[key][self.token(w, j + 1)] = 1
            for j, l in ((a, b) for a in range(n - 1) for b in range(a + 2, n - 1)):
                # Leibniz on two disjoint pair tokens at positions j and l.
                u = list(w)
                u[j + 1] = self.classes(2)[w[j : j + 3]][1]
                u[l + 1] = self.classes(2)[w[l : l + 3]][1]
                key = (1, j, l) + tuple(u)
                entries[key][self.token(w, l)] = 1
                entries[key][self.token(w, j)] = (-1) ** (l - j - 1)
            for a in range(n - 1):
                rows.add(self.token(w, a))
        # Every column is a cocycle by expansion into length-five words.
        expansion = defaultdict(dict)
        for w in words:
            for j in range(n - 1):
                expansion[self.token(w, j)][w] = (-1) ** j
        for key, z in entries.items():
            eq = {}
            for t, a in z.items():
                plus(eq, a, expansion[t])
            assert not eq
        return sorted(rows), dict(sorted(entries.items()))

    def eta(self, i, j, k, h):
        # h=0: eta_i then two arrows. h=1: the middle vertex.
        w = (i, j, k)
        assert w[h] in self.h
        u = w[:h] + (w[h], w[h], 1, w[h]) + w[h + 1 :]
        return {self.token(u, h): 1, self.token(u, h + 1): 1}


def rank_and_solve(D, want):
    """Sparse rational elimination with column history for every claimed relation."""
    piv = {}
    for j, u in enumerate(D):
        v = u.copy()
        c = {j: 1}
        while v:
            k = min(v)
            if k not in piv:
                a = F(1, v[k])
                piv[k] = (plus({}, a, v), plus({}, a, c))
                break
            b = -v[k]
            plus(v, b, piv[k][0])
            plus(c, b, piv[k][1])
    v = want.copy()
    result = {}
    while v:
        k = min(v)
        b = v[k]
        assert k in piv
        plus(v, -b, piv[k][0])
        plus(result, b, piv[k][1])
    z = {}
    for j, t in result.items():
        plus(z, t, D[j])
    assert z == want
    return len(piv), result


def witness(G, i, k):
    rows, C = G.columns(i, k)
    if i in (0, 4):
        want = plus(G.eta(i, 2, k, 0), 1, G.eta(i, 2, k, 2))
    else:
        want = plus(G.eta(i, 0, k, 1), -1, G.eta(i, 4, k, 1))
    rank, solution = rank_and_solve(list(C.values()), want)
    keys = list(C)
    return dict(
        endpoints=[i, k],
        shape=[len(rows), len(C)],
        rank=rank,
        requested=[[list(k), str(v)] for k, v in sorted(want.items())],
        solution=[[list(keys[j]), str(t)] for j, t in sorted(solution.items())],
    )


def proof():
    five = Graph()
    four = Graph(False)
    for g in (five, four):
        for i in g.vertices:
            # Every return class at a hub has the standard translation form.
            for j in g.neigh[i]:
                if i == j or i not in g.h:
                    continue
                v = (i, i, j, i)
                a = {v, (i, j, i, i)}
                if j != 1:
                    a.add((i, j, j, i))
                assert {w for w, u in g.classes(3).items() if u == g.classes(3)[v]} == a
    return dict(
        five=[witness(five, i, k) for i, k in [(0, 4), (4, 0), (2, 3), (3, 2)]],
        square=[witness(four, 2, 2)],
    )


if __name__ == "__main__":
    for a, group in proof().items():
        for u in group:
            print(a, u["endpoints"], u["shape"], u["rank"], len(u["solution"]))


def psi(G, i, k, reverse=False):
    assert {i, k} == {0, 4}
    w = [((i, 1, i, 2, k), 0), ((i, 1, i, 2, k), 1), ((i, 1, k, 2, k), 2)]
    if reverse:
        w = [((i, 2, k, 1, k), 2), ((i, 2, k, 1, k), 1), ((i, 2, i, 1, k), 0)]
    return {G.token(p, t): 1 for p, t in w}


def attach(G, s, m, before):
    return (
        {(k[0] + 1, m) + k[1:]: a for k, a in s.items()}
        if before
        else {k + (m,): a for k, a in s.items()}
    )


def solve_psi(G, i, k, w, n):
    rows, C = G.columns(i, k, n)
    assert set(w) <= set(rows)
    r, sol = rank_and_solve(list(C.values()), w)
    keys = list(C)
    return dict(
        endpoints=[i, k],
        weight=n,
        shape=[len(rows), len(C)],
        rank=r,
        requested=[[list(k), str(v)] for k, v in sorted(w.items())],
        solution=[[list(keys[j]), str(t)] for j, t in sorted(sol.items())],
    )


def psi_proof():
    g = Graph()
    rev = []
    sides = []
    for i, k in [(0, 4), (4, 0)]:
        u = psi(g, i, k)
        v = psi(g, i, k, True)
        rev.append(solve_psi(g, i, k, plus(u.copy(), 1, v), 4))
        for m in [1, 2, 3]:
            for b in [True, False]:
                sides.append(solve_psi(g, m if b else i, k if b else m, attach(g, u, m, b), 5))
    return dict(opposite=rev, offdiagonal=sides)
