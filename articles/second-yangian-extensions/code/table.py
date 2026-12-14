"""An explicit pair of identities. See the English manuscript.
J is twice the conventional shifted current. Each (w,r,k) denotes
k ad_{J_x}ad_{J_y}r for w=xy or k r g_w for uppercase w.
D,C indicate successive lowering operations on a relation.
"""

PLUS = [
    ("ab", "0", -7),
    ("ba", "0", 1),
    ("eh", "0", 4),
    ("ek", "0", 7),
    ("he", "0", -2),
    ("ke", "0", -3),
    ("ae", "0D", 2),
    ("ee", "0DC", 2),
    ("aa", "1", -6),
    ("ae", "1C", -3),
    ("ea", "1C", -1),
    ("ee", "1CC", -1),
    ("AB", "0", -9),
    ("EH", "0", -18),
    ("EK", "0", -9),
    ("E", "0", -72),
    ("AE", "0D", -6),
    ("EE", "0DC", -9),
    ("AA", "1", 9),
    ("AE", "1C", 3),
]
SWAP = str.maketrans("abcdehkABCDEHK01", "badcekhBADCEKH10")
MINUS = [
    (w.translate(SWAP), r.translate(SWAP), k * (-1) ** w.lower().count("e")) for w, r, k in PLUS
]
TABLE = [PLUS, MINUS]


def verify_table():
    import sympy as sp
    from jsyz import check, find, normal
    from linear import inc

    out = []
    for p, (L, m) in enumerate(zip(TABLE, [(3, 2), (2, 3)])):
        # The free-current expansion here uses J/2. Divide the relation by
        # four, so a nested current pair has to be multiplied by four.
        sol = {(w, r): (4 * t if w.islower() else t) for w, r, t in L}
        z = check(sol)
        A, K, ks = find(m)
        assert A.shape == (78, 22) and K.shape == (22, 3)
        collected = {}
        for (w, r), t in sol.items():
            for v, b in normal(w).items():
                inc(collected, (v, r), t * b)
        assert set(collected) <= set(ks)
        assert (A * sp.Matrix([collected.get(k, 0) for k in ks])).is_zero_matrix
        cur = {}
        for (l, r, s), t in z.items():
            if len(l) == 2 and not s:
                cur[l, r] = t
        # The tensor multiplying the opposite relation has a symmetric square.
        assert cur[("aa" if p == 0 else "bb", str(1 - p))] == -24
        out.append(
            dict(
                weight=m,
                entries=L,
                expanded_terms=len(z),
                expansion_zero=True,
                dimensions=list(A.shape),
                nullity=K.cols,
                leading_term=-24,
            )
        )
    return out


if __name__ == "__main__":
    print(verify_table())
