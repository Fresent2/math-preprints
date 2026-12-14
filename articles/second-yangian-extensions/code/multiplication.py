"""Read the presentation in paper E as a graded path algebra over Q.

Nothing here presupposes the dimensions or multiplies Yangian matrices.
Reduce the two-sided ideal by exact arithmetic, including degrees 5, 6, 7,
then compare to the independent extension computations and check associativity.
The integer CSV and the sparse JSON file use the same ordered basis.
"""

import argparse
import csv
import io
import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
I, J, SIGNS = (0, 4), (1, 2, 3), (2, 3)
V = range(5)
NAMES = ["A", "O", "C+", "C-", "D"]


def x(i, j):
    return f"x{i}{j}"


def eta(i):
    return f"eta{i}"


def psi(i, k):
    return f"psi{i}{k}"


def names():
    letters = {}
    for i, j in product(V, repeat=2):
        if (i in I) != (j in I) or i == j != 1:
            letters[x(i, j)] = (1, i, j)
    for i, k in (I, I[::-1]):
        letters[eta(i)] = (2, i, i)
        letters[psi(i, k)] = (3, i, k)
    return letters


G = names()


def certificate(w):
    assert w
    for lft, rgt in zip(w, w[1:]):
        assert G[lft][2] == G[rgt][1]
    return sum(G[g][0] for g in w), G[w[0]][1], G[w[-1]][2]


def relations():
    # The coefficients are concatenation coefficients, with left factor first.
    rows = defaultdict(list)

    def add(*ws):
        deg, i, j = certificate(ws[0][1])
        assert all(certificate(w) == (deg, i, j) for c, w in ws)
        row = {w: Fraction(c) for c, w in ws}
        assert len(row) == len(ws)
        rows[deg].append(row)

    def kill(*w):
        add((1, w))

    for i, k in product(V, repeat=2):
        paths = [(x(i, j), x(j, k)) for j in V if x(i, j) in G and x(j, k) in G]
        if i == k:
            for w in paths:
                kill(*w)
        else:
            add(*[(1, w) for w in paths])
    assert len(rows[2]) == 36
    for i, k in (I, I[::-1]):
        u, v = eta(i), psi(i, k)
        kill(x(i, i), u)
        kill(u, x(i, i))
        kill(u, x(i, 1))
        kill(x(1, i), u)
        kill(u, u)
        p = (x(i, 2), x(2, k))
        add((1, (u, *p)), (1, (*p, eta(k))))
        if i == 0:
            for a, b in product(SIGNS, repeat=2):
                add((1, (x(a, i), u, x(i, b))), (-1, (x(a, k), eta(k), x(k, b))))
        add((1, (x(i, i), v)), (-1, (u, *p)))
        add((1, (v, x(k, k))), (1, (u, *p)))
        for j in J:
            kill(x(j, i), v)
            kill(v, x(k, j))
        kill(u, v)
        kill(v, eta(k))
        kill(v, psi(k, i))
    return rows


def preferred():
    basis = set((g,) for g in G)
    for i, k in product(V, repeat=2):
        if i == k:
            continue
        paths = [(x(i, j), x(j, k)) for j in V if x(i, j) in G and x(j, k) in G]
        basis.update(paths[:-1])
    for i, k in (I, I[::-1]):
        p = (x(i, 2), x(2, k))
        basis.add((x(i, i), *p))
        basis.add((eta(i), *p))
        for a in SIGNS:
            basis.add((eta(i), x(i, a)))
            basis.add((x(a, i), eta(i)))
    for a, b in (SIGNS, SIGNS[::-1]):
        basis.add((x(a, a), x(a, 0), x(0, b)))
    for a, b in product(SIGNS, repeat=2):
        basis.add((x(a, 0), eta(0), x(0, b)))
    return basis


def axpy(u, v, c):
    for w, a in v.items():
        t = u.get(w, 0) + a * c
        if t:
            u[w] = t
        else:
            u.pop(w, None)


def quotient():
    raw = defaultdict(list)
    pivots = defaultdict(dict)
    rels = relations()
    pref = preferred()
    log = []

    def key(w):
        return w not in pref, w

    for degree in range(1, 8):
        out = pivots[degree]
        pool = raw[degree]

        def insert(row):
            while row:
                w = max(row, key=key)
                if w in out:
                    axpy(row, out[w], -row[w])
                else:
                    out[w] = {v: c / row[w] for v, c in row.items()}
                    break

        # I_d = R_d + sum_g g I_{d-|g|} + sum_g I_{d-|g|} g.
        for row in rels[degree]:
            insert(row.copy())
        for g, (a, i, j) in G.items():
            if a == degree:
                pool.append((g,))
            if a >= degree:
                continue
            pool.extend((g, *w) for w in raw[degree - a] if G[w[0]][1] == j)
            for w, row in pivots[degree - a].items():
                if G[w[0]][1] == j:
                    insert({(g, *v): c for v, c in row.items()})
                if G[w[-1]][2] == i:
                    insert({(*v, g): c for v, c in row.items()})
        assert len(pool) == len(set(pool)) and out.keys() <= set(pool)
        normal = set(pool) - set(out)
        assert normal == {w for w in pref if certificate(w)[0] == degree}
        for w in sorted(out, key=key):
            row = out[w]
            for v in tuple(row):
                if v != w and v in out:
                    axpy(row, out[v], -row[v])
            assert row[w] == 1 and set(row) - {w} <= normal
        log.append(
            dict(
                degree=degree,
                words=len(pool),
                primitive_rows=len(rels[degree]),
                ideal=len(out),
                quotient=len(normal),
            )
        )

    # No letters have weight above 3. Three consecutive zeros force all later
    # degrees to vanish by deleting the first letter of any word.
    assert all(row["quotient"] == 0 for row in log[-3:])
    return pivots, log


def make():
    pivots, log = quotient()
    base = [()] * 5 + sorted(preferred(), key=lambda w: (*certificate(w), w))
    lookup = {w: i for i, w in enumerate(base) if w}
    info = [certificate(w) if w else (0, i, i) for i, w in enumerate(base)]
    degs = [[[0] * 5 for _ in V] for _ in range(6)]
    for d, i, k in info:
        degs[d][i][k] += 1
    assert (
        degs
        == json.loads((ROOT / "data/higher.json").read_text("utf8"))[
            "relative_dimensions"
        ]
    )
    words = [" ".join(w) if w else f"e{i}" for i, w in enumerate(base)]
    index = range(len(base))
    table = {}
    for i, k in product(index, repeat=2):
        a, u, v = info[i]
        b, y, z = info[k]
        if v != y or a + b > 4:
            continue
        if not a or not b:
            table[i, k] = {i if a else k: 1}
            continue
        w = base[i] + base[k]
        if w in lookup:
            table[i, k] = {lookup[w]: 1}
            continue
        r = pivots[a + b][w]
        assert all(c.denominator == 1 for c in r.values())
        if len(r) > 1:
            table[i, k] = {lookup[t]: -int(c) for t, c in r.items() if t != w}
        assert all(info[t] == (a + b, u, z) for t in table.get((i, k), {}))
    # Compare every column with both unrelated choices of representation basis.
    blocks = json.loads((ROOT / "ext2_blocks.json").read_text("utf8"))
    assert blocks["order"] == NAMES
    for sign in ["plus", "minus"]:
        for i, k in product(V, repeat=2):
            b = blocks[sign]["blocks"][f"{i},{k}"]
            coords = b["product_coordinates"]["entries"]
            dest = [q for q in index if info[q] == (2, i, k)]
            assert len(dest) == len(coords)
            for col, j in enumerate(b["intermediates"]):
                prodrow = table.get((lookup[x(i, j),], lookup[x(j, k),]), {})
                assert all(
                    int(coords[r][col]) == prodrow.get(t, 0) for r, t in enumerate(dest)
                )
                assert set(prodrow) <= set(dest)
    # Test all triples including noncomposable products and idempotents.
    for i, j, k in product(index, repeat=3):
        lft, rgt = {}, {}
        for t, c in table.get((i, j), {}).items():
            axpy(lft, table.get((t, k), {}), c)
        for t, c in table.get((j, k), {}).items():
            axpy(rgt, table.get((i, t), {}), c)
        assert lft == rgt
    assert len(base) == 61
    details = [
        dict(id=i, word=words[i], degree=d, target=NAMES[u], source=NAMES[v])
        for i, (d, u, v) in enumerate(info)
    ]
    sparse = [
        dict(left=i, right=k, result=[[t, v[t]] for t in sorted(v)])
        for (i, k), v in table.items()
    ]
    data = dict(
        order=NAMES,
        meaning="Paper E (1.3), (6.4), (8.7). xij : j to i. Right factor acts first. Each result lists [basis id, coefficient]. Omitted pairs vanish.",
        basis=details,
        products=sparse,
        dimensions=degs,
        reduction=log,
        all_pairs=len(base) ** 2,
        associativity=len(base) ** 3,
    )
    csvtext = io.StringIO(newline="")
    writer = csv.writer(csvtext, lineterminator="\n")
    writer.writerow(["left / right", *words])
    for i in index:
        cells = []
        for j in index:
            terms = []
            for k, c in sorted(table.get((i, j), {}).items()):
                assert abs(c) == 1
                terms.append(
                    (" + " if terms else "") + "(" + words[k] + ")"
                    if c == 1
                    else (" - " if terms else "−") + "(" + words[k] + ")"
                )
            cells.append("".join(terms) or "0")
        writer.writerow([words[i], *cells])
    return data, csvtext.getvalue().encode("utf-8-sig")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    result, text = make()
    f = ROOT / "data/multiplication.json"
    c = ROOT / "proofs/乘法表.csv"
    if ap.parse_args().save:
        f.write_text(
            json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
        )
        c.write_bytes(text)
    assert json.loads(f.read_text("utf8")) == result and c.read_bytes() == text
    print(
        "Presentation PASS",
        result["reduction"],
        len(result["products"]),
        "nonzero products,",
        result["associativity"],
        "triples",
    )
