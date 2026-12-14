"""Run from this directory with Python 3.11+ and SymPy, assertions enabled."""

if not __debug__:
    raise RuntimeError("Use Python without -O. Exact identities require assertions.")

import sys
from verify6 import *
from hom6 import hom, smith, counterexample
from cycles6 import statepath
from upper6 import upper, rank, yon


def offdiag(S, T, U, M, C, ij):
    # In all tabulated off-diagonal cases the projection of the leading
    # kernel has a lift with the original denominator. Verify it independently.
    if ij is not None:
        return simple(S, ij)
    for a in U["kernel"]:
        Y = gsum(M, [a.get(k, 0) for k in range(len(M))])
        if rank(C + [asvec(Y)]) > U["cob"]:
            return simple(S, Y)
    raise AssertionError("missing off-diagonal representative")


def second(S, vecs):
    M, E, F, C, D, K = statepath(S, S, [])
    for j in range(K.cols):
        v = K[:, j]
        W = gsum(M, [nz(Fr(x)) for x in v])
        if rank(vecs + [asvec(W)]) > rank(vecs):
            return lifted(M, E, F, C, D, v)
    raise AssertionError("no second self-extension")


def extpair(S, T, actual=None, upper_data=None):
    U, M, H, C = upper_data or upper(S, T, keep=True)
    candidates = []
    if U["upper"]:
        if S is T:
            candidates.append(translate(S))
            if U["upper"] > 1:
                candidates.append(second(S, C + [asvec(candidates[0][1][0])]))
        else:
            candidates.append(offdiag(S, T, U, M, C, actual))
    assert len(candidates) == U["upper"]
    tests = [check(S, T, c) for c in candidates]
    spl = independent_split(
        S, T, [y[0] for d, y in candidates], [actual] if actual is not None else []
    )
    assert (spl["g_hom"], spl["cob"]) == (U["gl"], U["cob"])
    return dict(
        Ext=U["upper"],
        upper=U,
        representatives=list(map(compact, candidates)),
        all_polynomial_scalar_checks=tests,
        splitting=spl,
    ), candidates


def rebase(A):
    # Edge order for rows/columns 0=8,1=1,2=10,3=dual10,4=35.
    for j, t in enumerate((1, Fr(1, 3), Fr(-1, 3)), 1):
        A[j, 0] = scalar(A[j, 0], t)
    for j, t in enumerate((-8, Fr(-1, 10), Fr(1, 20)), 1):
        A[4, j] = scalar(A[4, j], t)


def pathproof(Z, A):
    # Row i is target and column k is source. Prove all quadratic relations
    # in the subspace of Yoneda products through the indicated five vertices.
    P = Z[0]
    rebase(A)
    summaries = {}
    tot = [0, 0]
    image = []
    for i, S in enumerate(P):
        r = []
        for k, T in enumerate(P):
            mid = [j for j in range(5) if (i, j) in A and (j, k) in A]
            paths = [(A[i, j], A[j, k]) for j in mid]
            U = upper(S, T, paths)
            W = sp.Matrix(U["projection"])
            if i == k:
                assert W.rank() == len(mid)
                data = sp.eye(len(mid)).tolist()
            else:
                assert W.rank() == 1 and W[0, 0] != 0 and all(q == W[0, 0] for q in W)
                data = [[1] * len(mid)]
            t = len(mid) - len(data)
            r.append(t)
            tot[0] += len(mid)
            tot[1] += t
            out = dict(intermediates=mid, rank=t, upper=U, relations=data, nonloop_lifts=[])
            # Relations with loops come from the second derivative and from
            # simultaneous translation, see the general proof. All remaining
            # relations must be lifted through the actual RTT equation.
            if not any(j in (i, k) for j in mid) or i == k:
                non = [j for j in mid if j not in (i, k)]
                ps = [(A[i, j], A[j, k]) for j in non]
                M, E, F, C, D, K = statepath(S, T, ps)
                m = len(M)
                r0 = len(non)
                for c in sp.eye(r0).columnspace() if i == k else [sp.ones(r0, 1)]:
                    q = K[m:, :]
                    u, y = q.gauss_jordan_solve(c)
                    v = K * u.subs({t: 0 for t in y})
                    assert v[m:, :] == c
                    Z0 = lifted(M, E, F, C, D, v) if M or E else simple(S, {k: {} for k in S.g})
                    checked = check(S, T, Z0, [(int(g), L, R) for g, (L, R) in zip(c, ps)])
                    out["nonloop_lifts"].append(
                        dict(via=non, weights=list(c), lift=compact(Z0), checked=checked)
                    )
            summaries[i, k] = out
        image.append(r)
    assert tot == [54, 18]
    return dict(
        presentation="normalized arrows in order 8,1,10,dual10,35",
        paths=tot[0],
        dimension=tot[1],
        ranks=image,
        arrows={ij: serial(y) for ij, y in A.items()},
        data=summaries,
    )


def modelrun(Z, adj=False, all_pairs=True):
    P, ix, B, G, E, L, edges = Z
    output = dict(
        basis=vect(E),
        labels=[S.label() for S in P],
        blocks=ix,
        edges=edges,
        s=P[0].s,
        G=[serial(S.g) for S in P],
        B=[serial(S.b) for S in P],
        arrows={},
    )
    if adj:
        output["smith"] = smith(P[0].s, Z)
    if len(P) == 5:
        a = yon(Z)
        assert len(a["projection"]) == 1 and len(set(a["projection"][0])) == 1
        output["top_bottom_obstruction"] = a
    ext = {}
    arrows = {}
    dims = []
    for i, S in enumerate(P):
        row = []
        for k, T in enumerate(P):
            connected = (
                (i, k) == (0, 1) if len(P) == 2 else (i < k and (i in (0, 4)) != (k in (0, 4)))
            )
            A = subblock(B, ix[i], ix[k]) if connected else None
            if A is not None:
                assert any(A.values())
                output["arrows"][i, k] = serial(A)
            if all_pairs or connected:
                X, reps = extpair(S, T, A)
                ext[i, k] = X
                row.append(X["Ext"])
                if reps:
                    arrows[i, k] = reps[0][1][0]
            else:
                row.append(None)
        dims.append(row)
    if adj and len(P) == 5 and P[0].s == 1:
        output["Yoneda"] = pathproof(Z, arrows)
    output.update(ext=ext, matrix=dims)
    return output


def main():
    assert __debug__
    models = {}
    hom_data = []
    for n, lam in [(2, (1,)), (3, (1,)), (3, (1, 1)), (3, (2, 1))]:
        for s in addable(n, lam):
            a = modelrun(vector_case(n, lam, s))
            models[n, lam, s] = a
            print(n, lam, s, a["matrix"], file=sys.stderr, flush=True)
    for s in [1, -1, 3, -3]:
        # The negative spectra are common spectral translates with reversed
        # labeling. Recompute every pair and every actual nonsplit arrow in that basis.
        a = modelrun(adj_case(s), True, True)
        models["W", s] = a
        print("W", s, a["matrix"], file=sys.stderr, flush=True)
    for n, lam, mu in [
        (3, (1, 1), (2,)),
        (4, (1, 1), (2,)),
        (3, (2, 1), (1, 1)),
        (3, (2, 1), (2,)),
        (3, (2, 1), (2, 1)),
    ]:
        hom_data.append(hom(n, lam, mu))
    print(
        json.dumps(
            canon(
                dict(
                    models=models,
                    all_parameter_Hom=hom_data,
                    lattice_tests=[counterexample(n) for n in (2, 3)],
                )
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
