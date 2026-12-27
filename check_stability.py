"""Einstein operator nabla*nabla - 2R on flag manifolds G/H, on the V-isotypic tensors.

G/H has tangent m = m1 + m2 (the +-i and +-2i spaces of ad J) with the Kaehler-Einstein
metric -B on m1 and -2B on m2.  Sections of symmetric 2-tensors of type V are H-maps
A : V -> S^2 m, and nabla_X A = Lambda(X) A - A rho(X).  Nothing about pull-backs is used.
Printed: the TT eigenvalues on that component, rescaled to the stated Einstein constant.
"""
import itertools
import numpy as np


def null(a, tol=1e-8):
    u, s, vt = np.linalg.svd(a, full_matrices=a.shape[0] < a.shape[1])
    rank = int((s > tol * max(1.0, s[0] if s.size else 1.0)).sum())
    return vt[rank:].T


def run(name, gbasis, J, rho, einstein_target):
    flat = np.array([x.ravel() for x in gbasis]).T
    pinv = np.linalg.pinv(flat)
    coords = lambda x: pinv @ x.ravel()
    dg = len(gbasis)
    ad = [np.array([coords(x @ y - y @ x) for y in gbasis]).T for x in gbasis]
    B = np.array([[np.trace(ad[i] @ ad[j]) for j in range(dg)] for i in range(dg)])
    cj = coords(J)
    adJ = sum(cj[i] * ad[i] for i in range(dg))
    H = null(adJ)
    parts = []
    for weight, factor in ((1, 1.0), (4, 2.0)):
        V = null(adJ @ adJ + weight * np.eye(dg))
        if V.shape[1]:
            G = -factor * V.T @ B @ V
            w, q = np.linalg.eigh(G)
            parts.append(V @ q / np.sqrt(w))
    M = np.hstack(parts)
    n = M.shape[1]
    T = np.hstack([H, M])
    assert T.shape[0] == T.shape[1], "h + m does not fill g"
    Ti = np.linalg.inv(T)
    nh = H.shape[1]
    mat = lambda c: sum(c[i] * gbasis[i] for i in range(dg))
    E = [mat(M[:, a]) for a in range(n)]
    Hm = [mat(H[:, z]) for z in range(nh)]
    C = np.zeros((n, n, n))
    Ch = np.zeros((n, n, nh))
    for a in range(n):
        for b in range(n):
            c = Ti @ coords(E[a] @ E[b] - E[b] @ E[a])
            Ch[a, b], C[a, b] = c[:nh], c[nh:]
    adh = [np.array([(Ti @ coords(Z @ E[b] - E[b] @ Z))[nh:] for b in range(n)]).T for Z in Hm]
    Lam = [0.5 * (C[a].T + C[:, a, :] + C[:, :, a]) for a in range(n)]
    for L in Lam + adh:
        assert np.abs(L + L.T).max() < 1e-8, "operator not skew"

    def R(a, b):
        out = Lam[a] @ Lam[b] - Lam[b] @ Lam[a]
        out -= sum(C[a, b, c] * Lam[c] for c in range(n))
        out -= sum(Ch[a, b, z] * adh[z] for z in range(nh))
        return out

    Rm = np.array([[R(a, b) for b in range(n)] for a in range(n)])
    Ric = np.einsum("ayaz->yz", Rm)
    einstein = np.trace(Ric) / n
    assert np.abs(Ric - einstein * np.eye(n)).max() < 1e-8, "metric not Einstein"

    pairs = list(itertools.combinations_with_replacement(range(n), 2))
    S = np.zeros((n * n, len(pairs)))
    for w, (i, j) in enumerate(pairs):
        S[i * n + j, w] += 1.0
        S[j * n + i, w] += 1.0
        S[:, w] /= np.linalg.norm(S[:, w])
    dw = len(pairs)
    I = np.eye(n)
    onW = lambda L: S.T @ (np.kron(L, I) + np.kron(I, L)) @ S
    LW = [onW(L) for L in Lam]
    HW = [onW(L) for L in adh]
    d = rho(E[0]).shape[0]
    gram = np.zeros((dw * d, dw * d))
    for z in range(nh):
        Z = np.kron(HW[z], np.eye(d)) - np.kron(np.eye(dw), rho(Hm[z]).T)
        gram += Z.T @ Z
    w, q = np.linalg.eigh(gram)
    inv = q[:, w < 1e-8]
    A = [inv[:, i].reshape(dw, d) for i in range(inv.shape[1])]
    re = [rho(E[a]) for a in range(n)]
    D = lambda a, X: LW[a] @ X - X @ re[a]
    # (R h)(X,Y) = sum_a h(R(e_a,X)Y, e_a)
    Rring = np.zeros((n * n, n * n))
    for x in range(n):
        for y in range(n):
            for a in range(n):
                Rring[x * n + y, :][:] += np.kron(Rm[a, x][:, y], np.eye(n)[a])
    RW = S.T @ Rring @ S
    op = np.zeros((len(A), len(A)))
    cons = []
    for i, X in enumerate(A):
        lap = -sum(D(a, D(a, X)) for a in range(n))
        Y = lap - 2 * RW @ X
        op[:, i] = inv.T @ Y.ravel()
        assert np.linalg.norm(inv @ op[:, i] - Y.ravel()) < 1e-6, "left the H-invariant space"
        tens = [(S @ D(a, X)).reshape(n, n, d) for a in range(n)]
        div = sum(tens[a][a] for a in range(n))
        tr = np.einsum("iiv->v", (S @ X).reshape(n, n, d))
        cons.append(np.concatenate([div.ravel(), tr]))
    tt = null(np.array(cons).T)
    op = 0.5 * (op + op.T)
    ev = np.linalg.eigvalsh(tt.T @ op @ tt) * (einstein_target / einstein)
    print(f"{name}: dim m = {n}, Einstein constant {einstein:.6f} -> {einstein_target}, "
          f"invariant maps {len(A)}, TT {tt.shape[1]}, TT eigenvalues {np.round(ev, 4).tolist()}", flush=True)


def skew(N, i, j):
    m = np.zeros((N, N))
    m[i, j], m[j, i] = 1.0, -1.0
    return m


def orthogonal(k, q, adjoint=False):
    N = 2 * k + q
    basis = [skew(N, i, j) for i in range(N) for j in range(i + 1, N)]
    J = sum(skew(N, 2 * r + 1, 2 * r) for r in range(k))
    if adjoint:
        flat = np.array([x.ravel() for x in basis]).T / np.sqrt(2)
        rho = lambda X: np.array([flat.T @ (X @ y - y @ X).ravel() for y in [b / np.sqrt(2) for b in basis]]).T
    else:
        rho = lambda X: X
    name = f"SO({N})/(U({k})xSO({q}))" + (" [V = adjoint]" if adjoint else f" [V = R^{N}]")
    run(name, basis, J, rho, k + q - 1)


def g2():
    lines = [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]
    phi = np.zeros((7, 7, 7))
    for a, b, c in lines:
        for p in itertools.permutations(range(3)):
            sign = round(np.linalg.det(np.eye(3)[list(p)]))
            t = (a - 1, b - 1, c - 1)
            phi[t[p[0]], t[p[1]], t[p[2]]] = sign
    so7 = [skew(7, i, j) for i in range(7) for j in range(i + 1, 7)]
    act = lambda X: (np.einsum("ai,ajk->ijk", X, phi) + np.einsum("aj,iak->ijk", X, phi)
                     + np.einsum("ak,ija->ijk", X, phi))
    coeff = null(np.array([act(x).ravel() for x in so7]).T)
    basis = [sum(c * x for c, x in zip(col, so7)) for col in coeff.T]
    assert len(basis) == 14
    fix = null(np.array([x[:, :3].ravel() for x in basis]).T)
    J = sum(c * x for c, x in zip(fix[:, 0], basis))
    J = J / np.sqrt(-np.trace(J @ J) / 4)
    assert np.allclose(J @ J, -np.diag([0, 0, 0, 1, 1, 1, 1])), "J is not a complex structure on the 4-space"
    run("G2/U(2) [V = R^7]", basis, J, lambda X: X, 3)


if __name__ == "__main__":
    g2()
    orthogonal(1, 3)
    orthogonal(2, 3)
    orthogonal(3, 3)
    orthogonal(1, 4, adjoint=True)
