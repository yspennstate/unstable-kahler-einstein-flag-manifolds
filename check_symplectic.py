"""Direct check of the test tensor on Sp(k+p)/(U(k) x Sp(p)) from matrices.

For each (k,p): build the invariant metric g1, its Levi-Civita connection and curvature, and the tensors h_v
for v in an orthonormal basis of V. Print the Ricci constant, the largest trace and divergence, and
(Delta_E h, h)/|h|^2 for the metric g = g1/2 next to the closed formula.
With any command line argument the coefficients are random instead (first six pairs)."""
import numpy as np

# quaternion units as real 4x4 matrices of left multiplication
I4 = np.eye(4)
qi = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], float)
qj = np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], float)
qk = qi @ qj
UNITS = [I4, qi, qj, qk]


def check(k, p, rand=None):
    """rand=None: the test tensor. Otherwise random theta, to test the quadratic form and the divergence criterion."""
    n = k + p

    def E(a, b, q):
        M = np.zeros((4 * n, 4 * n))
        M[4 * a:4 * a + 4, 4 * b:4 * b + 4] = q
        return M

    ip = lambda X, Y: float(np.sum(X * Y)) / 4          # Re tr(X Y*)
    iI = np.kron(np.diag([1.0] * k + [0.0] * p), qi)    # i on the first k coordinates

    def orthonormal(mats):
        out = []
        for M in mats:
            for B in out:
                M = M - ip(M, B) * B
            r = ip(M, M)
            if r > 1e-9:
                out.append(M / np.sqrt(r))
        return out

    P = orthonormal([E(m, k + l, q) - E(k + l, m, q.T) for m in range(k) for l in range(p) for q in UNITS])
    W = orthonormal([E(a, b, q) + E(b, a, q) for a in range(k) for b in range(a, k) for q in (qj, qk)])
    P = [np.sqrt(2) * f for f in P]                       # unit in the block x, so <f,f> = 2
    frame = P + W
    m = len(frame)
    npd = len(P)
    assert npd == 4 * k * p and len(W) == k * (k + 1)

    # the frame is orthonormal in the coordinates x and w, and g1 = 4<,> in those coordinates
    e = [f / 2 for f in frame]
    dual = [f / ip(f, f) for f in frame]
    D = np.array([d.ravel() for d in dual]) / 4             # coef(Z) = coordinates of Z on the frame
    coef = lambda Z: D @ Z.ravel()
    Fr = np.array(frame)
    g1m = lambda Z: 2 * coef(Z)                             # g1(Z, e_z) for all z, since e_z = f_z/2
    br = lambda X, Y: X @ Y - Y @ X

    def mpart(Z):
        return np.tensordot(coef(Z), Fr, 1)

    c = np.array([[g1m(br(x, y)) for y in e] for x in e])   # c[x,y,z]
    # Lam[x][z,y] = g(nabla_x y, z)
    Lam = [np.array([[0.5 * (c[x, y, z] - c[y, z, x] + c[z, x, y]) for y in range(m)] for z in range(m)])
           for x in range(m)]
    Riem = np.zeros((m, m, m, m))        # Riem[x,y] = matrix of R(e_x, e_y)
    for x in range(m):
        for y in range(m):
            Z = br(e[x], e[y])
            h = Z - mpart(Z)
            adh = np.array([g1m(br(h, ey)) for ey in e]).T
            Riem[x, y] = Lam[x] @ Lam[y] - Lam[y] @ Lam[x] - sum(c[x, y, z] * Lam[z] for z in range(m)) - adh
    ric = np.einsum('axya->xy', Riem.transpose(0, 1, 3, 2))   # Ric(x,y) = sum_a g(R(a,x)y, a)
    Ec = np.trace(ric) / m
    einstein_defect = np.abs(ric - Ec * np.eye(m)).max()

    # V: quaternionic Hermitian with real trace zero
    V = [E(a, b, q) + E(b, a, q.T) for a in range(n) for b in range(a + 1, n) for q in UNITS]
    V += [sum(E(a, a, I4) for a in range(r)) - r * E(r, r, I4) for r in range(1, n)]
    V = orthonormal(V)
    assert len(V) == (n - 1) * (2 * n + 1)

    nu = 2 * k * k + (6 * p - 1) * k + 4 * p * p - 2 * p - 1
    L = k + 4 * p + 1
    al = (k + 2) * nu
    be = k * nu + 2 * (k - 1) * (k + 2 * p)
    ep = 2 * (k - 1) * (k + 2) * (k + 2 * p)
    ga = (k + 1) * ep / (2 * k)
    de = (k - 1) * (k + 2) * L

    if rand is not None:
        al, be, ga, de, ep = np.random.default_rng(rand).uniform(-3, 3, 5)
    Ik = np.kron(np.diag([1.0] * k + [0.0] * p), I4)
    Ip = np.eye(4 * n) - Ik

    def A(v):
        PP, S, R = Ik @ v @ Ik, Ip @ v @ Ip, Ik @ v @ Ip
        s, t = np.trace(PP) / (4 * k), np.trace(S) / (4 * p)
        P0 = 0.5 * (PP - iI @ PP @ iI) - s * Ik
        S0 = S - t * Ip
        u, u2 = -(k + 1) * de / L * (s - t), 4 * p * de / L * (s - t)
        M = np.zeros((m, m))
        for a in range(npd):
            x = frame[a]                                 # block form of x: [[0,x],[-x*,0]]
            xb = Ik @ x @ Ip
            y = al * P0 @ xb + ga * xb @ S0 + u * xb
            y = y - y.T
            M[:npd, a] = [ip(y, f) / 2 for f in P]
        for a in range(npd, m):
            w = frame[a]
            z = be * (P0 @ w + w @ P0) + u2 * w
            M[npd:, a] = [ip(z, f) for f in W]
            y = ep * w @ R
            y = y - y.T
            M[:npd, a] = [ip(y, f) / 2 for f in P]
            M[a, :npd] = M[:npd, a]
        return M

    H = [A(v) for v in V]
    Vmat = np.array([v.ravel() / 4 for v in V])
    num = den = tr = div = dsq = 0.0
    for lam, v in enumerate(V):
        h = H[lam]
        assert np.abs(h - h.T).max() < 1e-6
        nab = []
        for x in range(m):
            coef = Vmat @ (-br(e[x], v)).ravel()         # -[X,v] in the basis of V
            nab.append(sum(cf * H[mu] for mu, cf in enumerate(coef) if abs(cf) > 1e-12)
                       + Lam[x] @ h - h @ Lam[x])
        # (R h)_{xy} = sum_a h(R(e_a,e_x)e_y, e_a)
        Rh = np.einsum('axby,ba->xy', Riem, h)
        num += sum(np.sum(t * t) for t in nab) - 2 * np.sum(h * Rh)
        den += np.sum(h * h)
        tr = max(tr, abs(np.trace(h)))
        dv = sum(nab[a][a, :] for a in range(m))
        div = max(div, np.abs(dv).max())
        dsq += np.sum(dv * dv)
    scale = np.sqrt(den / len(V))
    F = (k + 2 * p) * (-2 * k * k + (4 * p * p - 8 * p - 1) * k - 8 * p * p + 2 * p + 3) + 2 * p * (2 * p + 1)
    Ns = (4 * p * (k * k - 1) * al ** 2 + 2 * (k + 2) * (k * k - 1) * be ** 2 + 4 * k * (2 * p * p - p - 1) * ga ** 2
          + 4 * (k + 1) * n * de ** 2 / L + 4 * k * p * (k + 1) * ep ** 2)
    if rand is not None:
        # g1 values:  (Delta_E h,h)/|h|^2 = (S - N(theta,e)^2/(4kp))/N + 2|div h|^2/|h|^2
        A_, B_, y = k * k - 1, 2 * p * p - p - 1, ep
        S1 = 4 * p * ((k + 1) * ((be - al) ** 2 + (be - y) ** 2) + 2 * (be - al) * (be - y)) - 4 * p * al ** 2 - 2 * (k + 2) * be ** 2
        S2 = 4 * k * ((k + 1) * (ga - y) ** 2 + (k - 1) * ga ** 2)
        S3 = 4 * (k + 1) * n * ((de - y) ** 2 + (k - 1) * de ** 2 / L)
        Ne = 4 * (p * A_ * al - k * B_ * ga - (k + 1) * n / L * de - k * p * (k + 1) * y)
        rhs = (A_ * S1 + B_ * S2 + S3 - Ne ** 2 / (4 * k * p)) / Ns + 2 * dsq / den
        print('random theta: k=%d p=%d  from matrices %.8f  formula %.8f  |div|^2 part %.4f  N(theta,e) %.2f'
              % (k, p, num / den, rhs, 2 * dsq / den, Ne), flush=True)
        return
    value = 2 * num / den
    formula = 4 * (k + 2) * (k * k - 1) * be * F / Ns
    print('k=%d p=%d dim=%d space=%d  Ric(g)/g=%.6f (k+2p+1=%d, defect %.1e)  trace %.1e  div %.1e  '
          'quotient %.6f  formula %.6f' % (k, p, m, len(V), 2 * Ec, k + 2 * p + 1, einstein_defect,
                                           tr / scale, div / scale, value, formula), flush=True)


import sys

CASES = [(2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (2, 3), (3, 3)]
if len(sys.argv) > 1:
    for case in CASES[:6]:
        check(*case, rand=sum(case) * 7 + case[0])
else:
    for case in CASES:
        check(*case)
