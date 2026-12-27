"""Exact rational check of the algebra in the section on the symplectic family.
(a) T/2 - (k+2p+1)N + N(theta,e)^2/(4kp) = S as quadratic forms in theta=(alpha,beta,gamma,delta,eps);
(b) theta_* satisfies the co-closedness equation; (c) 2 S(theta_*)/N(theta_*) equals the stated value.
At the end (a)-(c) are proved again with k and p as symbols, together with S(theta_*, eta) = 0 for beta(eta) = 0."""
from fractions import Fraction as Fr


def pieces(k, p, th):
    a, b, g, d, y = th
    n, A, B, L = k + p, k * k - 1, 2 * p * p - p - 1, k + 4 * p + 1
    s, r, kap = a + y, g - y, d - y
    mu = -2 * a / k + 2 * g / p - 2 * (k + 1) * n * d / (k * p * L)
    T = 4 * k * (k + 2) * A * b * b
    T += 8 * p * (k + 2) * A * b * b + Fr(64 * p * n * n * (k + 1), L * L) * d * d
    T += 4 * p * (k + 2) * A * (s - 2 * b) ** 2 + 4 * p * k * A * s * s + 8 * k * (k + 1) * B * r * r + 8 * n * (k + 1) * kap * kap
    T += 2 * k * p * (4 * (2 * k * p - 1) * s * s + 4 * (4 * k * p + 2 * p - 2 * k - 3) * r * r + (2 * k * p - 1) * mu * mu
                      + 8 * (2 * k * p - k - 2) * s * r + 4 * (2 * p - k) * s * mu + 4 * (2 * p - 2 * k - 1) * r * mu)
    N = 4 * p * A * a * a + 2 * (k + 2) * A * b * b + 4 * k * B * g * g + Fr(4 * (k + 1) * n, L) * d * d + 4 * k * p * (k + 1) * y * y
    Ne = 4 * (p * A * a - k * B * g - Fr((k + 1) * n, L) * d - k * p * (k + 1) * y)
    S1 = 4 * p * ((k + 1) * ((b - a) ** 2 + (b - y) ** 2) + 2 * (b - a) * (b - y)) - 4 * p * a * a - 2 * (k + 2) * b * b
    S2 = 4 * k * ((k + 1) * (g - y) ** 2 + (k - 1) * g * g)
    S3 = 4 * (k + 1) * n * ((d - y) ** 2 + Fr(k - 1, L) * d * d)
    return T, N, Ne, A * S1 + B * S2 + S3


def E(i, j=None):
    v = [Fr(0)] * 5
    v[i] += 1
    if j is not None:
        v[j] += 1
    return v


def defect(k, p, th):
    T, N, Ne, S = pieces(k, p, th)
    return T / 2 - (k + 2 * p + 1) * N + Ne * Ne / (4 * k * p) - S


bad_form = bad_co = bad_val = cases = 0
for k in range(2, 31):
    for p in range(1, 31):
        cases += 1
        vecs = [E(i) for i in range(5)] + [E(i, j) for i in range(5) for j in range(i + 1, 5)]
        bad_form += any(defect(k, p, v) != 0 for v in vecs)        # 15 evaluations fix a quadratic form
        n, A, B, L = k + p, k * k - 1, 2 * p * p - p - 1, k + 4 * p + 1
        nu = 2 * k * k + (6 * p - 1) * k + 4 * p * p - 2 * p - 1
        a = Fr((k + 2) * nu)
        b = Fr(k * nu + 2 * (k - 1) * (k + 2 * p))
        y = Fr(2 * (k - 1) * (k + 2) * (k + 2 * p))
        g = (k + 1) * y / (2 * k)
        d = Fr((k - 1) * (k + 2) * L)
        T, N, Ne, S = pieces(k, p, [a, b, g, d, y])
        bad_co += p * (k - 1) * a != Fr(k * B, k + 1) * g + Fr(n, L) * d + k * p * y or Ne != 0
        F = (k + 2 * p) * (-2 * k * k + (4 * p * p - 8 * p - 1) * k - 8 * p * p + 2 * p + 3) + 2 * p * (2 * p + 1)
        bad_val += (T - 2 * (k + 2 * p + 1) * N) / N != Fr(4 * (k + 2) * A) * b * F / N or b <= 0 or N <= 0
print('cases', cases, 'form mismatches', bad_form, 'co-closed failures', bad_co, 'value failures', bad_val)

# The same identities with k and p as symbols, and S(theta_*, eta) = 0 whenever eta has beta = 0.
import sympy as sp


def Fr(a, b=1):  # pieces() and E() now work with symbols
    return sp.sympify(a) / b


def zero(x):
    return sp.expand(sp.fraction(sp.together(x))[0]) == 0


k, p = sp.symbols('k p')
th = sp.symbols('a b g d y')
n, A, B, L = k + p, k * k - 1, 2 * p * p - p - 1, k + 4 * p + 1
nu = 2 * k * k + (6 * p - 1) * k + 4 * p * p - 2 * p - 1
a = (k + 2) * nu
b = k * nu + 2 * (k - 1) * (k + 2 * p)
y = 2 * (k - 1) * (k + 2) * (k + 2 * p)
star = [a, b, (k + 1) * y / (2 * k), (k - 1) * (k + 2) * L, y]
F = (k + 2 * p) * (-2 * k * k + (4 * p * p - 8 * p - 1) * k - 8 * p * p + 2 * p + 3) + 2 * p * (2 * p + 1)
T, N, Ne, S = pieces(k, p, star)
print('symbolic: identity', zero(defect(k, p, th)), '| co-closed', zero(Ne),
      '| value', zero(T - 2 * (k + 2 * p + 1) * N - 4 * (k + 2) * A * b * F),
      '| S(theta_*) = 2(k+2)(k^2-1) beta F', zero(S - 2 * (k + 2) * A * b * F),
      '| S(theta_*, eta) = 0 for beta = 0',
      all(zero(pieces(k, p, [star[j] + E(i)[j] for j in range(5)])[3] - S - pieces(k, p, E(i))[3]) for i in (0, 2, 3, 4)))
