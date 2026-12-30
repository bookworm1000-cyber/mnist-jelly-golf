"""Train a binary Jelly readout on MNIST, from scratch. No test data used.
Z+Ɲ$9¡½... frontend and Bœs⁵ packing inspired by morshalevz/mnist-golf.
Requires NumPy + Numba, train IDX gzip files and a Jelly page.txt.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from pathlib import Path
import gzip, math, sys, time
import numpy as np
from numba import njit


def features(x, blur=9, nf=6, den=10):
    x = x.astype(float)
    for _ in range(blur):
        x = x.transpose(0, 2, 1)
        x = x[:, 1:] + x[:, :-1]
    x = np.sqrt(x)
    a = -np.diff(x, axis=1)
    b = np.diff(x, axis=2)
    z = np.zeros_like(x, dtype=complex)
    z[:, :-1, :] = a
    z[:, :, :-1] += 1j * b
    z[:, -1, :-1] = b[:, -1, :]

    def s(n):
        return np.sin(np.arange(1, nf + 1)[:, None] * np.arange(1, n + 1) / den)

    return (
        (s(z.shape[1]) @ (z * z) @ s(z.shape[2]).T)
        .copy()
        .view(float)
        .reshape(len(x), -1)
    )


def get_data(folder, opts):
    with gzip.open(folder / "train-images-idx3-ubyte.gz", "rb") as fh:
        X = np.frombuffer(fh.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(folder / "train-labels-idx1-ubyte.gz", "rb") as fh:
        y = np.frombuffer(fh.read(), np.uint8, offset=8)
    F = np.vstack([features(x, *opts) for x in np.array_split(X, 120)])
    return F, y


def encode(W):
    n = int("".join(map(str, W.astype(int).flatten())), 2)
    payload = []
    while n:
        n, c = divmod(n - 1, 250)
        payload.append(c)
    return bytes(payload[::-1])


def model(W, opts, page):
    b, f, d = opts
    den = "⁵" if d == 10 else str(d)
    pre = "Z+Ɲ$" + str(b) + "¡½µ_ƝæịI²µ⁹×þ" + str(f) + "÷" + den + "ÆSḋ€µ⁺Æiµ“"
    suf = "’Bœs⁵ḋFM’"
    return bytes(map(page.index, pre)) + encode(W) + bytes(map(page.index, suf))


@njit(cache=True, fastmath=True)
def steps(X, y, W, steps, t1, t2, seed):
    np.random.seed(seed)
    n = len(y)
    d = X.shape[0]
    E = np.exp(W @ X)
    A = np.exp(X)
    B = np.exp(-X)
    S = E.sum(axis=0)
    tn = t1 * n
    factor = (t2 / t1) ** (1 / steps)
    accepted = 0
    # Bounded softmax loss. Each step recomputes only the class that changed.
    # Include proposals involving two bits in one class for local escape.
    for u in range(steps):
        if u % 200 == 0:
            S = E.sum(axis=0)
        tn *= factor
        c = np.random.randint(10)
        f = np.random.randint(d)
        if c == 0 and f == 0:
            continue
        g = f
        if np.random.random() < 0.30:
            g = np.random.randint(d)
            if c == 0 and g == 0:
                continue
        wc = E[c]
        row = A[f] if W[c, f] == 0 else B[f]
        row2 = A[g] if W[c, g] == 0 else B[g]
        tot = 0.0
        if g == f:
            for i in range(n):
                a = row[i]
                p = E[y[i], i]
                Z = S[i] + wc[i] * (a - 1.0)
                r = p * a if y[i] == c else p
                tot += p / (S[i] + p) - r / (Z + r)
        else:
            for i in range(n):
                a = row[i] * row2[i]
                p = E[y[i], i]
                Z = S[i] + wc[i] * (a - 1.0)
                r = p * a if y[i] == c else p
                tot += p / (S[i] + p) - r / (Z + r)
        if tot < 0 or np.random.random() < math.exp(-tot / tn):
            accepted += 1
            W[c, f] = 1 - W[c, f]
            if g != f:
                W[c, g] = 1 - W[c, g]
            for i in range(n):
                p = wc[i]
                wc[i] *= row[i] if f == g else row[i] * row2[i]
                S[i] += wc[i] - p
    return accepted


def stats(X, y, W):
    L = X @ W.T
    return (L.argmax(1) == y).mean(), np.log(
        np.exp(L - L[np.arange(len(y)), y, None]).sum(1)
    ).mean()


def decode(code):
    v = 0
    for c in code.split(bytes([254]))[1].split(bytes([253]))[0]:
        v = v * 250 + c + 1
    return np.array(list(bin(v)[2:]), float).reshape(10, -1)


@njit(cache=True, fastmath=True)
def moves(A, B, X, fmin):
    d, n = X.shape
    ans = np.empty((d**3, 4))
    count = 0
    for i in range(fmin, d - 1):
        for j in range(i + 1, d - 1):
            M = X[i] * X[j]
            for k in range(j + 1, d):
                score = 0.0
                for h in range(n):
                    u = M[h] * X[k, h] - 1
                    score += B[h] * u / (1 + u * A[h])
                ans[count, 0] = score
                ans[count, 1] = i
                ans[count, 2] = j
                ans[count, 3] = k
                count += 1
    return ans[:count]


def polish(X, y, W, scale):
    X = X[:, : W.shape[1]]
    X = np.ascontiguousarray(X * (scale / np.linalg.norm(X, axis=1, keepdims=True)))
    U = X[:50000]
    Y = y[:50000]
    for c in range(10):
        E = np.exp(U @ W.T)
        true = E[np.arange(len(Y)), Y]
        norm = E.sum(1) + true
        P = true / norm
        A = E[:, c] * (1.0 + (Y == c)) / norm
        B = P * ((Y == c) - A)
        top = np.argpartition(-np.abs(B), 3000)[:3000]
        Z = np.exp(U * (1.0 - 2.0 * W[c])).T.copy()
        Z = np.vstack((Z, np.ones_like(Z[:2])))
        choices = moves(A[top], B[top], Z[:, top].copy(), int(c == 0))
        best = 0
        for idx in np.argsort(-choices[:, 0])[:35]:
            f = choices[idx, 1:].astype(int)
            M = Z[f[0]] * Z[f[1]] * Z[f[2]] - 1.0
            delta = (B * M / (1.0 + A * M)).sum()
            if delta > best:
                best = delta
                win = f[f < W.shape[1]]
        if best > 0:
            W[c, win] = 1 - W[c, win]
    return W


def train(folder, output):
    opts = (9, 6, 10)
    d, seed, scale = 38, 68, 9
    F, y = get_data(folder, opts)
    X = np.ascontiguousarray(
        F[:, :d] * (scale / np.linalg.norm(F[:, :d], axis=1, keepdims=True))
    )
    Y = y[:50000]
    R = np.random.default_rng(seed)
    page = Path(__file__).with_name("page.txt").read_text(encoding="utf8")
    W = R.integers(0, 2, size=(10, d)).astype(float)
    W[0, 0] = 1
    best = -1
    start = time.perf_counter()
    for h in range(27):
        strength = 0.00032 * 0.85**h
        if h == 0:
            subs = R.choice(50000, 5000, replace=False)
            strength = 0.0004
        else:
            subs = R.choice(
                50000,
                6000 if h < 12 else 10000 if h < 20 else 20000 if h < 24 else 50000,
                replace=False,
            )
        n = 14000 if h < 12 else 7000 if h < 20 else 4000
        a = steps(X[subs].T.copy(), Y[subs], W, n, strength, strength * 0.69, seed + h)
        tr, loss = stats(X[:50000], Y, W)
        va, vloss = stats(X[50000:], y[50000:], W)
        print(
            seed,
            h,
            a,
            round(tr, 5),
            round(loss, 5),
            round(va, 5),
            round(vloss, 5),
            round(time.perf_counter() - start, 1),
            flush=True,
        )
        merit = tr + 0.35 * va - 0.02 * loss
        if merit > best and 127 not in encode(W):
            best = merit
            pick = W.copy()
    W = pick
    best = -1
    for s in [9, 9, 12, 12, 16, 16, 21, 21, 27]:
        W = polish(F, y, W, s)
        X = F[:, : W.shape[1]]
        X = X * 9.0 / np.linalg.norm(X, axis=1, keepdims=True)
        tr, loss = stats(X[:50000], y[:50000], W)
        va, v = stats(X[50000:], y[50000:], W)
        print(s, tr, loss, va, v, flush=True)
        if tr + 0.5 * va - 0.02 * loss > best and 127 not in encode(W):
            best = tr + 0.5 * va - 0.02 * loss
            chosen = W.copy()

    code = model(chosen, opts, page)
    assert len(code) == 88 and np.array_equal(decode(code), chosen)
    print(
        "Train/validation accuracy:",
        stats(X[:50000], y[:50000], chosen)[0],
        stats(X[50000:], y[50000:], chosen)[0],
    )
    output.write_bytes(code)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("trained88.jelly")
    train(folder, output)
