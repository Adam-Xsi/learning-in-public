"""Linear algebra from scratch for week 1.

Every routine here is written with explicit loops or element-wise NumPy
operations. NumPy is used only as an array container; its linear algebra
routines (matmul, solve, eig, svd, lstsq) are not called. The tests compare
each result with those NumPy routines.
"""

import math

import numpy as np


def _vec(x):
    v = np.asarray(x, dtype=float)
    if v.ndim != 1:
        raise ValueError("expected a 1-D vector")
    return v


def _mat(a):
    m = np.asarray(a, dtype=float)
    if m.ndim != 2:
        raise ValueError("expected a 2-D matrix")
    return m


def dot(a, b):
    """Dot product of two vectors."""
    a, b = _vec(a), _vec(b)
    if a.size != b.size:
        raise ValueError("vectors must have the same length")
    total = 0.0
    for i in range(a.size):
        total += a[i] * b[i]
    return float(total)


def norm(a):
    """Euclidean (L2) norm of a vector."""
    return math.sqrt(dot(a, a))


def transpose(a):
    """Transpose of a matrix."""
    a = _mat(a)
    rows, cols = a.shape
    out = np.empty((cols, rows))
    for i in range(rows):
        for j in range(cols):
            out[j, i] = a[i, j]
    return out


def matmul(a, b):
    """Matrix product A B, computed as dot products of rows and columns."""
    a, b = _mat(a), _mat(b)
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"shapes {a.shape} and {b.shape} cannot be multiplied")
    out = np.zeros((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            s = 0.0
            for k in range(a.shape[1]):
                s += a[i, k] * b[k, j]
            out[i, j] = s
    return out


def matvec(a, x):
    """Matrix-vector product A x."""
    return matmul(a, _vec(x).reshape(-1, 1))[:, 0]


def solve(a, b):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    a = _mat(a).copy()
    b = _vec(b).copy()
    n = a.shape[0]
    if a.shape[0] != a.shape[1]:
        raise ValueError("matrix must be square")
    if b.size != n:
        raise ValueError("right-hand side has the wrong length")
    scale = max(1.0, float(np.max(np.abs(a))))
    for k in range(n):
        pivot = k + int(np.argmax(np.abs(a[k:, k])))
        if abs(a[pivot, k]) < 1e-14 * scale:
            raise np.linalg.LinAlgError("matrix is singular")
        if pivot != k:
            a[[k, pivot]] = a[[pivot, k]]
            b[[k, pivot]] = b[[pivot, k]]
        for i in range(k + 1, n):
            factor = a[i, k] / a[k, k]
            for j in range(k, n):
                a[i, j] -= factor * a[k, j]
            b[i] -= factor * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, n):
            s -= a[i, j] * x[j]
        x[i] = s / a[i, i]
    return x


def least_squares(x, y):
    """Least squares fit through the normal equations (X^T X) c = X^T y."""
    x = _mat(x)
    y = _vec(y)
    xt = transpose(x)
    return solve(matmul(xt, x), matvec(xt, y))


def design_matrix(t, degree=1):
    """Columns [1, t, t^2, ..., t^degree] for a polynomial fit."""
    t = _vec(t)
    return np.stack([t ** p for p in range(degree + 1)], axis=1)


def power_iteration(a, max_iter=1000, tol=1e-14, seed=0):
    """Dominant eigenpair of a matrix by power iteration.

    Returns (eigenvalue, unit eigenvector, iterations used). The sign of the
    eigenvector is fixed so that its largest-magnitude entry is positive.
    """
    a = _mat(a)
    n = a.shape[0]
    if a.shape[0] != a.shape[1]:
        raise ValueError("matrix must be square")
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n)
    v = v / norm(v)
    lam = dot(v, matvec(a, v))
    used = 0
    for used in range(1, max_iter + 1):
        w = matvec(a, v)
        nw = norm(w)
        if nw == 0.0:
            raise ValueError("iteration reached the zero vector")
        v = w / nw
        lam_new = dot(v, matvec(a, v))
        lam = lam_new
        # The eigenvalue converges faster than the vector, so stop on the
        # eigenpair residual instead of the change in the eigenvalue.
        if norm(matvec(a, v) - lam * v) <= tol * max(1.0, abs(lam)):
            break
    k = int(np.argmax(np.abs(v)))
    if v[k] < 0:
        v = -v
    return float(lam), v, used


def jacobi_eigen(a, tol=1e-15, max_sweeps=100):
    """Eigen-decomposition of a symmetric matrix by the cyclic Jacobi method.

    Returns (eigenvalues, eigenvectors) sorted by eigenvalue in descending
    order. Column j of the eigenvector matrix belongs to eigenvalue j, and its
    sign is fixed so that its largest-magnitude entry is positive.
    """
    a = _mat(a).copy()
    n = a.shape[0]
    if a.shape[0] != a.shape[1]:
        raise ValueError("matrix must be square")
    if not np.allclose(a, transpose(a)):
        raise ValueError("matrix must be symmetric")
    v = np.eye(n)
    for _ in range(max_sweeps):
        off = math.sqrt(sum(a[p, q] ** 2 for p in range(n) for q in range(n) if p != q))
        if off <= tol * max(1.0, norm(np.diag(a))):
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p, q]
                if apq == 0.0:
                    continue
                theta = (a[q, q] - a[p, p]) / (2.0 * apq)
                sign = 1.0 if theta >= 0 else -1.0
                t = sign / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                # Apply the rotation to rows and columns p and q.
                for k in range(n):
                    akp, akq = a[k, p], a[k, q]
                    a[k, p] = c * akp - s * akq
                    a[k, q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p, k], a[q, k]
                    a[p, k] = c * apk - s * aqk
                    a[q, k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k, p], v[k, q]
                    v[k, p] = c * vkp - s * vkq
                    v[k, q] = s * vkp + c * vkq
    values = np.array([a[i, i] for i in range(n)])
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = v[:, order]
    for j in range(n):
        k = int(np.argmax(np.abs(vectors[:, j])))
        if vectors[k, j] < 0:
            vectors[:, j] = -vectors[:, j]
    return values, vectors


def standardize(x):
    """Center each column and scale it to unit sample standard deviation."""
    x = _mat(x)
    n = x.shape[0]
    mean = np.array([sum(x[:, j]) / n for j in range(x.shape[1])])
    centered = x - mean
    std = np.array([
        math.sqrt(sum(centered[:, j] ** 2) / (n - 1)) for j in range(x.shape[1])
    ])
    if np.any(std == 0):
        raise ValueError("cannot standardize a constant column")
    return centered / std, mean, std


def pca(x, standardize_columns=True):
    """PCA through the eigen-decomposition of the covariance matrix.

    Returns a dict with eigenvalues, explained variance ratios, loadings
    (columns are principal axes) and scores (coordinates of each row).
    """
    x = _mat(x)
    if standardize_columns:
        z, _, _ = standardize(x)
    else:
        n = x.shape[0]
        mean = np.array([sum(x[:, j]) / n for j in range(x.shape[1])])
        z = x - mean
    n = z.shape[0]
    cov = matmul(transpose(z), z) / (n - 1)
    values, vectors = jacobi_eigen(cov)
    ratios = values / sum(values)
    scores = matmul(z, vectors)
    return {
        "eigenvalues": values,
        "explained_variance_ratio": ratios,
        "loadings": vectors,
        "scores": scores,
    }
