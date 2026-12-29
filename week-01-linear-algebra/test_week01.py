"""Tests for the week 1 linear algebra routines, checked against NumPy."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import week01  # noqa: E402
from linalg import (  # noqa: E402
    design_matrix,
    dot,
    jacobi_eigen,
    least_squares,
    matmul,
    matvec,
    norm,
    pca,
    power_iteration,
    solve,
    standardize,
    transpose,
)

RNG = np.random.default_rng(7)


def test_dot_and_norm():
    a = RNG.normal(size=6)
    b = RNG.normal(size=6)
    assert dot(a, b) == pytest.approx(float(a @ b))
    assert norm(a) == pytest.approx(float(np.linalg.norm(a)))


def test_transpose():
    a = RNG.normal(size=(3, 5))
    assert np.array_equal(transpose(a), a.T)


def test_matmul_matches_numpy():
    a = RNG.normal(size=(5, 4))
    b = RNG.normal(size=(4, 3))
    assert np.allclose(matmul(a, b), a @ b)


def test_matmul_rejects_bad_shapes():
    with pytest.raises(ValueError):
        matmul(np.ones((2, 3)), np.ones((2, 3)))


def test_solve_matches_numpy():
    a = RNG.normal(size=(6, 6))
    b = RNG.normal(size=6)
    x = solve(a, b)
    assert np.allclose(x, np.linalg.solve(a, b))
    assert norm(matvec(a, x) - b) < 1e-12


def test_solve_uses_pivoting():
    # The first pivot is zero, so the solver must swap rows.
    a = [[0.0, 2.0], [1.0, 1.0]]
    b = [4.0, 3.0]
    assert np.allclose(solve(a, b), [1.0, 2.0])


def test_solve_detects_singular_matrix():
    with pytest.raises(np.linalg.LinAlgError):
        solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


def test_least_squares_matches_numpy():
    t = np.linspace(-2, 2, 25)
    y = 1.5 - 0.7 * t + 0.3 * t ** 2 + RNG.normal(scale=0.1, size=t.size)
    x = design_matrix(t, degree=2)
    coef = least_squares(x, y)
    ref = np.linalg.lstsq(x, y, rcond=None)[0]
    assert np.allclose(coef, ref)


def test_power_iteration_finds_dominant_eigenpair():
    q, _ = np.linalg.qr(RNG.normal(size=(5, 5)))
    a = q @ np.diag([6.0, -2.0, 1.0, 0.5, 0.1]) @ q.T
    lam, v, used = power_iteration(a)
    values, vectors = np.linalg.eigh(a)
    top = int(np.argmax(np.abs(values)))
    assert lam == pytest.approx(values[top], rel=1e-9)
    assert abs(float(v @ vectors[:, top])) == pytest.approx(1.0, abs=1e-9)
    assert norm(matvec(a, v) - lam * v) < 1e-8
    assert used < 1000


def test_jacobi_eigen_matches_numpy():
    m = RNG.normal(size=(6, 6))
    a = m + m.T
    values, vectors = jacobi_eigen(a)
    ref_values, ref_vectors = np.linalg.eigh(a)
    order = np.argsort(ref_values)[::-1]
    assert np.allclose(values, ref_values[order])
    for j in range(a.shape[0]):
        assert abs(float(vectors[:, j] @ ref_vectors[:, order[j]])) == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(matmul(transpose(vectors), vectors), np.eye(6), atol=1e-12)


def test_jacobi_rejects_nonsymmetric_matrix():
    with pytest.raises(ValueError):
        jacobi_eigen([[1.0, 2.0], [0.0, 1.0]])


def test_standardize_columns():
    x = RNG.normal(loc=3.0, scale=2.0, size=(50, 3))
    z, mean, std = standardize(x)
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(z.std(axis=0, ddof=1), 1.0)
    assert np.allclose(mean, x.mean(axis=0))


def test_pca_matches_numpy_svd():
    x = RNG.normal(size=(80, 4)) @ RNG.normal(size=(4, 4))
    result = pca(x)
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    ref = s ** 2 / np.sum(s ** 2)
    assert np.allclose(result["explained_variance_ratio"], ref)
    assert result["explained_variance_ratio"].sum() == pytest.approx(1.0)
    for j in range(4):
        assert abs(float(result["loadings"][:, j] @ vt[j])) == pytest.approx(1.0, abs=1e-10)


def test_etch_rate_matches_process_simulator_example():
    # process-simulator README: default inputs give an etch rate of 0.0003 nm/s.
    rate = week01.etch_rate(673, 50, 100)
    assert round(rate, 4) == 0.0003


def test_arrhenius_fit_recovers_activation_energy():
    arr = week01.experiment_arrhenius()
    assert arr["ea_fit"] == pytest.approx(week01.ACTIVATION_ENERGY_EV, rel=1e-9)
    assert arr["r2"] == pytest.approx(1.0, abs=1e-12)


def test_process_table_time_is_uncorrelated_with_etch_rate():
    pc = week01.experiment_pca(np.random.default_rng(week01.SEED))
    time_col = pc["table"][:, 2]
    rate_col = pc["table"][:, 4]
    assert abs(float(np.corrcoef(time_col, rate_col)[0, 1])) < 0.2
