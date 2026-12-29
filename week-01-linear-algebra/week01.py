"""Week 1 practice: linear algebra for machine learning.

Runs four experiments and prints every number quoted in README.md:

1. Matrix multiplication and a linear system, from scratch vs NumPy.
2. Dominant eigenpair by power iteration vs NumPy.
3. Least squares fit of the Arrhenius form of the process-simulator etch rate.
4. PCA of a process-simulator table, from scratch vs NumPy SVD.

Also saves week01_figure.png next to this file.

Usage (from the repository root):
    python week-01-linear-algebra/week01.py
"""

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from linalg import (  # noqa: E402
    design_matrix,
    jacobi_eigen,
    least_squares,
    matmul,
    matvec,
    norm,
    pca,
    power_iteration,
    solve,
    standardize,
)

FIGURE = HERE / "week01_figure.png"
SEED = 2027

# Constants of the etch-rate model in Adam-Xsi/process-simulator (simulation.py).
RATE_CONSTANT = 0.02  # 1/sccm, times nm/s
ACTIVATION_ENERGY_EV = 0.5
BOLTZMANN_EV_PER_K = 8.617e-5


def etch_rate(temperature, pressure, gas_flow):
    """Etch rate in nm/s, same formula as process-simulator/simulation.py.

    The original function also takes process time, which does not enter the
    formula, so it is omitted here.
    """
    rate = RATE_CONSTANT * gas_flow * math.exp(
        -ACTIVATION_ENERGY_EV / (BOLTZMANN_EV_PER_K * temperature)
    )
    return rate * math.sqrt(pressure / 100)


def experiment_products_and_systems(rng):
    a = rng.normal(size=(4, 3)).round(3)
    b = rng.normal(size=(3, 2)).round(3)
    product = matmul(a, b)
    product_err = float(np.max(np.abs(product - a @ b)))

    m = rng.normal(size=(4, 4)).round(3)
    rhs = rng.normal(size=4).round(3)
    x = solve(m, rhs)
    x_ref = np.linalg.solve(m, rhs)
    residual = norm(matvec(m, x) - rhs)
    return {
        "product": product,
        "product_err": product_err,
        "x": x,
        "x_err": float(np.max(np.abs(x - x_ref))),
        "residual": residual,
    }


def experiment_power_iteration(rng):
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    spectrum = np.array([5.0, 3.0, -2.0, 1.0])
    a = q @ np.diag(spectrum) @ q.T
    a = (a + a.T) / 2
    lam, v, used = power_iteration(a)
    values, vectors = np.linalg.eigh(a)
    top = int(np.argmax(np.abs(values)))
    ref_vec = vectors[:, top]
    alignment = abs(float(v @ ref_vec))
    residual = norm(matvec(a, v) - lam * v)
    return {
        "matrix": a,
        "eigenvalue": lam,
        "numpy_eigenvalue": float(values[top]),
        "iterations": used,
        "alignment": alignment,
        "residual": residual,
    }


def experiment_arrhenius():
    temperature = np.linspace(573.15, 873.15, 13)  # 300 C to 600 C
    pressure, gas_flow = 50.0, 100.0
    rate = np.array([etch_rate(t, pressure, gas_flow) for t in temperature])
    inv_t = 1.0 / temperature
    log_rate = np.log(rate)
    x = design_matrix(inv_t, degree=1)
    coef = least_squares(x, log_rate)
    coef_ref = np.linalg.lstsq(x, log_rate, rcond=None)[0]
    fitted = matvec(x, coef)
    ss_res = float(np.sum((log_rate - fitted) ** 2))
    ss_tot = float(np.sum((log_rate - log_rate.mean()) ** 2))
    slope = float(coef[1])
    return {
        "temperature": temperature,
        "inv_t": inv_t,
        "log_rate": log_rate,
        "fitted": fitted,
        "intercept": float(coef[0]),
        "slope": slope,
        "coef_err": float(np.max(np.abs(coef - coef_ref))),
        "r2": 1.0 - ss_res / ss_tot,
        "ea_fit": -slope * BOLTZMANN_EV_PER_K,
        "ea_model": ACTIVATION_ENERGY_EV,
        "pressure": pressure,
        "gas_flow": gas_flow,
    }


def experiment_pca(rng, n_samples=200):
    temperature = rng.uniform(573.15, 873.15, n_samples)
    pressure = rng.uniform(10.0, 100.0, n_samples)
    time = rng.uniform(10.0, 120.0, n_samples)
    gas_flow = rng.uniform(20.0, 200.0, n_samples)
    rate = np.array([
        etch_rate(t, p, g) for t, p, g in zip(temperature, pressure, gas_flow)
    ])
    names = ["temperature", "pressure", "time", "gas flow", "etch rate"]
    table = np.column_stack([temperature, pressure, time, gas_flow, rate])

    result = pca(table, standardize_columns=True)
    z, _, _ = standardize(table)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    ref_ratios = s ** 2 / np.sum(s ** 2)
    loadings = result["loadings"]
    align = [abs(float(loadings[:, j] @ vt[j])) for j in range(len(names))]
    values_check, _ = jacobi_eigen(matmul(z.T, z) / (n_samples - 1))
    return {
        "names": names,
        "n_samples": n_samples,
        "table": table,
        "eigenvalues": result["eigenvalues"],
        "ratios": result["explained_variance_ratio"],
        "loadings": loadings,
        "scores": result["scores"],
        "ref_ratios": ref_ratios,
        "ratio_err": float(np.max(np.abs(result["explained_variance_ratio"] - ref_ratios))),
        "align": align,
        "jacobi_values": values_check,
    }


def make_figure(arr, pc):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.scatter(arr["inv_t"] * 1e3, arr["log_rate"], s=28, color="#1f4e79",
                label="process-simulator etch rate", zorder=3)
    ax1.plot(arr["inv_t"] * 1e3, arr["fitted"], color="#c0504d",
             label=f"least squares fit, slope {arr['slope']:.1f} K")
    ax1.set_xlabel("1000 / T  (1/K)")
    ax1.set_ylabel("ln(etch rate / (nm/s))")
    ax1.set_title("Arrhenius plot with a least squares line")
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.25)

    names = pc["names"]
    ratios = pc["ratios"] * 100
    idx = np.arange(len(names))
    ax2.bar(idx, ratios, color="#1f4e79", width=0.62)
    for i, r in enumerate(ratios):
        ax2.text(i, r + 1.2, f"{r:.1f}%", ha="center", fontsize=9)
    ax2.set_xticks(idx)
    ax2.set_xticklabels([f"PC{i + 1}" for i in idx])
    ax2.set_ylim(0, max(ratios) * 1.2)
    ax2.set_ylabel("explained variance (%)")
    ax2.set_title(f"PCA of {pc['n_samples']} simulated process runs")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    prod = experiment_products_and_systems(rng)
    eig = experiment_power_iteration(rng)
    arr = experiment_arrhenius()
    pc = experiment_pca(rng)

    np.set_printoptions(precision=6, suppress=True)
    print("1. Matrix multiplication and linear systems")
    print("   A B =\n", prod["product"])
    print(f"   max |A B - numpy| = {prod['product_err']:.3e}")
    print(f"   solution x = {prod['x']}")
    print(f"   max |x - numpy.linalg.solve| = {prod['x_err']:.3e}")
    print(f"   residual ||A x - b|| = {prod['residual']:.3e}")

    print("2. Power iteration")
    print(f"   dominant eigenvalue = {eig['eigenvalue']:.10f}")
    print(f"   numpy dominant eigenvalue = {eig['numpy_eigenvalue']:.10f}")
    print(f"   iterations = {eig['iterations']}")
    print(f"   |v . v_numpy| = {eig['alignment']:.12f}")
    print(f"   residual ||A v - lambda v|| = {eig['residual']:.3e}")

    print("3. Least squares on the Arrhenius plot")
    print(f"   points = {arr['temperature'].size}, T from {arr['temperature'][0]:.2f} K"
          f" to {arr['temperature'][-1]:.2f} K, pressure {arr['pressure']} Pa,"
          f" gas flow {arr['gas_flow']} sccm")
    print(f"   intercept = {arr['intercept']:.6f}")
    print(f"   slope = {arr['slope']:.4f} K")
    print(f"   max |coef - numpy.linalg.lstsq| = {arr['coef_err']:.3e}")
    print(f"   R^2 = {arr['r2']:.6f}")
    print(f"   activation energy from slope = {arr['ea_fit']:.6f} eV"
          f" (model value {arr['ea_model']} eV)")

    print("4. PCA of the process-simulator table")
    print(f"   samples = {pc['n_samples']}, columns = {', '.join(pc['names'])}")
    print(f"   eigenvalues = {pc['eigenvalues']}")
    print("   explained variance ratio = "
          + ", ".join(f"{r:.4f}" for r in pc["ratios"]))
    print(f"   max |ratio - numpy SVD| = {pc['ratio_err']:.3e}")
    print("   loadings (rows = variables, columns = PC1..PC5):")
    for name, row in zip(pc["names"], pc["loadings"]):
        print(f"     {name:>12}: " + "  ".join(f"{v: .4f}" for v in row))

    make_figure(arr, pc)
    print(f"figure saved: {FIGURE.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
