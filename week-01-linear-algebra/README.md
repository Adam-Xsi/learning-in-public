# Week 1 - Linear algebra for ML

Dates: January 4 - 10, 2027
Status: next

## Goal

Work confidently with vectors, matrices and linear transformations, and understand why neural networks are mostly linear algebra plus a nonlinearity.

## Resources

- [Essence of linear algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) - 3Blue1Brown, video. Geometric intuition: vectors, matrices as transformations, eigenvectors.
- [Mathematics for Machine Learning](https://mml-book.github.io/) - book, free PDF. Chapters 2 - 4: linear algebra, analytic geometry, matrix decompositions.
- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) - MIT OpenCourseWare. Gilbert Strang's lectures, for more depth.

Practice from the study plan: implement matrix multiplication, solving A x = b, and PCA through SVD on NumPy without ready-made functions, then apply PCA to a table from process-simulator (temperature, pressure, time, gas flow, etch rate).

## Code

| File | Content |
| --- | --- |
| `linalg.py` | Dot product, matrix product, transpose, Gaussian elimination with partial pivoting, least squares through the normal equations, power iteration, symmetric eigen-decomposition by the Jacobi method, standardization and PCA. NumPy is used only as an array container. |
| `week01.py` | Runs the four experiments below, prints the results and saves `week01_figure.png`. |
| `test_week01.py` | 16 pytest tests that compare each routine with NumPy. |

```bash
python week-01-linear-algebra/week01.py
python -m pytest
```

All inputs are generated with a fixed seed (2027), so every run prints the same numbers.

### 1. Matrix multiplication and linear systems

A random 4 x 3 matrix times a 3 x 2 matrix, and a random 4 x 4 system A x = b.

- Largest difference between the from-scratch product and `numpy` matmul: 2.220e-16.
- Solution x = [5.371175, 0.034741, -8.732272, 7.005977].
- Largest difference from `numpy.linalg.solve`: 1.776e-15.
- Residual ||A x - b||: 2.581e-15.

### 2. Dominant eigenpair by power iteration

A symmetric 4 x 4 matrix built with the spectrum 5, 3, -2, 1.

- Dominant eigenvalue: 5.0000000000, the same as `numpy.linalg.eigh`.
- Iterations until the residual fell below the tolerance: 62.
- Alignment |v . v_numpy|: 1.000000000000.
- Residual ||A v - lambda v||: 4.272e-14.

### 3. Least squares on the Arrhenius plot

The etch rate in [process-simulator](https://github.com/Adam-Xsi/process-simulator) follows an Arrhenius-type law, so ln(rate) is linear in 1 / T. The script evaluates the model at 13 temperatures from 573.15 K to 873.15 K, with pressure 50.0 Pa and gas flow 100.0 sccm, and fits a straight line through the normal equations.

- Intercept: 0.346574.
- Slope: -5802.4835 K.
- Largest difference from `numpy.linalg.lstsq`: 1.801e-10.
- R^2: 1.000000.
- Activation energy recovered as -slope x k_B: 0.500000 eV, equal to the 0.5 eV used in the model.

### 4. PCA of a process-simulator table

200 process runs with inputs sampled uniformly: temperature 573.15 - 873.15 K, pressure 10 - 100 Pa, time 10 - 120 s, gas flow 20 - 200 sccm. The etch rate is computed with the process-simulator formula. Each column is standardized before PCA, because the columns have different units. The principal axes are the eigenvectors of the covariance matrix, found with the Jacobi method; they are the same directions that an SVD of the standardized table gives.

| Component | Eigenvalue | Explained variance |
| --- | --- | --- |
| PC1 | 1.875127 | 37.50% |
| PC2 | 1.197029 | 23.94% |
| PC3 | 0.968560 | 19.37% |
| PC4 | 0.847485 | 16.95% |
| PC5 | 0.111799 | 2.24% |

Largest difference between these ratios and those from `numpy.linalg.svd`: 4.441e-16.

Loadings (rows are variables, columns are components):

| Variable | PC1 | PC2 | PC3 | PC4 | PC5 |
| --- | --- | --- | --- | --- | --- |
| temperature | 0.5946 | -0.3124 | -0.4122 | 0.1343 | -0.6008 |
| pressure | 0.2051 | -0.3253 | 0.8637 | 0.2856 | -0.1566 |
| time | 0.1077 | 0.6346 | -0.0433 | 0.7637 | -0.0230 |
| gas flow | 0.3025 | 0.6276 | 0.2860 | -0.5583 | -0.3480 |
| etch rate | 0.7080 | -0.0080 | -0.0197 | -0.0731 | 0.7021 |

PC1 is dominated by etch rate (0.7080) and temperature (0.5946): the largest share of variance follows how strongly temperature changes the rate. Time loads mainly on PC2 (0.6346) and PC4 (0.7637) and almost not on PC1, which fits the model, where process time does not enter the etch-rate formula. PC5 explains only 2.24% and contrasts etch rate (0.7021) with temperature (-0.6008): once the inputs are known, the rate is fixed, so this direction carries little independent variance.

![Arrhenius least squares fit and PCA explained variance](week01_figure.png)

## What I learned

To be filled in during the week.

## Open questions

- To be filled in during the week.
