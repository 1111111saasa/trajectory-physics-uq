# Trajectory-Level Physics-Informed Uncertainty Quantification

**[Read the paper with Appendices A–D (PDF, 23 pages)](paper.pdf)**

Yu Zhang · Liuhua Peng · Changliang Zou  
Accepted at AAAI 2027 · Main Technical Track

A neural operator predicts a solution field, but its errors can vary substantially across inputs and locations. We use physics residuals to estimate how large those errors are likely to be at each query. We then calibrate prediction intervals on held-out trajectories, giving each trajectory equal weight even when the number of queries varies.

## Guide to the extended paper

| Section | Contents | PDF pages |
| --- | --- | ---: |
| Main paper | Method, theory, and experiments | 1–7 |
| References | Bibliography | 8–9 |
| Appendix A | Finite-sample validity proofs for CRC and AA-CRC | 10 |
| Appendix B | Local coverage variation and the proof of Theorem 2 | 11–14 |
| Appendix C | Workflow, model fitting, and experimental protocols | 15–19 |
| Appendix D | Sensitivity analyses, residual diagnostics, and additional results | 20–23 |

## How the method works

[![Figure C.1. Fit a predictor and two error scales on training trajectories, calibrate a shared or input-dependent threshold, then construct one interval per query.](assets/workflow.png)](paper.pdf)

The shared threshold (CRC) controls the expected fraction of missed responses on a new trajectory under trajectory exchangeability. The input-dependent threshold (AA-CRC) adapts to the physical input, with weighted risk bounds given in Theorem 1.

## Run the calibration example

From the repository root, run the following commands with Python 3.10 or later.

```bash
python -m pip install -r code/requirements.txt
python code/example.py
```

The [example](code/example.py) uses a one-dimensional Poisson equation with a fixed approximate solution. It fits location-only and physics-informed error scales, then compares CRC and AA-CRC at a target mean coverage of 90%. The output reports the mean trajectory coverage and mean interval length for each of the four combinations.

This example generates its own data and illustrates the calibration step. The paper reports separate experiments on Burgers and wave equations, thermography, and electromagnetic scattering.

### Use your own trajectories

The [calibration functions](code/calibration.py) take one vector of nonnegative scores per calibration trajectory. For a scalar response, each score is the absolute prediction error divided by the fitted scale at that query. Vectors can have different lengths.

- `crc_threshold(scores, alpha)` returns a shared threshold.
- `aacrc_thresholds(scores, calibration_basis, test_basis, alpha)` returns one threshold per test input. Use the same training-fitted basis for both matrices and include an intercept column. The solver uses the sparse linear program from the thermography experiment.

Multiply the threshold by each fitted scale to obtain the interval half-width. An infinite threshold gives the full real line.
