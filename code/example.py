"""Small synthetic example of Sections 3 and C.3. Run with python code/example.py."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from calibration import aacrc_thresholds, crc_threshold


@dataclass
class Trajectory:
    amplitude: float
    location: np.ndarray
    center: np.ndarray
    residual: np.ndarray
    response: np.ndarray

    def features(self, physics):
        if physics:
            return np.column_stack([self.location, np.log1p(np.abs(self.residual))])
        return self.location[:, None]


def sample(rng):
    # -u''(z) = pi^2 x sin(pi z) with zero boundaries. The fixed surrogate
    # uses a perturbed amplitude, so its equation residual is known analytically.
    x = rng.uniform(0.5, 1.5)
    z = rng.uniform(size=rng.poisson(8 * x) + 3)
    solution = x * np.sin(np.pi * z)
    center = (x - 0.12 * x**2) * np.sin(np.pi * z)
    residual = np.pi**2 * (center - solution)
    response = solution + rng.normal(scale=0.04, size=z.size)
    return Trajectory(x, z, center, residual, response)


def fit_scale(training, physics):
    """Integrate fitted error quantiles with nine Gauss–Legendre nodes."""
    features = np.vstack([t.features(physics) for t in training])
    errors = np.concatenate([np.abs(t.response - t.center) for t in training])
    weights = np.concatenate([np.full(t.location.size, 1 / t.location.size) for t in training])
    nodes, quadrature = np.polynomial.legendre.leggauss(9)
    models = []
    for index, tau in enumerate((nodes + 1) / 2):
        model = GradientBoostingRegressor(
            loss="quantile", alpha=float(tau), n_estimators=30, max_depth=2,
            min_samples_leaf=15, learning_rate=0.05, random_state=index,
        )
        models.append(model.fit(features, errors, sample_weight=weights))

    def predict(trajectories):
        query_features = np.vstack([t.features(physics) for t in trajectories])
        quantiles = np.column_stack([model.predict(query_features) for model in models])
        quantiles = np.sort(np.maximum(0, quantiles), axis=1)
        rms = np.sqrt(quantiles**2 @ (quadrature / 2))
        boundaries = np.cumsum([t.location.size for t in trajectories])[:-1]
        return np.split(np.maximum(rms, 1e-3), boundaries)

    return predict


def basis(training, trajectories):
    reference = np.sort([t.amplitude for t in training])
    ranks = np.searchsorted(reference, [t.amplitude for t in trajectories], side="right")
    u = (ranks + 0.5) / (reference.size + 1)
    centers = np.array([1 / 3, 2 / 3])
    kernels = np.exp(-0.5 * ((u[:, None] - centers) / 0.5)**2)
    return np.column_stack([np.ones(len(u)), kernels])


def main():
    rng = np.random.default_rng(2027)
    training = [sample(rng) for _ in range(100)]
    calibration = [sample(rng) for _ in range(100)]
    test = [sample(rng) for _ in range(40)]
    calibration_basis = basis(training, calibration)
    test_basis = basis(training, test)
    print("Scale              Method    Mean coverage    Mean length")
    for physics in (False, True):
        scale = fit_scale(training, physics)
        scores = [
            np.abs(t.response - t.center) / s
            for t, s in zip(calibration, scale(calibration))
        ]
        shared = np.full(len(test), crc_threshold(scores))
        adaptive = aacrc_thresholds(scores, calibration_basis, test_basis)
        test_scales = scale(test)
        for method, thresholds in [("CRC", shared), ("AA-CRC", adaptive)]:
            coverage, length = [], []
            for t, s, q in zip(test, test_scales, thresholds):
                lower, upper = t.center - q * s, t.center + q * s
                coverage.append(np.mean((lower <= t.response) & (t.response <= upper)))
                length.append(np.mean(upper - lower))
            name = "Physics-informed" if physics else "Location-only"
            print(f"{name:18} {method:8} {np.mean(coverage):14.4f} {np.mean(length):14.4f}")


if __name__ == "__main__":
    main()
