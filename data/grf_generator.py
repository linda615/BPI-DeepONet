import numpy as np


def generate_gaussian_random_field(points, length_scale, num_samples):
    num_points = len(points)
    dists = np.linalg.norm(points[None, :, :] - points[:, None, :], axis=-1)
    kernel = np.exp(-dists ** 2 / (2 * length_scale ** 2))
    L = np.linalg.cholesky(kernel + 1e-6 * np.eye(num_points))
    normals = np.random.randn(num_points, num_samples)
    samples = L @ normals
    return samples.T


def generate_rff_grf(points, length_scale, num_samples, num_features=1000):
    """
    Random Fourier Features approximation of Gaussian random field.

    Args:
        points: ndarray, shape (N, d)
        length_scale: float
        num_samples: int
        num_features: int

    Returns:
        samples: ndarray, shape (num_samples, N)
    """
    N, d = points.shape

    omega = np.random.normal(
        loc=0.0,
        scale=1.0 / length_scale,
        size=(num_features, d),
    )
    bias = np.random.uniform(0.0, 2 * np.pi, size=(num_features,))

    phi = np.sqrt(2.0 / num_features) * np.cos(points @ omega.T + bias)
    weights = np.random.randn(num_samples, num_features)

    samples = weights @ phi.T
    return samples