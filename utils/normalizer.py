import joblib
import numpy as np


class GlobalNormalizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, data):
        data = np.asarray(data, dtype=np.float32)
        self.mean = float(np.mean(data))
        self.std = float(np.std(data) + 1e-8)
        return self

    def transform(self, data):
        data = np.asarray(data, dtype=np.float32)
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        data = np.asarray(data, dtype=np.float32)
        return data * self.std + self.mean


def fit_u_normalizer(u_train):
    normalizer = GlobalNormalizer()
    normalizer.fit(u_train)
    return normalizer


def transform_u(normalizer, u):
    return normalizer.transform(u)


def inverse_transform_u(normalizer, u):
    return normalizer.inverse_transform(u)


def save_u_normalizer(normalizer, path):
    joblib.dump(normalizer, path)


def load_u_normalizer(path):
    return joblib.load(path)