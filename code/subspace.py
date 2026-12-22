from __future__ import annotations

import numpy as np


class MoeSubspace:
    def __init__(self, mean: np.ndarray, components: np.ndarray) -> None:
        self.mean = mean.astype(np.float32)
        self.components = components.astype(np.float32)

    @classmethod
    def fit(cls, samples: list[np.ndarray], k: int = 24) -> "MoeSubspace":
        if not samples:
            raise ValueError("Cannot fit a subspace with no samples")
        X = np.stack([np.asarray(s, dtype=np.float32).ravel() for s in samples])
        mean = X.mean(axis=0)
        Xc = X - mean
        n = Xc.shape[0]
        gram = (Xc @ Xc.T) / max(n - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        keep = min(k, n, int((eigvals > 1e-8).sum()))
        if keep == 0:
            return cls(mean, np.zeros((1, mean.size), dtype=np.float32))
        vals = eigvals[:keep]
        vecs = eigvecs[:, :keep]
        components = (vecs.T @ Xc) / np.sqrt(np.maximum(vals * max(n - 1, 1), 1e-8))[:, None]
        return cls(mean, components)

    def project(self, x: np.ndarray) -> np.ndarray:
        return self.components @ (np.asarray(x, dtype=np.float32).ravel() - self.mean)

    def reconstruct(self, z: np.ndarray) -> np.ndarray:
        return self.mean + self.components.T @ np.asarray(z, dtype=np.float32)

    def replace(self, x_target: np.ndarray, x_moe: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        z_target = self.project(x_target)
        z_moe = self.project(x_moe)
        z_out = (1.0 - float(alpha)) * z_target + float(alpha) * z_moe
        return self.reconstruct(z_out)
