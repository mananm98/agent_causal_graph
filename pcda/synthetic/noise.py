"""Noise models for synthetic trace generation."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class NoiseModel(ABC):
    """Base class for noise models."""

    @abstractmethod
    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        raise NotImplementedError


class GaussianNoise(NoiseModel):
    def __init__(self, mean: float = 0.0, std: float = 0.1):
        self.mean = mean
        self.std = std

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        return rng.normal(self.mean, self.std, size=size)


class BernoulliNoise(NoiseModel):
    """For binary decision variables: flips with probability p."""

    def __init__(self, p: float = 0.1):
        self.p = p

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        return (rng.random(size) < self.p).astype(float)


class UniformNoise(NoiseModel):
    def __init__(self, low: float = -0.1, high: float = 0.1):
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        return rng.uniform(self.low, self.high, size=size)
