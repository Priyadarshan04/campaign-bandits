"""Synthetic campaign decisions with bandit feedback and a known oracle."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.preprocessing import OneHotEncoder

TEMPLATES = ("T1", "T2", "T3")
CHANNELS = ("Email", "SMS", "WhatsApp")
HOURS = (9, 12, 15, 18)
ACTIONS = list(product(TEMPLATES, CHANNELS, HOURS))
N = len(ACTIONS)
POLICIES = ("random", "narrow_prior", "unit_prior")
OUTPUT = Path(__file__).parent / "results"


def population(size, rng):
    """Construct contexts and expected rewards separately. No user records needed."""
    preferred = rng.integers(len(CHANNELS), size=size)
    slot = rng.integers(len(HOURS), size=size)
    hour = np.array(HOURS)[slot] + rng.integers(-1, 2, size)
    ctr = rng.uniform(0, 0.4, size)
    bounce = rng.uniform(0, 0.05, size)
    encoder = OneHotEncoder(
        categories=[np.arange(len(CHANNELS)), np.arange(len(HOURS))],
        sparse_output=False,
    )
    indicators = encoder.fit_transform(np.column_stack([preferred, slot]))
    contexts = np.column_stack([np.ones(size), indicators, ctr, bounce])

    # A fixed template bonus makes the best template identical for everyone.
    bonuses = {"T1": 0.5, "T2": 0.0, "T3": 0.2}
    base = np.column_stack([
        bonuses[t] + (preferred == CHANNELS.index(c)) + (abs(hour - h) <= 1)
        for t, c, h in ACTIONS
    ])
    return contexts, base, base + 2 * (ctr - bounce)[:, None]


class Thompson:
    """Independent linear Gaussian model per action, with isotropic prior."""

    def __init__(self, dimension, rng, prior_sd=1.0, scale=0.25):
        self.rng = rng
        self.scale = scale
        # Posterior covariance equals noise variance times inverse Gram matrix.
        initial = np.eye(dimension) * (prior_sd / scale) ** 2
        self.inv_gram = np.repeat(initial[None, :, :], N, axis=0)
        self.mean = np.zeros((N, dimension))

    def choose(self, x):
        # Sampling each projected payoff avoids 36 matrix factorizations per step.
        variance = (self.inv_gram @ x) @ x
        sigma = self.scale * np.sqrt(np.maximum(variance, 0))
        return int(np.argmax(self.rng.normal(self.mean @ x, sigma)))

    def observe(self, action, x, reward):
        # Rank-one update for just the chosen action.
        v = self.inv_gram[action] @ x
        gain = v / (1.0 + x @ v)
        self.mean[action] += gain * (reward - self.mean[action] @ x)
        self.inv_gram[action] -= np.outer(gain, v)


def simulate(seed, size=4000):
    streams = np.random.SeedSequence(seed).spawn(4)
    people, policy, random_policy, noise = streams
    contexts, base, scores = population(size, np.random.default_rng(people))
    choices = [np.random.default_rng(random_policy).integers(N, size=size)]
    errors = np.random.default_rng(noise).normal(0, 0.25, size)
    # Pair the noise and Gaussian sampling draws to isolate the prior change.
    for prior_sd in (0.25, 1.0):
        model = Thompson(contexts.shape[1], np.random.default_rng(policy), prior_sd)
        selected = np.empty(size, dtype=int)
        for i, x in enumerate(contexts):
            a = model.choose(x)
            selected[i] = a
            model.observe(a, x, scores[i, a] + errors[i])
        choices.append(selected)

    best = scores.max(axis=1)
    idx = np.arange(size)
    # Evaluate against noiseless means. The learner only saw one noisy score per row.
    gaps = np.column_stack([best - scores[idx, a] for a in choices])
    same_order = np.all(np.argsort(base, kind="stable") ==
                        np.argsort(scores, kind="stable"), axis=1)
    return gaps, int(same_order.sum())


def run():
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "metrics.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["seed", "users", "unchanged_rankings", "policy",
                         "mean_regret", "last_1000_regret", "optimal_fraction"])
        trials = []
        for seed in range(5):
            gaps, unchanged = simulate(seed)
            trials.append(gaps)
            for label, column in zip(POLICIES, gaps.T):
                metrics = (column.mean(), column[-1000:].mean(), (column == 0).mean())
                writer.writerow([seed, len(gaps), unchanged, label,
                                 *(f"{x:.6f}" for x in metrics)])
    curves = np.array(trials).cumsum(axis=1)
    with (OUTPUT / "curves.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["decisions", *POLICIES])
        writer.writerow([0] * (1 + len(POLICIES)))
        for n in range(100, curves.shape[1] + 1, 100):
            writer.writerow([n, *np.round(curves[:, n-1].mean(axis=0), 4)])
    print((OUTPUT / "metrics.csv").read_text())


if __name__ == "__main__":
    run()
