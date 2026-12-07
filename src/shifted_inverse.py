"""Exact ShiftedInverse, CCS 2022 Algorithm 2 / Sections 5.1 and 5.2.

One primary private relation (ell=1). A row has one owner; an adjacent
instance may delete any subset of one owner's rows. Integer public output
domain is {0,...,D}. MIN uses reflection; median uses adaptive composition.
Finite-precision/seeded numerical research implementation, not a hardened DP library.
"""
import math
from dataclasses import dataclass
import numpy as np


def _input(owners, values):
    owners = np.asarray(owners)
    values = np.asarray(values)
    if owners.ndim != 1 or values.ndim != 1 or len(owners) != len(values):
        raise ValueError('Require parallel one-dimensional owner/value arrays')
    if values.dtype.kind not in 'iu' or np.any(values < 0):
        raise ValueError('Require nonnegative integer values')
    _, ids = np.unique(owners, return_inverse=True)
    return ids, values.astype(np.int64)


def sum_profile(owners, values):
    """Minimum SUM remaining after at most j user deletions, all j."""
    ids, values = _input(owners, values)
    totals = [0] * (int(ids.max()) + 1 if len(ids) else 0)
    for i, v in zip(ids, values):
        totals[int(i)] += int(v)
    totals.sort(reverse=True)
    return np.full(len(totals)+1, sum(totals), dtype=np.int64) - np.array(
        [0] + list(np.cumsum(totals, dtype=np.int64)), dtype=np.int64)


class _CounterTree:
    """Frequency-of-user-counts Fenwick tree; exact integer top-j sum."""
    def __init__(self, n):
        self.n = n + 1
        self.freq = [0] * (self.n + 1)
        self.mass = [0] * (self.n + 1)
        self.users = 0
        self.total = 0

    def add(self, count, sign):
        if count == 0:
            return
        self.users += sign
        self.total += count * sign
        i = count
        while i <= self.n:
            self.freq[i] += sign
            self.mass[i] += count * sign
            i += i & -i

    def top(self, j):
        # Total minus the sum of the smallest users-j positive counters.
        keep = max(0, self.users - j)
        pos = got = subtotal = 0
        bit = 1 << (self.n.bit_length() - 1)
        while bit:
            nxt = pos + bit
            if nxt <= self.n and got + self.freq[nxt] <= keep:
                pos = nxt
                got += self.freq[nxt]
                subtotal += self.mass[nxt]
            bit >>= 1
        subtotal += (keep - got) * (pos + 1)
        return self.total - subtotal


def selection_profile(owners, values, k):
    """Exact kth largest after j deletions, paper Algorithm 3.

    k is fixed/public (or chosen using a separately private release).
    Returns 0 when fewer than k rows remain. Handles repeated values.
    """
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError('k must be a positive integer')
    ids, values = _input(owners, values)
    nu = int(ids.max()) + 1 if len(ids) else 0
    result = np.zeros(nu + 1, dtype=np.int64)
    if k > len(values):
        return result
    order = np.argsort(-values, kind='stable')
    counts = np.zeros(nu, dtype=np.int64)
    tree = _CounterTree(len(values))
    j = 0
    for i, idx in enumerate(order):
        # i rows preceding current row must have at most k-1 uncovered rows.
        if i - tree.top(j) > k - 1:
            j += 1
        result[j] = values[idx]
        user = ids[idx]
        tree.add(int(counts[user]), -1)
        counts[user] += 1
        tree.add(int(counts[user]), 1)
    if len(values) - tree.top(j) > k - 1:
        j += 1
    result[j:] = 0
    return result


@dataclass
class ShiftedDistribution:
    """Disjoint inclusive integer intervals with constant Algorithm 2 scores."""
    intervals: list
    epsilon: float
    tau: int
    domain: int

    @property
    def probabilities(self):
        logs = np.array([math.log(hi-lo+1) + self.epsilon*s/2
                         for lo, hi, s in self.intervals])
        p = np.exp(logs-logs.max())
        return p/p.sum()

    def sample(self, rng, repetitions=1):
        choices = rng.choice(len(self.intervals), size=repetitions, p=self.probabilities)
        return np.array([rng.integers(self.intervals[i][0], self.intervals[i][1]+1)
                         for i in choices], dtype=np.int64)

    def score(self, r):
        for lo, hi, s in self.intervals:
            if lo <= r <= hi:
                return s
        raise ValueError('Output outside public domain')


def distribution(profile, domain, epsilon, beta=.1):
    """Algorithm 2, including all boundary points and the outside-tail mass."""
    if not math.isfinite(epsilon) or epsilon <= 0 or not 0 < beta < 1:
        raise ValueError('Require finite epsilon>0 and 0<beta<1')
    if not isinstance(domain, (int, np.integer)) or not 0 <= domain < 2**62:
        raise ValueError('Require public integer domain 0<=D<2^62')
    p = np.asarray(profile)
    if p.ndim != 1 or not len(p) or p.dtype.kind not in 'iu':
        raise ValueError('Require nonempty integer deletion profile')
    if np.any(p < 0) or np.any(p > domain) or np.any(p[1:] > p[:-1]) or p[-1] != 0:
        raise ValueError('Profile must decrease to zero within public domain')
    tau = math.ceil(2/epsilon * math.log((domain+1)/beta))
    f = lambda j: int(p[j]) if j < len(p) else 0
    intervals = []
    def add(lo, hi, s):
        if lo <= hi:
            intervals.append((lo, hi, s))
    add(0, f(2*tau)-1, -tau-1)
    for j in range(2*tau, tau, -1):
        add(f(j), f(j-1)-1, tau-j)
    add(f(tau), f(tau), 0)
    for j in range(tau, 0, -1):
        add(f(j)+1, f(j-1), -tau+j-1)
    add(f(0)+1, int(domain), -tau-1)
    assert sum(hi-lo+1 for lo, hi, _ in intervals) == domain+1
    return ShiftedDistribution(intervals, epsilon, tau, int(domain))


def private_median(owners, values, value_domain, count_domain, epsilon, rng,
                   repetitions=1, beta=.1):
    """Paper footnote 2: private count then fixed-k selection, eps/2 each.

    Target convention is upper median: ceil(n/2)-th largest (empty=0).
    Beta is split too, so a union-bound failure budget is at most beta.
    """
    ids, vals = _input(owners, values)
    nprofile = sum_profile(ids, np.ones(len(vals), dtype=np.int64))
    counts = distribution(nprofile, count_domain, epsilon/2, beta/2).sample(rng, repetitions)
    ranks = np.maximum(1, (counts+1)//2)
    output = np.empty(repetitions, dtype=np.int64)
    for k in np.unique(ranks):
        positions = np.flatnonzero(ranks == k)
        profile = selection_profile(ids, vals, int(k))
        output[positions] = distribution(profile, value_domain, epsilon/2, beta/2).sample(rng,len(positions))
    return output, counts
