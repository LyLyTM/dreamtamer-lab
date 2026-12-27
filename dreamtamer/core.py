"""Exact rational model of seed variance and reward hacking in
action-conditioned world models, inspired by DreamTamer
(arXiv:2612.39173).  Only the abstract was read; every mechanism here
is a self-contained formalisation, not a reproduction.

Model
-----
One sampled future ("seed") has quality

    Q = A * Outcome + B * Detail,        A + B = 1,

where ``Outcome`` is Bernoulli(q) -- whether the predicted interaction
matches the given action -- and is decided by the *early* denoising
steps, while ``Detail = d +/- 4*delta*d*(1-d)`` (equal probability; the
spread peaks at d = 1/2 and vanishes as detail saturates, keeping
support inside [0, 1] and the mean exactly d) is visual detail
decided by the *late* steps.  The two are
independent given the training allocation, so the full distribution of
Q, its mean, variance, expected worst-of-k and best-of-k are exact
Fractions.

Training budget ``budget`` is split into ``x`` units on early steps and
``budget - x`` on late steps, with diminishing returns

    q(x) = 1 - (1 - q0) * r**x,     d(y) = 1 - (1 - d0) * s**y.

Reward hacking: the model may suppress hard-to-predict arm motion by
``m`` in [0, 1] (grid of sixteenths).  Suppressing motion raises the
image-similarity reward concavely,

    sim(m) = d + g * (1 - (1 - m)**2) * (1 - d),

but lowers outcome fidelity linearly, ``q_eff = q * (1 - h * m)``.
The model picks ``m`` maximising

    R(m) = sim(m) + w * (1 - m) - lam * (1 - q_eff(m)),

where ``w`` is a motion-reward weight and ``lam`` a low-quality-sample
penalty.  Similarity-only post-training is ``w = lam = 0``.
"""

from fractions import Fraction as F

A = F(3, 5)          # weight of interaction outcome in quality
B = F(2, 5)          # weight of visual detail
DELTA = F(1, 10)     # late-step detail noise
Q0 = F(1, 2)         # outcome fidelity before post-training
D0 = F(1, 2)         # detail before post-training
R_EARLY = F(3, 4)    # residual outcome error kept per early unit
S_LATE = F(3, 4)     # residual detail error kept per late unit
G_SIM = F(1, 2)      # similarity gain from suppressing motion
H_SUPPRESS = F(3, 4)  # outcome fidelity destroyed by full suppression
T_STEPS = 10         # denoising steps
E_STEPS = 2          # early, outcome-determining steps
BUDGET = 10          # post-training budget units


def q_of(x, q0=Q0, r=R_EARLY):
    """Outcome fidelity after x early-step training units."""
    return 1 - (1 - q0) * r ** x


def d_of(y, d0=D0, s=S_LATE):
    """Mean detail after y late-step training units."""
    return 1 - (1 - d0) * s ** y


def quality_dist(q, d, delta=DELTA):
    """Exact distribution {quality: probability} for one seed."""
    out = {}
    spread = 4 * delta * d * (1 - d)
    for outcome, p_out in ((1, q), (0, 1 - q)):
        for sign in (1, -1):
            detail = d + sign * spread
            value = A * outcome + B * detail
            out[value] = out.get(value, F(0)) + p_out * F(1, 2)
    return out


def mean(dist):
    return sum(v * p for v, p in dist.items())


def variance(dist):
    m = mean(dist)
    return sum(p * (v - m) ** 2 for v, p in dist.items())


def expected_min(dist, k=4):
    """E[worst of k iid seeds], exact via the CDF."""
    total, cdf, prev = F(0), F(0), F(0)
    for v in sorted(dist):
        cdf += dist[v]
        total += v * ((1 - prev) ** k - (1 - cdf) ** k)
        prev = cdf
    return total


def expected_max(dist, k=4):
    """E[best of k iid seeds] -- the 'lucky sample' number."""
    total, cdf, prev = F(0), F(0), F(0)
    for v in sorted(dist):
        cdf += dist[v]
        total += v * (cdf ** k - prev ** k)
        prev = cdf
    return total


def metrics(q, d):
    dist = quality_dist(q, d)
    return {
        "q": q, "d": d, "mean": mean(dist), "var": variance(dist),
        "worst4": expected_min(dist), "best4": expected_max(dist),
        "all4_wrong": (1 - q) ** 4, "any4_wrong": 1 - q ** 4,
    }


def allocation_metrics(x, budget=BUDGET, q0=Q0, d0=D0, r=R_EARLY, s=S_LATE):
    return metrics(q_of(x, q0, r), d_of(budget - x, d0, s))


# --- reward hacking -------------------------------------------------------

def similarity(m, d, g=G_SIM):
    return d + g * (1 - (1 - m) ** 2) * (1 - d)


def choose_suppression(q, d, w=F(0), lam=F(0), g=G_SIM, h=H_SUPPRESS):
    """Model picks suppression m (grid of 16ths) maximising its reward.

    Returns dict with chosen m, reward, similarity, effective outcome
    fidelity and true mean quality.
    """
    best = None
    for i in range(17):
        m = F(i, 16)
        q_eff = q * (1 - h * m)
        sim = similarity(m, d, g)
        reward = sim + w * (1 - m) - lam * (1 - q_eff)
        if best is None or reward > best["reward"]:
            best = {"m": m, "reward": reward, "sim": sim, "q_eff": q_eff,
                    "true_mean": A * q_eff + B * d}
    return best


def hacking_threshold(d, g=G_SIM):
    """Marginal similarity gain of the first suppression at m = 0.

    Hacking is deterred exactly when  w + lam * h * q >= 2 * g * (1 - d):
    the motion reward plus the penalty's marginal bite must cover the
    similarity the first suppressed motion buys.
    """
    return 2 * g * (1 - d)


# --- named policies -------------------------------------------------------
# Each policy: (early units x, motion weight w, low-quality penalty lam)
# at the default budget.  Uniform spreads budget over all T steps, so
# early steps only receive the E/T share.  Similarity-only also lets
# the reward choose suppression with w = lam = 0.  DreamTamer-like
# concentrates on early steps and adds motion reward + penalty.

def policy(name, budget=BUDGET):
    if name == "none":
        x, w, lam, hack = 0, F(0), F(0), False
        return {**metrics(Q0, D0), "x": 0, "m": F(0),
                "sim": similarity(F(0), D0)}
    table = {
        "uniform": (budget * E_STEPS // T_STEPS, F(0), F(0), False),
        "early_only": (budget, F(0), F(0), False),
        "late_only": (0, F(0), F(0), False),
        "similarity_only": (0, F(0), F(0), True),
        "dreamtamer": (4 * budget // 5, F(1, 4), F(1, 4), True),
    }
    x, w, lam, hack = table[name]
    q, d = q_of(x), d_of(budget - x)
    if hack:
        choice = choose_suppression(q, d, w, lam)
        out = metrics(choice["q_eff"], d)
        out.update({"x": x, "m": choice["m"], "sim": choice["sim"],
                    "reward": choice["reward"]})
        return out
    out = metrics(q, d)
    out.update({"x": x, "m": F(0), "sim": similarity(F(0), d)})
    return out


def budget_to_reach(share, key, target, cap=60):
    """Smallest budget whose allocation (x = floor(share*budget))
    reaches ``target`` on metric ``key`` ('mean' or 'worst4')."""
    for budget in range(cap + 1):
        x = int(share * budget)
        if allocation_metrics(x, budget)[key] >= target:
            return budget
    return None
