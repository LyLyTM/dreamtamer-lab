import unittest
from fractions import Fraction as F

from dreamtamer.core import (
    A, B, DELTA, allocation_metrics, budget_to_reach, choose_suppression,
    d_of, expected_max, expected_min, hacking_threshold, mean, metrics,
    policy, q_of, quality_dist, similarity, variance,
)


class TestDistribution(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        for q in (F(0), F(1, 4), F(1, 2), F(1)):
            self.assertEqual(sum(quality_dist(q, F(1, 2)).values()), 1)

    def test_mean_closed_form(self):
        q, d = F(3, 4), F(5, 8)
        self.assertEqual(mean(quality_dist(q, d)), A * q + B * d)

    def test_variance_decomposition(self):
        q, d = q_of(2), d_of(8)
        spread = 4 * DELTA * d * (1 - d)
        self.assertEqual(variance(quality_dist(q, d)),
                         A * A * q * (1 - q) + B * B * spread * spread)

    def test_outcome_dominates_variance(self):
        q, d = q_of(2), d_of(8)
        spread = 4 * DELTA * d * (1 - d)
        self.assertGreater(A * A * q * (1 - q), 40 * B * B * spread * spread)

    def test_worst_best_bracket_mean(self):
        dist = quality_dist(F(1, 2), F(1, 2))
        self.assertLess(expected_min(dist), mean(dist))
        self.assertGreater(expected_max(dist), mean(dist))

    def test_worst_of_one_is_mean(self):
        dist = quality_dist(F(3, 4), F(1, 2))
        self.assertEqual(expected_min(dist, 1), mean(dist))
        self.assertEqual(expected_max(dist, 1), mean(dist))

    def test_training_diminishing_returns(self):
        gains = [q_of(x + 1) - q_of(x) for x in range(6)]
        self.assertEqual(gains, sorted(gains, reverse=True))
        self.assertTrue(all(g > 0 for g in gains))


class TestAllocation(unittest.TestCase):
    def test_three_objectives_three_optima(self):
        self.assertEqual(max(range(11),
                             key=lambda x: allocation_metrics(x)["mean"]), 6)
        self.assertEqual(max(range(11),
                             key=lambda x: allocation_metrics(x)["worst4"]), 8)
        self.assertEqual(min(range(11),
                             key=lambda x: allocation_metrics(x)["var"]), 10)

    def test_uniform_is_two_early_units(self):
        self.assertEqual(policy("uniform")["x"], 2)

    def test_early_only_mean_capped(self):
        # detail frozen at 1/2 caps mean at A + B/2 = 4/5 < 17/20
        self.assertIsNone(budget_to_reach(F(1), "mean", F(17, 20)))

    def test_early_focus_reaches_worst_target_faster(self):
        self.assertEqual(budget_to_reach(F(1, 5), "worst4", F(65, 100)), 20)
        self.assertEqual(budget_to_reach(F(4, 5), "worst4", F(65, 100)), 8)

    def test_dreamtamer_beats_uniform_everywhere(self):
        u, dt = policy("uniform"), policy("dreamtamer")
        self.assertGreater(dt["mean"], u["mean"])
        self.assertGreater(dt["worst4"], u["worst4"])
        self.assertLess(dt["var"], u["var"])


class TestHacking(unittest.TestCase):
    def test_similarity_only_suppresses_fully(self):
        p = policy("similarity_only")
        self.assertEqual(p["m"], 1)

    def test_similarity_up_quality_below_untrained(self):
        sim, none = policy("similarity_only"), policy("none")
        self.assertGreater(sim["sim"], policy("uniform")["sim"])
        self.assertLess(sim["mean"], none["mean"])

    def test_similarity_concave_in_suppression(self):
        d = F(1, 2)
        gains = [similarity(F(i + 1, 16), d) - similarity(F(i, 16), d)
                 for i in range(16)]
        self.assertEqual(gains, sorted(gains, reverse=True))

    def test_threshold_formula(self):
        self.assertEqual(hacking_threshold(F(1, 2)), F(1, 2))
        q, d = q_of(2), d_of(8)
        # w just above threshold deters, just below does not
        self.assertEqual(choose_suppression(q, d, w=F(1, 16))["m"], 0)
        self.assertGreater(choose_suppression(q, d, w=F(1, 32))["m"], 0)

    def test_penalty_alone_can_deter(self):
        q, d = q_of(2), d_of(8)
        self.assertGreater(choose_suppression(q, d, lam=F(1, 16))["m"], 0)
        self.assertEqual(choose_suppression(q, d, lam=F(1, 8))["m"], 0)

    def test_worse_detail_buys_more_hacking(self):
        self.assertGreater(hacking_threshold(F(1, 4)),
                           hacking_threshold(F(3, 4)))

    def test_dreamtamer_does_not_hack(self):
        self.assertEqual(policy("dreamtamer")["m"], 0)


class TestCensus(unittest.TestCase):
    def test_hacking_census_all_harmful(self):
        hack = harmful = n = 0
        for q in (F(1, 4), F(1, 2), F(3, 4)):
            for d in (F(1, 4), F(1, 2), F(3, 4), F(7, 8)):
                for g in (F(1, 4), F(1, 2), F(3, 4)):
                    for h in (F(1, 4), F(1, 2), F(3, 4), F(1)):
                        c = choose_suppression(q, d, g=g, h=h)
                        n += 1
                        if c["m"] > 0:
                            hack += 1
                            harmful += (c["sim"] > d and c["true_mean"]
                                        < A * q + B * d)
        self.assertEqual((hack, harmful, n), (144, 144, 144))

    def test_allocation_census(self):
        c = {"mean": 0, "worst": 0, "var": 0, "both": 0}
        for q0 in (F(1, 4), F(1, 2), F(3, 4)):
            for d0 in (F(1, 4), F(1, 2), F(3, 4)):
                for r in (F(1, 2), F(3, 4), F(7, 8)):
                    for s in (F(1, 2), F(3, 4), F(7, 8)):
                        du = allocation_metrics(2, q0=q0, d0=d0, r=r, s=s)
                        de = allocation_metrics(10, q0=q0, d0=d0, r=r, s=s)
                        c["mean"] += de["mean"] > du["mean"]
                        c["worst"] += de["worst4"] > du["worst4"]
                        c["var"] += de["var"] < du["var"]
                        c["both"] += (de["mean"] > du["mean"]
                                      and de["worst4"] > du["worst4"])
        self.assertEqual(c, {"mean": 28, "worst": 62, "var": 81,
                             "both": 28})

    def test_lucky_seed_gap_peaks_at_half(self):
        # inflation is worst where outcome variance q(1-q) peaks
        gaps = []
        for q in (F(1, 4), F(1, 2), F(3, 4), F(9, 10)):
            m = metrics(q, F(1, 2))
            gaps.append(m["best4"] - m["mean"])
        self.assertEqual(max(gaps), gaps[1])
        self.assertLess(gaps[3], gaps[0])


if __name__ == "__main__":
    unittest.main()
