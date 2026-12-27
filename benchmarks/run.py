"""Ten exact tables.  Run: python3 -m benchmarks.run"""
from fractions import Fraction as F

from dreamtamer.core import (
    A, B, BUDGET, DELTA, allocation_metrics, budget_to_reach,
    choose_suppression, d_of, hacking_threshold, metrics, policy, q_of,
    quality_dist, variance,
)


def f(x, n=4):
    return f"{float(x):.{n}f}"


def table1_policies():
    print("== 1. Policies at budget 10 (x early units, m suppression) ==")
    print(f"{'policy':<17}{'x':>3}{'m':>6}{'q':>8}{'mean':>8}{'var':>8}"
          f"{'worst4':>8}{'best4':>8}{'sim':>8}")
    for name in ("none", "uniform", "early_only", "late_only",
                 "similarity_only", "dreamtamer"):
        p = policy(name)
        print(f"{name:<17}{p['x']:>3}{f(p['m'],2):>6}{f(p['q']):>8}"
              f"{f(p['mean']):>8}{f(p['var']):>8}{f(p['worst4']):>8}"
              f"{f(p['best4']):>8}{f(p['sim']):>8}")


def table2_branching():
    print("\n== 2. Branching variance decomposition (uniform allocation) ==")
    q, d = q_of(2), d_of(8)
    total = variance(quality_dist(q, d))
    outcome = A * A * q * (1 - q)
    spread = 4 * DELTA * d * (1 - d)
    detail = B * B * spread * spread
    print(f"total var {f(total)} = outcome(early) {f(outcome)} "
          f"({f(outcome/total*100,2)}%) + detail(late) {f(detail)}")
    print("resampling only late steps moves quality by at most "
          f"{f(2*B*spread)}; resampling early flips {f(A,2)}")


def table3_allocation():
    print("\n== 3. Allocation sweep x early of 10 ==")
    for x in range(BUDGET + 1):
        m = allocation_metrics(x)
        print(f"x={x:<3} mean {f(m['mean'])}  worst4 {f(m['worst4'])}  "
              f"var {f(m['var'])}")
    print("optima: mean x=6, worst4 x=8, variance x=10; uniform is x=2")


def table4_lucky_seed():
    print("\n== 4. Lucky-seed inflation (d=1/2): best-of-4 vs mean ==")
    for q in (F(1, 4), F(1, 2), F(3, 4), F(9, 10)):
        m = metrics(q, F(1, 2))
        print(f"q={f(q,2)} mean {f(m['mean'])} best4 {f(m['best4'])} "
              f"worst4 {f(m['worst4'])} P(any of 4 wrong) {f(m['any4_wrong'])}")


def table5_hacking():
    print("\n== 5. Similarity-only hacking vs detail level d (q=3/4) ==")
    for d in (F(1, 4), F(1, 2), F(3, 4), F(7, 8)):
        c = choose_suppression(F(3, 4), d)
        print(f"d={f(d,3)} m={f(c['m'],2)} sim {f(d)}->{f(c['sim'])} "
              f"q {f(F(3,4))}->{f(c['q_eff'])} "
              f"true mean {f(A*F(3,4)+B*d)}->{f(c['true_mean'])}")


def table6_thresholds():
    print("\n== 6. Motion weight w / penalty lam needed to stop hacking ==")
    q, d = q_of(2), d_of(8)
    print(f"uniform point q={f(q)} d={f(d)}: threshold 2g(1-d)="
          f"{f(hacking_threshold(d))}; deterred iff w + lam*h*q >= that")
    for w in (F(0), F(1, 64), F(1, 32), F(1, 16), F(1, 8)):
        c = choose_suppression(q, d, w=w)
        print(f"  w={f(w):>7} m={f(c['m'],3)} true mean {f(c['true_mean'])}")
    for lam in (F(0), F(1, 16), F(1, 8), F(1, 4)):
        c = choose_suppression(q, d, lam=lam)
        print(f"  lam={f(lam):>7} m={f(c['m'],3)} true mean {f(c['true_mean'])}")
    print(f"at d=1/2 the threshold is {f(hacking_threshold(F(1,2)),2)}: "
          "the worse the detail, the more similarity suppression buys")


def table7_budget():
    print("\n== 7. Budget to reach a target, by early share ==")
    shares = [("uniform 1/5", F(1, 5)), ("half", F(1, 2)),
              ("early-focus 4/5", F(4, 5)), ("early-only", F(1))]
    for key, target in (("worst4", F(65, 100)), ("worst4", F(7, 10)),
                        ("mean", F(85, 100))):
        row = {n: budget_to_reach(s, key, target) for n, s in shares}
        print(f"{key}>={f(target,2)}: " +
              "  ".join(f"{n}={v}" for n, v in row.items()))


def table8_census_allocation():
    print("\n== 8. Census 81 (q0,d0,r,s): early-only vs uniform ==")
    c = {"mean": 0, "worst": 0, "var": 0, "both": 0, "n": 0}
    for q0 in (F(1, 4), F(1, 2), F(3, 4)):
        for d0 in (F(1, 4), F(1, 2), F(3, 4)):
            for r in (F(1, 2), F(3, 4), F(7, 8)):
                for s in (F(1, 2), F(3, 4), F(7, 8)):
                    du = allocation_metrics(2, q0=q0, d0=d0, r=r, s=s)
                    de = allocation_metrics(10, q0=q0, d0=d0, r=r, s=s)
                    c["n"] += 1
                    c["mean"] += de["mean"] > du["mean"]
                    c["worst"] += de["worst4"] > du["worst4"]
                    c["var"] += de["var"] < du["var"]
                    c["both"] += (de["mean"] > du["mean"]
                                  and de["worst4"] > du["worst4"])
    print(f"early-only wins mean {c['mean']}/{c['n']}, worst4 "
          f"{c['worst']}/{c['n']}, variance {c['var']}/{c['n']}, "
          f"mean+worst4 {c['both']}/{c['n']}")


def table9_census_hacking():
    print("\n== 9. Census 144 (q,d,g,h): similarity-only choice ==")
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
    print(f"model suppresses motion in {hack}/{n} cells; in {harmful} "
          "of them similarity rises while true quality falls")


def table10_recall():
    print("\n== 10. Success recall analogue: q = P(predicted outcome "
          "matches real) ==")
    for name in ("none", "uniform", "similarity_only", "dreamtamer"):
        p = policy(name)
        print(f"{name:<17} recall {f(p['q']*100,2)}%  "
              f"P(all 4 seeds wrong) {f(p['all4_wrong'])}")


if __name__ == "__main__":
    for fn in (table1_policies, table2_branching, table3_allocation,
               table4_lucky_seed, table5_hacking, table6_thresholds,
               table7_budget, table8_census_allocation,
               table9_census_hacking, table10_recall):
        fn()
