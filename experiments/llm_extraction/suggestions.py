"""Do published syntheses support the framework's synthesis suggestions?

1. rules    Every statement about particle size in recommender.py that names a quantity to change is compared
            with the verified syntheses: Spearman correlation of that quantity with size inside the route, with a
            95% bootstrap interval over papers, and the direction inside single papers that varied it. A statement
            is "supported" if the interval excludes zero with the expected sign, "contradicted" if it excludes zero
            with the other sign, else "not shown". Statements without at least MIN_PAPERS papers are "too few data".
2. screen   Given a target size, choose which published protocols to try, without having seen their papers: by the
            route whose known syntheses hit the target most often, or by a random forest's estimate of the chance
            that a protocol hits. A hit is a reported size within a factor of 1.25 of the target. The baseline is a
            protocol drawn at random. A route needs ten known papers to be suggested; "any_route" repeats the
            comparison with the first rule we tried, which let rarer routes win after shrinking their rate towards the
            overall one (one pseudo-paper). Records are scored out of fold, with whole papers held out.

    python experiments/llm_extraction/suggestions.py            both analyses (exp_suggestions.json, about a minute)
    python experiments/llm_extraction/suggestions.py 20         ranked routes and the closest published protocols
                                                                for a 20 nm target
"""

import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold

import curated_models as cm
import verify_extractions as ve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "exp_suggestions.json"
FACTOR, PICKS, MIN_PAPERS, BOOT = 1.25, 20, 10, 2000
TARGETS = [3, 5, 10, 15, 20, 30, 40, 50, 80]
SEEDED = "Seed-Mediated (spheres)"
# (route, what the table says, column, expected sign of its correlation with size)
RULES = [
    ("Turkevich", "More citrate per gold gives smaller particles", "citrate_to_au", -1),
    ("Turkevich", "A lower temperature gives larger particles", "temperature_c", -1),
    (SEEDED, "Smaller seeds give smaller particles", "seed_diameter_nm", 1),
    (SEEDED, "More seeds (less gold per seed) give smaller particles", "gold_per_seed_gold", 1),
    (SEEDED, "More gold in the growth solution gives larger particles", "au_conc_mm", 1),
    ("Brust-Schiffrin", "More thiol per gold gives smaller particles", "thiol_to_au", -1),
    ("Brust-Schiffrin", "Less borohydride gives larger particles", "nabh4_to_au", -1),
    ("Biogenic", "A higher temperature gives smaller particles", "temperature_c", -1),
]
THIOL = re.compile(r"thiol|mercapto|tiopronin|glutathione|\bgsh\b|cysteine|\bddt\b|\bmua\b|\bmpa\b", re.I)
THIOL_MASS = [(r"dodecanethiol|\bddt\b", 202.4), (r"mercaptoundecanoic|\bmua\b", 218.4), (r"glutathione|\bgsh\b", 307.3),
              (r"mercaptopropionic|\bmpa\b", 106.1), (r"hexanethiol", 118.2), (r"octadecanethiol", 286.6),
              (r"decanethiol", 174.3), (r"phenylethan", 138.2), (r"tiopronin", 163.2)]


def thiol_to_gold(d):
    """Thiol : gold for the Brust-Schiffrin records, from the same verified amounts as the other ratios."""
    dirs = {tier: (src, out) for src, out, tier in ve.PAIRS if tier == "second"}
    mains = [(src, out) for src, out, tier in ve.PAIRS if tier == "main"]
    ratio = pd.Series(np.nan, index=d.index)
    for i, r in d[d.route.eq("Brust-Schiffrin") & d.au_mmol.notna()].iterrows():
        for src, out in (mains if r.tier == "main" else [dirs["second"]]):
            path = f"{out}/{r.key}.json"
            if not (os.path.exists(path) and os.path.exists(f"{src}/{r.key}.txt")):
                continue
            text = ve.norm(open(f"{src}/{r.key}.txt", encoding="utf-8").read())
            syn = next((s for s in json.load(open(path, encoding="utf-8-sig"))["syntheses"] if str(s.get("id")) == str(r.id)), None)
            total = 0.0
            for g in (syn or {}).get("reagents") or []:
                name = g.get("name") or ""
                if not THIOL.search(name):
                    continue
                _, p = ve.reagent_parts(g, text)
                mass = next((m for rx, m in THIOL_MASS if re.search(rx, name, re.I)), None)
                total += p["mmol"] or (p["vol"] or 0) * (p["conc"] or 0) * 1e-3 or ((p["mass"] or 0) / mass if mass else 0)
            if total:
                ratio[i] = total / r.au_mmol
            break
    return ratio


def spearman(x, y):
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def rule_test(d, col, sign):
    g = d[d[col].notna() & (d[col] > 0)][["key", col, "size_nm"]]
    out = {"records": len(g), "papers": int(g.key.nunique())}
    net = []
    for _, h in g.groupby("key"):
        if h[col].nunique() > 1:
            x, y = h[col].values, h.size_nm.values
            net.append(np.sign(np.subtract.outer(x, x) * np.subtract.outer(y, y)).sum() * sign)
    net = np.array(net)
    out["within_papers"] = {"varied_it": len(net), "expected": int((net > 0).sum()), "opposite": int((net < 0).sum())}
    if (net != 0).any():
        out["within_papers"]["sign_test_p"] = round(float(binomtest(int((net > 0).sum()), int((net != 0).sum())).pvalue), 4)
    if out["papers"] < MIN_PAPERS or g[col].nunique() < 4:
        return {**out, "verdict": "too few data"}
    rng = np.random.default_rng(cm.SEED)
    groups = [h[[col, "size_nm"]].values for _, h in g.groupby("key")]
    boot = []
    for _ in range(BOOT):
        s = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(s[:, 0])) > 1:
            boot.append(spearman(s[:, 0], s[:, 1]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out.update(rho=round(float(spearman(g[col], g.size_nm)), 3), ci95=[round(float(lo), 3), round(float(hi), 3)])
    out["verdict"] = "not shown" if lo <= 0 <= hi else "supported" if np.sign(lo) == sign else "contradicted"
    return out


def rules(tiers):
    d, _ = cm.add_details(cm.load(tiers))
    d["thiol_to_au"] = thiol_to_gold(d)
    d["gold_per_seed_gold"] = (cm.seeded_growth_size(d) / d.seed_diameter_nm) ** 3 - 1
    return [{"route": r, "advice": text, "quantity": col, "expected_sign": s, **rule_test(d[d.route.eq(r)], col, s)}
            for r, text, col, s in RULES]


def forest_weights(Xtr, ytr, Xte, seed):
    """Weight each test record's forest prediction puts on every training record (rows sum to one)."""
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True).fit(Xtr)
    rf = RandomForestRegressor(500, min_samples_leaf=3, random_state=seed, n_jobs=cm.JOBS).fit(imp.transform(Xtr), ytr)
    a, b = rf.apply(imp.transform(Xtr)), rf.apply(imp.transform(Xte))
    w = np.zeros((len(Xte), len(Xtr)))
    for t in range(a.shape[1]):
        same = b[:, [t]] == a[:, t]
        w += same / np.maximum(same.sum(1, keepdims=True), 1)
    return w / a.shape[1]


def paper_weight(keys):
    return 1 / keys.map(keys.value_counts()).values


def chances(d, X, tr, te, seed):
    """For each held-out record and target: the forest's chance of a hit, and whether its route is the suggested one."""
    y = np.log(d.size_nm.values)
    w = forest_weights(X.iloc[tr], y[tr], X.iloc[te], seed)
    hit = np.abs(y[tr][:, None] - np.log(TARGETS)) <= np.log(FACTOR)
    pw, route = paper_weight(d.key.iloc[tr]), d.route.values
    # A route needs MIN_PAPERS known papers to be suggested, so that one lucky paper cannot win a target.
    names = np.array(sorted(set(route[tr])))
    n = np.array([pw[route[tr] == r].sum() for r in names])
    hits = np.array([pw[route[tr] == r] @ hit[route[tr] == r] for r in names])
    share = np.where(n[:, None] >= MIN_PAPERS, hits / n[:, None], -1)
    shrunk = (hits + (pw @ hit) / pw.sum()) / (n[:, None] + 1)
    best = [names[share.argmax(0)], names[shrunk.argmax(0)]]
    return w @ hit, np.array([route[te][:, None] == b for b in best]), best[0]


def one_repeat(args):
    d, X, rep = args
    shuffled = np.random.default_rng(cm.SEED + rep).permutation(d.key.unique())
    groups = d.key.map({k: i for i, k in enumerate(shuffled)}).values
    p, chosen = np.zeros((len(d), len(TARGETS))), np.zeros((2, len(d), len(TARGETS)))
    tops = []
    folds = np.array([i % 5 for i in range(len(shuffled))])[groups]
    for f in range(5):
        te = np.flatnonzero(folds == f)
        p[te], chosen[:, te], best = chances(d, X, np.flatnonzero(folds != f), te, cm.SEED + rep)
        tops.append(best.tolist())
    return p, chosen, tops


def hit_rates(keys, hit, p, chosen, picks):
    """Mean hit rate per target: random protocol, suggested route, forest's top picks (one protocol per paper)."""
    pw = paper_weight(keys)
    rand = (pw @ hit) / pw.sum()
    route = ((pw[:, None] * chosen * hit).sum(0)) / np.maximum((pw[:, None] * chosen).sum(0), 1e-9)
    model = []
    for t in range(hit.shape[1]):
        order = np.argsort(-p[:, t], kind="stable")
        top = order[~keys.iloc[order].duplicated().values][:picks]
        model.append(hit[top, t].mean())
    return np.array([rand, route, model])


def screen_summary(d, p, chosen, picks):
    hit = (np.abs(np.log(d.size_nm.values)[:, None] - np.log(TARGETS)) <= np.log(FACTOR)).astype(float)
    r = hit_rates(d.key, hit, p, chosen, picks)
    rng, by = np.random.default_rng(cm.SEED), {k: np.flatnonzero(d.key.values == k) for k in d.key.unique()}
    names, boot = list(by), []
    for _ in range(BOOT // 4):
        drawn = rng.integers(len(names), size=len(names))
        idx = np.concatenate([by[names[i]] for i in drawn])
        keys = pd.Series(np.repeat(np.arange(len(drawn)), [len(by[names[i]]) for i in drawn]))  # a paper drawn twice counts twice
        boot.append(hit_rates(keys, hit[idx], p[idx], chosen[idx], picks).mean(1))
    boot = np.array(boot)
    ci = lambda v: [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]
    m = r.mean(1)
    return {"papers": int(d.key.nunique()), "records": len(d), "picks": picks,
            "by_target": {str(t): {"random": round(r[0, i], 3), "route": round(r[1, i], 3), "forest": round(r[2, i], 3)}
                          for i, t in enumerate(TARGETS)},
            "mean": {n: {"hit_rate": round(m[i], 3), "ci95": ci(boot[:, i])} for i, n in enumerate(("random", "route", "forest"))},
            "route_minus_random_ci95": ci(boot[:, 1] - boot[:, 0]), "forest_minus_route_ci95": ci(boot[:, 2] - boot[:, 1])}


def defined(tiers=("main",)):
    d = cm.load(tiers)
    d = d[~d.route.isin(cm.UNDESCRIBED)].reset_index(drop=True)
    return d, cm.features(d, sorted(d.route.unique()))


def screen():
    d, X = defined()
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(one_repeat, [(d, X, r) for r in range(5)]))
    p, chosen = sum(r[0] for r in res) / 5, sum(r[1] for r in res) / 5
    out = {"cross_validated": screen_summary(d, p, chosen[0], PICKS), "any_route": screen_summary(d, p, chosen[1], PICKS)}
    tops = np.array([t for r in res for t in r[2]])
    out["cross_validated"]["suggested_route"] = {str(t): dict(zip(*[v.tolist() for v in np.unique(tops[:, i], return_counts=True)]))
                                                 for i, t in enumerate(TARGETS)}
    cut = int(cm.load().year.median())
    tr, te = np.flatnonzero(d.year <= cut), np.flatnonzero(d.year > cut)
    p, chosen, best = chances(d, X, tr, te, cm.SEED)
    out["later_papers"] = {"trained_up_to": cut, **screen_summary(d.iloc[te].reset_index(drop=True), p, chosen[0].astype(float), PICKS // 2),
                           "suggested_route": dict(zip(map(str, TARGETS), best.tolist()))}
    late = d.iloc[te].reset_index(drop=True)
    out["any_route_later_papers"] = screen_summary(late, p, chosen[1].astype(float), PICKS // 2)
    return out


def suggest(target):
    """Routes ranked by how often their published syntheses hit the target, and the closest published protocols."""
    d, _ = defined()
    d["off"] = np.abs(np.log(d.size_nm / target))
    d["w"] = paper_weight(d.key)
    print(f"Target {target:g} nm. A hit is a reported size within a factor of {FACTOR}.\n")
    rows = [(r, (g.w * (g.off <= np.log(FACTOR))).sum() / g.w.sum(), g.key.nunique()) for r, g in d.groupby("route")]
    for r, share, n in sorted(rows, key=lambda x: -x[1]):
        print(f"  {r:26s}{100 * share:4.0f}% of {n} papers" + ("   (few papers)" if n < MIN_PAPERS else ""))
    cols = ["doi", "route", "size_nm", "temperature_c", "time_min", "au_conc_mm", "citrate_to_au", "nabh4_to_au", "seed_diameter_nm"]
    near = d[d.off <= np.log(FACTOR)].assign(stated=d[cols[3:]].notna().sum(axis=1))
    near = near.sort_values(["stated", "off"], ascending=[False, True]).drop_duplicates("key").head(10)
    print("\nPublished protocols that gave this size, most completely described first (blank = not stated):\n")
    print(near[cols].round(2).to_string(index=False, na_rep=""))
    print("\nCheck the cited paper before using a protocol. Nothing here has been tested in a laboratory.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        suggest(float(sys.argv[1]))
    else:
        result = {"hit_factor": FACTOR, "rules_main_tier": rules(("main",)), "rules_both_tiers": rules(("main", "second")), "screen": screen()}
        json.dump(result, open(OUT, "w"), indent=1)
        for k in ("rules_main_tier", "rules_both_tiers"):
            print(k)
            for r in result[k]:
                print(f"  {r['route'][:16]:17s}{r['quantity']:20s} n={r['records']}/{r['papers']} rho={r.get('rho')} {r.get('ci95')} "
                      f"within={r['within_papers']} -> {r['verdict']}")
        print(json.dumps(result["screen"], indent=1))
