"""Does a score track fit once the resume's and the ad's own averages are removed?

Grades and scores are centered by ad and by resume (two-way fixed effects) and then correlated. A score that knows only
the resume, or only the ad, has nothing left after centering. Trained rankers and the language model are scored on test
pairs only; the others also on every pair, which gives narrower intervals. Intervals resample ads."""
import json, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
R = "results/"; D = json.load(open(R + "scores.json")); P = np.array([p[:3] for p in D["pairs"]], float); test = np.array([p[3] for p in D["pairs"]]); every = np.ones(len(test), bool); rng = np.random.default_rng(0)
def center(v, a, r, n=80):
    v = v - v.mean()
    for _ in range(n):
        for g in (a, r): v = v - (np.bincount(g, v) / np.bincount(g))[g]
    return v
def within(s, m, boot=4000):
    _, a = np.unique(P[m, 0], return_inverse=True); _, r = np.unique(P[m, 1], return_inverse=True); g = P[m, 2]; s = np.asarray(s)[m]; x, y = center(s, a, r), center(g, a, r)
    if x.std() < 1e-6 * max(s.std(), 1e-9): return dict(pairs=int(m.sum()), raw=float(np.corrcoef(s, g)[0, 1]), corr=[0., 0., 0.])
    xy, xx, yy = (np.bincount(a, v) for v in (x * y, x * x, y * y)); i = rng.integers(0, a.max() + 1, (boot, a.max() + 1)); b = xy[i].sum(1) / np.sqrt(xx[i].sum(1) * yy[i].sum(1))
    return dict(pairs=int(m.sum()), raw=float(np.corrcoef(s, g)[0, 1]), corr=[float(xy.sum() / np.sqrt(xx.sum() * yy.sum())), *np.percentile(b, [2.5, 97.5]).tolist()])
T = json.load(open("data/resume/pairs.json")); v = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english").fit(T["resumes"] + T["ads"]); S = (v.transform(T["ads"]) @ v.transform(T["resumes"]).T).toarray(); ai, ri = P[:, 0].astype(int), P[:, 1].astype(int)
out = {"test": {}, "all": {}}; D["scores"]["word overlap"] = S[ai, ri]
for n, s in D["scores"].items():
    out["test"][n] = within(s, test)
    if n not in ("llm", "resume prior (no ad)") and "fit model" not in n: out["all"][n] = within(s, every)
# Control: give every ad the text of another ad. Nothing should be left.
out["shuffled_ads"] = [within(S[rng.permutation(len(S))][ai, ri], every, 10)["corr"][0] for _ in range(20)]
for k in ("test", "all"):
    for n, r in out[k].items(): print(f"{k:5} {n:28} {r['pairs']:5} pairs  plain {r['raw']:+.3f}  within {r['corr'][0]:+.3f} [{r['corr'][1]:+.3f}, {r['corr'][2]:+.3f}]")
print("shuffled ads, range", round(min(out["shuffled_ads"]), 3), round(max(out["shuffled_ads"]), 3)); json.dump(out, open(R + "within.json", "w"), indent=1)
