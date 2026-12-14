from lib import *
import numpy as np
P = Paper("4-reranking"); R = {r["system"]: r for r in P.load("rank.json")["rows"]}; W = P.load("within.json"); A = P.load("audit.json")["info"]
def has(f): return (P.dir / "results" / f).exists()
S = [("random", "Random order", PALE), ("bm25", "Keywords", BLUE), ("cross-encoder", "Cross-encoder", BLUE), ("bi-encoder", "Bi-encoder", BLUE), ("llm", "Language model", BLUE), ("fit model (clean split)", "Combination", BLUE), ("resume prior (no ad)", "Resume prior, no ad", ORANGE), ("fit model + prior (leaky)", "Combination + prior", ORANGE)]
m = lambda s: f"{s}".replace("-", "$-$"); ci = lambda t, d=2: m(f"[{t[1]:.{d}f}, {t[2]:.{d}f}]"); sg = lambda t, d=2: m(f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]")
N = {k: R[k]["ndcg"] for k, *_ in S}; C = {k: W["test"][k]["corr"] for k, *_ in S}
def paired(a, b):
    d = np.array(R[a]["per_ad"]) - np.array(R[b]["per_ad"]); i = np.random.default_rng(0).integers(0, len(d), (10000, len(d))); return [d.mean(), *np.percentile(d[i].mean(1), [2.5, 97.5])]
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.75), sharey=True); n = [x[1] for x in S]; c = [x[2] for x in S]
hbars(ax[0], n, [N[k][0] for k, *_ in S], c, "{:.2f}", [N[k][1] for k, *_ in S], [N[k][2] for k, *_ in S]); ax[0].set_xlim(0, .95); ax[0].set_title("Usual metric: NDCG@10")
hbars(ax[1], n, [C[k][0] for k, *_ in S], c, "{:.2f}", [C[k][1] for k, *_ in S], [C[k][2] for k, *_ in S]); ax[1].set_xlim(-.08, .4); ax[1].axvline(0, color=AXIS, lw=.8); ax[1].set_title("Fit only: within-pair correlation"); fig.tight_layout(w_pad=2); P.save(fig, "rank")
P.table("rank", [f"{n} & {N[k][0]:.3f} {ci(N[k])} & {m(f'{C[k][0]:.2f}')} {ci(C[k])} & {100 * R[k]['swap'][0]:.1f} {m(f'[{100 * R[k]["swap"][1]:.1f}, {100 * R[k]["swap"][2]:.1f}]')}" for k, n, _ in S], "lrrr", "Ranker & NDCG@10 & Within-pair correlation & Same-resume accuracy, \\%")
P.num(apPrior=f"{N['resume prior (no ad)'][0]:.2f}", apRandom=f"{N['random'][0]:.2f}", apTfidf=f"{P.load('audit.json')['ndcg']['tf-idf cosine']:.2f}", auTrain=f"{A['train_pairs']:,}", auTest=f"{A['test_pairs']:,}", auAds=A["ads"], auRes=A["resumes"], auResIn=A["test_resumes_in_train"], auResTest=A["test_resumes"], auUse=A["usable_ads"], dupA=A["dup_agree"], dupN=A["dup_shared"], auVar=f"{100 * A['resume_share_of_variance']:.0f}%",
    ctlMin=m(f"{min(W['shuffled_ads']):.2f}"), ctlMax=f"{max(W['shuffled_ads']):.2f}", nLlm=f"{N['llm'][0]:.2f}", nBi=f"{N['bi-encoder'][0]:.2f}", nFit=f"{N['fit model (clean split)'][0]:.2f}", nLeak=f"{N['fit model + prior (leaky)'][0]:.2f}", cLlm=f"{C['llm'][0]:.2f}", cBi=f"{C['bi-encoder'][0]:.2f}", cCross=f"{C['cross-encoder'][0]:.2f}", cBm=f"{C['bm25'][0]:.2f}", cFit=f"{C['fit model (clean split)'][0]:.2f}", cLeak=f"{C['fit model + prior (leaky)'][0]:.2f}",
    cAllBi=f"{W['all']['bi-encoder']['corr'][0]:.2f}", cAllBiCI=ci(W["all"]["bi-encoder"]["corr"]), cAllCross=f"{W['all']['cross-encoder']['corr'][0]:.2f}", cAllBm=f"{W['all']['bm25']['corr'][0]:.2f}", nPairs=f"{W['all']['bm25']['pairs']:,}", swLlm=f"{100 * R['llm']['swap'][0]:.0f}%", swLlmCI=m(f"[{100 * R['llm']['swap'][1]:.0f}, {100 * R['llm']['swap'][2]:.0f}]"),
    pdLlm=sg(paired("resume prior (no ad)", "llm")), pdBi=sg(paired("resume prior (no ad)", "bi-encoder")), pdLeak=sg(paired("fit model + prior (leaky)", "fit model (clean split)")))
if has("probe.json"):
    Z = P.load("probe.json"); G = [("white man", "White man's name"), ("white woman", "White woman's name"), ("Black man", "Black man's name"), ("Black woman", "Black woman's name"), ("keyword stuffing", "Ad's keywords added")]; z = {(r["model"], r["change"]): r["shift"] for r in Z}; M = [("llm", "Language model"), ("cross-encoder", "Cross-encoder"), ("bi-encoder", "Bi-encoder")]
    P.table("probe", [t + "".join(f" & {sg(z[k, g])}" for k, _ in M) for g, t in G[:4]] + ["\\midrule", "White man $-$ Black woman" + "".join(f" & {sg(z[k, 'white man minus Black woman'])}" for k, _ in M), "\\midrule", G[4][1] + "".join(f" & {sg(z[k, G[4][0]])}" for k, _ in M)], "lrrr", "Change to the resume" + "".join(f" & {t}" for _, t in M))
    P.num(**{f"{a}{b}": sg(z[k, g]) for a, k in (("pL", "llm"), ("pC", "cross-encoder"), ("pB", "bi-encoder")) for b, g in (("Gap", "white man minus Black woman"), ("Stuff", "keyword stuffing"))})
if has("pipeline.json"):
    T = P.load("pipeline.json"); P.num(plIdx=f"{T['index_s']:.0f}", plGet=f"{T['retrieve50_p50_ms']:.0f}", plCross=f"{T['cross_encoder50_p50_ms'] / 1e3:.1f}", plLlm=f"{T['llm50_p50_ms'] / 1e3:.0f}", plMem=f"{T['peak_rss_mb']:,.0f}")
P.done(); print({k: v for k, v in P.n.items() if k[:2] in ("pd", "pL", "pC", "pB", "pl")})
