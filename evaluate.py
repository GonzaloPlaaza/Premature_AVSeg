"""Dice and clDice (artery / vein / vessel) of predicted label maps against the manual annotations, at native resolution.

Predictions are read from <pred_root>/<method>/labels/<name>.png (written by inference.py / baselines/*).
Class masks (identical for GT and predictions of every method): artery = {artery, crossing}, vein = {vein, crossing},
vessel = any vessel; uncertain pixels of the annotation (white) are removed from both. Classes absent from the GT of an
image are skipped (NaN).

If the set has a `group` (patient / infant) column, statistics are also computed at group level (mean over the images of each
group, which are not independent) and every method is compared with --ref by a paired two-sided Wilcoxon signed-rank test
over groups (Holm-corrected within each class and metric).

Datasets:
    --dataset irop                 the 100 i-ROP images (needs the out-of-fold or any predictions for all of them)
    --csv my_set.csv               columns name,image,annotation[,group]; annotation = colour-coded PNG (see premature_av/data.py)

Example:
    python evaluate.py --dataset irop --pred_root predictions --methods ours_oof automorph retsam ocularnet --ref ours_oof --out results/irop
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

from premature_av.data import csv_records, irop_records, load_label
from premature_av.metrics import EVAL_CLASSES, av_scores


def score(job):
    method, rec, pred_path = job
    gt = load_label(rec["annotation"])
    pred = np.asarray(Image.open(pred_path))
    assert pred.shape == gt.shape, f"{method}/{rec['name']}: prediction {pred.shape} vs annotation {gt.shape}"
    return dict(method=method, name=rec["name"], group=rec.get("group", rec["name"]), **av_scores(gt, pred))


def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty_like(p), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["irop"], default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--pred_root", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ref", default=None, help="reference method for the Wilcoxon tests (default: first of --methods)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--images_dir", default="data/irop")
    ap.add_argument("--annotations_dir", default="irop_annotations")
    ap.add_argument("--splits", default="splits/irop_5fold.csv")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ref = a.ref or a.methods[0]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.csv:
        recs = csv_records(a.csv)
        assert all("annotation" in r for r in recs), "the CSV needs an `annotation` column"
    else:
        recs = irop_records(a.splits, a.images_dir, a.annotations_dir)

    jobs = []
    for m in a.methods:
        have = [(m, r, Path(a.pred_root) / m / "labels" / f"{r['name']}.png") for r in recs]
        miss = sum(not j[2].exists() for j in have)
        if miss:
            print(f"WARNING {m}: {miss}/{len(recs)} predictions missing, method skipped"); continue
        jobs += have
    with Pool(a.workers) as pool:
        rows = pool.map(score, jobs, chunksize=4)
    pi = pd.DataFrame(rows)
    pi.to_csv(out / "per_image.csv", index=False)
    methods = [m for m in a.methods if m in set(pi.method)]

    long = pi.melt(id_vars=["method", "name", "group"], var_name="metric_cls", value_name="value")
    long[["metric", "cls"]] = long.metric_cls.str.split("_", n=1, expand=True)
    pg = long.groupby(["method", "group", "metric", "cls"], as_index=False).value.mean()
    pg.to_csv(out / "per_group.csv", index=False)

    def summarise(df, by):
        s = df.groupby(["method", "metric", "cls"]).value.agg(n="count", mean="mean", sd="std").reset_index()
        s["fmt"] = s["mean"].map("{:.3f}".format) + " ± " + s["sd"].map("{:.3f}".format)
        s.to_csv(out / f"summary_{by}.csv", index=False)
        cols = [(m, c) for m in ("dice", "cldice") for c in EVAL_CLASSES]
        t = s.pivot(index="method", columns=["metric", "cls"], values="fmt").reindex(columns=cols).reindex(methods)
        return int(s.n.max()), t

    md = []
    n, t = summarise(long, "image"); md += [f"## Image level (n = {n})\n", t.to_markdown(), ""]
    if pi.group.nunique() < len(pi.name.unique()):
        n, t = summarise(pg, "group"); md += [f"## Group (patient) level (n = {n})\n", t.to_markdown(), ""]
        wx = []
        for (c, met), g in pg.groupby(["cls", "metric"]):
            w = g.pivot(index="group", columns="method", values="value")
            if ref not in w:
                continue
            for m in [x for x in methods if x != ref and x in w]:
                pr = w[[ref, m]].dropna()
                if len(pr) > 1 and (pr[ref] - pr[m]).abs().sum() > 0:
                    wx.append(dict(cls=c, metric=met, ref=ref, other=m, n_groups=len(pr), median_diff=float((pr[ref] - pr[m]).median()),
                                   p=wilcoxon(pr[ref], pr[m]).pvalue))
        if wx:
            wx = pd.DataFrame(wx)
            wx["p_holm"] = holm(wx.p)
            wx.to_csv(out / "wilcoxon_group.csv", index=False)
            cols = [(m, c) for m in ("dice", "cldice") for c in EVAL_CLASSES]
            wx["v"] = wx.median_diff.map("{:+.3f}".format) + " (p=" + wx.p_holm.map("{:.1e}".format) + ")"
            md += [f"### Paired Wilcoxon over groups, {ref} minus other (median difference, Holm-adjusted p)\n",
                   wx.pivot(index="other", columns=["metric", "cls"], values="v").reindex(columns=cols).to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
