"""Score one or more hypothesis files against a manifest, with an honest confidence interval.

  python score.py --manifest test.jsonl --hyps hyps/a.json hyps/b.json [--by mode|device|speaker]

With 2+ files it also prints a paired bootstrap for (first - other) CER: if the 95% interval includes 0,
do not claim a difference.  Clips missing from ANY file are dropped so all systems are scored on the same clips.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, read_json, clip_errors, get_normalizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hyps", nargs="+", required=True)
    ap.add_argument("--by", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    rows = [r for r in read_jsonl(a.manifest) if r.get("text")]
    H = {os.path.basename(p): read_json(p, {}) for p in a.hyps}
    rows = [r for r in rows if all(r["id"] in h for h in H.values())]
    print("clips scored by all systems:", len(rows), "| normaliser:", get_normalizer()[1])
    if not rows:
        sys.exit("no overlapping clips")
    groups = {"all": rows}
    if a.by:
        for r in rows:
            groups.setdefault(str(r.get(a.by, "?")), []).append(r)
    E = {n: np.array([clip_errors(r["text"], h[r["id"]]) for r in rows], dtype=float) for n, h in H.items()}
    idx = {r["id"]: i for i, r in enumerate(rows)}
    print("\n%-28s %-12s %5s %8s %8s" % ("system", "group", "n", "WER %", "CER %"))
    for g, rs in groups.items():
        ii = [idx[r["id"]] for r in rs]
        for n, e in E.items():
            s = e[ii].sum(0)
            print("%-28s %-12s %5d %8.1f %8.1f" % (n[:28], g[:12], len(ii), 100 * s[0] / max(s[1], 1), 100 * s[2] / max(s[3], 1)))
    names = list(E)
    if len(names) > 1:
        rng = np.random.RandomState(0)
        n = len(rows)
        print("\nPaired bootstrap of CER difference (%s minus other), 95%% interval, %d resamples:" % (names[0], a.boot))
        for o in names[1:]:
            d = []
            for _ in range(a.boot):
                b = rng.randint(0, n, n)
                x, y = E[names[0]][b], E[o][b]
                d.append(100 * x[:, 2].sum() / max(x[:, 3].sum(), 1) - 100 * y[:, 2].sum() / max(y[:, 3].sum(), 1))
            lo, hi = np.percentile(d, [2.5, 97.5])
            verdict = "first is better" if hi < 0 else ("other is better" if lo > 0 else "NO clear difference")
            print("  vs %-24s %+.1f  [%+.1f, %+.1f]  -> %s" % (o[:24], np.mean(d), lo, hi, verdict))


if __name__ == "__main__":
    main()
