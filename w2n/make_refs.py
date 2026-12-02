"""Make refs.csv from a sentence list and the videos you recorded IN THAT ORDER (no renaming needed).

  python make_refs.py --sentences ~/clips/sentences_20.txt --videos ~/clips --out ~/clips/refs.csv
Videos are matched to sentences by recording time (oldest first). It prints the pairing; check it, then run prep_videos.py.
"""
import argparse, csv, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--sentences", required=True)
ap.add_argument("--videos", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
sents = [l.strip() for l in open(os.path.expanduser(a.sentences), encoding="utf-8") if l.strip()]
d = os.path.expanduser(a.videos)
vids = sorted((f for f in os.listdir(d) if f.lower().endswith((".mov", ".mp4", ".m4v"))),
              key=lambda f: os.stat(os.path.join(d, f)).st_mtime)
if len(vids) != len(sents):
    sys.exit("%d videos but %d sentences. Record one video per sentence (retakes: delete the bad ones) or edit the list." % (len(vids), len(sents)))
with open(os.path.expanduser(a.out), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file", "text"])
    for v, s in zip(vids, sents):
        w.writerow([v, s])
        print("%-28s %s" % (v, s))
print("\nwrote", a.out)
