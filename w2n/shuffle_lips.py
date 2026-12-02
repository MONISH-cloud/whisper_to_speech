"""Make the WRONG-LIPS control file: every clip gets the lip transcript of another clip with a different true sentence.

  python shuffle_lips.py --manifest M.jsonl --lips hyps/lips.json --out hyps/lips_wrong.json
Then repeat every step that uses lips (the lip-hint recognition pass AND the fusion) with lips_wrong.json.
If the results with wrong lips are as good as with real lips, the lips are not what is helping.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, read_json, write_json, wrong_lip_ids

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--lips", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
L = read_json(a.lips, {})
rows = [r for r in read_jsonl(a.manifest) if r["id"] in L]
wl = wrong_lip_ids(rows)
write_json(a.out, {r["id"]: L[wl[r["id"]]] for r in rows})
print("wrote %d wrong-lip transcripts -> %s" % (len(rows), a.out))
