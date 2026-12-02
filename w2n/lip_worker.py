"""Runs INSIDE the lip-reading environment, from the folder of the VSR repo
(github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages). Do not run it by hand: lipread.py starts it.
Reads a JSONL manifest (id, video), writes {id: text}. Uses only the standard library + the repo's own code.
Exit code 3 = could not import the repo's pipeline (lipread.py then falls back to calling infer.py per clip)."""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--detector", default="mediapipe")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

sys.path.insert(0, os.getcwd())
try:
    import torch
    from pipelines.pipeline import InferencePipeline
except Exception:
    print("IMPORT_FAIL")
    traceback.print_exc()
    sys.exit(3)

rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
rows = [r for r in rows if r.get("video")]
if a.limit:
    rows = rows[:a.limit]
out = json.load(open(a.out)) if os.path.exists(a.out) else {}
dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
print("lip model on", dev, flush=True)
pipe = InferencePipeline(a.config, device=dev, detector=a.detector, face_track=True)
for i, r in enumerate(rows, 1):
    if r["id"] in out:
        continue
    t0 = time.time()
    try:
        out[r["id"]] = str(pipe(r["video"])).strip()
    except Exception as e:
        print("   FAILED on", r["video"], repr(e)[:200], flush=True)
        out[r["id"]] = ""
    print("[%d/%d] %.1fs  %s" % (i, len(rows), time.time() - t0, out[r["id"]][:80]), flush=True)
    if i % 3 == 0:
        json.dump(out, open(a.out, "w"), indent=1)
json.dump(out, open(a.out, "w"), indent=1)
print("DONE")
