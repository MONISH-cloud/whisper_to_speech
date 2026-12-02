"""Lip reading (video only, no audio is used) with the open VSR model, run in its own Python environment.

  python lipread.py --manifest ~/mac_w2n/work/data/own/manifest.jsonl --out ~/mac_w2n/work/hyps/lips.json

Set up the lip environment once with ./setup_lips.sh  (needs Python 3.8 through uv, plus two model downloads).
Output {id: lip transcript}. Lip-only text is rough (many wrong words) - it is used as EVIDENCE for fusion,
never as the answer.  Score it alone too:  python score.py --manifest ... --hyps hyps/lips.json
"""
import argparse, json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, read_json, write_json, WORK


def cli_fallback(py, repo, cfg, detector, rows, out_path, out):
    for i, r in enumerate(rows, 1):
        if r["id"] in out:
            continue
        p = subprocess.run([py, "infer.py", "config_filename=" + cfg, "data_filename=" + r["video"], "detector=" + detector],
                           cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = [l for l in p.stdout.splitlines() if l.strip()]
        hit = [l for l in lines if l.lower().startswith("hyp")]
        text = re.sub(r"^hyp\s*[:=]\s*", "", hit[-1], flags=re.I) if hit else (lines[-1] if lines else "")
        if p.returncode != 0:
            print("   infer.py failed for", r["video"], "\n   ", "\n    ".join(lines[-6:]))
            text = ""
        out[r["id"]] = text.strip()
        print("[%d/%d] %s" % (i, len(rows), text[:80]), flush=True)
        write_json(out_path, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=os.path.join(WORK, "vsr"))
    ap.add_argument("--python", default=os.path.join(WORK, "lipenv", "bin", "python"))
    ap.add_argument("--config", default="configs/LRS3_V_WER19.1.ini", help="a file from <repo>/configs (ls it!)")
    ap.add_argument("--detector", default="mediapipe")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.manifest, a.out = os.path.abspath(a.manifest), os.path.abspath(a.out)   # the worker runs from inside the repo

    for p, hint in ((a.repo, "run ./setup_lips.sh first"), (a.python, "run ./setup_lips.sh first")):
        if not os.path.exists(p):
            sys.exit("missing %s  (%s)" % (p, hint))
    if not os.path.exists(os.path.join(a.repo, a.config)):
        sys.exit("config not found: %s\nAvailable configs:\n  %s" % (os.path.join(a.repo, a.config),
                 "\n  ".join(sorted(os.listdir(os.path.join(a.repo, "configs"))))))
    rows = [r for r in read_jsonl(a.manifest) if r.get("video")]
    if a.limit:
        rows = rows[:a.limit]
    if not rows:
        sys.exit("manifest has no 'video' entries (build it with prep_videos.py)")
    here = os.path.dirname(os.path.abspath(__file__))
    worker = os.path.join(here, "lip_worker.py")
    cmd = [a.python, worker, "--config", a.config, "--manifest", a.manifest, "--out", a.out,
           "--detector", a.detector] + (["--limit", str(a.limit)] if a.limit else [])
    rc = subprocess.call(cmd, cwd=a.repo)
    if rc == 3:
        print("\nworker could not import the repo pipeline -> trying infer.py per clip (slower)")
        cli_fallback(a.python, a.repo, a.config, a.detector, rows, a.out, read_json(a.out, {}))
    elif rc != 0:
        sys.exit("lip worker failed (exit %d). Scroll up for the first error and send it to me." % rc)


if __name__ == "__main__":
    main()
