"""Turn the wSPIRE folder into train/val/test manifests (speaker-disjoint), with the beep tones cut off.

First look at your folder:      python prep_wspire.py --root /path/to/wSPIRE --probe
Then build the manifests:       python prep_wspire.py --root /path/to/wSPIRE --out ~/mac_w2n/work/data/wspire --devices Headset

File name pattern:  ID06_006_F_Whisper_Headset_11.wav   (speaker, set, gender, mode, device, sentence)
Sentence text comes from the .lab file next to the audio (words between silences). If the .lab files only hold
phones or no words, give a sentence list with --text-file (one MOCHA-TIMIT sentence per line, 450 lines;
set N sentence M is line (N-1)*50+M) and CHECK three clips by ear first.
"""
import argparse, os, random, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_wav, save_wav, write_jsonl, SR, WORK

NAME = re.compile(r"^ID(\d+)_(\d+)_([MF])_(Neutral|Whisper)_([A-Za-z0-9]+)_(\d+)$", re.I)
SILENCE = {"sil", "sp", "silence", "pau", "spn", "noise", "h#", "#", "breath", "tone", "beep", "<sil>", "<sp>", "<noise>",
           "noi", "snoi", "pnoi"}   # wSPIRE's breath/noise marks: they leaked into training text once


def parse_lab(path, dur):
    """-> list of (start_s, end_s, label). Handles 'start end label' with seconds, ms or 100 ns units."""
    rows = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        t = line.strip().split()
        if not t:
            continue
        nums = []
        for tok in t[:2]:
            try:
                nums.append(float(tok))
            except ValueError:
                break
        label = " ".join(t[len(nums):]) if nums else " ".join(t)
        rows.append((nums, label))
    if not rows:
        return []
    ends = [n[1] for n, _ in rows if len(n) == 2]
    scale = 1.0
    if ends and dur > 0:
        ratio = max(ends) / dur
        scale = 1e-7 if ratio > 5000 else (1e-3 if ratio > 50 else 1.0)
    out = []
    for nums, label in rows:
        if len(nums) == 2:
            out.append((nums[0] * scale, nums[1] * scale, label))
        else:
            out.append((None, None, label))
    return out


def words_from_lab(lab):
    ws, times = [], []
    for s, e, lab_ in lab:
        l = lab_.strip()
        if not l or l.lower() in SILENCE or l.lower().startswith(("tone", "beep", "<")):
            continue
        if not re.search(r"[A-Za-z]", l):
            continue
        ws.append(l.strip(".,;:!?\"").lower())
        if s is not None:
            times.append((s, e))
    return ws, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="wSPIRE folder (searched recursively)")
    ap.add_argument("--out", default=os.path.join(WORK, "data", "wspire"))
    ap.add_argument("--devices", default="Headset", help="comma list, e.g. Headset,iPhone  or 'all'")
    ap.add_argument("--modes", default="Whisper,Neutral")
    ap.add_argument("--test-speakers", type=int, default=8)
    ap.add_argument("--val-speakers", type=int, default=4)
    ap.add_argument("--max-per-speaker", type=int, default=0, help="0 = all")
    ap.add_argument("--text-file", default=None, help="MOCHA-TIMIT sentences, one per line (450)")
    ap.add_argument("--probe", action="store_true", help="only show what is in the folder")
    ap.add_argument("--pad", type=float, nargs=2, default=[0.20, 0.30], help="seconds kept before/after the speech")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    wavs, labs = {}, {}
    for d, _, fs in os.walk(a.root):
        for f in fs:
            stem, ext = os.path.splitext(f)
            if ext.lower() == ".wav":
                wavs[stem] = os.path.join(d, f)
            elif ext.lower() == ".lab":
                labs[stem] = os.path.join(d, f)
    print("found %d wav and %d lab files under %s" % (len(wavs), len(labs), a.root))
    parsed = {s: NAME.match(s) for s in wavs}
    ok = {s: m for s, m in parsed.items() if m}
    print("names matching the wSPIRE pattern:", len(ok), "| not matching:", len(wavs) - len(ok))
    if ok:
        from collections import Counter
        print("modes  :", dict(Counter(m.group(4).capitalize() for m in ok.values())))
        print("devices:", dict(Counter(m.group(5) for m in ok.values())))
        print("speakers:", len({m.group(1) for m in ok.values()}))
    if a.probe or not ok:
        for s in list(ok)[:3]:
            print("\n--- example:", s)
            lp = labs.get(s)
            print("lab file:", lp)
            if lp:
                print(open(lp, errors="ignore").read()[:600])
        if not ok:
            print("No file names matched. Show me 10 names:", list(wavs)[:10])
        return

    devs = None if a.devices.lower() == "all" else {d.strip().lower() for d in a.devices.split(",")}
    modes = {m.strip().lower() for m in a.modes.split(",")}
    sentences = None
    if a.text_file:
        sentences = [l.strip() for l in open(a.text_file, encoding="utf-8") if l.strip()]
        print("sentence list:", len(sentences), "lines")

    rows, per_spk, skipped = [], {}, {"no_text": 0, "no_lab": 0}
    for stem, m in sorted(ok.items()):
        spk, st, gender, mode, dev, num = m.group(1), int(m.group(2)), m.group(3).upper(), m.group(4).capitalize(), m.group(5), int(m.group(6))
        if mode.lower() not in modes or (devs and dev.lower() not in devs):
            continue
        if a.max_per_speaker and per_spk.get((spk, mode), 0) >= a.max_per_speaker:
            continue
        x = load_wav(wavs[stem])
        dur = len(x) / SR
        text, t0, t1 = "", 0.0, dur
        lp = labs.get(stem)
        if lp:
            lab = parse_lab(lp, dur)
            ws, times = words_from_lab(lab)
            if ws:
                text = " ".join(ws)
            if times:
                t0, t1 = max(0.0, times[0][0] - a.pad[0]), min(dur, times[-1][1] + a.pad[1])
        else:
            skipped["no_lab"] += 1
        if sentences:
            idx = (st - 1) * 50 + (num - 1)
            if 0 <= idx < len(sentences):
                text = sentences[idx]          # an explicit sentence list wins over the .lab words
        if not text:
            skipped["no_text"] += 1
            continue
        seg = x[int(t0 * SR): int(t1 * SR)]
        if len(seg) < 0.3 * SR:
            continue
        outp = os.path.join(a.out, "audio", stem + ".wav")
        save_wav(outp, seg, SR)
        rows.append({"id": stem, "audio": outp, "text": text, "speaker": spk, "set": st, "sent": num,
                     "gender": gender, "mode": mode, "device": dev, "dur": round(len(seg) / SR, 2)})
        per_spk[(spk, mode)] = per_spk.get((spk, mode), 0) + 1
        if len(rows) % 200 == 0:
            print("prepared", len(rows), flush=True)

    print("prepared %d clips | skipped: %s" % (len(rows), skipped))
    if not rows:
        sys.exit("Nothing prepared. Run with --probe and show me the output.")

    spks = sorted({r["speaker"] for r in rows})
    random.Random(a.seed).shuffle(spks)
    test = set(spks[: a.test_speakers])
    val = set(spks[a.test_speakers: a.test_speakers + a.val_speakers])
    for r in rows:
        r["split"] = "test" if r["speaker"] in test else ("val" if r["speaker"] in val else "train")
    for sp in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == sp]
        write_jsonl(os.path.join(a.out, sp + ".jsonl"), part)
        print("%-5s %5d clips, %2d speakers" % (sp, len(part), len({r["speaker"] for r in part})))
    write_jsonl(os.path.join(a.out, "all.jsonl"), rows)
    print("\nFIRST 5 TEXTS (check these against what is actually said!):")
    for r in rows[:5]:
        print(" ", r["id"], "->", r["text"])


if __name__ == "__main__":
    main()
