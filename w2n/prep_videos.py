"""Make a manifest from your own videos (or GRID clips): extracts 16 kHz audio, optional synthetic whisper.

  python prep_videos.py --videos ~/clips --refs refs.csv --out ~/mac_w2n/work/data/own --speaker monish
  refs.csv has two columns:  file,text      (file = video file name, e.g. take01.mp4)

Add --synth-whisper to ALSO write a synthetic-whisper copy of every clip (label it 'synthetic' in the paper),
and --snr 10 to add noise to that copy.  Video files are not changed; the manifest points at them.
"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_wav, save_wav, write_jsonl, read_jsonl, SR
from make_whisper import to_whisper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speaker", default="spk")
    ap.add_argument("--mode", default="Whisper", help="what the audio is: Whisper or Neutral (label only)")
    ap.add_argument("--synth-whisper", action="store_true")
    ap.add_argument("--snr", type=float, default=None)
    a = ap.parse_args()

    refs = {}
    for r in csv.DictReader(open(a.refs, encoding="utf-8")):
        refs[os.path.basename(r["file"])] = r["text"]
    rows, miss = [], 0
    for f, text in refs.items():
        vp = os.path.abspath(os.path.expanduser(os.path.join(a.videos, f)))
        if not os.path.exists(vp):
            miss += 1
            continue
        stem = a.speaker + "_" + os.path.splitext(f)[0]      # speaker in the name: different people can reuse file names
        x = load_wav(vp)
        outp = os.path.join(a.out, "audio", stem + ".wav")
        save_wav(outp, x)
        rows.append({"id": stem, "audio": outp, "video": vp, "text": text,
                     "speaker": a.speaker, "mode": a.mode, "device": "own", "dur": round(len(x) / SR, 2), "split": "test"})
        if a.synth_whisper:
            y = to_whisper(x.astype("float64"), SR, a.snr)
            sp = os.path.join(a.out, "audio_synth", stem + ".wav")
            save_wav(sp, y)
            rows.append({"id": stem + "_synth", "audio": sp, "video": vp, "text": text,
                         "speaker": a.speaker, "mode": "SyntheticWhisper", "device": "own", "dur": round(len(y) / SR, 2), "split": "test"})
    mp = os.path.join(a.out, "manifest.jsonl")
    old = [r for r in (read_jsonl(mp) if os.path.exists(mp) else []) if r.get("speaker") != a.speaker]
    write_jsonl(mp, old + rows)          # other speakers already in the manifest are kept
    print("wrote %d rows for '%s' (%d listed files missing); manifest now has %d rows from %d speakers -> %s" %
          (len(rows), a.speaker, miss, len(old) + len(rows), len({r["speaker"] for r in old + rows}), mp))


if __name__ == "__main__":
    main()
