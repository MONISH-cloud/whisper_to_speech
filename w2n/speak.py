"""Text -> normal speech with Kokoro (one fixed voice). Works on the Mac CPU (fast enough, ~0.5 s per short sentence).

  python speak.py --sentence "Pull the lever down slowly." --out hello.wav
  python speak.py --text hyps/fused.json --outdir ~/mac_w2n/work/speech/fused       # JSON {id: text}
Resumable. 24 kHz wav files.
"""
import argparse, os, sys, time
import numpy as np
from scipy.io import wavfile

_pipe = None


def synth(text, voice="af_heart", speed=1.0):
    global _pipe
    if _pipe is None:
        from kokoro import KPipeline
        _pipe = KPipeline(lang_code="a")
    parts = []
    for item in _pipe(text, voice=voice, speed=speed):
        au = item[2] if isinstance(item, tuple) else item.audio
        if au is not None:
            parts.append(au.detach().cpu().numpy() if hasattr(au, "detach") else np.asarray(au))
    if not parts:
        return None
    return np.concatenate(parts)


def write24(path, x):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wavfile.write(path, 24000, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentence")
    ap.add_argument("--out")
    ap.add_argument("--text", help="JSON {id: text}")
    ap.add_argument("--outdir")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    if a.sentence:
        x = synth(a.sentence, a.voice, a.speed)
        write24(a.out or "spoken.wav", x)
        print("wrote", a.out or "spoken.wav")
        return
    import json
    texts = json.load(open(a.text))
    for i, (k, t) in enumerate(texts.items(), 1):
        out = os.path.join(a.outdir, os.path.splitext(os.path.basename(k))[0] + ".wav")
        if os.path.exists(out) or not (t or "").strip():
            continue
        t0 = time.time()
        x = synth(t.strip(), a.voice, a.speed)
        if x is not None:
            write24(out, x)
        print("[%d/%d] %.1fs %s <- %s" % (i, len(texts), time.time() - t0, os.path.basename(out), t[:60]), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
