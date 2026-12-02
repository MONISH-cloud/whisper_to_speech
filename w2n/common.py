"""Shared helpers: audio I/O through ffmpeg, text normalising, WER/CER, JSON/JSONL, guards.
Only needs numpy + scipy (whisper-normalizer is optional but recommended)."""
import json, os, re, subprocess, sys, time
import numpy as np
from scipy.io import wavfile

SR = 16000
# workspace (Python envs, models, data, results, private .env): <project>/work unless W2N_HOME says otherwise
WORK = os.environ.get("W2N_HOME") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")


# ---------------------------------------------------------------- files
def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_json(path, default=None):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- audio
def need_ffmpeg():
    from shutil import which
    if not which("ffmpeg"):
        sys.exit("ffmpeg not found. Install it with:  brew install ffmpeg")


def load_wav(path, sr=SR):
    """Any audio/video file -> float32 mono array at `sr` (uses ffmpeg, never reads the keyboard)."""
    need_ffmpeg()
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError("ffmpeg could not read %s: %s" % (path, p.stderr.decode(errors="ignore")[:300]))
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def save_wav(path, x, sr=SR, peak=0.9):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    x = np.asarray(x, dtype=np.float32)
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak and m > 0:
        x = x / m * peak
    wavfile.write(path, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def enhance_audio(x, sr=SR, strength=1.0, floor=0.15):
    """Light noise reduction (spectral subtraction): high-pass 70 Hz, estimate noise per frequency from the quietest 15% of
    frames, shrink bins that are mostly noise. An EXPERIMENT - keep it only if score.py shows it helps."""
    from scipy.signal import stft, istft, butter, sosfilt
    from scipy.ndimage import uniform_filter1d
    x = sosfilt(butter(2, 70 / (sr / 2), "high", output="sos"), np.asarray(x, dtype=np.float64))
    _, _, Z = stft(x, sr, nperseg=512, noverlap=384)
    P = np.abs(Z) ** 2
    noise = np.percentile(P, 15, axis=1, keepdims=True)
    gain = np.sqrt(np.maximum(1 - strength * noise / (P + 1e-12), floor))
    gain = uniform_filter1d(gain, size=3, axis=1)
    _, y = istft(Z * gain, sr, nperseg=512, noverlap=384)
    y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
    return peak_norm(y.astype(np.float32))


def peak_norm(x, peak=0.9):
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return x / m * peak if m > 0 else x


# ---------------------------------------------------------------- text
_norm = None
_norm_name = None


def get_normalizer():
    """Whisper's English normaliser when available, else a plain fallback. Name is printed in every score."""
    global _norm, _norm_name
    if _norm is not None:
        return _norm, _norm_name
    try:
        from whisper_normalizer.english import EnglishTextNormalizer
        n = EnglishTextNormalizer()
        _norm, _norm_name = n, "whisper-english"
    except Exception:
        try:
            from whisper.normalizers import EnglishTextNormalizer
            n = EnglishTextNormalizer()
            _norm, _norm_name = n, "whisper-english"
        except Exception:
            def basic(s):
                s = s.lower().replace("&", " and ")
                s = re.sub(r"[^a-z0-9' ]+", " ", s)
                return re.sub(r"\s+", " ", s).strip()
            _norm, _norm_name = basic, "basic (install whisper-normalizer for the standard one)"
    return _norm, _norm_name


def clean(s):
    n, _ = get_normalizer()
    return n(s or "").strip()


def squash(s):
    return re.sub(r"[^a-z0-9]", "", clean(s).lower())


def cap_by_duration(text, seconds, words_per_sec=5.0, slack=8):
    """Stops recogniser loops: nobody speaks more than ~5 words per second."""
    w = (text or "").split()
    m = int(seconds * words_per_sec) + slack
    return " ".join(w[:m]) if len(w) > m else (text or "").strip()


# ---------------------------------------------------------------- metrics
def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def clip_errors(ref, hyp):
    """Per-clip (word_errors, word_len, char_errors, char_len)."""
    rw, hw = clean(ref).split(), clean(hyp).split()
    rc, hc = squash(ref), squash(hyp)
    return (edit_distance(rw, hw), len(rw), edit_distance(list(rc), list(hc)), len(rc))


def corpus_scores(refs, hyps):
    e = np.array([clip_errors(r, h) for r, h in zip(refs, hyps)], dtype=np.float64)
    if len(e) == 0:
        return {"n": 0, "wer": float("nan"), "cer": float("nan")}
    return {"n": len(e), "wer": 100 * e[:, 0].sum() / max(e[:, 1].sum(), 1), "cer": 100 * e[:, 2].sum() / max(e[:, 3].sum(), 1)}


def wrong_lip_ids(rows):
    """{clip id: id of ANOTHER clip with a different true sentence} - for the wrong-lips control."""
    ids = [r["id"] for r in rows]
    n = len(ids)
    shift = 7 % max(n, 1)
    m = {}
    for i, r in enumerate(rows):
        j = (i + shift) % n
        for _ in range(n):
            if rows[j].get("text", "").strip().lower() != r.get("text", "").strip().lower():
                break
            j = (j + 1) % n
        m[r["id"]] = ids[j]
    return m


def timer():
    t = time.time()
    return lambda: time.time() - t


def progress(i, n, msg):
    print("[%d/%d] %s" % (i, n, msg), flush=True)
