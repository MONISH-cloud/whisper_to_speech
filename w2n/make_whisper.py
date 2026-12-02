"""Synthetic whisper from normal speech (LPC-based devoicing). Only numpy+scipy.
Keeps the vocal-tract envelope, replaces voiced excitation with noise, lowers level.
Label every result 'synthetic whisper' in the paper.
  python make_whisper.py in.wav out.wav [--snr 10]   (or a directory in, directory out)
"""
import argparse, os, sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter, resample_poly
from scipy.linalg import solve_toeplitz

def lpc(frame, order):
    r = np.correlate(frame, frame, "full")[len(frame) - 1: len(frame) + order]
    if r[0] <= 1e-9:
        return np.r_[1.0, np.zeros(order)]
    r[0] *= 1.0001
    a = solve_toeplitz(r[:order], -r[1:order + 1])
    return np.r_[1.0, a]

def devoice(x, sr, order=16, win_ms=25, hop_ms=10):
    win, hop = int(sr * win_ms / 1000), int(sr * hop_ms / 1000)
    w = np.hanning(win)
    out = np.zeros(len(x) + win)
    norm = np.zeros(len(x) + win)
    rng = np.random.RandomState(0)
    for s in range(0, len(x) - win, hop):
        fr = x[s:s + win] * w
        a = lpc(fr, order)
        e = lfilter(a, [1.0], fr)                 # residual
        gain = np.sqrt(np.mean(e ** 2) + 1e-12)
        noise = rng.randn(win)
        y = lfilter([1.0], a, noise * gain)       # noise through vocal-tract filter
        out[s:s + win] += y * w
        norm[s:s + win] += w ** 2
    out = out[:len(x)] / np.maximum(norm[:len(x)], 1e-3)
    return out

def to_whisper(x, sr, snr_db=None, seed=0):
    x = x.astype(np.float64)
    x = x / (np.max(np.abs(x)) + 1e-9)
    y = devoice(x, sr)
    # whisper has little energy below ~200 Hz and a flatter spectrum: mild high-pass
    from scipy.signal import butter, sosfilt
    y = sosfilt(butter(2, 200 / (sr / 2), "high", output="sos"), y)
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.5
    if snr_db is not None:
        rng = np.random.RandomState(seed + 1)
        p = np.mean(y ** 2)
        n = rng.randn(len(y)) * np.sqrt(p / (10 ** (snr_db / 10)))
        y = y + n
        y = y / (np.max(np.abs(y)) + 1e-9) * 0.5
    return y.astype(np.float32)

def load(path):
    sr, x = wavfile.read(path)
    if x.dtype == np.int16: x = x / 32768.0
    elif x.dtype == np.int32: x = x / 2147483648.0
    if x.ndim > 1: x = x.mean(1)
    return sr, x.astype(np.float64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--snr", type=float, default=None, help="add noise at this SNR (dB)")
    a = ap.parse_args()
    if os.path.isdir(a.inp):
        os.makedirs(a.out, exist_ok=True)
        files = [f for f in sorted(os.listdir(a.inp)) if f.lower().endswith(".wav")]
        for f in files:
            sr, x = load(os.path.join(a.inp, f))
            wavfile.write(os.path.join(a.out, f), sr, to_whisper(x, sr, a.snr))
        print("wrote", len(files), "files to", a.out)
    else:
        sr, x = load(a.inp)
        wavfile.write(a.out, sr, to_whisper(x, sr, a.snr)); print("wrote", a.out)

if __name__ == "__main__":
    main()
