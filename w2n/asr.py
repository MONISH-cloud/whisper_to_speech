"""Speech -> text with three interchangeable backends, so every option is scored on the SAME clips.

  mlx   : mlx-whisper on Apple Silicon (fast, local).           --model mlx-community/whisper-large-v3-turbo
  hf    : transformers on MPS/CPU (also used for your fine-tuned model).  --model openai/whisper-small.en
          fine-tuned:  --model runs/lora1/merged     or     --model openai/whisper-small.en --lora runs/lora1/best
  groq  : Groq's free hosted Whisper (needs GROQ_API_KEY; limits ~20 requests/min).  --model whisper-large-v3

  python asr.py --manifest ~/mac_w2n/work/data/wspire/test.jsonl --backend mlx --out ~/mac_w2n/work/hyps/mlx_turbo.json
Resumable: run it again and it continues where it stopped.
"""
import argparse, io, os, re, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (SR, read_jsonl, read_json, write_json, load_wav, peak_norm, cap_by_duration, enhance_audio,
                    corpus_scores, get_normalizer, progress)

# wSPIRE transcripts mark breath/noise as noi / snoi / pnoi; a model trained on them may "write" these at clip edges
NOISE_MARKS = re.compile(r"\b[sp]?noi\b[.,!?]?", re.I)


class Recognizer:
    def __init__(self, backend="mlx", model=None, lora=None, beams=5, fp16=False):
        self.backend, self.beams = backend, beams
        self.last_call = 0.0
        self.last_conf = None        # mean segment avg_logprob of the last call (mlx only; None = unknown)
        if backend == "mlx":
            import mlx_whisper
            self.mlx = mlx_whisper
            self.model = model or "mlx-community/whisper-large-v3-turbo"
        elif backend == "hf":
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            self.torch = torch
            self.model_name = model or "openai/whisper-small.en"
            self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = torch.float16 if (fp16 and self.device != "cpu") else torch.float32
            self.proc = WhisperProcessor.from_pretrained(self.model_name)
            m = WhisperForConditionalGeneration.from_pretrained(self.model_name, torch_dtype=self.dtype)
            if lora:
                from peft import PeftModel
                m = PeftModel.from_pretrained(m, lora).merge_and_unload()
            self.m = m.to(self.device).eval()
            self.multi = bool(getattr(self.m.generation_config, "is_multilingual", True))
            print("hf whisper on", self.device, "| multilingual:", self.multi, flush=True)
        elif backend == "groq":
            self.key = os.environ.get("GROQ_API_KEY") or sys.exit("Set your free key first:  export GROQ_API_KEY=...")
            self.base = os.environ.get("GROQ_BASE", "https://api.groq.com/openai/v1")
            self.model = model or os.environ.get("GROQ_STT_MODEL", "whisper-large-v3")
            self.gap = float(os.environ.get("GROQ_MIN_INTERVAL", "3.2"))
        else:
            sys.exit("unknown backend " + backend)

    # ---- one array -> text
    def __call__(self, x, prompt=None, enhance=False):
        x = np.asarray(x, dtype=np.float32)
        if enhance:
            x = enhance_audio(x)
        x = peak_norm(x)
        prompt = " ".join((prompt or "").split()[:150]) or None   # Groq allows 224 tokens; stay well inside
        secs = len(x) / SR
        self.last_conf = None
        if self.backend == "mlx":
            kw = {"initial_prompt": prompt} if prompt else {}
            r = self.mlx.transcribe(x, path_or_hf_repo=self.model, language="en", temperature=0.0,
                                    condition_on_previous_text=False, verbose=None, **kw)
            text = r["text"]
            lp = [s["avg_logprob"] for s in r.get("segments", []) if "avg_logprob" in s]
            self.last_conf = float(np.mean(lp)) if lp else None
        elif self.backend == "hf":
            if prompt:
                print("   (hf backend ignores --prompt; use mlx or groq for prompt hints)", flush=True)
            parts = []
            for s in range(0, len(x), 30 * SR):
                parts.append(self._hf(x[s:s + 30 * SR]))
            text = " ".join(p for p in parts if p)
        else:
            text = self._groq(x, prompt)
        text = re.sub(r"\s+", " ", NOISE_MARKS.sub(" ", text)).strip()
        return cap_by_duration(text, secs)

    def _hf(self, x):
        torch = self.torch
        feats = self.proc(x, sampling_rate=SR, return_tensors="pt").input_features.to(self.device, self.dtype)
        kw = dict(max_new_tokens=int(len(x) / SR * 8) + 16, num_beams=self.beams)
        if self.multi:
            kw.update(language="en", task="transcribe")
        with torch.no_grad():
            ids = self.m.generate(input_features=feats, **kw)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def _groq(self, x, prompt=None):
        import requests
        from scipy.io import wavfile
        buf = io.BytesIO()
        wavfile.write(buf, SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        for attempt in range(8):
            wait = self.gap - (time.time() - self.last_call)
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.time()
            r = requests.post(self.base + "/audio/transcriptions",
                              headers={"Authorization": "Bearer " + self.key},
                              files={"file": ("clip.wav", buf.getvalue(), "audio/wav")},
                              data=dict({"model": self.model, "language": "en", "temperature": "0", "response_format": "json"},
                                        **({"prompt": prompt} if prompt else {})),
                              timeout=180)
            if r.status_code == 200:
                return r.json().get("text", "")
            if r.status_code == 429:
                w = float(r.headers.get("retry-after", 10))
                print("   rate limit, waiting %.0fs" % (w + 1), flush=True)
                time.sleep(w + 1)
                continue
            raise RuntimeError("Groq error %d: %s" % (r.status_code, r.text[:300]))
        raise RuntimeError("Groq: too many rate-limit retries (daily audio limit reached?)")


def list_groq_models():
    import requests
    key = os.environ.get("GROQ_API_KEY") or sys.exit("export GROQ_API_KEY=... first")
    r = requests.get(os.environ.get("GROQ_BASE", "https://api.groq.com/openai/v1") + "/models",
                     headers={"Authorization": "Bearer " + key}, timeout=60)
    for m in sorted(x["id"] for x in r.json().get("data", [])):
        print(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--backend", default="mlx", choices=["mlx", "hf", "groq"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--lora", default=None, help="LoRA adapter folder (hf backend)")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--filter", default=None, help="key=value, e.g. mode=Whisper  or  device=iPhone")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--prompt", default=None, help="text hint for Whisper (style / vocabulary), mlx and groq backends")
    ap.add_argument("--prompt-from", default=None, help="JSON {id: hint}, e.g. the lip transcripts: tells Whisper what the lips suggest")
    ap.add_argument("--enhance", action="store_true", help="light noise reduction before recognising (experiment)")
    ap.add_argument("--list-groq-models", action="store_true")
    a = ap.parse_args()
    if a.list_groq_models:
        return list_groq_models()
    if not (a.manifest and a.out):
        sys.exit("need --manifest and --out")

    rows = read_jsonl(a.manifest)
    if a.filter:
        k, v = a.filter.split("=", 1)
        rows = [r for r in rows if str(r.get(k, "")).lower() == v.lower()]
    if a.limit:
        rows = rows[:a.limit]
    hyps = read_json(a.out, {})
    hints = read_json(a.prompt_from, {}) if a.prompt_from else {}
    rec = Recognizer(a.backend, a.model, a.lora, a.beams, a.fp16)
    t_all = time.time()
    for i, r in enumerate(rows, 1):
        if r["id"] in hyps:
            continue
        t0 = time.time()
        x = load_wav(r["audio"])
        hyps[r["id"]] = rec(x, prompt=hints.get(r["id"]) if a.prompt_from else a.prompt, enhance=a.enhance)
        progress(i, len(rows), "%.1fs (audio %.1fs)  %s" % (time.time() - t0, len(x) / SR, hyps[r["id"]][:70]))
        if i % 5 == 0:
            write_json(a.out, hyps)
    write_json(a.out, hyps)
    done = [r for r in rows if r["id"] in hyps and r.get("text")]
    s = corpus_scores([r["text"] for r in done], [hyps[r["id"]] for r in done])
    print("\n%s  n=%d  WER=%.1f%%  CER=%.1f%%   (normaliser: %s)" % (os.path.basename(a.out), s["n"], s["wer"], s["cer"], get_normalizer()[1]))
    print("total %.0fs, %.2fs per clip" % (time.time() - t_all, (time.time() - t_all) / max(len(rows), 1)))


if __name__ == "__main__":
    main()
