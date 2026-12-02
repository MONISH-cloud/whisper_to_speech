"""Combine evidence with a language model: several AUDIO transcripts (different recognisers) and/or the LIPS text.

  # best free-cloud recipe: three recognisers + lips -> one sentence
  python fuse.py --manifest M.jsonl --audio hyps/groq_v3.json hyps/groq_turbo.json hyps/tuned.json \
                 --lips hyps/lips.json --out hyps/fused_real.json --llm groq
  # CONTROLS (always run them):
  ... --lips-mode shuffled --out hyps/fused_shuffled.json     # wrong lips (another clip's)
  ... --lips-mode none     --out hyps/fused_nolips.json       # same recognisers, no lips

Lips (or the ensemble) only "help" if the real run beats the controls and the best single recogniser (score.py gives the interval).
Answers that look like explanations, or are far longer/shorter than the audio text, are REJECTED and the
majority audio transcript is kept instead.

LLM choices: groq (free key GROQ_API_KEY; models: openai/gpt-oss-120b, openai/gpt-oss-20b, ... see asr.py --list-groq-models),
gemini (GEMINI_API_KEY; free-tier data may be used by Google), openrouter (OPENROUTER_API_KEY), mlx (local, private).
"""
import argparse, json, os, re, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, read_json, write_json, progress, clean, wrong_lip_ids

RULES = (
    "Return the single most likely sentence that was actually spoken.\n"
    "Rules: keep the AUDIO wording unless there is clear evidence for a change; never add words that appear in none of the inputs; "
    "the result must be a natural English sentence; output ONLY the sentence, no quotes, no explanation."
)


def system_prompt(n_audio, has_lips):
    s = "You repair speech-recognition output. A person SPOKE one short sentence (whispered).\n"
    if n_audio == 1:
        s += "AUDIO is the transcript from an audio recogniser: usually close, but whispered speech makes it confuse similar-sounding words.\n"
    else:
        s += ("AUDIO 1..%d are transcripts of the SAME recording from different recognisers: usually close, but whispered speech makes them "
              "confuse similar-sounding words. Where they disagree, choose the words that fit the sentence best (agreement between "
              "recognisers is a good sign).\n" % n_audio)
    if has_lips:
        s += "LIPS is a rough transcript from reading the lips (no sound): many words are wrong, but its mistakes are different from the audio's. Use it to settle disagreements and to fix words that sound alike but look different on the lips.\n"
    else:
        s += "No lip information is available. " + ("Only settle disagreements between the recognisers and fix obvious slips.\n" if n_audio > 1 else "Only fix obvious spelling or grammar slips; otherwise return AUDIO unchanged.\n")
    return s + RULES


SHOTS = [
    {"a": ["He wore a fed hat to the party.", "He wore a red hat to the party.", "He wore a bed hat to the party."],
     "lip": "he wore a red hat to the party", "ans": "He wore a red hat to the party."},
    {"a": ["Pull the leaver down slowly.", "Pull the lever down slowly.", "Pull the lever down slowly."],
     "lip": "pull the lever down slowly", "ans": "Pull the lever down slowly."},
    {"a": ["We will meet at the sea shore.", "We will meet at the seashore.", "We will meat at the sea shore."],
     "lip": "we want to meet at the sea sure", "ans": "We will meet at the seashore."},
    # lips wrong (names and rare words are unreadable on lips): the audio agrees with itself, so keep it
    {"a": ["Tell Ravi the meeting moved to Friday.", "Tell Ravi the meeting moved to Friday.", "Tell Ravi the meeting moved to Friday."],
     "lip": "tell her if the meeting moved to friday", "ans": "Tell Ravi the meeting moved to Friday."},
]

PRESETS = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", os.environ.get("GROQ_LLM_MODEL", "openai/gpt-oss-120b"), 2.2),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY", os.environ.get("GEMINI_LLM_MODEL", "gemini-flash-latest"), 4.5),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", os.environ.get("OPENROUTER_LLM_MODEL", "meta-llama/llama-3.3-70b-instruct:free"), 4.0),
}


def user_text(audios, lip):
    if len(audios) == 1:
        t = "AUDIO: %s" % audios[0]
    else:
        t = "\n".join("AUDIO %d: %s" % (i, a) for i, a in enumerate(audios, 1))
    if lip is not None:
        t += "\nLIPS: %s" % (lip.strip() or "(unreadable)")
    return t


class LLM:
    def __init__(self, kind, model=None):
        self.kind, self.last = kind, 0.0
        if kind == "mlx":
            from mlx_lm import load
            self.name = model or "mlx-community/Qwen2.5-3B-Instruct-4bit"
            self.model, self.tok = load(self.name)
            self.gap = 0
        else:
            self.url, env, dflt, self.gap = PRESETS[kind]
            self.key = os.environ.get(env) or sys.exit("export %s=... first" % env)
            self.name = model or dflt

    def chat(self, msgs):
        if self.kind == "mlx":
            from mlx_lm import generate
            prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            return generate(self.model, self.tok, prompt=prompt, max_tokens=80, verbose=False)
        import requests
        body = {"model": self.name, "messages": msgs, "temperature": 0, "max_tokens": 80}
        if "gpt-oss" in self.name:                       # reasoning models: keep thinking short, leave room for the answer
            body.update({"reasoning_effort": "low", "max_tokens": 600})
        for _ in range(8):
            w = self.gap - (time.time() - self.last)
            if w > 0:
                time.sleep(w)
            self.last = time.time()
            r = requests.post(self.url, headers={"Authorization": "Bearer " + self.key}, json=body, timeout=120)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"].get("content") or ""
            if r.status_code in (429, 503):
                time.sleep(float(r.headers.get("retry-after", 10)) + 1)
                continue
            raise RuntimeError("%s error %d: %s" % (self.kind, r.status_code, r.text[:300]))
        raise RuntimeError("too many rate-limit retries")


def majority(audios):
    """Fallback answer: the transcript most recognisers agree on, else the first."""
    c = Counter(clean(a) for a in audios)
    top, n = c.most_common(1)[0]
    if n > 1:
        for a in audios:
            if clean(a) == top:
                return a
    return audios[0]


def tidy(out, audio):
    t = (out or "").strip().splitlines()[0].strip() if (out or "").strip() else ""
    t = re.sub(r"^(sentence|answer|output|result)\s*[:\-]\s*", "", t, flags=re.I).strip(" \"'")
    n_a, n_t = len(audio.split()), len(t.split())
    if not t or ":" in t or n_t > 1.6 * n_a + 2 or n_t < 0.5 * n_a - 1:
        return audio, False
    return t, True


def fuse_one(llm, audios, lip=None):
    """audios: list of transcripts; lip: lip transcript or None. -> (final_text, accepted_llm_answer)"""
    audios = [a.strip() for a in audios]
    k = len(audios)
    msgs = [{"role": "system", "content": system_prompt(k, lip is not None)}]
    if not (lip is None and k == 1):                       # nothing to demonstrate for a single audio with no lips
        for s in SHOTS:
            a = (s["a"] * 3)[:k] if k <= 3 else (s["a"] * 4)[:k]
            msgs += [{"role": "user", "content": user_text(a, s["lip"] if lip is not None else None)},
                     {"role": "assistant", "content": s["ans"]}]
    msgs.append({"role": "user", "content": user_text(audios, lip)})
    try:
        raw = llm.chat(msgs)
    except Exception as e:
        print("   LLM failed:", repr(e)[:200], flush=True)
        raw = ""
    fb = majority(audios)
    return tidy(raw, fb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio", nargs="+", required=True, help="one or more hyps json files from asr.py")
    ap.add_argument("--lips", default=None, help="hyps json from lipread.py")
    ap.add_argument("--lips-mode", default="real", choices=["real", "shuffled", "none"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm", default="groq", choices=["groq", "gemini", "openrouter", "mlx"])
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rows = read_jsonl(a.manifest)
    AL = [read_json(p, {}) for p in a.audio]
    L = read_json(a.lips, {}) if a.lips else {}
    if a.lips_mode != "none" and not L:
        sys.exit("--lips is needed unless --lips-mode none")
    rows = [r for r in rows if all(r["id"] in A for A in AL) and (a.lips_mode == "none" or r["id"] in L)]
    if a.limit:
        rows = rows[:a.limit]
    wl = wrong_lip_ids(rows)
    out = read_json(a.out, {})
    llm = LLM(a.llm, a.llm_model)
    print("LLM:", llm.name, "| recognisers:", len(AL), "| lips mode:", a.lips_mode, "| clips:", len(rows), flush=True)
    kept = 0
    for i, r in enumerate(rows, 1):
        if r["id"] in out:
            continue
        audios = [A[r["id"]] for A in AL]
        if a.lips_mode == "none":
            lip = None
        elif a.lips_mode == "shuffled":
            lip = L[wl[r["id"]]]
        else:
            lip = L[r["id"]]
        text, ok = fuse_one(llm, audios, lip)
        kept += ok
        out[r["id"]] = text
        base = majority([x.strip() for x in audios])
        progress(i, len(rows), text[:70] + ("" if ok else "   (rejected, kept audio)") + (("   | audio: " + base[:50]) if text != base else ""))
        if i % 5 == 0:
            write_json(a.out, out)
    write_json(a.out, out)
    print("done. accepted LLM answers: %d / %d" % (kept, len(rows)))


if __name__ == "__main__":
    main()
