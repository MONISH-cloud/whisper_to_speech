"""The whole system on ONE video:  whispered video -> words -> normal voice.

  python run_pipeline.py --video my_whisper.mp4 --profile local --lips
  python run_pipeline.py --video my_whisper.mp4 --profile cloud --ensemble --lips --lip-hint
  python run_pipeline.py --video my_whisper.mp4 --lora-model ~/mac_w2n/work/runs/small_en_v1/merged --lips --llm mlx

profile local : mlx-whisper (or the --lora-model you fine-tuned) + local LLM + Kokoro.  Nothing leaves the Mac.
profile cloud : Groq Whisper + Groq LLM (free keys) + Kokoro locally.  Audio/text go to Groq.
--lips adds the lip-reading stage and the fusion step (needs setup_lips.sh done).
--ensemble also asks Groq's two Whisper models (large-v3, large-v3-turbo) and lets the language model settle disagreements.
--lip-hint (with --lips) adds one more Groq Whisper pass that is given the lip text as a hint.
Groq steps need GROQ_API_KEY and send the audio/text to Groq.
Writes: <out>/audio.wav  <out>/result.json  <out>/spoken.wav   and prints the text at every stage.
"""
import argparse, json, os, platform, subprocess, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_wav, save_wav, write_jsonl, write_json, read_json, cap_by_duration, SR, WORK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--profile", default="local", choices=["local", "cloud"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--lips", action="store_true")
    ap.add_argument("--asr-backend", default=None, choices=["mlx", "hf", "groq"])
    ap.add_argument("--asr-model", default=None)
    ap.add_argument("--lora-model", default=None, help="merged fine-tuned Whisper folder (uses the hf backend)")
    ap.add_argument("--llm", default=None, choices=["groq", "gemini", "openrouter", "mlx"])
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--ensemble", action="store_true")
    ap.add_argument("--groq-models", default="whisper-large-v3,whisper-large-v3-turbo",
                    help="Groq Whisper models that join --ensemble (on 20 own whispered clips, whisper-large-v3 alone voted best)")
    ap.add_argument("--add-original", action="store_true",
                    help="with --lora-model: also run the original Whisper-turbo on this machine as a second opinion for the combiner")
    ap.add_argument("--lip-hint", action="store_true")
    ap.add_argument("--enhance", action="store_true", help="light noise reduction first (experiment)")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--lip-gate", type=float, default=-0.5,
                    help="use the lips only when Whisper's mean avg_logprob is below this (unsure); mlx backend only")
    ap.add_argument("--silence-rms", type=float, default=3e-4,
                    help="audio quieter than this counts as no speech (Whisper invents text on silence); own whispers: 6e-4 to 2e-3")
    a = ap.parse_args()

    vid = os.path.abspath(os.path.expanduser(a.video))
    out = a.out or os.path.join(os.path.join(WORK, "out"), os.path.splitext(os.path.basename(vid))[0])
    os.makedirs(out, exist_ok=True)
    res, T = {"video": vid, "profile": a.profile}, {}

    arm = platform.machine() == "arm64"
    backend = a.asr_backend or ("hf" if a.lora_model else ("groq" if a.profile == "cloud" else ("mlx" if arm else "hf")))
    model = a.lora_model or a.asr_model
    llm_kind = a.llm or ("groq" if a.profile == "cloud" else "mlx")

    t = time.time()
    x = load_wav(vid)
    wav = os.path.join(out, "audio.wav")
    save_wav(wav, x)
    T["extract_audio"] = time.time() - t
    rms = res["audio_rms"] = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    silent = res["no_speech"] = rms < a.silence_rms
    print("audio: %.1f s, loudness %.5f%s" % (len(x) / SR, rms, "  -> no speech in the audio" if silent else ""))

    t = time.time()
    from asr import Recognizer
    rec = Recognizer(backend, model)
    audios = [rec(x, enhance=a.enhance)]
    res["audio_text"] = audios[0]
    conf = res["audio_logprob"] = rec.last_conf
    sure = conf is not None and conf > a.lip_gate
    T["asr(%s)" % backend] = time.time() - t
    print("HEARD (audio):", audios[0], "" if conf is None else "  (confidence %.2f, %s)" % (conf, "sure" if sure else "unsure"), flush=True)
    del rec

    if a.add_original:
        t = time.time()
        orig = Recognizer("mlx", None) if arm else Recognizer("hf", "openai/whisper-large-v3-turbo")
        audios.append(orig(x, enhance=a.enhance))
        T["asr(original)"] = time.time() - t
        if conf is None and orig.last_conf is not None:     # the fine-tuned (hf) model gives no confidence: use the original's
            conf = res["audio_logprob"] = orig.last_conf
            sure = conf > a.lip_gate
        print("HEARD (original turbo):", audios[-1], "" if orig.last_conf is None else
              "  (confidence %.2f, %s)" % (orig.last_conf, "sure" if sure else "unsure"), flush=True)
        del orig

    groq_models = [m.strip() for m in a.groq_models.split(",") if m.strip()]
    if a.ensemble:
        t = time.time()
        for gm in groq_models:
            if backend == "groq" and (model or "whisper-large-v3") == gm:
                continue
            audios.append(Recognizer("groq", gm)(x, enhance=a.enhance))
            print("HEARD (groq %s): %s" % (gm, audios[-1]), flush=True)
        T["asr_ensemble"] = time.time() - t

    sure = sure and not silent       # whatever Whisper "heard" in silence is invented
    lip_text = ""
    if a.lips and sure:
        print("Whisper is sure (%.2f > %.2f): lip reader skipped" % (conf, a.lip_gate), flush=True)
    elif a.lips:
        t = time.time()
        man = os.path.join(out, "one.jsonl")
        write_jsonl(man, [{"id": "clip", "audio": wav, "video": vid, "text": ""}])
        lips_json = os.path.join(out, "lips.json")
        if os.path.exists(lips_json):
            os.remove(lips_json)
        rc = subprocess.call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lipread.py"),
                              "--manifest", man, "--out", lips_json])
        T["lips"] = time.time() - t
        lip_text = (read_json(lips_json, {}) or {}).get("clip", "") if rc == 0 else ""
        lip_text = cap_by_duration(lip_text, len(x) / SR)        # the lip decoder can loop on whispers
        res["lip_text"] = lip_text
        print("LIPS say:", lip_text or "(nothing - lip stage failed, continuing without lips)", flush=True)
        if lip_text and a.lip_hint:
            t = time.time()
            audios.append(Recognizer("groq", groq_models[0])(x, prompt=lip_text, enhance=a.enhance))
            T["asr_lip_hint"] = time.time() - t
            print("HEARD (groq, lip hint):", audios[-1], flush=True)
    res["all_audio_texts"] = audios
    use_lips = bool(lip_text) and not sure
    res["lips_used"] = use_lips
    if lip_text and sure:
        print("Whisper is sure (%.2f > %.2f): keeping the audio text, lips not used" % (conf, a.lip_gate), flush=True)

    final = audios[0]
    if silent:
        # no speech: the audio transcripts are inventions, so the lips are the only evidence
        final = lip_text[:1].upper() + lip_text[1:].lower() + "." if lip_text else ""
        print("No speech in the audio:", ("using the lip text: " + final) if final else "and no lip text, nothing to say", flush=True)
    elif len(audios) > 1 or use_lips:
        t = time.time()
        from fuse import LLM, fuse_one
        llm = LLM(llm_kind, a.llm_model)
        final, accepted = fuse_one(llm, audios, lip_text if use_lips else None)
        T["fuse(%s)" % llm_kind] = time.time() - t
        res["fusion_accepted"] = accepted
        print("FUSED:", final, "" if accepted else "(LLM answer rejected, kept the majority audio text)", flush=True)
    res["final_text"] = final

    t = time.time()
    from speak import synth, write24
    y = synth(final, a.voice) if final else None
    sp = os.path.join(out, "spoken.wav")
    if y is not None:
        write24(sp, y)
    T["speak"] = time.time() - t
    res["spoken_wav"] = sp
    res["seconds"] = {k: round(v, 1) for k, v in T.items()}
    write_json(os.path.join(out, "result.json"), res)
    print("\nFINAL TEXT :", final)
    print("SPOKEN FILE:", sp)
    print("TIMES (s)  :", res["seconds"])


if __name__ == "__main__":
    main()
