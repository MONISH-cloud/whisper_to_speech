"""LoRA fine-tune Whisper on the Mac itself (Apple GPU via MPS, falls back to CPU).

  # quick smoke test (5 minutes, proves everything works and prints the speed):
  python finetune_lora.py --train ~/mac_w2n/work/data/wspire/train.jsonl --val ~/mac_w2n/work/data/wspire/val.jsonl \
        --model openai/whisper-small.en --out ~/mac_w2n/work/runs/smoke --max-steps 20 --eval-n 20
  # real run:
  python finetune_lora.py --train .../train.jsonl --val .../val.jsonl --model openai/whisper-small.en \
        --out ~/mac_w2n/work/runs/small_en_v1 --epochs 3

Result folders:  out/best (LoRA adapter with the lowest val CER), out/last, out/merged (adapter folded into the
model = a normal Whisper folder you can load anywhere), out/log.jsonl, out/summary.json.
Use it:  python asr.py --backend hf --model out/merged ...
Memory: whisper-small.en ~ 4-6 GB with batch 4. whisper-medium.en needs a 24 GB+ Mac; try --bs 1 --accum 16 --grad-ckpt.
"""
import argparse, json, math, os, random, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SR, read_jsonl, write_json, load_wav, cap_by_duration, corpus_scores, peak_norm
from make_whisper import to_whisper


def style(text, mode):
    t = text.strip()
    if mode == "sentence" and t:
        t = t[0].upper() + t[1:]
        if t[-1] not in ".?!":
            t += "."
    return t


def augment(x, rng, a, mode_label):
    x = x.astype(np.float32) * float(10 ** (rng.uniform(-6, 6) / 20))
    if mode_label.lower() == "neutral" and rng.rand() < a.synth_p:
        x = to_whisper(x.astype(np.float64), SR).astype(np.float32)       # neutral -> synthetic whisper
    if rng.rand() < a.noise_p:
        snr = rng.uniform(5, 30)
        p = float(np.mean(x ** 2)) + 1e-10
        x = x + rng.randn(len(x)).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
    return np.clip(x, -1.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--model", default="openai/whisper-small.en")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="Whisper", help="which rows to train on (comma list of Whisper,Neutral,SyntheticWhisper)")
    ap.add_argument("--synth-p", type=float, default=0.0, help="chance a Neutral clip is turned into synthetic whisper")
    ap.add_argument("--noise-p", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-sec", type=float, default=15.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke test)")
    ap.add_argument("--eval-n", type=int, default=100, help="validation clips per epoch (0 = all)")
    ap.add_argument("--style", default="sentence", choices=["sentence", "raw"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from peft import LoraConfig, get_peft_model, PeftModel
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, "| torch", torch.__version__, flush=True)
    os.makedirs(a.out, exist_ok=True)

    modes = {m.strip().lower() for m in a.modes.split(",")}
    train = [r for r in read_jsonl(a.train) if r["mode"].lower() in modes and r["dur"] <= a.max_sec and r.get("text")]
    val = [r for r in read_jsonl(a.val) if r["mode"].lower() in modes and r.get("text")]
    if a.eval_n:
        random.Random(1).shuffle(val)
        val = val[:a.eval_n]
    print("train clips: %d (%.2f h) | val clips: %d | speakers in train: %d" %
          (len(train), sum(r["dur"] for r in train) / 3600, len(val), len({r["speaker"] for r in train})), flush=True)
    if len(train) < 20:
        sys.exit("Too few training clips. Check --modes (e.g. Whisper) and the manifest.")

    proc = WhisperProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    base = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32)
    multi = bool(getattr(base.generation_config, "is_multilingual", True))
    if multi:
        tok.set_prefix_tokens(language="english", task="transcribe")
    start_id = base.config.decoder_start_token_id

    def labels_for(texts):
        ids = []
        for t in texts:
            x = tok(style(t, a.style)).input_ids
            if x and x[0] == start_id:
                x = x[1:]
            ids.append(x[:200])
        L = max(len(x) for x in ids)
        return torch.tensor([x + [-100] * (L - len(x)) for x in ids])

    def feats_for(arrs):
        f = proc.feature_extractor(arrs, sampling_rate=SR, return_tensors="np").input_features
        return torch.from_numpy(f)

    cache = {}

    def audio(r):
        if r["audio"] not in cache:
            cache[r["audio"]] = load_wav(r["audio"])
        return cache[r["audio"]]

    @torch.no_grad()
    def evaluate(model, rows, tag):
        model.eval()
        hyps, refs = [], []
        rows = sorted(rows, key=lambda r: r["dur"])
        for i in range(0, len(rows), 8):
            b = rows[i:i + 8]
            f = feats_for([peak_norm(audio(r)) for r in b]).to(dev)
            kw = dict(max_new_tokens=int(max(r["dur"] for r in b) * 8) + 16, num_beams=1, use_cache=True)
            if multi:
                kw.update(language="en", task="transcribe")
            ids = model.generate(input_features=f, **kw)
            out = proc.batch_decode(ids, skip_special_tokens=True)
            for r, h in zip(b, out):
                hyps.append(cap_by_duration(h, r["dur"]))
                refs.append(r["text"])
        s = corpus_scores(refs, hyps)
        print("   [%s] val n=%d  WER=%.1f%%  CER=%.1f%%" % (tag, s["n"], s["wer"], s["cer"]), flush=True)
        return s

    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    last_dir = os.path.join(a.out, "last")
    start_epoch = 0
    state_path = os.path.join(a.out, "state.json")
    best = {"cer": 1e9, "epoch": -1}
    if a.resume and os.path.isdir(last_dir) and os.path.exists(state_path):
        st = json.load(open(state_path))
        start_epoch, best = st["epoch_done"], st["best"]
        model = PeftModel.from_pretrained(base, last_dir, is_trainable=True)
        print("resumed from epoch", start_epoch, flush=True)
    else:
        model = get_peft_model(base, cfg)
    model.print_trainable_parameters()
    model.config.use_cache = False
    if a.grad_ckpt:
        model.base_model.model.gradient_checkpointing_enable()
        model.base_model.model.model.encoder.conv1.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    model.to(dev)

    results = {"baseline": None, "epochs": []}
    if not a.skip_baseline and start_epoch == 0:
        print("baseline (before training):", flush=True)
        results["baseline"] = evaluate(model, val, "baseline")
        model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / (a.bs * a.accum))
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    step, t_start = 0, time.time()
    for ep in range(start_epoch, a.epochs):
        order = list(range(len(train)))
        random.Random(a.seed + ep).shuffle(order)
        model.train()
        micro, run_loss = 0, 0.0
        for bi in range(0, len(order), a.bs):
            rows = [train[j] for j in order[bi:bi + a.bs]]
            arrs = [peak_norm(augment(audio(r), rng, a, r["mode"])) for r in rows]
            f = feats_for(arrs).to(dev)
            y = labels_for([r["text"] for r in rows]).to(dev)
            loss = model(input_features=f, labels=y).loss / a.accum
            loss.backward()
            run_loss += loss.item()
            micro += 1
            if micro % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if dev == "mps" and step % 10 == 0:
                    torch.mps.empty_cache()
                if step in (3, 5) or step % 10 == 0:
                    el = time.time() - t_start
                    eta = el / step * (total - step)
                    print("epoch %d step %d/%d  loss %.3f  lr %.2e  %.1fs/step  ETA %.0f min" %
                          (ep + 1, step, total, run_loss, sched.get_last_lr()[0], el / step, eta / 60), flush=True)
                logf.write(json.dumps({"step": step, "epoch": ep + 1, "loss": run_loss}) + "\n"); logf.flush()
                run_loss = 0.0
                if a.max_steps and step >= a.max_steps:
                    break
        model.eval()
        model.config.use_cache = True
        s = evaluate(model, val, "epoch %d" % (ep + 1))
        results["epochs"].append(s)
        model.save_pretrained(last_dir)
        if s["cer"] < best["cer"]:
            best = {"cer": s["cer"], "epoch": ep + 1}
            model.save_pretrained(os.path.join(a.out, "best"))
            print("   saved best (CER %.1f%%)" % s["cer"], flush=True)
        json.dump({"epoch_done": ep + 1, "best": best}, open(state_path, "w"))
        model.config.use_cache = False
        if a.max_steps and step >= a.max_steps:
            break

    if os.path.isdir(os.path.join(a.out, "best")):
        print("merging best adapter into a normal Whisper folder ...", flush=True)
        del model, opt, base
        fresh = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32)
        merged = PeftModel.from_pretrained(fresh, os.path.join(a.out, "best")).merge_and_unload()
        merged.save_pretrained(os.path.join(a.out, "merged"))
        proc.save_pretrained(os.path.join(a.out, "merged"))
        print("saved", os.path.join(a.out, "merged"))
    results["best"] = best
    results["minutes"] = round((time.time() - t_start) / 60, 1)
    write_json(os.path.join(a.out, "summary.json"), results)
    print("\nSUMMARY", json.dumps(results))


if __name__ == "__main__":
    main()
