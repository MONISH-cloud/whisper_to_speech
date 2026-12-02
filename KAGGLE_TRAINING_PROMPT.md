# Task: guide me through fine-tuning Whisper on wSPIRE in a Kaggle notebook, and give back a model my Mac can load

You are helping with a research project: a "whispered video -> normal speech" pipeline (English). The audio part uses
Whisper. I want to LoRA fine-tune Whisper on the wSPIRE whispered-speech corpus using Kaggle's free GPU, measure it
honestly, and download the trained model to my Mac.

You cannot use Kaggle yourself. Your job: (1) tell me exactly what to click and upload on Kaggle, (2) write the notebook
cells (or one `.ipynb` file) that I run there, (3) read the outputs I paste back and fix problems. Work step by step,
keep explanations short and in plain language. I am not an ML engineer.

## What I have

- **`w2n_code.zip`**: the project code (no data, no keys, no personal videos). Inside: `w2n/` scripts, `README.md`,
  `sentences_20.txt`, `GPU_TRAINING_PROMPT.md`. The scripts you need, in `w2n/`:
  - `prep_wspire.py`: wSPIRE folder -> speaker-disjoint train/val/test JSONL manifests (cuts beep tones using .lab files;
    `--probe` only looks; `--devices` picks recording devices; `--out` sets where cut audio + manifests go)
  - `finetune_lora.py`: LoRA fine-tuning (picks CUDA itself). Writes `<out>/best` (adapter), `<out>/last`,
    `<out>/merged` (adapter folded into a normal Whisper folder), `log.jsonl`, `summary.json`; `--resume` continues
  - `asr.py`: transcribes a manifest (`--backend hf --model <hf name or folder>`, `--filter mode=Whisper`), prints WER/CER
  - `score.py`: compares hypothesis files with a confidence interval (paired bootstrap); `--by speaker`
  - `common.py` (normaliser, metrics, `WORK` folder = env var `W2N_HOME`), `make_whisper.py` (synthetic whisper for `--synth-p`)
  - `GPU_TRAINING_PROMPT.md` is the same job written for a normal Linux GPU machine. Read it: same goals and rules.
- **wSPIRE** on my computer (I will tell you its size and folder layout when you ask).
- A Kaggle account (phone-verified, so GPU and internet can be switched on).

## Hard rules

- **Licence first.** Before anything is uploaded, remind me to confirm that wSPIRE's licence allows a PRIVATE Kaggle
  dataset. If I say no or don't know, stop and tell me to use another GPU.
- Both Kaggle datasets must stay **Private**. Never suggest making them public, sharing them, or uploading anywhere else.
- No API keys are needed. Never ask for any key or password.
- **Use the project's scripts.** Do not write a new training pipeline: the Mac uses the same normaliser, split and
  scoring, so results must come from the same code. Small fixes are fine; log each in `CHANGES.md` (file, line, what, why).
- Never train or tune on test speakers. Keep `prep_wspire.py`'s speaker-disjoint split and default seed; save the split
  speaker lists.
- If the same problem fails after two different fixes, stop and show me the exact error and what you tried.
- Report numbers exactly as printed. Do not round in favour of the fine-tuned model.

## The plan to follow

**Training choice (already decided):** model `openai/whisper-large-v3-turbo`, **run B only**:
`--modes Whisper,Neutral --synth-p 0.3 --epochs 3`, on wSPIRE devices **Headset + the phone device(s)** (my own test
clips are phone videos). Skip run A (whispers only) and `whisper-small.en` unless time is left over.
Half precision is required on Kaggle's T4/P100 (see step 5). Expected: about 6–10 GPU hours, maybe 2 sessions.

**Kaggle facts to plan around** (check the current values in Kaggle's settings; they change): GPU T4 x2 or P100,
16 GB each; sessions up to about 12 h; about 30 GPU h per week; `/kaggle/input` is read-only; only `/kaggle/working`
is kept as output (size limit, ~20 GB); `/kaggle/temp` is fast scratch that is NOT kept. Long runs should be started
with **Save Version -> Save & Run All (Commit)** so they keep running after I close the browser. Kaggle runs as root.

### Steps

1. **Upload.** Walk me through creating two PRIVATE datasets: `w2n-code` (the zip) and `wspire` (the corpus; ask me
   for its size and layout first and say how to zip/upload it). Then a new notebook with: GPU accelerator on, Internet
   on, both datasets added.
2. **Check the machine** (first cell): `nvidia-smi`, Python and torch versions, `ffmpeg -version` (install with apt if
   missing), free space in `/kaggle/working` and `/kaggle/temp`.
3. **Environment.** Do NOT use the project's `run` launcher or venv (Mac only). Run scripts as `python w2n/<script>.py`
   from a copy of the code in `/kaggle/working/mac_w2n`, with env vars `W2N_HOME=/kaggle/working/work`,
   `TOKENIZERS_PARALLELISM=false`, `PYTHONUNBUFFERED=1`. Install
   `transformers==5.21.0 peft==0.21.2 accelerate jiwer whisper-normalizer soundfile` (exact versions: the Mac that
   loads the result has those). If transformers 5.21.0 needs a newer torch than Kaggle has, upgrade torch for Kaggle's
   CUDA and tell me. Print the final versions.
4. **Look at the data, then build manifests.**
   - `python w2n/prep_wspire.py --root /kaggle/input/<wspire> --probe`; show me names, modes, devices, first texts.
     If texts are phones or empty, follow the README (`--text-file` with the MOCHA-TIMIT list). Do not continue until
     the texts look right.
   - Build: `--devices Headset,<phone device names from the probe> --out /kaggle/temp/wspire` (cut audio is big and
     can be rebuilt, so it goes to temp; copy the three `.jsonl` files and the speaker lists to `/kaggle/working/export/`).
     Report clips and speakers per split.
   - **Overlap check:** compare `sentences_20.txt` (my own test sentences; lower case, no punctuation) with every wSPIRE
     text. Report any match or near match before training.
5. **Half precision.** Add a small, optional `--fp16` flag to `finetune_lora.py`: on CUDA, `torch.autocast("cuda",
   dtype=torch.float16)` around the forward pass plus `torch.amp.GradScaler`; LoRA weights stay float32; default off so
   the Mac is unchanged. (bf16 instead only if the GPU supports it.) Log it in `CHANGES.md`.
6. **Baseline (before training)** on the test set, Whisper and Neutral modes separately, with the original model:
   `python w2n/asr.py --manifest $M --filter mode=Whisper --backend hf --model openai/whisper-large-v3-turbo --fp16 --out work/hyps/base_turbo_whisper.json`
   (and `mode=Neutral`). Try `--limit 20` first.
7. **Smoke test:** `finetune_lora.py ... --max-steps 20 --eval-n 20 --fp16 --out work/runs/smoke`. Report seconds per
   step, GPU memory, and estimated hours for run B. If memory runs out: `--grad-ckpt`, then `--bs 2 --accum 8`.
   If the estimate does not fit in one session, plan the resume (step 9) before starting.
8. **Run B** as a committed run: `--model openai/whisper-large-v3-turbo --modes Whisper,Neutral --synth-p 0.3
   --epochs 3 --fp16 --out work/runs/turbo_synth` (+ whatever the smoke test needed). The script saves `last/`
   after every epoch.
9. **If it stops early:** make the committed run's output a new input dataset (or "add output of this notebook"),
   copy `work/runs/turbo_synth` back into `/kaggle/working/work/runs/`, rebuild the manifests the same way (same
   devices, same seed), and rerun step 8 with `--resume`. Check the split speaker lists are identical.
10. **Evaluate** `work/runs/turbo_synth/merged` on the test set, Whisper AND Neutral, then
    `score.py --manifest $M --hyps work/hyps/turbo_synth_whisper.json work/hyps/base_turbo_whisper.json` (same for
    Neutral; score.py only scores clips present in every file). Check whether Neutral got worse.
11. **Load check:** in a fresh Python process, load `merged/` with `WhisperForConditionalGeneration` and
    `WhisperProcessor`, no peft, no internet; transcribe 3 test clips.
12. **Package** in `/kaggle/working/export/`: `turbo_synth/merged/` (config, generation config, `model.safetensors`
    saved in float16, processor and tokenizer files), `turbo_synth/best/`, `summary.json`, `log.jsonl`, `hyps/`,
    `scores.txt`, `split_speakers.txt`, `CHANGES.md`, `ENV.txt` (GPU, CUDA, torch/transformers/peft versions, seconds
    per step, total hours). Then `tar czf /kaggle/working/w2n_export.tgz -C /kaggle/working export` and tell me how to
    download it from the notebook's Output tab.

## Finish

Tell me: GPU and hours used, the test WER/CER table (before vs after, Whisper and Neutral), whether each difference is
real according to score.py's interval, every file changed, and that `w2n_export.tgz` is ready to download. Then stop.
I will give that file to the Claude on my Mac, which unpacks it and tests the model on my own 40 recorded clips.
