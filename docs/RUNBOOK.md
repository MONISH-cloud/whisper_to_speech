> **Note:** this is the original step-by-step lab guide used while building the project. Some early plans in it (e.g. fine-tuning `whisper-small.en` on the Mac) were superseded: the final model is Whisper large-v3-turbo fine-tuned with LoRA on Kaggle. See the main [README](../README.md) for the final system and results.

# Whisper → normal speech, English, all on your Mac

Input: a **video** of someone whispering. Output: the **same words**, spoken in one fixed normal voice (Kokoro).
No translation. The speaker's own voice is not kept.

```
video ──ffmpeg──► audio (16 kHz) ──► [A] Whisper  ──► "what it HEARD"  ──┐
  │                                   (pretrained, or YOUR LoRA fine-tune) │
  └──► mouth video ──► [B] lip reader ──► "what the LIPS say" (rough) ─────┤
                                                                           ▼
                                  [C] fusion: language model decides the most likely sentence
                                                                           ▼
                                                 [D] Kokoro voice ──► spoken.wav
```

[B] and [C] are optional. Without them the system is still complete (audio → text → voice).

## What I tested, and what I could not

| Tested here (my cloud machine) | NOT tested (needs your Mac) |
| --- | --- |
| Every script compiles. wSPIRE preparation on a fake folder that has beep tones and `.lab` files in 100 ns units: tones were cut off, text was rebuilt, speaker-disjoint split worked. Scoring, the confidence interval, the fusion logic (with a stand-in model, including the "wrong lips" and "no lips" controls). | `mlx-whisper`, Hugging Face + LoRA training on the Apple GPU, Kokoro on Mac, the Groq/Gemini calls, the lip-reading repo. I could not install these from my machine. |

So **Phase 0 below is a smoke test of every piece before anything long**. Each script prints plain errors; paste them to me.
No speed or accuracy number in this file is measured. The scripts print real numbers (seconds per step, WER/CER) on your Mac.

## The honest design (why it is built this way)

* **Fusion is late, not deep.** The DGX plan (Whisper-Flamingo) feeds lip features into Whisper's decoder. That needs Fairseq and is not realistic on a Mac. Here, the lip model writes its own rough text and a language model combines the two texts. It is a simpler idea, so test it with controls: real lips must beat **wrong lips** and **no lips** (`fuse.py` makes both controls). If it does not, the paper says so.
* **Lips-only is weak** (the open lip model gets about 19% word error on normal TV speech, much worse on whispers and phone video). It is only evidence for the fusion step.
* **Best audio model is decided by your data, not by me.** Phase 2–3 compares: pretrained large-v3-turbo (local), Groq's large-v3 (free cloud), small.en, and your LoRA fine-tune, all on the same speaker-disjoint test clips, with a confidence interval.
* **Fine-tuning on a Mac** = LoRA on `whisper-small.en` (about 244M parameters). Medium needs a big-memory Mac. Large-v3 cannot be fine-tuned on a 16 GB Mac. Lip model fine-tuning is not attempted.

## Phase 0 — set up (about 30 minutes, mostly downloads)

Unzip this folder to your home folder (`~/mac_w2n`), then in Terminal:

```bash
cd ~/mac_w2n
chmod +x run setup_mac.sh setup_lips.sh
./setup_mac.sh                      # installs everything into ~/mac_w2n/work/env (needs Homebrew: https://brew.sh)
./run check_mac.py                  # shows chip, RAM, what is installed
./run speak.py --sentence "Pull the lever down slowly." --out ~/hello.wav && open ~/hello.wav
```

Done when you hear a clear voice. (First run downloads Kokoro, about 330 MB.)

Free cloud key (optional but useful): make a free account at console.groq.com, create an API key, then
```bash
export GROQ_API_KEY=paste_the_key_here
./run asr.py --list-groq-models      # shows the model names that exist today
```

## Test it yourself — in this order

**Test 1 (5 minutes): does the pipeline run?** Record or find any short video of a face talking in a normal voice, then:

```bash
./run run_pipeline.py --video ~/Movies/anything.mov --profile local
```

You should see `HEARD:`, the final text, and a `spoken.wav` to play. This proves the install, not the accuracy.

**Test 2 (20 minutes): you whispering on camera.** This is the pilot that matters, because it is real whisper with real lips.

1. Make a folder and copy the sentence list: `mkdir -p ~/clips && cp ~/mac_w2n/sentences_20.txt ~/clips/`
2. Open **QuickTime Player → File → New Movie Recording**. Face the screen with light on your face (window in front of you, not behind), about an arm's length away, mouth clearly visible.
3. Record **one video per sentence, in the order of the list.** Click record, wait one second, whisper the sentence (no voice, just breath, like in a library), wait one second, stop. Save into `~/clips` (any name; the default "Recording" names are fine). Bad take? Delete it and record again.
4. Tell it which sentence is in which video (matched by recording time):
```bash
./run make_refs.py --sentences ~/clips/sentences_20.txt --videos ~/clips --out ~/clips/refs.csv
./run prep_videos.py --videos ~/clips --refs ~/clips/refs.csv --out ~/mac_w2n/work/data/me --speaker me
```
5. Score every recogniser on your 20 clips:
```bash
O=~/mac_w2n/work/data/me/manifest.jsonl ; H=~/mac_w2n/work/hyps
./run asr.py --manifest $O --backend mlx  --model mlx-community/whisper-large-v3-turbo --out $H/me_turbo.json
./run asr.py --manifest $O --backend groq --model whisper-large-v3                   --out $H/me_groq.json
./run score.py --manifest $O --hyps $H/me_turbo.json $H/me_groq.json
```
Optional but useful: also record the same 20 sentences in a normal voice into a second folder (`~/clips_normal`) and run the same steps with `--speaker me_normal --mode Neutral`. The gap between normal and whispered is your project's core number.

With 20 clips from one person, differences of a few points are noise (score.py shows the interval). This is a pilot, not a benchmark. When you add the lip stage (Phase 4) use the same clips: real lips vs wrong lips vs no lips.

**Test 3 (when the wSPIRE folder is ready): many real whispers, audio only.** This is Phases 1–3: many speakers, speaker-disjoint, and the data for fine-tuning. Your own clips stay as an extra test set that no training ever touches.

Why this order: Test 1 finds install problems fast; Test 2 is the only one with whisper plus lips; Test 3 gives the statistics and the fine-tuning data.

## Phase 1 — your wSPIRE data → clean manifests

```bash
./run prep_wspire.py --root "/path/to/wSPIRE" --probe        # look first: names, modes, devices, first .lab files
./run prep_wspire.py --root "/path/to/wSPIRE" --out ~/mac_w2n/work/data/wspire --devices Headset
```

It cuts off the beep tones (using the `.lab` times), rebuilds each sentence from the `.lab` words, and splits **by speaker** into train / val / test (8 test speakers, 4 val).

**Check the 5 printed texts against what is actually said (play two clips).** If the `.lab` files hold phones or no words, get the MOCHA-TIMIT sentence list (450 lines) and add `--text-file mocha.txt` (set N sentence M = line (N−1)·50+M).

Use `--devices Headset,iPhone` for more data later. Train on one device and test on another to show robustness.

## Phase 2 — baselines on real whisper (no training yet)

Whisper-mode clips of the test speakers, every candidate on the same clips:

```bash
M=~/mac_w2n/work/data/wspire/test.jsonl
./run asr.py --manifest $M --filter mode=Whisper --backend mlx  --model mlx-community/whisper-large-v3-turbo --out ~/mac_w2n/work/hyps/mlx_turbo.json
./run asr.py --manifest $M --filter mode=Whisper --backend hf   --model openai/whisper-small.en            --out ~/mac_w2n/work/hyps/hf_small.json
./run asr.py --manifest $M --filter mode=Whisper --backend groq --model whisper-large-v3                   --out ~/mac_w2n/work/hyps/groq_v3.json
./run asr.py --manifest $M --filter mode=Neutral --backend mlx  --model mlx-community/whisper-large-v3-turbo --out ~/mac_w2n/work/hyps/mlx_turbo_neutral.json   # normal-speech reference
./run score.py --manifest $M --hyps ~/mac_w2n/work/hyps/mlx_turbo.json ~/mac_w2n/work/hyps/hf_small.json ~/mac_w2n/work/hyps/groq_v3.json
```

Each script prints seconds per clip. Add `--limit 40` first to test quickly. Groq is rate-limited (about 20 requests/minute), so it paces itself.
The gap between the Neutral and Whisper rows is the number that justifies the whole project.

## Phase 3 — fine-tune on your Mac

Smoke test first (about 5 minutes; proves it works and prints seconds per step):

```bash
D=~/mac_w2n/work/data/wspire
./run finetune_lora.py --train $D/train.jsonl --val $D/val.jsonl --model openai/whisper-small.en \
      --out ~/mac_w2n/work/runs/smoke --max-steps 20 --eval-n 20
```

If it prints `s/step` below about 15 and no memory error, run the real one (leave the Mac plugged in, close other apps):

```bash
./run finetune_lora.py --train $D/train.jsonl --val $D/val.jsonl --model openai/whisper-small.en \
      --out ~/mac_w2n/work/runs/small_en_v1 --epochs 3
```

It prints the validation CER before training and after every epoch, keeps the best adapter, and writes `merged/` (a normal Whisper folder). It can be resumed with `--resume`.
Optional extras: `--synth-p 0.3 --modes Whisper,Neutral` also trains on normal clips turned into synthetic whisper.

Compare tuned vs pretrained on the **held-out speakers**:

```bash
./run asr.py --manifest $M --filter mode=Whisper --backend hf --model ~/mac_w2n/work/runs/small_en_v1/merged --out ~/mac_w2n/work/hyps/tuned_small.json
./run score.py --manifest $M --hyps ~/mac_w2n/work/hyps/tuned_small.json ~/mac_w2n/work/hyps/hf_small.json ~/mac_w2n/work/hyps/mlx_turbo.json ~/mac_w2n/work/hyps/groq_v3.json
```

The first file is compared with each other file; the interval tells you whether the difference is real. The **winner is your audio model** for the rest.

## Phase 4 — lips (your own recordings; the only data with whisper + lips + text)

Record at least 4 speakers whispering sentences on video (face lit and facing the camera, quiet room, 25–30 fps, phone is fine). Each person signs a consent form that names the use. Write the sentences beforehand. Put videos in one folder and make `refs.csv`:

```
file,text
take01.mp4,she had your dark suit in greasy wash water all year
```

```bash
./setup_lips.sh                     # separate Python 3.8 environment + one manual model download (it prints exactly what)
./run prep_videos.py --videos ~/clips --refs ~/clips/refs.csv --out ~/mac_w2n/work/data/own --speaker anna   # once per speaker (use the same --out)
```

Then, with short names for the long paths:

```bash
O=~/mac_w2n/work/data/own/manifest.jsonl ; H=~/mac_w2n/work/hyps ; CFG=configs/PUT_THE_NAME_FROM_ls_HERE.ini
./run asr.py     --manifest $O --backend hf --model ~/mac_w2n/work/runs/small_en_v1/merged --out $H/own_audio.json
./run lipread.py --manifest $O --out $H/own_lips.json --config $CFG
./run fuse.py --manifest $O --audio $H/own_audio.json --lips $H/own_lips.json --lips-mode real     --out $H/own_fused_real.json     --llm mlx
./run fuse.py --manifest $O --audio $H/own_audio.json --lips $H/own_lips.json --lips-mode shuffled --out $H/own_fused_shuffled.json --llm mlx
./run fuse.py --manifest $O --audio $H/own_audio.json --lips $H/own_lips.json --lips-mode none     --out $H/own_fused_none.json     --llm mlx
./run score.py --manifest $O --hyps $H/own_fused_real.json $H/own_fused_shuffled.json $H/own_fused_none.json $H/own_audio.json $H/own_lips.json
```

**How to read it:** lips help only if `real` is clearly better than `shuffled` AND `none` AND `own_audio` (the interval stays below 0). Anything else: report it honestly and use the audio-only system.
`--llm` choices: `mlx` (local, private), `groq` (free key, fast), `openrouter`, `gemini`. Use `mlx` or `groq` for consented recordings (see the privacy notes).

## Phase 4b — make it better with Groq (free): recognisers that vote, a lip hint, a smarter combiner

Groq (checked in its docs today) offers two Whisper models, `whisper-large-v3` and `whisper-large-v3-turbo`, and chat models such as `openai/gpt-oss-120b` (`llama-3.3-70b-versatile` was no longer listed on 28 Oct 2026). Its Whisper accepts a short `prompt` hint. Three ideas, each **tested by score.py before you trust it**:

1. **Voting.** Different recognisers make different mistakes on whispers. The language model sees all transcripts and picks the words that fit.
2. **Lip hint.** One extra Whisper pass is given the lip text as its prompt, so it leans toward words that look right on the lips.
3. **Clean-up (`--enhance`).** Light noise reduction before recognising. It can hurt as easily as help.

Budget: the free Whisper allowance is counted in audio seconds (see the table below). 100 test clips of about 4 s are 400 s per pass; the script waits 3.2 s between calls, so a pass takes about 6 minutes.

Without lips (works on the wSPIRE test set):

```bash
M=~/mac_w2n/work/data/wspire/test.jsonl ; H=~/mac_w2n/work/hyps
./run asr.py --manifest $M --filter mode=Whisper --backend groq --model whisper-large-v3       --out $H/groq_v3.json
./run asr.py --manifest $M --filter mode=Whisper --backend groq --model whisper-large-v3-turbo --out $H/groq_turbo.json
./run asr.py --manifest $M --filter mode=Whisper --backend groq --model whisper-large-v3 --prompt "A short English sentence, whispered." --out $H/groq_v3_prompt.json
./run asr.py --manifest $M --filter mode=Whisper --backend groq --model whisper-large-v3 --enhance --out $H/groq_v3_enh.json
./run fuse.py --manifest $M --audio $H/groq_v3.json $H/groq_turbo.json $H/tuned_small.json --lips-mode none --llm groq --out $H/vote3.json
./run score.py --manifest $M --hyps $H/vote3.json $H/groq_v3.json $H/groq_turbo.json $H/tuned_small.json $H/groq_v3_prompt.json $H/groq_v3_enh.json
```

(`tuned_small.json` is the fine-tuned model from Phase 3. Leave it out if you did not train.)
Try `--llm-model openai/gpt-oss-120b` for the combiner too; it is a reasoning model, so it is slower and the script keeps its thinking short.

With lips (your own recordings), using the **wrong-lips control in the same chain** so nothing leaks:

```bash
O=~/mac_w2n/work/data/own/manifest.jsonl ; H=~/mac_w2n/work/hyps
./run shuffle_lips.py --manifest $O --lips $H/own_lips.json --out $H/own_lips_wrong.json
for L in own_lips own_lips_wrong ; do
  ./run asr.py --manifest $O --backend groq --model whisper-large-v3 --prompt-from $H/$L.json --out $H/${L}_hint.json
  ./run fuse.py --manifest $O --audio $H/own_groq_v3.json $H/own_groq_turbo.json $H/${L}_hint.json --lips $H/$L.json --llm groq --out $H/fused_$L.json
done
./run fuse.py --manifest $O --audio $H/own_groq_v3.json $H/own_groq_turbo.json --lips-mode none --llm groq --out $H/fused_nolips.json
./run score.py --manifest $O --hyps $H/fused_own_lips.json $H/fused_own_lips_wrong.json $H/fused_nolips.json $H/own_groq_v3.json
```

(`own_groq_v3.json` and `own_groq_turbo.json` come from the same `asr.py --backend groq` commands as above, run on `$O`.)
Read it as before: real lips must clearly beat wrong lips, no lips, and the best single recogniser (interval below 0). One caution: the lip text goes to Groq as a prompt, so only do this with recordings whose speakers agreed to cloud processing.

## Phase 5 — the working system on one video

```bash
./run run_pipeline.py --video ~/clips/take01.mp4 --profile local --lora-model ~/mac_w2n/work/runs/small_en_v1/merged --lips --llm mlx
./run run_pipeline.py --video ~/clips/take01.mp4 --profile cloud          # Groq Whisper + Groq LLM, Kokoro on the Mac
./run run_pipeline.py --video ~/clips/take01.mp4 --profile cloud --ensemble --lips --lip-hint   # everything Phase 4b tested
```

It prints the text at each stage and the seconds per stage (use those numbers in the paper, with your Mac model and RAM), and writes `spoken.wav`.

## Free services: what is true today (checked 27 Oct 2026)

| Service | What you get | Watch out for |
| --- | --- | --- |
| Groq (Whisper large-v3 / turbo) | Free key, no card. A third-party article lists about 20 requests/min, 2,000/day, 7,200 audio-seconds/hour, 28,800/day. | Those numbers are not from Groq's own page; your console shows the real limits. Check Groq's data terms before sending anyone's recording. Model names change: `--list-groq-models`. |
| Groq LLMs (fusion) | Free tier, OpenAI-style API. Listed on 28 Oct 2026: `openai/gpt-oss-120b` (default), `openai/gpt-oss-20b`; free tier 1,000 requests/day and 8,000 tokens/min for gpt-oss-120b | Same limits idea; set `GROQ_LLM_MODEL` or use `--llm-model` if a name has gone. Whisper prompt hints are limited to 224 tokens (the script sends about 150 words at most). |
| Gemini API (free tier) | Text and audio models are free | Google says free-tier prompts and answers may be used to improve its products and read by human reviewers. **Do not send recordings of consenting people through it.** The video model is not free, so there is no free "send the whole video" route. |
| Local (MLX, HF, Kokoro) | Free, private, no limits | Uses your Mac's memory and time. |

## If something fails

| What you see | Meaning | Do this |
| --- | --- | --- |
| `brew: command not found` | No Homebrew | Install from https://brew.sh, rerun `./setup_mac.sh` |
| `uv venv` cannot make Python 3.11 | Python not fetched | `uv python install 3.11`, rerun |
| Intel Mac: `mlx` fails | MLX is Apple Silicon only | Use `--backend hf` (slow) or `--backend groq`; skip training or use whisper-base.en |
| mlx model download 404 | Repo name changed | Look up the name at huggingface.co/mlx-community and pass it with `--model` |
| Kokoro error about spaCy / `en_core_web_sm` | Text model missing | `uv pip install --python ~/mac_w2n/work/env/bin/python "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"` |
| Kokoro complains about espeak | Not installed | `brew install espeak-ng` |
| Training: out of memory | Batch too big | `--bs 2 --accum 8`, add `--grad-ckpt`, `--max-sec 10`, close apps; still failing: `--model openai/whisper-base.en` |
| Training: "operator not implemented for MPS" | Missing GPU op | Already falls back to CPU for that op (slower); if it crashes, send me the line |
| Training loss is `nan` | Learning rate too high for MPS | `--lr 5e-5` |
| Training too slow (over about 15 s/step) | Mac too small for this model | Use `whisper-base.en`, fewer clips (`--epochs 1`), or skip fine-tuning and use pretrained + Groq |
| Fine-tuned WER gets worse | Overfit, or wrong text | Check the 5 printed texts in Phase 1; lower `--epochs`, use `--rank 16`; compare with `best` not `last` |
| Whisper repeats the same words | Loop on a short clip | Already capped by duration in `asr.py`; if still odd, use `--beams 1` |
| Groq: 429 / rate limit | Free limit hit | The script waits and retries; the daily audio cap needs another day or the local backend |
| Groq: model not found | Name changed | `./run asr.py --list-groq-models` then `--model <name>` |
| gpt-oss answers come back empty | The reasoning model used its tokens thinking | Use `--llm-model openai/gpt-oss-20b`, or rerun (the script already asks for low reasoning effort) |
| Fusion output looks wrong or chatty | Model ignored the rules | Those answers are rejected and the audio text is kept (see "accepted LLM answers"); try a bigger LLM (`--llm-model mlx-community/Qwen2.5-7B-Instruct-4bit`) |
| `lipread.py`: "missing .../lipenv" | Lip env not built | `./setup_lips.sh` |
| `setup_lips.sh`: Python 3.8 or mediapipe fails | Old Python or wheel missing | In the script change `--python 3.8` to `3.9` or `3.10`, delete `~/mac_w2n/work/lipenv`, rerun |
| Lip text is empty or random | Wrong config or models not unzipped | `ls ~/mac_w2n/work/vsr/configs`, `ls ~/mac_w2n/work/vsr/benchmarks/LRS3/models`; test first on a clear normal-speech video, it should be mostly right. If that is also wrong, the install is the problem, not the idea |
| `lip_worker` import fails | Repo layout differs | `lipread.py` falls back to calling `infer.py`; if that fails too, send me the error |
| Lips look useless on whispers | Model trained on normal TV speech | Expected risk. Report real vs shuffled honestly; the audio-only system is still the product |

If two attempts at one fix fail, stop and send me the exact error text.

## Files

* `setup_mac.sh`, `setup_lips.sh`, `run` (launcher)
* `sentences_20.txt` (20 sentences to whisper on camera), `w2n/make_refs.py`
* `w2n/prep_wspire.py`, `prep_videos.py`, `make_whisper.py` (synthetic whisper, label it "synthetic")
* `w2n/asr.py`, `finetune_lora.py`, `lipread.py` + `lip_worker.py`, `fuse.py`, `speak.py`, `run_pipeline.py`
* `w2n/score.py` (WER/CER, paired bootstrap), `shuffle_lips.py` (wrong-lips control), `common.py`, `check_mac.py`

## What the paper can claim from this

Only claim what the matching table shows: audio-only vs fine-tuned vs lips-with-controls, on speaker-disjoint real whisper (wSPIRE and your pilot recordings), with the machine's chip and RAM and the measured seconds per stage. Synthetic whisper is for debugging, not for claims. A 4-speaker recording set is a pilot, not a benchmark.
