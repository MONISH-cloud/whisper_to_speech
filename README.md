<div align="center">

# Whisper to Speech

**Turn a whispered video into the same words spoken in a clear, natural voice. It runs on a MacBook.**

Fine-tuned Whisper · two-recogniser Judge · automatic lip reading · neural text-to-speech

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20MPS-000000?logo=apple&logoColor=white)
![Whisper](https://img.shields.io/badge/ASR-Whisper%20large--v3--turbo%20%2B%20LoRA-412991)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)

<img src="docs/ui.png" alt="The Whisper to Speech web page" width="820">

</div>

---

## Results at a glance

| | Original Whisper | **This system** |
|---|---|---|
| Whispered speech, own phone videos (WER ↓) | 26.7 % | **6.0 %** (94.0 % word accuracy) |
| Normal speech, same sentences (WER ↓) | 4.7 % | **4.0 %** (96.0 % word accuracy) |
| Whispered speech, wSPIRE test set, 10 unseen speakers (WER ↓) | 19.2 % | **14.8 %** (fine-tuned recogniser alone) |

* Fine-tuning cuts whispered-speech errors on **unseen speakers and unseen sentences by about 23 %**. The 95 % CI of the improvement lies entirely below zero, and **9 of 10** test speakers improved.
* Normal speech does **not** get worse (6.5 % → 6.8 % WER, not a significant difference).
* Whispering costs the original Whisper **about 5.7× more word errors** than speaking normally. This system closes most of that gap.

<img src="docs/results.png" alt="Evaluation charts from the web page" width="820">

---

## How it works

```mermaid
flowchart LR
    V([Video<br/>face + whisper]) --> F[FFmpeg<br/>25 fps video · 16 kHz mono audio]
    F --> A1[Fine-tuned Whisper<br/>large-v3-turbo + LoRA]
    F --> A2[Original Whisper<br/>large-v3-turbo]
    A2 -. confidence .-> G{Audio unclear<br/>or silent?}
    G -- yes --> L[Lip reader<br/>Auto-AVSR · LRS3]
    A1 --> J[Judge<br/>gpt-oss-120b]
    A2 --> J
    L -.-> J
    J --> K[Kokoro-82M<br/>text to speech]
    K --> O([Clear spoken<br/>sentence])
```

1. **Prepare.** FFmpeg converts any input (webcam `.webm`, phone `.mp4`/`.mov`) into 25 fps H.264 with **lossless** audio, then extracts 16 kHz mono audio. Lossy AAC re-encoding was measurably changing whispered transcripts, so the audio stays lossless.
2. **Hear twice.** Two recognisers transcribe the audio:
   * the **fine-tuned** Whisper large-v3-turbo (LoRA, trained on 12 h of whispered and normal speech from wSPIRE)
   * the **original** Whisper large-v3-turbo as a second opinion.

   They make *different* mistakes. The fine-tuned model fixes gross whisper failures, and the original is sometimes right where the fine-tuned model slips.
3. **Read lips only when needed.** If the original Whisper's confidence is low (mean segment log-probability ≤ −0.5) or the audio is effectively silent (RMS < 3·10⁻⁴), the **lip reader** runs. Otherwise it is skipped. The gate exists because, on clearly spoken audio, lip text made correct sentences *worse*.
4. **Judge.** A language model, **gpt-oss-120b**, reads all transcripts (plus lip text, if used) and writes the single most likely sentence. Strict rules apply: keep the audio's wording unless there is clear evidence, never add words that no input contains, and output one sentence only. Answers that break the rules (empty, chatty, too short or too long) are **rejected** and the majority transcript is kept. With no API key, an on-device **Qwen2.5-3B-Instruct (4-bit)** acts as the Judge, so the whole system can run offline.
5. **Speak.** **Kokoro-82M** reads the final sentence aloud in one fixed, natural voice (`af_heart`).

If the audio is completely silent, the system does not trust Whisper, which tends to invent text such as *"Thank you."* on silence. It answers from the lips alone, or says nothing.

### Models

| Stage | Model | Size | Runs on |
|---|---|---|---|
| Recogniser (main) | [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) + **LoRA (this work)** | 809 M (+27.9 M trained) | Mac GPU (PyTorch MPS) |
| Recogniser (second opinion) | [Whisper large-v3-turbo, MLX](https://huggingface.co/mlx-community/whisper-large-v3-turbo) | 809 M | Mac GPU (MLX) |
| Lip reader | [Auto-AVSR visual-only, LRS3](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) (WER 19.1 on LRS3) | Conformer 12 + 6 layers | Mac CPU |
| Judge | [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) via Groq · offline fallback [Qwen2.5-3B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit) | 117 B MoE · 3 B | Cloud · Mac GPU |
| Voice | [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | 82 M | Mac |

---

## Quick start

**Requirements:**
* an Apple Silicon Mac (tested on an M5 MacBook Air, 16 GB, macOS 26.1)
* [Homebrew](https://brew.sh)
* about 10 GB of free disk space

Intel Macs and Linux work through the slower PyTorch backend.

```bash
git clone https://github.com/MONISH-cloud/whisper_to_speech.git
cd whisper_to_speech
chmod +x run setup_mac.sh setup_lips.sh
./setup_mac.sh                 # FFmpeg, espeak-ng, Python 3.11 env in ./work/env (10–20 min)
./run app.py                   # open http://127.0.0.1:7860
```

Every script runs through `./run`, which uses the project's own Python environment and settings. Don't use the system `python`.

### Optional: the cloud Judge (better and faster)

Create a free key at [console.groq.com](https://console.groq.com). Put it in `work/.env`, which is ignored by git and never committed:

```bash
echo 'GROQ_API_KEY=your_key_here' >> work/.env
```

Without a key, the on-device Judge (Qwen2.5-3B) is used automatically, and nothing leaves the Mac.

### Optional: lip reading

```bash
./setup_lips.sh                # separate Python 3.8 env, so it can't break the main one
```

The model files are on Google Drive, so the script prints the one manual download step: the LRS3 visual-only model and the LRS3 language model, unzipped into `work/vsr/benchmarks/LRS3/`.

### The fine-tuned model

The fine-tuned weights (1.5 GB) aren't stored in git. Train them yourself with [`KAGGLE_TRAINING_PROMPT.md`](KAGGLE_TRAINING_PROMPT.md), which takes about 8 h on a free Kaggle T4, and put the merged folder at `work/runs/<name>/merged/`. The page finds it automatically. Without it, the system uses the original Whisper.

---

## Usage

**Web page:** record with the webcam, upload a video, or pick a test clip, then press **Convert to speech**. The page always runs the best measured setup, with no settings to tune. It shows:
* the final sentence and its spoken audio
* what each stage heard
* an accuracy check against the true sentence, if you type it.

**Command line:**

```bash
# the full system on one video (what the page runs)
./run run_pipeline.py --video clip.mp4 --profile local --llm groq \
      --lora-model work/runs/turbo_synth/merged --add-original --lips

# speech only, fully on-device
./run run_pipeline.py --video clip.mp4 --profile local --llm mlx

# just the voice
./run speak.py --sentence "Pull the lever down slowly." --out hello.wav
```

Each run prints the text at every stage and the seconds per stage. It writes `audio.wav`, `result.json` and `spoken.wav` to `work/out/<clip>/`.

---

## Training

| Setting | Value |
|---|---|
| Base model | `openai/whisper-large-v3-turbo` |
| Method | LoRA r = 32, α = 64, dropout 0.05 on `q/k/v/out_proj, fc1, fc2` (encoder **and** decoder) |
| Trainable | 27.9 M of 836.7 M parameters (3.33 %) |
| Data | wSPIRE, whispered + normal, Headset + iPhone: **14,589 clips, 73 speakers, 12 h** |
| Split | by sentence set (1–7 train, 8 val, 9 test), which is also speaker-disjoint: no shared speakers or sentences |
| Augmentation | ±6 dB gain; white noise at 5–30 dB SNR (p = 0.3); **synthetic whisper** (LPC devoicing) on 30 % of normal clips |
| Optimisation | AdamW, lr 1e-4, cosine schedule, 5 % warm-up, batch 16, fp16, gradient checkpointing |
| Run | 2 epochs, 1,824 steps, **8.1 h on one Kaggle T4** |
| Validation WER | 14.2 % → 11.9 % → **10.8 %** |

**Data-quality note:** wSPIRE transcripts contain breath and noise marks (`noi`, `snoi`, `pnoi`) in 5 % of training texts. They leak into the model's output unless filtered. Data preparation and recogniser output now strip them, and all reported test scores were rescored without them.

---

## Evaluation

All scores are WER/CER after Whisper's English text normaliser. Significance comes from a **paired bootstrap** (2,000 resamples, 95 % CI). A difference counts as "clearly better" only if the whole interval lies below zero.

<details>
<summary><b>wSPIRE test set: 10 unseen speakers, 1,000 clips per mode</b></summary>

| Test | Original | Fine-tuned | CER difference [95 % CI] |
|---|---|---|---|
| Whispered | WER 19.2 %, CER 9.6 % | **WER 14.8 %, CER 7.1 %** | −2.5 [−3.2, −1.8]: clearly better |
| Normal | WER 6.5 %, CER 2.3 % | WER 6.8 %, CER 2.6 % | +0.3 [−0.0, +0.6]: no clear difference |

| Group (whispered WER) | Original → Fine-tuned |
|---|---|
| Headset | 24.1 % → **17.7 %** |
| iPhone | 14.3 % → **11.9 %** |
| Female speakers | 17.7 % → **13.1 %** |
| Male speakers | 20.7 % → **16.6 %** |

</details>

<details>
<summary><b>Own phone videos: 20 sentences, whispered (one speaker, never used in training)</b></summary>

| System | WER | CER | Fully correct |
|---|---|---|---|
| Original Whisper-turbo | 26.7 % | 18.0 % | 9 / 20 |
| Whisper large-v3 | 20.7 % | 14.1 % | 11 / 20 |
| Fine-tuned Whisper-turbo | 12.7 % | 9.9 % | 9 / 20 |
| Fine-tuned + original → Judge (on-device Qwen2.5-3B) | 7.3 % | 5.5 % | 12 / 20 |
| Fine-tuned + original → Judge (gpt-oss-120b) | 6.7 % | 5.2 % | 12 / 20 |
| **Final system** (+ lips when unclear) | **6.0 %** | | **13 / 20** |

With n = 20, the differences *between* combined systems are within chance. Each combined system is clearly better than the original Whisper.

</details>

Full numbers, per-speaker tables, qualitative examples and runtimes are in [**PAPER_DATA.md**](PAPER_DATA.md).

### Runtime on a MacBook Air M5

| Stage | Time per clip |
|---|---|
| Fine-tuned Whisper (MPS) | about 1.8 s |
| Original Whisper (MLX) | about 1.0 s |
| Judge, gpt-oss-120b / Qwen2.5-3B | about 0.7 s / about 7 s |
| Lip reader (CPU, only when needed) | about 9–15 s |
| Kokoro voice | about 6–11 s incl. loading |
| **Whole page** | **about 10–25 s** |

---

## Project structure

```
├── run                       launcher: right Python, env vars, private .env
├── setup_mac.sh              main environment (Python 3.11)
├── setup_lips.sh             lip-reading environment (Python 3.8, optional)
├── sentences_20.txt          the 20 test sentences
├── w2n/
│   ├── app.py                web page (Gradio)          ── results_view.py: charts
│   ├── run_pipeline.py       the whole system on one video
│   ├── asr.py                Whisper backends: MLX, PyTorch/HF, Groq
│   ├── fuse.py               the Judge: prompt, rules, rejection
│   ├── lipread.py            lip-reading wrapper        ── lip_worker.py
│   ├── speak.py              Kokoro text-to-speech
│   ├── finetune_lora.py      LoRA fine-tuning
│   ├── prep_wspire.py        wSPIRE → train/val/test manifests
│   ├── prep_videos.py        own videos → manifest      ── make_refs.py
│   ├── make_whisper.py       synthetic whisper (LPC devoicing)
│   ├── score.py              WER/CER + paired bootstrap ── shuffle_lips.py: wrong-lips control
│   └── common.py, check_mac.py
├── KAGGLE_TRAINING_PROMPT.md how to reproduce the fine-tuning on Kaggle
├── PAPER_DATA.md             every number, for the report/paper
└── docs/RUNBOOK.md           step-by-step experiment guide
```

`work/` (environments, models, data, results, private `.env`) is created locally and never committed.

---

## Limitations

* **Small real-use test.** The phone-video set is 20 sentences from one speaker. wSPIRE (10 speakers, 2,000 clips) is the main evidence for fine-tuning.
* **Read speech.** Both test sets are read sentences. Spontaneous speech, names and rare words may be harder, and the Judge benefits from predictable sentences.
* **Lip reading** was evaluated only qualitatively. The model was trained on normal TED speech, not whispers, which is why it is gated.
* **One output voice.** The speaker's own voice is not preserved, by design.
* **Cloud Judge.** With a Groq key, the *transcripts* (text, not audio) are sent to Groq. Use the on-device Judge for sensitive recordings.

## Ethics and licences

Record only people who have given informed consent. wSPIRE is used under the IISc SPIRE Lab's terms. Third-party licences:
* Whisper: MIT
* gpt-oss: Apache 2.0
* Kokoro-82M: Apache 2.0
* MediaPipe: Apache 2.0
* Qwen2.5-3B: Qwen Research License
* Auto-AVSR code and models: non-commercial research only, trained on LRS3.

## Acknowledgements

* **Whisper:** Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, 2023.
* **LoRA:** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
* **Auto-AVSR:** Ma et al., *Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels*, ICASSP 2023.
* **wSPIRE:** parallel neutral/whispered speech corpus, SPIRE Lab, Indian Institute of Science.
* **Kokoro-82M** by hexgrad · **gpt-oss** by OpenAI · **Qwen2.5** by Alibaba · **MLX** by Apple · **Groq** for hosted inference.
