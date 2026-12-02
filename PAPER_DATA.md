# Whisper → Speech: data pack for the research paper

All numbers below were measured in this project (Kaggle training run and runs on the MacBook Air, 28–30 Oct 2026).
Source files are listed in section 13. WER = word error rate, CER = character error rate (both after Whisper's
English text normaliser). "Accuracy" = 100% − WER (an easier reading; report WER/CER as the primary metrics).

---

## 1. Research question and contributions

**Question.** Can a whispered video be turned into the same words spoken in a clear, normal voice, and how much do
(a) fine-tuning the speech recogniser on whispered speech, (b) combining several recognisers with a language model,
and (c) lip reading contribute?

**Contributions (supported by the data below)**
1. A complete, modular whisper → text → normal-speech pipeline that can run **entirely on a laptop** (Apple M5, 16 GB).
2. **LoRA fine-tuning of Whisper large-v3-turbo on wSPIRE** reduces whispered-speech errors on unseen speakers and
   unseen sentences, without a clear loss on normal speech.
3. **Text-level combination** of two recognisers by a language model further reduces errors on real phone recordings;
   a **fully on-device** combination (small local LLM) performs on par with cloud-based combinations in the pilot.
4. A negative/cautionary result: **lip reading via text-level (late) fusion can harm** clearly spoken input; a
   confidence gate is needed.
5. A data-quality finding: **noise-annotation tokens in wSPIRE transcripts** (`noi`, `snoi`, `pnoi`) leak into
   training and evaluation unless filtered.

---

## 2. Hardware and software

| Item | Value |
|---|---|
| Inference machine | MacBook Air, Apple **M5**, **16 GB** unified memory, macOS 26.1 (arm64) |
| Training machine | **Kaggle** notebook, NVIDIA **Tesla T4** (15,360 MiB), driver 580.178.04 |
| Python | 3.11 (main), 3.8 (lip-reading environment) |
| Training libraries | torch 2.11.0+cu128, transformers 5.21.0, peft 0.21.2 |
| Mac libraries | torch 2.14.1 (MPS), transformers 5.21.0, peft 0.21.2, mlx 0.32.4, mlx-whisper 0.4.3, mlx-lm, kokoro 0.9.4, gradio 6.30.0 |
| Lip-reading libraries | torch 2.4.1 (CPU), mediapipe 0.10.10 |
| Media | FFmpeg (Homebrew), espeak-ng |
| Engineering note | On M5 + macOS 26.1, MLX's M5-specific GPU kernels failed to compile; MLX was run with the previous GPU generation's kernels (`MLX_METAL_GPU_ARCH=applegpu_g16s`). |

---

## 3. Models used

| Role | Model | Size | Runs on | Notes |
|---|---|---|---|---|
| Speech recognition (on-device) | **Whisper large-v3-turbo** (OpenAI) | ≈809 M parameters | Mac GPU via MLX (original) / PyTorch MPS (fine-tuned) | Large-v3 encoder, 4-layer decoder |
| Speech recognition (fine-tuned) | Whisper large-v3-turbo + **LoRA** (this work), merged | ≈809 M (+27.9 M trained) | Mac GPU via PyTorch MPS | Stored float16, Hugging Face format |
| Speech recognition (cloud) | **Whisper large-v3** | ≈1.55 B | Cloud inference service | Full 32-layer decoder |
| Speech recognition (cloud, tested, not kept) | Whisper large-v3-turbo | ≈809 M | Cloud inference service | |
| Lip reading | **Auto-AVSR visual-only model, LRS3** (`LRS3_V_WER19.1`) | Conformer: 12 encoder layers, 6 decoder layers, d=768, 12 heads | Mac CPU | 3D-conv + ResNet front-end; hybrid CTC/attention; subword Transformer LM (weight 0.3); beam 40; CTC weight 0.1; MediaPipe face/mouth tracking |
| Combiner (cloud) | **gpt-oss-120b** (OpenAI open-weight) | ≈117 B total (mixture-of-experts) | Cloud inference service | temperature 0, reasoning effort "low", max 600 tokens |
| Combiner (on-device) | **Qwen2.5-3B-Instruct**, 4-bit MLX | ≈3 B | Mac GPU via MLX | greedy, max 80 tokens |
| Speech synthesis | **Kokoro-82M** | 82 M | Mac | voice `af_heart`, 24 kHz, StyleTTS2-family acoustic model |

---

## 4. Datasets

### 4.1 wSPIRE (training and main test)
Parallel neutral/whispered read speech (MOCHA-TIMIT sentence sets), multiple devices, Indian English, IISc SPIRE Lab.
Used devices: **Headset** and **iPhone**. Split **by sentence set**: sets 1–7 train, set 8 validation, set 9 test.
Each speaker reads one set, so the split is also **speaker-disjoint** (0 shared speakers, 0 shared sentences).

| Split | Clips | Speakers (F/M) | Hours | Whisper / Neutral | Headset / iPhone |
|---|---|---|---|---|---|
| Train | 14,589 | 73 (29 / 44) | 12.00 | 7,297 / 7,292 | 7,294 / 7,295 |
| Validation | 1,800 (200 used per check) | 9 (1 / 8) | 1.49 | 900 / 900 | 900 / 900 |
| Test | 2,000 | 10 (5 / 5) | 1.78 | 1,000 / 1,000 | 1,000 / 1,000 |

Test speakers: 019, 027, 036, 044, 053, 062, 071, 080, 089, 099.
Overlap with the personal test sentences (section 4.2): **none** (exact or near).

**Annotation issue found.** wSPIRE transcripts contain breath/noise marks `noi`, `snoi`, `pnoi`. They appeared in
**732 / 14,589 training texts (5.0%)** and **76 / 2,000 test references (46 whispered)**. They were not filtered
during this training run, so the model learned to emit them. All test results below are **rescored with the marks
removed from references and hypotheses**; the filter is now part of data preparation and recognition output.

### 4.2 Personal pilot set (real-use test)
One speaker, the project's 20 everyday sentences (`sentences_20.txt`), each recorded **whispered and in a normal
voice** as phone videos (transferred via WhatsApp, i.e. compressed), face visible. Never used for training or tuning.

| | Clips | Duration per clip | Total audio |
|---|---|---|---|
| Whispered | 20 | 3.7–5.4 s | ≈ 90 s |
| Normal voice | 20 | 4.4–6.1 s | ≈ 101 s |

Two sentences of the original list were replaced because they resembled the combiner's built-in examples.

---

## 5. Fine-tuning setup

| Setting | Value |
|---|---|
| Base model | `openai/whisper-large-v3-turbo` |
| Method | LoRA, rank r = 32, α = 64, dropout 0.05, no bias |
| LoRA targets | q_proj, k_proj, v_proj, out_proj, fc1, fc2 (attention + feed-forward, **encoder and decoder**) |
| Trainable parameters | 27,852,800 of 836,730,880 (3.33%) |
| Training data | wSPIRE train, modes **Whisper + Neutral** |
| Augmentation | random gain ±6 dB; additive white noise with p = 0.3 at SNR 5–30 dB; **synthetic whisper** for 30% of neutral clips (LPC devoicing: per-frame LPC envelope kept, excitation replaced by noise) |
| Max clip length | 15 s |
| Target text | sentence case (first letter capital, final period); prefix tokens English / transcribe |
| Batch | 4 × gradient accumulation 4 = **16** clips per step |
| Optimiser | AdamW, lr 1e-4, weight decay 0.01, gradient clipping 1.0 |
| Schedule | linear warm-up over 5% of steps, then cosine decay (planned over 3 epochs) |
| Precision / memory | float16 autocast + GradScaler (LoRA weights float32), gradient checkpointing |
| Steps | 912 per epoch; **2 epochs = 1,824 steps** completed (3 planned; stopped by the session time limit) |
| Speed | 14.0 s per step on a T4 |
| Time | 455.6 min training incl. validation; 8.14 h total notebook |
| Model selection | best validation CER after each epoch (greedy decoding, 200 validation clips) |
| Output | adapter merged into the weights, saved float16 safetensors (1.5 GB); adapter alone 106 MB |

**Validation curve (200 clips, before noise-mark rescoring)**

| Checkpoint | WER | CER |
|---|---|---|
| Before training | 14.2% | 7.5% |
| After epoch 1 | 11.9% | 5.8% |
| After epoch 2 (selected) | **10.8%** | **5.5%** |

---

## 6. Inference and combination settings

| Component | Setting |
|---|---|
| Audio | mono, 16 kHz; video-to-audio via FFmpeg; audio kept lossless in the interface (AAC re-encoding changed whispered results) |
| Whisper via MLX (original, on Mac) | temperature 0, no conditioning on previous text, language English (greedy decoding) |
| Whisper via PyTorch (fine-tuned, on Mac; all wSPIRE test runs) | beam search, 5 beams; max new tokens ≈ 8 per second of audio + 16 |
| Cloud Whisper | temperature 0, language English |
| Loop guard | output capped at 5 words/second of audio + 8 |
| Noise-mark filter | `noi`, `snoi`, `pnoi` removed from every recogniser's output |
| Combiner input | all transcripts (and lip text, if used), labelled AUDIO 1..n / LIPS |
| Combiner prompt | rules: keep audio wording unless clear evidence; never add words absent from all inputs; output one sentence only. Four worked examples, one where the lips are wrong and the audio is kept |
| Rejection rule | LLM answer rejected (majority/first transcript kept) if empty, contains ":" or has < 0.5× − 1 or > 1.6× + 2 the words of the audio transcript |
| Lip confidence gate | lips used only if mean segment average log-probability of on-device Whisper ≤ −0.5 (first guess; to be tuned on whispered data) |
| Statistics | paired bootstrap of the CER difference, 2,000 resamples, 95% interval; "clearly better" only if the whole interval is below 0 |

---

## 7. Results

### 7.1 wSPIRE test set: unseen speakers and unseen sentences (noise marks removed)

| Test | Original Whisper-turbo | Fine-tuned | CER difference [95% CI] | Verdict |
|---|---|---|---|---|
| **Whispered** (n = 1,000) | WER 19.2%, CER 9.6% | **WER 14.8%, CER 7.1%** | −2.5 [−3.2, −1.8] | **Fine-tuned clearly better** |
| Normal (n = 1,000) | WER 6.5%, CER 2.3% | WER 6.8%, CER 2.6% | +0.3 [−0.0, +0.6] | No clear difference |

Relative reduction in whispered WER: **≈ 23%**. (Before removing the noise marks: 19.5% → 15.2% whispered, 6.9% →
7.1% normal; same conclusions.) Word accuracy, whispered: 80.8% → 85.2%; normal: 93.5% → 93.2%.

### 7.2 wSPIRE by device and gender (WER, noise marks removed)

| Group | Whispered: original → fine-tuned | Normal: original → fine-tuned |
|---|---|---|
| Headset | 24.1% → **17.7%** | 6.9% → 7.7% |
| iPhone | 14.3% → **11.9%** | 6.2% → 5.9% |
| Female speakers (5) | 17.7% → **13.1%** | 5.6% → 5.9% |
| Male speakers (5) | 20.7% → **16.6%** | 7.5% → 7.8% |

### 7.3 wSPIRE per speaker (WER, 100 clips per speaker per mode)

| Speaker | Whispered: original | Whispered: fine-tuned | Normal: original | Normal: fine-tuned |
|---|---|---|---|---|
| 019 | 19.2 | **13.4** | 3.8 | 5.0 |
| 027 | 16.9 | **14.7** | 7.2 | 8.0 |
| 036 | 18.8 | **14.4** | 5.5 | 4.7 |
| 044 | 7.9 | **5.8** | 3.2 | 3.5 |
| 053 | 19.5 | **14.8** | 7.3 | 7.8 |
| 062 | 14.0 | **13.0** | 4.4 | 4.8 |
| 071 | 15.2 | **11.9** | 5.1 | 4.4 |
| 080 | 27.3 | **19.9** | 10.2 | 11.9 |
| 089 | 40.3 | **25.1** | 12.6 | 11.9 |
| 099 | **12.7** | 15.4 | 5.7 | 6.3 |

Whispered: improved for **9 of 10** speakers (largest gains for the hardest speakers); worse for 1 (099).
Because clips within a speaker are correlated, the clip-level bootstrap interval in 7.1 is likely too narrow; the
per-speaker table is the more conservative evidence.

### 7.4 Personal pilot set: whispered (n = 20, one speaker, phone recordings)

| # | System | WER | Word acc. | CER | Fully correct | Data leaves device |
|---|---|---|---|---|---|---|
| 1 | Original Whisper-turbo (MLX) | 26.7% | 73.3% | 18.0% | 9/20 | No |
| 2 | Cloud Whisper large-v3 | 20.7% | 79.3% | 14.1% | 11/20 | Audio |
| 3 | Cloud Whisper large-v3-turbo | 33.3% | 66.7% | 23.7% | 9/20 | Audio |
| 4 | #1 + #2 → gpt-oss-120b | 16.0% | 84.0% | 10.7% | 12/20 | Audio + text |
| 5 | #1 + #2 + #3 → gpt-oss-120b | 21.3% | 78.7% | 14.8% | 13/20 | Audio + text |
| 6 | **Fine-tuned Whisper-turbo** (PyTorch) | 12.7% | 87.3% | 9.9% | 9/20 | No |
| 7 | #6 + #2 → gpt-oss-120b | 7.3% | 92.7% | 5.2% | 13/20 | Audio + text |
| 8 | #6 + #1 → gpt-oss-120b | **6.7%** | **93.3%** | 5.2% | 12/20 | Text |
| 9 | #6 + #2 + #1 → gpt-oss-120b | 7.3% | 92.7% | **5.0%** | 13/20 | Audio + text |
| 10 | **#6 + #1 → Qwen2.5-3B (fully on-device)** | 7.3% | 92.7% | 5.5% | 12/20 | **No** |

### 7.5 Personal pilot set: normal voice (n = 20)

| System | WER | Word acc. | CER | Fully correct |
|---|---|---|---|---|
| Original Whisper-turbo (MLX) | 4.7% | 95.3% | 3.7% | 17/20 |
| Cloud Whisper large-v3 | 4.7% | 95.3% | 3.7% | 17/20 |
| Fine-tuned Whisper-turbo | 5.3% | 94.7% | 4.2% | 17/20 |
| Fine-tuned + cloud large-v3 → gpt-oss-120b | 4.0% | 96.0% | 3.7% | 18/20 |

Whispered vs normal with the original model on the same sentences and speaker: **26.7% vs 4.7% WER** (≈ 5.7× more
word errors when whispering).

### 7.6 Significance tests on the pilot set (CER difference, first minus second, 95% CI)

| Comparison | Difference [95% CI] | Verdict |
|---|---|---|
| Fine-tuned vs original | −8.0 [−19.4, +3.2] | not clear (n = 20) |
| Cloud large-v3 vs original | −3.9 [−10.9, +3.1] | not clear |
| #4 (original + cloud → gpt-oss) vs original | −7.2 [−13.6, −1.4] | **clearly better** |
| #7 (fine-tuned + cloud → gpt-oss) vs fine-tuned | −4.7 [−11.3, −0.2] | **clearly better** |
| #8 (fine-tuned + original → gpt-oss) vs fine-tuned | −4.7 [−11.4, +0.0] | borderline, not clear |
| #10 (fully on-device) vs fine-tuned | −4.4 [−11.0, +0.3] | not clear |
| **#10 (fully on-device) vs original** | −12.5 [−21.4, −4.8] | **clearly better** |
| #7 vs #8, #9, #10 | +0.1, +0.2, −0.4 (all CIs include 0) | no clear difference |
| #5 (3 voices) vs #4 (2 voices) | +4.1 [−0.8, +11.6] | not clear (3 voices numerically worse) |
| Normal: fine-tuned vs original | +0.5 [+0.0, +1.3] | not clear |

Note on #6 vs #1: the original ran through MLX with greedy decoding, the fine-tuned model through PyTorch with
5-beam search. A same-engine control (original via PyTorch, 5 beams) is still to be run.

### 7.7 Lip-reading observations (qualitative, normal-voice clip)
On a clearly spoken clip ("Hello everyone, so myself Amit, I am a boy."), on-device Whisper was fully correct. The lip
reader produced "HELLO EVERYONE SO MAX IF I MEET AND I'M IN" (25 fps input) / "HELLO EVERYONE SO MARCEL AHMED AND"
(30 fps input). Text-level fusion with the on-device LLM changed the correct sentence to "…so I'm Max, and I'm a
boy." (4 of 9 words wrong); adding a "lips are wrong" example alone did not prevent it ("…so I am Marcel Ahmed").
With the confidence gate (Whisper confidence −0.46 > −0.5), the lips were skipped and the output stayed correct.
A systematic lip evaluation (real vs shuffled vs no lips) on whispered video is still to be done.

### 7.8 Runtime on the MacBook Air (per clip, measured)

| Stage | Time |
|---|---|
| Original Whisper-turbo, MLX | ≈ 1.0 s per clip (batch of 20; ≈ 2.5–5 s single run incl. loading) |
| Fine-tuned Whisper-turbo, PyTorch MPS | ≈ 1.8 s per clip (batch of 20) |
| Cloud Whisper large-v3 | ≈ 0.4 s per request (+ 3.2 s pacing for the free tier) |
| Lip reading (CPU, incl. model loading) | ≈ 9–15 s |
| Combiner gpt-oss-120b (cloud) | ≈ 0.7 s per sentence |
| Combiner Qwen2.5-3B (on-device) | ≈ 7 s incl. loading (first use downloads the model) |
| Kokoro speech synthesis | ≈ 6–11 s incl. model loading |
| Whole pipeline in the interface | ≈ 10 s (on-device), ≈ 20–25 s (combined or with lips) |

---

## 8. Qualitative examples (personal whispered set)

| # | Reference | Original Whisper-turbo | Fine-tuned | Fully on-device combination (#10) |
|---|---|---|---|---|
| 02 | Please bring the blue book to my room. | Please take the blue boat to my room. | please take the blue book to measure. | Please take the blue book to my room. |
| 03 | She had a warm cup of tea this morning. | I'm a fan of the cup of tea this morning. | share a warm cup of tea this morning. | share a warm cup of tea this morning. |
| 06 | The children played in the garden all afternoon. | Did you let me in the garden all afternoon? | the children play in the garden all afternoon. | the children play in the garden all afternoon. |
| 07 | The train leaves from platform number four. | The train leaves from platform number 4 | the dragonly soothed and found number four. | The train leaves from platform number 4. |
| 08 | Open the window and let some air in. | Open the window and let's up in. | open the window and let some air in. | Open the window and let some air in. |
| 11 | Put the keys on the kitchen table. | But the keys were the kitchen demon. | put the keys on the kitchen table. | put the keys on the kitchen table. |
| 13 | Can you pass me the salt and pepper? | Can you pass me the salt and pepper? | can you mask me with salt and pepper | Can you pass me the salt and pepper? |
| 15 | She bought fresh bread and ripe apples. | See more fresh bread and life happens. | she bought fresh paint and ripe apples | she bought fresh paint and ripe apples |
| 19 | Bring your umbrella because it may rain. | I think I'm gonna put it up because I'm amazing. | think your umbrella because it may rain. | think your umbrella because it may rain. |
| 20 | The teacher wrote a long word on the board. | The deeds have looked a long word on the board. | the teacher wrote a long word on the board | The teacher wrote a long word on the board |

Patterns: the fine-tuned model fixes gross acoustic failures (#11, #19, #20) but can fail where the original was right
(#07, #13); combining the two recovers both (#07, #13). Remaining errors are near-homophones in whisper
("bread"→"paint", "bring"→"think", "she had"→"share").

---

## 9. Problems found and how they were handled (useful for "Implementation" / "Lessons learned")

| Problem | Effect | Handling |
|---|---|---|
| wSPIRE noise marks in transcripts | model wrote "Pnoi…", "…noi" on clips with breath at the edges; inflated/deflated scores | filtered from output and from training-text preparation; test rescored |
| MLX GPU kernels on M5 / macOS 26.1 | on-device Whisper crashed | MLX run with previous-generation kernels |
| AAC re-encoding of audio in the interface | changed whispered recognition ("Meera" → "Mira") | audio kept lossless (ALAC) |
| Lip text in late fusion | correct sentences changed into wrong ones | confidence gate; lips only for uncertain audio |
| Third, weaker recogniser in the vote | combination numerically worse | use the two strongest recognisers |
| Session time limit on Kaggle | 2 of 3 planned epochs | best checkpoint by validation CER; cosine schedule had not fully decayed |
| Newest mediapipe (1.x) incompatible with the lip repo | lip environment failed | pinned mediapipe 0.10.10 |

---

## 10. Threats to validity and limitations

- **Pilot size:** the personal set has 20 sentences × 2 modes from **one speaker**; most differences between combined
  systems are within chance. wSPIRE (10 test speakers, 1,000 clips per mode) is the main evidence for fine-tuning.
- **Correlated clips:** clip-level bootstrap ignores speaker clustering; intervals are likely optimistic.
- **Engine/decoding confound** on the pilot set (MLX greedy vs PyTorch 5-beam) for original vs fine-tuned.
- **Read speech, simple sentences:** both test sets are read sentences; the LLM combiner benefits from predictable
  everyday sentences; spontaneous speech, names and rare words may behave differently.
- **Training stopped after 2 epochs**; a third epoch might change results slightly.
- **Synthetic whisper** was used only as training augmentation, never as test data.
- **Lip reading** was evaluated only qualitatively; the model is trained on normal TED speech, not whispers.
- **Single output voice:** speaker identity is not preserved (design choice).
- **WhatsApp transfer** compressed the personal recordings; real deployment audio may differ.

---

## 11. Ethics, privacy and licences (check before publishing)

- **Consent:** personal recordings are of the author; any other speaker needs informed consent naming the use.
- **Cloud processing:** cloud recognisers/combiner receive audio and/or text; use only with consent. The fully
  on-device configuration (#10) sends nothing off the device.
- **wSPIRE:** use under the SPIRE Lab's terms; confirm that training on a cloud notebook (private dataset) and sharing
  the derived model are allowed.
- **Lip-reading code/models:** BSD-style licence with conditions: non-commercial research / benchmarking only; trained
  on LRS3 (BBC/TED content), which must not be used for commercial training.
- **Other components:** Whisper (MIT), gpt-oss (Apache 2.0), Kokoro-82M (Apache 2.0), MediaPipe (Apache 2.0),
  Qwen2.5-3B (Qwen Research License: check terms; non-commercial).

---

## 12. Still to do before submission

1. Same-engine control: original Whisper-turbo via PyTorch with 5 beams on the pilot set.
2. Larger personal/real-use test: more sentences and several consenting speakers (whispered + normal, on video).
3. Systematic lip evaluation on whispered video: real vs shuffled vs no lips, and tuning of the confidence gate.
4. Optional: retrain with the noise marks filtered and a full third epoch; report both.

---

## 13. Reproducibility: where everything is

| What | Path (in `~/mac_w2n`) |
|---|---|
| Code | `w2n/` (`prep_wspire.py`, `finetune_lora.py`, `asr.py`, `fuse.py`, `lipread.py`, `speak.py`, `run_pipeline.py`, `score.py`, `app.py`) |
| Fine-tuned model | `work/runs/turbo_synth/merged/` (adapter: `work/runs/turbo_synth/best/`) |
| Kaggle reports | `work/kaggle_export/` (`ENV.txt`, `CHANGES.md`, `log_training.txt`, `scores.txt`, `split_speakers.txt`, `train/val/test.jsonl`, `hyps/`) |
| Rescored (marks removed) | `work/kaggle_export/clean/` |
| Personal test lists | `work/data/me/whisper.jsonl`, `work/data/me/neutral.jsonl`; clips in `clips_whisper/`, `clips_normal/` |
| All pilot transcripts | `work/hyps/me_*.json` |
| Re-score anything | `./run score.py --manifest <list.jsonl> --hyps <a.json> <b.json> [--by speaker|device|gender]` |

---

## 14. References (verify details before citing)

- Radford, A. et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). ICML.
- Hu, E. J. et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
- Singhal, B., Naini, A. R., Ghosh, P. K. (2021). *wSPIRE: A Parallel Multi-Device Corpus in Neutral and Whispered Speech.* O-COCOSDA.
- Wrench, A. (1999). *The MOCHA-TIMIT articulatory database.* Queen Margaret University College.
- Ma, P., Petridis, S., Pantic, M. (2022). *Visual Speech Recognition for Multiple Languages in the Wild.* Nature Machine Intelligence (arXiv:2202.13084).
- Ma, P. et al. (2023). *Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels.* ICASSP.
- Afouras, T., Chung, J. S., Zisserman, A. (2018). *LRS3-TED: a large-scale dataset for visual speech recognition.* arXiv:1809.00496.
- Gulati, A. et al. (2020). *Conformer: Convolution-augmented Transformer for Speech Recognition.* Interspeech.
- Watanabe, S. et al. (2017). *Hybrid CTC/Attention Architecture for End-to-End Speech Recognition.* IEEE JSTSP.
- Rouditchenko, A. et al. (2024). *Whisper-Flamingo: Integrating Visual Features into Whisper for Audio-Visual Speech Recognition and Translation.* Interspeech (arXiv:2406.10082).
- Lin, Z. et al. (2023). *Improving Whispered Speech Recognition Performance using Pseudo-whispered based Data Augmentation.* ASRU (arXiv:2311.05179).
- AISHELL6-Whisper (2025). *A Chinese Mandarin Audio-visual Whisper Speech Dataset with Speech Recognition Baselines.* arXiv:2509.23833.
- Yeo, J. H. et al. (2024). *Personalized Lip Reading: Adapting to Your Unique Lip Movements with Vision and Language.* arXiv:2409.00986.
- Fiscus, J. G. (1997). *A post-processing system to yield reduced word error rates: ROVER.* IEEE ASRU.
- Bisani, M., Ney, H. (2004). *Bootstrap estimates for confidence intervals in ASR performance evaluation.* ICASSP.
- OpenAI (2025). *gpt-oss-120b & gpt-oss-20b model card.*
- Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
- Li, Y. A. et al. (2023). *StyleTTS 2.* NeurIPS. Kokoro-82M (hexgrad), Hugging Face model card.
- Lugaresi, C. et al. (2019). *MediaPipe: A Framework for Building Perception Pipelines.* arXiv:1906.08172.
