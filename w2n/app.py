"""Local web page for the pipeline: record (webcam + mic), upload, or pick a test clip; see every stage; hear it spoken.

  ./run app.py            then open http://127.0.0.1:7860   (only this Mac can reach it)

No settings: it always runs the configuration that scored best on the own whispered test clips:
fine-tuned Whisper-turbo + original Whisper-turbo (both on this Mac) -> judge LLM (gpt-oss-120b in the cloud, or
Qwen2.5-3B on this Mac without a key) -> Kokoro voice. The lip reader joins automatically when the audio is unclear,
and gives the answer alone when the audio is silent. The page calls the LLM "Judge" and names no model.
Type the sentence you actually said to get WER/CER and the wrong words marked. Each run is kept in work/out/ui_<time>/.
"""
import csv, difflib, glob, html, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_json, clip_errors, clean, need_ffmpeg, WORK
import results_view
import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
OUT = os.path.join(WORK, "out")
CLOUD = bool(os.environ.get("GROQ_API_KEY"))
LIPS_READY = os.path.exists(os.path.join(WORK, "lipenv", "bin", "python"))
BUTTON = "Convert to speech"


def finetuned_model():
    """The fine-tuned Whisper to use: work/runs/turbo_synth if present, else the newest merged run, else None."""
    runs = [p for p in glob.glob(os.path.join(WORK, "runs", "*", "merged")) if os.path.exists(os.path.join(p, "config.json"))]
    pref = os.path.join(WORK, "runs", "turbo_synth", "merged")
    return pref if pref in runs else (max(runs, key=os.path.getmtime) if runs else None)


FT = finetuned_model()


def test_clips():
    """[(label, 'path|sentence')] from clips_*/refs.csv."""
    out = []
    for folder, kind in (("clips_whisper", "Whispered"), ("clips_normal", "Normal voice")):
        refs = os.path.join(PROJECT, folder, "refs.csv")
        if os.path.exists(refs):
            for i, r in enumerate(csv.DictReader(open(refs, encoding="utf-8")), 1):
                path = os.path.join(PROJECT, folder, r["file"])
                copy = os.path.join(WORK, "clips", folder, r["file"])   # lossless copy without WhatsApp's file markers
                path = copy if os.path.exists(copy) else path
                if os.path.exists(path):
                    out.append(("%s %02d · %s" % (kind, i, r["text"]), path + "|" + r["text"]))
    return out


# ---------------------------------------------------------------- wording shown on the page
STAGE_NAMES = {"extract_audio": "Audio", "asr(hf)": "Fine-tuned Whisper", "asr(mlx)": "Whisper",
               "asr(original)": "Original Whisper", "lips": "Lip reader", "speak": "Voice"}


def judge_free(text):
    """Page wording: the LLM is always 'Judge' (no model or service names)."""
    text = re.sub(r"fuse\((groq|mlx|gemini|openrouter)\)", "judge", text)
    return re.sub(r"(?i)\b(gpt-oss-\w+|qwen[\w.-]*|groq)\b", "judge", text)


def times_line(seconds):
    return " · ".join("%s %.1f s" % (STAGE_NAMES.get(k, "Judge" if k.startswith("fuse") else k), v) for k, v in seconds.items())


# ---------------------------------------------------------------- html pieces
def chip(text, ok):
    return '<span class="w2s-chip %s">%s</span>' % ("ok" if ok else "off", html.escape(text))


def header():
    return ('<div class="w2s-head"><div class="w2s-brand"><div class="w2s-logo">W→S</div><div>'
            '<div class="w2s-title">Whisper to Speech</div>'
            '<div class="w2s-sub">Recognises whispered speech from video and speaks it again in a clear, natural voice.</div>'
            '</div></div><div class="w2s-chips">%s%s%s%s</div></div>') % (
        chip("Fine-tuned recogniser" if FT else "Fine-tuned recogniser missing", bool(FT)),
        chip("Judge", True),
        chip("Lip reader · automatic" if LIPS_READY else "Lip reader not installed", LIPS_READY),
        chip("Voice", True))


def final_card(text, note=""):
    if not text:
        return ('<div class="w2s-final empty"><div class="w2s-label">Result</div>'
                '<div class="w2s-placeholder">Record, upload or pick a clip, then press “%s”.</div></div>' % BUTTON)
    return '<div class="w2s-final"><div class="w2s-label">Result</div><div class="w2s-text">%s</div>%s</div>' % (
        html.escape(text), '<div class="w2s-note">%s</div>' % html.escape(note) if note else "")


def error_card(msg):
    return '<div class="w2s-final error"><div class="w2s-label">Could not convert</div><div class="w2s-note">%s</div></div>' % html.escape(msg)


def score_card(ref, hyp):
    if not (ref or "").strip() or not hyp:
        return ""
    we, wn, ce, cn = clip_errors(ref, hyp)
    r, h = clean(ref).split(), clean(hyp).split()
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=r, b=h, autojunk=False).get_opcodes():
        if op == "equal":
            parts += [html.escape(w) for w in h[j1:j2]]
        else:
            parts += ['<span class="w2s-miss">%s</span>' % html.escape(w) for w in r[i1:i2]]
            parts += ['<span class="w2s-bad">%s</span>' % html.escape(w) for w in h[j1:j2]]
    verdict = "Perfect match" if we == 0 else "%d of %d words wrong" % (we, wn)
    return ('<div class="w2s-card"><div class="w2s-label">Accuracy</div><div class="w2s-metrics">'
            '<div><b>%.0f%%</b><span>word accuracy</span></div><div><b>%.0f%%</b><span>word errors</span></div>'
            '<div><b>%.0f%%</b><span>character errors</span></div><div class="w2s-verdict %s">%s</div></div>'
            '<div class="w2s-diff">%s</div><div class="w2s-legend"><span class="w2s-bad">heard wrongly</span>'
            '<span class="w2s-miss">missed</span></div></div>') % (
        max(0.0, 100 - 100 * we / max(wn, 1)), 100 * we / max(wn, 1), 100 * ce / max(cn, 1),
        "good" if we == 0 else "", verdict, " ".join(parts))


def stages_table(res):
    texts = res.get("all_audio_texts") or [res.get("audio_text", "")]
    names = ["Fine-tuned Whisper", "Original Whisper"] if FT else ["Whisper"]
    conf = res.get("audio_logprob")
    rows = [(names[i] if i < len(names) else "Recogniser %d" % (i + 1), t, "") for i, t in enumerate(texts)]
    if res.get("no_speech"):
        rows = [(n, t, "ignored · no speech in the audio") for n, t, _ in rows]
    elif conf is not None:
        rows[-1 if FT else 0] = rows[-1 if FT else 0][:2] + ("audio %s" % ("clear" if conf > -0.5 else "unclear"),)
    if res.get("lip_text"):
        rows.append(("Lip reader", res["lip_text"], "used · lips only" if res.get("no_speech") else "used · audio unclear"))
    elif LIPS_READY and "lips" not in res.get("seconds", {}):
        rows.append(("Lip reader", "—", "skipped · audio clear"))
    if "fusion_accepted" in res:
        rows.append(("Judge", res.get("final_text", ""), "decided" if res["fusion_accepted"] else "kept a recogniser's text"))
    body = "".join("<tr><td>%s</td><td>%s</td><td class='w2s-dim'>%s</td></tr>" % tuple(html.escape(c) for c in r) for r in rows)
    return ('<div class="w2s-card"><div class="w2s-label">How the result was reached</div>'
            '<table class="w2s-table"><tbody>%s</tbody></table><div class="w2s-dim w2s-times">%s</div></div>') % (
        body, html.escape(times_line(res.get("seconds", {}))))


# ---------------------------------------------------------------- actions
def pick_clip(choice):
    if not choice:
        return gr.update(), gr.update()
    path, text = choice.split("|", 1)
    return path, text


def run(video, ref, progress=gr.Progress()):
    if not video:
        raise gr.Error("Record, upload or pick a test clip first.")
    need_ffmpeg()
    t0 = time.time()
    out = os.path.join(OUT, time.strftime("ui_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    clip = os.path.join(out, "input.mp4")
    progress(0.05, desc="Preparing video")
    # webcam clips arrive as webm; a plain mp4 at 25 fps suits Whisper (via ffmpeg) and the lip reader.
    # Audio stays lossless (ALAC): re-encoding to AAC changed what Whisper heard on whispers ("Meera" -> "Mira").
    p = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", video, "-r", "25", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-c:a", "alac", clip], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        return error_card("The video could not be read: " + p.stdout[-300:]), None, "", ""
    cmd = [sys.executable, os.path.join(HERE, "run_pipeline.py"), "--video", clip, "--out", out, "--profile", "local",
           "--llm", "groq" if CLOUD else "mlx"]
    if FT:
        cmd += ["--lora-model", FT, "--add-original"]
    if LIPS_READY:
        cmd.append("--lips")        # run_pipeline only reads the lips when the audio is unclear
    progress(0.3, desc="Recognising and speaking")
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    noise = re.compile(r"^(objc\[|[WI]\d{4} |\[transformers\]|Loading weights|INFO:|WARNING:)|FutureWarning|torch\.load\(|"
                       r"it/s\]|warnings\.warn|WeightNorm|unauthenticated|^\s*$")
    log = "\n".join(l for l in p.stdout.replace("\r", "\n").splitlines() if not noise.search(l))
    details = judge_free("Saved in %s\nTotal %.1f s\n\n%s" % (out, time.time() - t0, log[-6000:]))
    res = read_json(os.path.join(out, "result.json"), {})
    if p.returncode != 0 or not res:
        return error_card("Processing stopped (exit %d). See “Run details” for the log." % p.returncode), None, "", details
    final = res.get("final_text", "")
    spoken = res.get("spoken_wav") if os.path.exists(res.get("spoken_wav", "")) else None
    if not final:
        return error_card("No speech in the audio, and no words could be read from the lips."), None, stages_table(res), details
    note = "Converted in %.1f s" % (time.time() - t0) + (" · read from the lips (no speech in the audio)" if res.get("no_speech") else "")
    return final_card(final, note), spoken, score_card(ref, final) + stages_table(res), details


def clear():
    return None, "", None, final_card(""), None, "", ""


# ---------------------------------------------------------------- page
CSS = """
.gradio-container {max-width: 1160px !important; margin: 0 auto !important; padding-top: 12px !important;}
.w2s-head {display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap;
  padding: 6px 2px 18px; border-bottom: 1px solid var(--border-color-primary); margin-bottom: 8px;}
.w2s-brand {display:flex; gap:14px; align-items:center;}
.w2s-logo {width: 44px; height: 44px; border-radius: 12px; display:flex; align-items:center; justify-content:center;
  font-weight: 700; font-size: 14px; color: #fff; background: linear-gradient(135deg, #4f46e5, #7c3aed); flex: none;}
.w2s-title {font-size: 24px; font-weight: 700; letter-spacing: -0.02em; color: var(--body-text-color);}
.w2s-sub {color: var(--body-text-color-subdued); margin-top: 2px; font-size: 14px;}
.w2s-chips {display:flex; gap:6px; flex-wrap:wrap;}
.w2s-chip {font-size: 12px; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border-color-primary);
  color: var(--body-text-color-subdued); white-space: nowrap; background: var(--block-background-fill);}
.w2s-chip::before {content: ""; display:inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px;
  background: var(--neutral-400); vertical-align: 1px;}
.w2s-chip.ok::before {background: #16a34a;}
.w2s-section {font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: .08em;
  color: var(--body-text-color-subdued); line-height: 16px;}
/* layout: text blocks sit flush with the boxes; both columns share one height; equal gaps everywhere */
.w2s-bare {padding: 0 !important; margin: 0 !important; border: none !important; background: transparent !important;
  min-height: 0 !important; box-shadow: none !important;}
.w2s-main {gap: 24px !important; align-items: stretch !important; margin-top: 4px;}
.block.w2s-bare.auto-margin, .w2s-col > .block, .w2s-col > div {margin-top: 0 !important; margin-bottom: 0 !important;}
.block.w2s-bare.auto-margin {margin-left: 0 !important; margin-right: 0 !important; width: 100% !important;}
.w2s-bare .html-container {padding: 0 !important;}
.w2s-col {gap: 14px !important;}
.w2s-main.stretch > .w2s-col > *, .w2s-main.stretch > .w2s-col > .form > * {flex-grow: 0 !important;}
.w2s-col > .block.w2s-details, .w2s-col > div.w2s-details {margin-top: auto !important;}
.w2s-actions {gap: 12px !important;}
.w2s-label {font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .09em;
  color: var(--body-text-color-subdued); margin-bottom: 6px;}
.w2s-final {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 20px 22px; min-height: 118px;
  background: var(--block-background-fill); box-shadow: 0 1px 2px rgba(0,0,0,.04); position: relative; overflow: hidden;}
.w2s-final::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--color-accent);}
.w2s-final.empty::before {background: var(--border-color-primary);}
.w2s-final.error::before {background: #dc2626;}
.w2s-placeholder {color: var(--body-text-color-subdued); font-size: 15px; margin-top: 8px;}
.w2s-text {font-size: 26px; font-weight: 600; line-height: 1.3; color: var(--body-text-color);}
.w2s-note {margin-top: 10px; color: var(--body-text-color-subdued); font-size: 13px;}
.w2s-card {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 16px 18px;
  background: var(--block-background-fill); box-shadow: 0 1px 2px rgba(0,0,0,.04);}
.w2s-metrics {display:flex; gap:28px; align-items:flex-end; flex-wrap:wrap; margin-bottom: 12px;}
.w2s-metrics b {font-size: 24px; display:block; color: var(--body-text-color); line-height: 1.1;}
.w2s-metrics span {font-size: 12px; color: var(--body-text-color-subdued);}
.w2s-verdict {margin-left:auto; font-weight:600; font-size: 14px; color:#b45309;}
.w2s-verdict.good {color:#16a34a;}
.w2s-diff {font-size: 16px; line-height: 1.9; padding-top: 10px; border-top: 1px solid var(--border-color-primary);}
.w2s-bad {background: rgba(220,38,38,.12); color: #dc2626; border-radius: 4px; padding: 1px 5px;}
.w2s-miss {color: var(--body-text-color-subdued); text-decoration: line-through; padding: 1px 2px;}
.w2s-legend {display:flex; gap:14px; font-size:12px; margin-top:8px;}
.w2s-table {width:100%; border-collapse: collapse; font-size: 14px;}
.w2s-table td {padding: 9px 8px; border-top: 1px solid var(--border-color-primary); vertical-align: top;}
.w2s-table tr:first-child td {border-top: none;}
.w2s-table td:first-child {white-space: nowrap; font-weight: 600; width: 1%; padding-left: 0;}
.w2s-table td:last-child {white-space: nowrap; text-align: right; padding-right: 0;}
.w2s-dim {color: var(--body-text-color-subdued); font-size: 12px;}
.w2s-times {margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border-color-primary);}
#w2s-go {font-weight: 600;}
footer {display: none !important;}
"""

THEME = gr.themes.Base(primary_hue="indigo", secondary_hue="slate", neutral_hue="slate", radius_size="lg",
                       font=["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Helvetica Neue", "sans-serif"])

def bare_html(value="", **kw):
    """HTML block without Gradio's own frame and padding, so it lines up with the other boxes."""
    return gr.HTML(value, container=False, padding=False, elem_classes="w2s-bare", **kw)


with gr.Blocks(title="Whisper to Speech") as ui:
    bare_html(header())
    with gr.Row(equal_height=True, elem_classes="w2s-main"):
        with gr.Column(scale=1, elem_classes="w2s-col"):
            bare_html('<div class="w2s-section">Input</div>')
            video = gr.Video(sources=["webcam", "upload"], include_audio=True, label="Video of the speaker (face and voice)", height=300)
            clips = test_clips()
            pick = gr.Dropdown(choices=clips, value=None, label="Or choose a test clip", visible=bool(clips))
            ref = gr.Textbox(label="What was actually said (optional, for the accuracy check)",
                             placeholder="e.g. Ask Meera to call me after lunch.")
            with gr.Row(elem_classes="w2s-actions"):
                go = gr.Button(BUTTON, variant="primary", size="lg", scale=3, elem_id="w2s-go")
                reset = gr.Button("Clear", size="lg", scale=1)
        with gr.Column(scale=1, elem_classes="w2s-col"):
            bare_html('<div class="w2s-section">Output</div>')
            final = bare_html(final_card(""))
            spoken = gr.Audio(label="Spoken in a clear voice", type="filepath", interactive=False)
            analysis = bare_html()
            with gr.Accordion("Run details", open=False, elem_classes="w2s-details"):
                details = gr.Textbox(lines=12, show_label=False, max_lines=30)
    bare_html(results_view.section(results_view.load()))
    pick.change(pick_clip, pick, [video, ref], show_progress="hidden")
    outputs = [final, spoken, analysis, details]
    # one progress indicator (on the result card); the button is disabled while converting
    go.click(lambda: gr.update(value="Converting…", interactive=False), None, go, show_progress="hidden") \
      .then(run, [video, ref], outputs, show_progress="full", show_progress_on=[final]) \
      .then(lambda: gr.update(value=BUTTON, interactive=True), None, go, show_progress="hidden")
    reset.click(clear, None, [video, ref, pick] + outputs, show_progress="hidden")

if __name__ == "__main__":
    ui.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), inbrowser=False, theme=THEME,
              css=CSS + results_view.CSS, head=results_view.HEAD)
