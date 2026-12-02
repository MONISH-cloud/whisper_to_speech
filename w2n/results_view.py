"""'Evaluation results' section of the web page: stat tiles, four SVG charts and a table view, built from the saved
result files (work/hyps, work/kaggle_export, work/runs/*/summary.json) every time the page starts.
Charts follow the project's dataviz rules: thin marks, one accent hue for the system the story is about, grey for
context, legends for 2+ series, hover/focus tooltips, and a table twin. The page never names the judge's model."""
import html, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK, read_json, read_jsonl, corpus_scores, clip_errors

H = os.path.join(WORK, "hyps")
ME = os.path.join(WORK, "data", "me")
KAGGLE = os.path.join(WORK, "kaggle_export", "clean")

# own whispered clips: (label shown on the page, hyps file key); the last one is the system the page runs
SETUPS = [("Original Whisper", "turbo"), ("Whisper large-v3, second opinion", "groq"), ("Fine-tuned Whisper", "ft"),
          ("Fine-tuned + original, Judge", "fuse_ft_orig"), ("Final system (+ lips when unclear)", "page")]
GAP_SETUPS = [("Original Whisper", "turbo"), ("Fine-tuned Whisper", "ft"), ("Final system", "page")]


def _scores(mode, key):
    man, hyp = os.path.join(ME, "%s.jsonl" % mode), os.path.join(H, "me_%s_%s.json" % (mode, key))
    if not (os.path.exists(man) and os.path.exists(hyp)):
        return None
    rows, h = read_jsonl(man), read_json(hyp, {})
    rows = [r for r in rows if r["id"] in h]
    if not rows:
        return None
    s = corpus_scores([r["text"] for r in rows], [h[r["id"]] for r in rows])
    s["full"] = sum(clip_errors(r["text"], h[r["id"]])[0] == 0 for r in rows)
    return s


def load():
    """Everything the section shows, or None when the result files are missing."""
    d = {"setups": [], "gap": [], "speakers": [], "curve": None, "wspire": {}}
    for label, key in SETUPS:
        s = _scores("whisper", key)
        if s:
            d["setups"].append((label, key, s))
    for label, key in GAP_SETUPS:
        w, n = _scores("whisper", key), _scores("neutral", key)
        if w and n:
            d["gap"].append((label, w, n))
    man = os.path.join(KAGGLE, "test.jsonl")
    if os.path.exists(man):
        rows = read_jsonl(man)
        for mode in ("whisper", "neutral"):
            b, f = read_json(os.path.join(KAGGLE, "base_%s.json" % mode), {}), read_json(os.path.join(KAGGLE, "turbo_synth_%s.json" % mode), {})
            rr = [r for r in rows if r["mode"].lower() == ("whisper" if mode == "whisper" else "neutral") and r["id"] in b and r["id"] in f]
            if rr:
                d["wspire"][mode] = (corpus_scores([r["text"] for r in rr], [b[r["id"]] for r in rr]),
                                     corpus_scores([r["text"] for r in rr], [f[r["id"]] for r in rr]))
                if mode == "whisper":
                    for spk in sorted({r["speaker"] for r in rr}):
                        sr = [r for r in rr if r["speaker"] == spk]
                        d["speakers"].append((spk, corpus_scores([r["text"] for r in sr], [b[r["id"]] for r in sr])["wer"],
                                              corpus_scores([r["text"] for r in sr], [f[r["id"]] for r in sr])["wer"]))
    summ = read_json(os.path.join(WORK, "runs", "turbo_synth", "summary.json"), None)
    if summ and summ.get("epochs"):
        d["curve"] = [("Before", summ["baseline"]["wer"])] + [("Epoch %d" % (i + 1), e["wer"]) for i, e in enumerate(summ["epochs"])]
    return d if (d["setups"] or d["speakers"]) else None


# ---------------------------------------------------------------- svg helpers
E = html.escape


def _tip(value, label):
    return ' tabindex="0" data-tip-v="%s" data-tip-l="%s" aria-label="%s: %s"' % (E(value), E(label), E(label), E(value))


def _hbar(x0, x1, y, h, r=4):
    """Horizontal bar: square at the baseline (x0), 4px rounded data-end (x1)."""
    r = max(0.0, min(r, (x1 - x0) / 2, h / 2))
    return "M%.1f %.1f H%.1f Q%.1f %.1f %.1f %.1f V%.1f Q%.1f %.1f %.1f %.1f H%.1f Z" % (
        x0, y, x1 - r, x1, y, x1, y + r, y + h - r, x1, y + h, x1 - r, y + h, x0)


def _xaxis(x0, x1, y_top, y_bot, vmax, step, fmt="%d%%"):
    out, v = [], 0
    while v <= vmax + 1e-9:
        x = x0 + (x1 - x0) * v / vmax
        out.append('<line class="%s" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>' % ("v-axis" if v == 0 else "v-grid", x, x, y_top, y_bot))
        out.append('<text class="v-tick" x="%.1f" y="%.1f" text-anchor="middle">%s</text>' % (x, y_bot + 16, fmt % v))
        v += step
    return "".join(out)


def _nice_max(v, step):
    return max(step, step * (int(v / step) + 1))


def bars_chart(setups):
    W, L, R, row, top = 600, 228, 556, 34, 6
    vmax = _nice_max(max(s["wer"] for _, _, s in setups), 10)
    hgt = top + row * len(setups) + 30
    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Whispered word error rate by setup">' % (W, hgt),
           _xaxis(L, R, top, top + row * len(setups), vmax, 10)]
    for i, (label, key, s) in enumerate(setups):
        y = top + i * row + (row - 18) / 2
        final = key == "page"
        x1 = L + (R - L) * s["wer"] / vmax
        out.append('<text class="v-cat%s" x="%d" y="%.1f" text-anchor="end">%s</text>' % (" strong" if final else "", L - 10, y + 13, E(label)))
        out.append('<g class="v-mark"%s><rect class="v-hit" x="%d" y="%.1f" width="%.1f" height="%d"/>'
                   '<path class="%s" d="%s"/></g>' % (_tip("%.1f%% word errors" % s["wer"], label), L, top + i * row, R - L, row,
                                                       "v-accent" if final else "v-context", _hbar(L, x1, y, 18)))
        out.append('<text class="v-val%s" x="%.1f" y="%.1f">%.1f%%</text>' % (" strong" if final else "", x1 + 6, y + 13, s["wer"]))
    out.append("</svg>")
    return "".join(out)


def dumbbell_chart(rows, a_name, b_name, a_cls, b_cls, label_side, aria, step=10, row=34, L=150, show_a_label=True):
    """rows: [(label, a_value, b_value)]; a and b are the two dots; values in %."""
    W, R, top = 600, 556, 6
    vmax = _nice_max(max(max(a, b) for _, a, b in rows), step)
    hgt = top + row * len(rows) + 30
    x = lambda v: L + (R - L) * v / vmax
    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s">' % (W, hgt, E(aria)), _xaxis(L, R, top, top + row * len(rows), vmax, step)]
    for i, (label, a, b) in enumerate(rows):
        cy = top + i * row + row / 2
        out.append('<text class="v-cat" x="%d" y="%.1f" text-anchor="end">%s</text>' % (L - 10, cy + 4, E(label)))
        out.append('<line class="v-link" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>' % (x(a), x(b), cy, cy))
        for v, name, cls in ((b, b_name, b_cls), (a, a_name, a_cls)):
            out.append('<g class="v-mark"%s><circle class="v-hit" cx="%.1f" cy="%.1f" r="12"/>'
                       '<circle class="%s v-dot" cx="%.1f" cy="%.1f" r="5"/></g>' % (
                           _tip("%.1f%% word errors" % v, "%s · %s" % (label, name)), x(v), cy, cls, x(v), cy))
        if show_a_label:
            right = a >= b
            out.append('<text class="v-val" x="%.1f" y="%.1f" text-anchor="%s">%.1f%%</text>' % (
                x(a) + (10 if right else -10), cy + 4, "start" if right else "end", a))
    out.append("</svg>")
    return "".join(out)


def line_chart(points):
    W, L, R, top, bot = 600, 52, 540, 14, 170
    vmax = _nice_max(max(v for _, v in points), 4)
    x = lambda i: L + (R - L) * i / max(1, len(points) - 1)
    y = lambda v: bot - (bot - top) * v / vmax
    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Validation word error rate during training">' % (W, bot + 30)]
    v = 0
    while v <= vmax:
        out.append('<line class="%s" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % ("v-axis" if v == 0 else "v-grid", L, R, y(v), y(v)))
        out.append('<text class="v-tick" x="%d" y="%.1f" text-anchor="end">%d%%</text>' % (L - 8, y(v) + 4, v))
        v += 4
    pts = " ".join("%.1f,%.1f" % (x(i), y(val)) for i, (_, val) in enumerate(points))
    out.append('<polygon class="v-area" points="%.1f,%.1f %s %.1f,%.1f"/>' % (x(0), y(0), pts, x(len(points) - 1), y(0)))
    out.append('<polyline class="v-line" points="%s"/>' % pts)
    for i, (lab, val) in enumerate(points):
        out.append('<text class="v-tick" x="%.1f" y="%d" text-anchor="middle">%s</text>' % (x(i), bot + 18, E(lab)))
        out.append('<g class="v-mark"%s><circle class="v-hit" cx="%.1f" cy="%.1f" r="14"/>'
                   '<circle class="v-accent v-dot" cx="%.1f" cy="%.1f" r="4.5"/></g>' % (
                       _tip("%.1f%% word errors" % val, "Validation · " + lab), x(i), y(val), x(i), y(val)))
    lab, val = points[-1]
    out.append('<text class="v-val strong" x="%.1f" y="%.1f" text-anchor="end">%.1f%%</text>' % (x(len(points) - 1) - 10, y(val) - 10, val))
    out.append("</svg>")
    return "".join(out)


def legend(items):
    return '<div class="v-legend">%s</div>' % "".join('<span><i class="v-key %s"></i>%s</span>' % (c, E(n)) for n, c in items)


def card(title, sub, body, note=""):
    return ('<div class="v-card"><div class="v-title">%s</div><div class="v-sub">%s</div>%s%s</div>' % (
        E(title), E(sub), body, '<div class="v-note">%s</div>' % E(note) if note else ""))


def tile(label, value, delta=""):
    return ('<div class="v-tile"><div class="v-tlabel">%s</div><div class="v-tvalue">%s</div>%s</div>' % (
        E(label), E(value), '<div class="v-delta">▲ %s</div>' % E(delta) if delta else ""))


def table(head, rows):
    th = "".join("<th>%s</th>" % E(h) for h in head)
    tr = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % E(str(c)) for c in r) for r in rows)
    return '<table class="v-table"><thead><tr>%s</tr></thead><tbody>%s</tbody></table>' % (th, tr)


# ---------------------------------------------------------------- the section
def section(d):
    if not d:
        return ""
    by = {k: s for _, k, s in d["setups"]}
    tiles = []
    if "page" in by and "turbo" in by:
        tiles.append(tile("Word accuracy, whispered", "%.1f%%" % (100 - by["page"]["wer"]),
                          "+%.1f pts vs original Whisper" % (by["turbo"]["wer"] - by["page"]["wer"])))
    g = {lab: (w, n) for lab, w, n in d["gap"]}
    if "Final system" in g and "Original Whisper" in g:
        fw, fn = g["Final system"]; ow, on = g["Original Whisper"]
        tiles.append(tile("Word accuracy, normal voice", "%.1f%%" % (100 - fn["wer"]),
                          ("+%.1f pts vs original Whisper" % (on["wer"] - fn["wer"])) if on["wer"] > fn["wer"] else ""))
    if d["speakers"]:
        better = sum(f < b for _, b, f in d["speakers"])
        tiles.append(tile("Unseen speakers improved by fine-tuning", "%d of %d" % (better, len(d["speakers"]))))

    charts, tables = [], []
    if d["setups"]:
        charts.append(card("Whispered word errors by setup", "Lower is better · own whispered clips (20)",
                           bars_chart(d["setups"]), "Highlighted: the setup this page runs."))
        tables.append(("Whispered word errors by setup", table(["Setup", "Word error rate", "Character error rate", "Fully correct"],
                       [(l, "%.1f%%" % s["wer"], "%.1f%%" % s["cer"], "%d / %d" % (s["full"], s["n"])) for l, _, s in d["setups"]])))
    if d["gap"]:
        charts.append(card("Whispering versus normal voice", "Word errors on the same 20 sentences, same speaker",
                           legend([("Whispered", "v-s1"), ("Normal voice", "v-s2")]) +
                           dumbbell_chart([(l, w["wer"], n["wer"]) for l, w, n in d["gap"]], "whispered", "normal voice",
                                          "v-s1", "v-s2", "a", "Whispered versus normal voice word errors", L=150)))
        tables.append(("Whispering versus normal voice", table(["Setup", "Whispered WER", "Normal-voice WER"],
                       [(l, "%.1f%%" % w["wer"], "%.1f%%" % n["wer"]) for l, w, n in d["gap"]])))
    if d["speakers"]:
        rows = sorted(d["speakers"], key=lambda r: -r[1])
        charts.append(card("Unseen speakers, before and after fine-tuning", "Whispered word errors · wSPIRE test set, 100 clips per speaker",
                           legend([("Original Whisper", "v-o1"), ("Fine-tuned Whisper", "v-o2")]) +
                           dumbbell_chart([("Speaker " + s, f, b) for s, b, f in rows], "fine-tuned", "original", "v-o2", "v-o1", "a",
                                          "Per-speaker whispered word errors before and after fine-tuning", row=26, L=110, show_a_label=False),
                           "Speakers and sentences never used in training."))
        tables.append(("Unseen speakers (wSPIRE)", table(["Speaker", "Original WER", "Fine-tuned WER"],
                       [(s, "%.1f%%" % b, "%.1f%%" % f) for s, b, f in rows])))
    if d["curve"]:
        charts.append(card("Training progress", "Word errors on validation speakers after each epoch", line_chart(d["curve"]),
                           "The best epoch is kept."))
        tables.append(("Training progress", table(["Checkpoint", "Validation WER"], [(l, "%.1f%%" % v) for l, v in d["curve"]])))
    if "whisper" in d["wspire"]:
        (bw, fw2), (bn, fn2) = d["wspire"]["whisper"], d["wspire"].get("neutral", (None, None))
        rows = [("Whispered", "%.1f%%" % bw["wer"], "%.1f%%" % fw2["wer"])] + ([("Normal voice", "%.1f%%" % bn["wer"], "%.1f%%" % fn2["wer"])] if bn else [])
        tables.append(("wSPIRE test set overall (%d clips per mode)" % bw["n"], table(["Mode", "Original WER", "Fine-tuned WER"], rows)))

    tbl = "".join('<div class="v-ttitle">%s</div>%s' % (E(t), b) for t, b in tables)
    return ('<div class="w2s-viz"><div class="v-head"><div class="v-h">Evaluation results</div>'
            '<div class="v-hsub">Measured on our own recordings (20 whispered and 20 normal-voice clips) and on the wSPIRE '
            'test set (10 speakers never seen in training).</div></div>'
            '<div class="v-tiles">%s</div><div class="v-charts">%s</div>'
            '<details class="v-details"><summary>Show the numbers as tables</summary>%s</details></div>') % (
        "".join(tiles), "".join(charts), tbl)


CSS = """
.w2s-viz {--v-surface:#fcfcfb; --v-ink:#0b0b0b; --v-ink2:#52514e; --v-muted:#898781; --v-grid:#e1e0d9; --v-axis:#c3c2b7;
  --v-ring:rgba(11,11,11,.10); --v-accent:#2a78d6; --v-context:#c3c2b7; --v-s1:#2a78d6; --v-s2:#eb6834;
  --v-o1:#86b6ef; --v-o2:#1c5cab; --v-good:#006300; margin-top: 28px; padding-top: 22px; border-top: 1px solid var(--border-color-primary);}
.dark .w2s-viz {--v-surface:#1a1a19; --v-ink:#f0efec; --v-ink2:#c3c2b7; --v-muted:#898781; --v-grid:#2c2c2a; --v-axis:#383835;
  --v-ring:rgba(255,255,255,.10); --v-accent:#3987e5; --v-context:#52514e; --v-s1:#3987e5; --v-s2:#d95926;
  --v-o1:#1c5cab; --v-o2:#6da7ec; --v-good:#0ca30c;}
.w2s-viz .v-h {font-size: 20px; font-weight: 700; letter-spacing: -0.01em; color: var(--body-text-color);}
.w2s-viz .v-hsub {color: var(--body-text-color-subdued); font-size: 13px; padding: 4px 0 16px;}
.w2s-viz .v-tiles {display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 14px;}
.w2s-viz .v-tile, .w2s-viz .v-card {background: var(--v-surface); border: 1px solid var(--v-ring); border-radius: 14px;}
.w2s-viz .v-tile {padding: 14px 16px;}
.w2s-viz .v-tlabel {font-size: 12px; color: var(--v-ink2);}
.w2s-viz .v-tvalue {font-size: 28px; font-weight: 600; color: var(--v-ink); margin-top: 4px; line-height: 1.15;}
.w2s-viz .v-delta {font-size: 12px; color: var(--v-good); margin-top: 4px;}
.w2s-viz .v-charts {display:grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px;}
.w2s-viz .v-card {padding: 16px 18px 12px;}
.w2s-viz .v-title {font-size: 15px; font-weight: 600; color: var(--v-ink);}
.w2s-viz .v-sub {font-size: 12px; color: var(--v-ink2); margin: 2px 0 10px;}
.w2s-viz .v-note {font-size: 12px; color: var(--v-muted); margin-top: 6px;}
.w2s-viz svg {width: 100%; height: auto; display: block; overflow: visible;}
.w2s-viz svg text {font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;}
.w2s-viz line.v-grid {stroke: var(--v-grid); stroke-width: 1;}
.w2s-viz line.v-axis {stroke: var(--v-axis); stroke-width: 1;}
.w2s-viz .v-tick {font-size: 11px; fill: var(--v-muted); font-variant-numeric: tabular-nums;}
.w2s-viz .v-cat {font-size: 12px; fill: var(--v-ink2);}
.w2s-viz .v-val {font-size: 12px; fill: var(--v-ink2); font-variant-numeric: tabular-nums;}
.w2s-viz .strong {fill: var(--v-ink); font-weight: 600;}
.w2s-viz .v-accent {fill: var(--v-accent);} .w2s-viz .v-context {fill: var(--v-context);}
.w2s-viz .v-s1 {fill: var(--v-s1);} .w2s-viz .v-s2 {fill: var(--v-s2);}
.w2s-viz .v-o1 {fill: var(--v-o1);} .w2s-viz .v-o2 {fill: var(--v-o2);}
.w2s-viz .v-dot {stroke: var(--v-surface); stroke-width: 2;}
.w2s-viz .v-link {stroke: var(--v-axis); stroke-width: 2; stroke-linecap: round;}
.w2s-viz .v-line {fill: none; stroke: var(--v-accent); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round;}
.w2s-viz .v-area {fill: var(--v-accent); opacity: .10;}
.w2s-viz .v-hit {fill: transparent;}
.w2s-viz .v-mark {cursor: default; outline: none;}
.w2s-viz .v-mark:hover path, .w2s-viz .v-mark:focus path, .w2s-viz .v-mark:hover .v-dot, .w2s-viz .v-mark:focus .v-dot {filter: brightness(1.12);}
.w2s-viz .v-mark:focus-visible .v-hit {stroke: var(--v-accent); stroke-width: 1.5;}
.w2s-viz .v-legend {display:flex; gap:16px; font-size: 12px; color: var(--v-ink2); margin-bottom: 6px;}
.w2s-viz .v-key {display:inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; vertical-align: 0;}
.w2s-viz .v-key.v-s1 {background: var(--v-s1);} .w2s-viz .v-key.v-s2 {background: var(--v-s2);}
.w2s-viz .v-key.v-o1 {background: var(--v-o1);} .w2s-viz .v-key.v-o2 {background: var(--v-o2);}
.w2s-viz .v-details {margin-top: 12px; font-size: 13px; color: var(--body-text-color);}
.w2s-viz .v-details summary {cursor: pointer; color: var(--body-text-color-subdued); padding: 6px 0;}
.w2s-viz .v-ttitle {font-weight: 600; margin: 14px 0 6px;}
.w2s-viz .v-table {border-collapse: collapse; width: 100%; max-width: 640px; font-size: 13px;}
.w2s-viz .v-table th, .w2s-viz .v-table td {text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--border-color-primary);}
.w2s-viz .v-table td:not(:first-child), .w2s-viz .v-table th:not(:first-child) {text-align: right; font-variant-numeric: tabular-nums;}
#v-tip {position: fixed; z-index: 1000; pointer-events: none; display: none; padding: 7px 10px; border-radius: 8px;
  background: #1a1a19; color: #f0efec; font: 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  box-shadow: 0 4px 14px rgba(0,0,0,.18); max-width: 260px;}
#v-tip b {display:block; font-size: 13px; font-weight: 600;}
#v-tip span {color: #c3c2b7;}
"""

# one tooltip for every chart mark: value first, label second; text inserted with textContent (labels are data)
HEAD = """<script>
(function () {
  function tip() { var t = document.getElementById('v-tip'); if (!t) { t = document.createElement('div'); t.id = 'v-tip';
    t.appendChild(document.createElement('b')); t.appendChild(document.createElement('span')); document.body.appendChild(t); } return t; }
  function show(m, x, y) { var t = tip(); t.firstChild.textContent = m.getAttribute('data-tip-v');
    t.lastChild.textContent = m.getAttribute('data-tip-l'); t.style.display = 'block';
    var w = t.offsetWidth, h = t.offsetHeight; t.style.left = Math.min(x + 14, innerWidth - w - 8) + 'px';
    t.style.top = Math.max(8, y - h - 12) + 'px'; }
  function hide() { var t = document.getElementById('v-tip'); if (t) t.style.display = 'none'; }
  document.addEventListener('pointermove', function (e) { var m = e.target.closest && e.target.closest('[data-tip-v]');
    if (m) show(m, e.clientX, e.clientY); else hide(); });
  document.addEventListener('focusin', function (e) { var m = e.target.closest && e.target.closest('[data-tip-v]');
    if (m) { var r = m.getBoundingClientRect(); show(m, r.left + r.width / 2, r.top); } });
  document.addEventListener('focusout', hide);
  document.addEventListener('scroll', hide, true);
})();
</script>"""
