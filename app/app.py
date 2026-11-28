"""Gradio demo: pick a contract, ask (English, Urdu or Roman Urdu), see the verified answer
beside the highlighted contract, plus optional Pakistani-law pointers.

  python app/app.py
  python app/app.py --set generator.model=qwen2.5:3b     # better answers, slower
"""
import argparse
import html
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vcqa.config import add_config_args, load_config  # noqa: E402
from vcqa.generate import make_generator  # noqa: E402
from vcqa.lang import is_urdu_script, question_to_english, sentences_to_urdu  # noqa: E402
from vcqa.pipeline import ABSTAIN_MESSAGE, Pipeline, redecide  # noqa: E402
from vcqa.pk_hints import DISCLAIMER, find_hints, scan_contract  # noqa: E402

LOCAL, CLOUD = "Local (Ollama, private)", "Cloud (Groq, fast)"
EN, AUTO, UR = "English", "Auto-detect", "Urdu / Roman Urdu"

GENERIC_EXAMPLES = ["Can this agreement be assigned without consent?", "How can this agreement be terminated?",
                    "What law governs this agreement?", "Is there a cap on liability?",
                    "Does the contract include a most-favored-nation clause?"]
EXAMPLES = {
    "pakistan/karachi_tenancy_agreement.txt": [
        "What is the monthly rent and when is it due?", "When is the security deposit returned?",
        "Can the tenant sublet the flat?", "کرایہ کتنا ہے اور کب ادا کرنا ہے؟", "Kya landlord rent barha sakta hai?"],
    "pakistan/lahore_employment_contract.txt": [
        "How long is the probation period?", "How much notice is needed to resign after confirmation?",
        "Is there a non-compete clause?", "سالانہ چھٹیاں کتنی ہیں؟", "Agar main ek saal se pehle resign karun to kya hoga?"],
    "pakistan/islamabad_software_services_agreement.txt": [
        "What happens if the app is delivered late?", "Who owns the source code?",
        "Can the developer subcontract the work?", "Can this agreement be signed electronically?",
        "Is there a most-favored-nation clause?"],
}

CSS = """
/* Cards follow Gradio's light/dark theme; coloured chips always use dark text. */
.vc-card {border:1px solid var(--border-color-primary); border-radius:10px; padding:14px 16px; margin:6px 0;
          background:var(--block-background-fill); color:var(--body-text-color)}
.vc-card b, .vc-card div, .vc-card summary {color:var(--body-text-color)}
.vc-badge {display:inline-block; font-weight:600; font-size:.85em; padding:3px 10px; border-radius:99px; margin-bottom:8px}
.vc-badge.ok {background:#dafbe1; color:#116329 !important} .vc-badge.no {background:#ffebe9; color:#a40e26 !important}
.vc-badge.na {background:#eaeef2; color:#424a53 !important}
.vc-ans span.s {padding:2px 4px; border-radius:4px; line-height:2}
.vc-ans span.ok {background:#dafbe1; color:#0b3d17 !important}
.vc-ans span.bad {background:#ffebe9; color:#5c0b0b !important; text-decoration:underline wavy #cf222e}
.vc-ans span.na {background:#eaeef2; color:#1f2328 !important}
.vc-cite {font-size:.75em; font-weight:700; color:#4493f8 !important; margin:0 3px}
.vc-urdu {direction:rtl; text-align:right; font-size:1.15em; line-height:2.1; margin-bottom:8px}
.vc-en-small, .vc-note, .vc-time {color:var(--body-text-color-subdued) !important; font-size:.82em}
.vc-time {margin-top:8px}
.vc-ev, .vc-ev * {color:#1f2328 !important}
.vc-ev {border-left:3px solid #d4a72c; background:#fff8c5; padding:8px 10px; margin:6px 0; border-radius:4px;
        font-size:.88em; white-space:pre-wrap}
.vc-pk, .vc-pk * {color:#1f2328 !important}
.vc-pk {border-left:3px solid #1a7f37; background:#f0fff4; padding:8px 10px; margin:6px 0; border-radius:4px; font-size:.9em}
.vc-pk .vc-note {color:#57606a !important}
.vc-doc, .vc-doc * {color:#1f2328 !important}
.vc-doc {max-height:72vh; overflow:auto; white-space:pre-wrap; font-family:Georgia,serif; font-size:14px;
         padding:14px; border:1px solid var(--border-color-primary); border-radius:10px; background:#fff}
mark.cited {background:#fff8c5; color:#111 !important; padding:1px 0}
mark.quote {background:#ffd33d; color:#111 !important; padding:1px 0; font-weight:600}
"""
SCROLL_JS = ("() => {const e = document.getElementById('vc-first');"
             " if (e) e.scrollIntoView({behavior: 'smooth', block: 'center'});}")


def _timings_line(t):
    if not t:
        return ""
    parts = " · ".join(f"{k} {v:.1f}s" for k, v in t.items())
    return f"<div class='vc-time'>⏱ {parts} · total {sum(t.values()):.1f}s</div>"


def render_answer(r, pk_on):
    head = ""
    if r.get("urdu"):
        head = f"<div class='vc-note'>Understood as: <i>{html.escape(r['question'])}</i></div>"
    if r["status"] == "abstained":
        closest = r["passages"][0]["text"] if r["passages"] else ""
        urdu = "<div class='vc-urdu'>معاہدے میں اس سوال کا جواب نہیں ملا۔</div>" if r.get("urdu") else ""
        return (f"<div class='vc-card'>{head}<span class='vc-badge na'>⛔ Can't answer</span>{urdu}"
                f"<div><b>{ABSTAIN_MESSAGE}</b></div><div class='vc-note'>reason: {r['reason']}</div>"
                f"<div class='vc-note' style='margin-top:8px'>Closest passage [P1]:</div>"
                f"<div class='vc-ev'>{html.escape(closest[:700])}</div>{_timings_line(r.get('timings'))}</div>")

    if r["status"] == "answered":
        badge = "<span class='vc-badge ok'>✅ Verified against the contract</span>"
    elif r["status"] == "unverified":
        badge = "<span class='vc-badge na'>⚠️ Not verified (verifier off)</span>"
    else:
        badge = "<span class='vc-badge no'>❌ Unsupported</span>"
    regen = " <span class='vc-note'>(rewritten once after a failed check)</span>" if r.get("regenerated") else ""

    parts, urdu_lines = [], []
    for s in r["sentences"]:
        cls = "na" if s.get("supported") is None else ("ok" if s["supported"] else "bad")
        tip = "not verified" if s.get("support") is None else f"P(supported) = {s['support']:.2f}"
        cites = "".join(f"<span class='vc-cite'>[P{c}]</span>" for c in s["cites"])
        parts.append(f"<span class='s {cls}' title='{tip}'>{html.escape(s['clean'])}</span>{cites}")
        if s.get("urdu"):
            mark = "✓" if s.get("supported") else ("✗" if s.get("supported") is False else "")
            urdu_lines.append(f"{html.escape(s['urdu'])} {mark}")
    body = " ".join(parts)
    if urdu_lines:
        body = (f"<div class='vc-urdu'>{'<br>'.join(urdu_lines)}</div>"
                f"<div class='vc-note'>Urdu is a machine translation of the verified English below:</div>"
                f"<div class='vc-en-small'>{body}</div>")

    cited = sorted({c for s in r["sentences"] for c in s["cites"]})
    ptext = {p["pid"]: p["text"] for p in r["passages"]}
    evidence = "".join(f"<div class='vc-ev'><b>[P{c}]</b> {html.escape(ptext[c][:600])}</div>" for c in cited if c in ptext)
    evidence = f"<details><summary><b>Evidence</b> ({len(cited)} passage(s))</summary>{evidence}</details>" if evidence else ""

    pk = ""
    if pk_on and cited:
        seen, items = set(), []
        for c in cited:
            for h in find_hints(ptext.get(c, "")):
                if h["rid"] not in seen:
                    seen.add(h["rid"])
                    items.append(f"<div class='vc-pk'>⚖️ <b>{h['topic']}</b> — {html.escape(h['law'])}<br>"
                                 f"{html.escape(h['check'])}</div>")
        if items:
            pk = f"<details><summary><b>Pakistani law pointers</b> ({len(items)})</summary>" \
                 f"<div class='vc-note'>{DISCLAIMER}</div>{''.join(items)}</details>"
    return (f"<div class='vc-card vc-ans'>{head}{badge}{regen}<div>{body}</div>{evidence}{pk}"
            f"{_timings_line(r.get('timings'))}</div>")


def render_contract(text, r=None):
    """Contract with the cited clause shaded and the exact quoted words marked strongly."""
    level = bytearray(len(text))          # 0 plain, 1 cited passage, 2 exact quote
    if r and r["status"] != "abstained":
        cited = {c for s in r["sentences"] for c in s["cites"]}
        for p in r["passages"]:
            if p["pid"] in cited:
                level[p["start"]:p["end"]] = b"\x01" * (p["end"] - p["start"])
        for s in r["sentences"]:
            for quote in re.findall(r'["\u201c]([^"\u201d]{8,})["\u201d]', s["text"]):
                for p in r["passages"]:
                    i = text.find(quote.strip(), p["start"], p["end"])
                    if i >= 0:
                        level[i:i + len(quote.strip())] = b"\x02" * len(quote.strip())
                        break
    out, i, anchored = [], 0, False
    while i < len(text):
        j = i
        while j < len(text) and level[j] == level[i]:
            j += 1
        chunk = html.escape(text[i:j])
        if level[i]:
            anchor = "" if anchored else " id='vc-first'"
            anchored = True
            chunk = f"<mark class='{'quote' if level[i] == 2 else 'cited'}'{anchor}>{chunk}</mark>"
        out.append(chunk)
        i = j
    legend = ("<div class='vc-note'><mark class='quote'>quoted words</mark> "
              "<mark class='cited'>cited clause</mark></div>") if r and r["status"] != "abstained" else ""
    return f"{legend}<div class='vc-doc'>{''.join(out)}</div>"


def render_scan(doc_id, text):
    hints = scan_contract(text)
    if not hints:
        return "<div class='vc-card'>No Pakistani-law topics matched in this contract.</div>"
    items = "".join(f"<div class='vc-pk'>⚖️ <b>{h['topic']}</b> — {html.escape(h['law'])}<br>{html.escape(h['check'])}"
                    f"<div class='vc-note' style='margin-top:4px'>Found near: “{html.escape(h['snippet'])}”</div></div>"
                    for h in hints)
    return (f"<div class='vc-card'><b>{len(hints)} topic(s) to check in {html.escape(doc_id)}</b>"
            f"<div class='vc-note'>{DISCLAIMER}</div>{items}</div>")


def error_card(msg):
    return f"<div class='vc-card'><span class='vc-badge no'>Error</span><div>{html.escape(msg)}</div></div>"


def main():
    ap = add_config_args(argparse.ArgumentParser())
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    import gradio as gr

    print("Loading models (first run downloads them)...")
    pipe = Pipeline.from_config(cfg, with_generator=False)
    docs = pipe.store.list()
    gens = {}

    def get_gen(choice):
        backend = "cloud" if choice == CLOUD else cfg["generator"]["backend"]
        if backend not in gens:
            gens[backend] = make_generator(cfg, backend)
        return gens[backend]

    def examples_for(doc_id):
        ex = EXAMPLES.get(doc_id, GENERIC_EXAMPLES)
        return [gr.update(value=e, visible=True) for e in ex] + [gr.update(visible=False)] * (5 - len(ex))

    def ask(doc_id, question, lang, model_choice, use_v, th, pk_on):
        if not doc_id or not question.strip():
            return error_card("Pick a contract and type a question."), gr.update(), None
        try:
            gen = get_gen(model_choice)
            pipe.generator = gen
            urdu = lang == UR or (lang == AUTO and is_urdu_script(question))
            t0 = time.perf_counter()
            q_en = question_to_english(gen, question) if urdu else question
            t_in = time.perf_counter() - t0
            r = pipe.answer(doc_id, q_en, use_verifier=use_v, threshold=th)
            r.update(question_original=question, urdu=urdu)
            if urdu:
                t0 = time.perf_counter()
                if r["status"] != "abstained":
                    for s, u in zip(r["sentences"], sentences_to_urdu(gen, [s["clean"] for s in r["sentences"]])):
                        s["urdu"] = u
                r["timings"] = {"translate": t_in + time.perf_counter() - t0, **r["timings"]}
        except Exception as e:  # noqa: BLE001 - show any failure in the UI
            msg = str(e)
            if "11434" in msg or "Connection" in type(e).__name__:
                msg = ("Can't reach Ollama (the local model). Either open Ollama from the Start menu, or switch "
                       "Settings → Answer model to Cloud (Groq, fast).")
            return error_card(msg), gr.update(), None
        return render_answer(r, pk_on), render_contract(pipe.store.get(doc_id), r), r

    def rethreshold(threshold, r, doc_id, pk_on):
        if not r or r["status"] == "unverified":
            return gr.update(), gr.update()
        r2 = redecide(r, threshold)
        return render_answer(r2, pk_on), render_contract(pipe.store.get(doc_id), r2)

    def on_doc(doc_id):
        return [render_contract(pipe.store.get(doc_id)), "", None, ""] + examples_for(doc_id)

    new_gradio = int(gr.__version__.split(".")[0]) >= 6      # Gradio 6 takes css/theme in launch()
    theme = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate")
    style = {"css": CSS, "theme": theme}
    import os
    has_key = bool(os.environ.get(cfg["cloud"]["api_key_env"]))          # .env was loaded by load_config
    default_model = CLOUD if cfg["generator"]["backend"] == "cloud" or has_key else LOCAL
    print(f"Answer model: {default_model}" + ("" if has_key else "  (add GROQ_API_KEY to .env for fast cloud mode)"))

    with gr.Blocks(title="Verified Contract QA", **({} if new_gradio else style)) as demo:
        gr.Markdown(
            "# 📄 Verified Contract QA\n"
            "Ask a question about a contract. The AI answers **only from the contract's own clauses**, cites them, "
            "and a second model **checks every sentence** against the cited text. "
            "🟩 supported · 🟥 not supported · ⛔ refuses when it can't find support.  \n"
            "<span class='vc-note'>Research prototype — not legal advice. Pakistani contracts here are made-up samples.</span>")
        state = gr.State(None)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=360):
                doc = gr.Dropdown(docs, value=docs[0] if docs else None, label="1 · Contract", filterable=True)
                q = gr.Textbox(label="2 · Question (English, اردو or Roman Urdu)", lines=2,
                               placeholder="e.g. Can this agreement be assigned without consent?")
                gr.Markdown("<span class='vc-note'>Try an example:</span>")
                with gr.Row():
                    ex_btns = [gr.Button(e, size="sm", variant="secondary") for e in
                               (EXAMPLES.get(docs[0], GENERIC_EXAMPLES) if docs else GENERIC_EXAMPLES)]
                btn = gr.Button("Ask", variant="primary", size="lg")
                ans = gr.HTML()
                with gr.Accordion("⚙️ Settings", open=False):
                    model = gr.Radio([LOCAL, CLOUD], value=default_model, label="Answer model",
                                     info="Cloud needs a free GROQ_API_KEY in a .env file; it is much faster.")
                    lang = gr.Radio([AUTO, EN, UR], value=AUTO, label="Language",
                                    info="Auto-detect catches Urdu script; pick Urdu for Roman Urdu.")
                    use_v = gr.Checkbox(value=pipe.verifier is not None, label="Verifier on",
                                        interactive=pipe.verifier is not None)
                    th = gr.Slider(0.05, 0.95, value=cfg["verifier"]["threshold"], step=0.05,
                                   label="Verifier strictness (higher = safer, answers fewer questions)")
                    pk_on = gr.Checkbox(value=True, label="Show Pakistani-law pointers for cited clauses")
            with gr.Column(scale=6, min_width=360):
                with gr.Tabs():
                    with gr.Tab("📜 Contract"):
                        contract = gr.HTML(render_contract(pipe.store.get(docs[0])) if docs else "")
                    with gr.Tab("⚖️ Pakistan law check"):
                        gr.Markdown("Scan the whole contract for clauses that touch Pakistani laws worth checking.")
                        scan_btn = gr.Button("Scan this contract")
                        scan_out = gr.HTML()

        inputs = [doc, q, lang, model, use_v, th, pk_on]
        btn.click(ask, inputs, [ans, contract, state]).then(None, None, None, js=SCROLL_JS)
        q.submit(ask, inputs, [ans, contract, state]).then(None, None, None, js=SCROLL_JS)
        for b in ex_btns:      # an example fills the box AND asks
            b.click(lambda x: x, b, q).then(ask, inputs, [ans, contract, state]).then(None, None, None, js=SCROLL_JS)
        th.release(rethreshold, [th, state, doc, pk_on], [ans, contract])
        doc.change(on_doc, doc, [contract, ans, state, scan_out] + ex_btns)
        scan_btn.click(lambda d: render_scan(d, pipe.store.get(d)), doc, scan_out)

    demo.launch(share=args.share, **(style if new_gradio else {}))


if __name__ == "__main__":
    main()
