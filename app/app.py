"""Gradio demo: pick a contract, ask, see the verified answer beside the highlighted contract.

  python app/app.py                                   # full pipeline
  python app/app.py --set rerank.enabled=false        # faster on a CPU laptop
"""
import argparse
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vcqa.config import add_config_args, load_config  # noqa: E402
from vcqa.pipeline import ABSTAIN_MESSAGE, Pipeline, redecide  # noqa: E402

CSS = """
.vc-ans span.ok {background:#d9f2dd; color:#0b3d17}
.vc-ans span.bad {background:#fbdcdc; color:#5c0b0b; text-decoration: underline wavy #c0392b}
.vc-ans span.na {background:#eee; color:#222}
.vc-ans span {padding:2px 4px; border-radius:4px; line-height:1.9}
.vc-cite {font-size:.75em; font-weight:600; color:#1a4f8b; margin-left:2px}
.vc-doc {max-height:640px; overflow:auto; white-space:pre-wrap; font-family:Georgia,serif;
         font-size:14px; padding:12px; border:1px solid #ccc; border-radius:8px; background:#fff; color:#111}
.vc-doc mark.cited {background:#ffe58a; color:#111} .vc-doc mark.ret {background:#e6eefc; color:#111}
.vc-abstain {padding:12px; border-left:4px solid #888; background:#f4f4f4; color:#222}
"""


def render_answer(r):
    if r["status"] == "abstained":
        closest = r["passages"][0]["text"] if r["passages"] else ""
        return (f"<div class='vc-abstain'><b>{ABSTAIN_MESSAGE}</b><br><small>reason: {r['reason']}</small>"
                f"<br><br><b>Closest passage [P1]:</b><br>{html.escape(closest[:800])}</div>")
    parts = []
    for s in r["sentences"]:
        cls = "na" if s.get("supported") is None else ("ok" if s["supported"] else "bad")
        tip = "not verified" if s.get("support") is None else f"P(supported) = {s['support']:.2f}"
        cites = "".join(f"<span class='vc-cite'>[P{c}]</span>" for c in s["cites"])
        parts.append(f"<span class='{cls}' title='{tip}'>{html.escape(s['clean'])}</span>{cites}")
    head = "Verified answer" if r["status"] == "answered" else "Unverified answer (verifier off)"
    regen = " - regenerated once" if r.get("regenerated") else ""
    return f"<div class='vc-ans'><b>{head}</b><small>{regen}</small><br>{' '.join(parts)}</div>"


def render_contract(text, r):
    cited = {c for s in r["sentences"] for c in s["cites"]} if r["status"] != "abstained" else set()
    spans = sorted(((p["start"], p["end"], "cited" if p["pid"] in cited else "ret", p["pid"]) for p in r["passages"]),
                   key=lambda x: (x[0], x[2] != "cited"))
    out, pos, first = [], 0, None
    for s, e, cls, pid in spans:
        s = max(s, pos)
        if s >= e:
            continue
        out.append(html.escape(text[pos:s]))
        anchor = ""
        if cls == "cited" and first is None:
            first = anchor = " id='vc-first'"
        out.append(f"<mark class='{cls}'{anchor} title='P{pid}'>{html.escape(text[s:e])}</mark>")
        pos = e
    out.append(html.escape(text[pos:]))
    legend = "<small><mark class='cited'>cited</mark> <mark class='ret'>retrieved, not cited</mark></small>"
    return f"{legend}<div class='vc-doc'>{''.join(out)}</div>"


def main():
    ap = add_config_args(argparse.ArgumentParser())
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    import gradio as gr

    print("Loading models...")
    pipe = Pipeline.from_config(cfg)
    docs = pipe.store.list()

    def ask(doc_id, question, use_verifier, threshold):
        if not question.strip():
            return "Type a question.", "", None
        r = pipe.answer(doc_id, question, use_verifier=use_verifier, threshold=threshold)
        return render_answer(r), render_contract(pipe.store.get(doc_id), r), r

    def rethreshold(threshold, r, doc_id):
        if not r or r["status"] == "unverified":
            return gr.update(), gr.update()
        r2 = redecide(r, threshold)
        return render_answer(r2), render_contract(pipe.store.get(doc_id), r2)

    # Gradio 6 takes css in launch(); older versions take it in Blocks().
    new_gradio = int(gr.__version__.split(".")[0]) >= 6
    blocks_kw = {} if new_gradio else {"css": CSS}
    with gr.Blocks(title="Verified Contract QA", **blocks_kw) as demo:
        gr.Markdown("# Verified Contract QA\nAnswers are quoted from the contract, checked sentence by sentence, "
                    "and withheld when the check fails. **Research prototype - not legal advice.**")
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=2):
                doc = gr.Dropdown(docs, value=docs[0] if docs else None, label="Contract")
                q = gr.Textbox(label="Question", placeholder="Can this agreement be assigned without consent?")
                btn = gr.Button("Ask", variant="primary")
                with gr.Accordion("Settings", open=False):
                    use_v = gr.Checkbox(value=pipe.verifier is not None, label="Verifier on",
                                        interactive=pipe.verifier is not None)
                    th = gr.Slider(0.05, 0.95, value=cfg["verifier"]["threshold"], step=0.05,
                                   label="Verifier threshold (higher = stricter, answers fewer questions)")
                    gr.Markdown("<small>Moving the slider re-applies the threshold to the stored scores; "
                                "press Ask again to also re-run regeneration.</small>")
                ans = gr.HTML()
            with gr.Column(scale=3):
                contract = gr.HTML()
        btn.click(ask, [doc, q, use_v, th], [ans, contract, state])
        q.submit(ask, [doc, q, use_v, th], [ans, contract, state])
        th.release(rethreshold, [th, state, doc], [ans, contract])
    demo.launch(share=args.share, **({"css": CSS} if new_gradio else {}))


if __name__ == "__main__":
    main()
