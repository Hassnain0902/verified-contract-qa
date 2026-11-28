"""Fast tests: no model downloads. Fake generator/verifier exercise the decision logic."""
import numpy as np
import pytest

from vcqa.config import load_config, resolve
from vcqa.generate import is_not_found, parse_answer, sentence_spans, split_sentences
from vcqa.ingest import ContractStore, chunk_text
from vcqa.metrics import (auroc, char_precision_recall, ece, prf_unsupported, risk_coverage,
                          snippet_hit_recall)
from vcqa.pipeline import Pipeline, redecide
from vcqa.retrieval import HybridRetriever, rrf

CFG = load_config(overrides=["rerank.enabled=false", "retrieval.mode=bm25"])
STORE = ContractStore(resolve(CFG["corpus"]["sample_root"]), CFG["corpus"]["sample_pattern"])
DOC = "sample/sample_services_agreement.txt"
TEXT = STORE.get(DOC)


def test_chunks_keep_exact_offsets_and_cover_text():
    chunks = chunk_text(TEXT, DOC, size=400, overlap=80)
    assert len(chunks) > 3
    for c in chunks:
        assert TEXT[c.start:c.end] == c.text
        assert len(c.text) <= 400
    covered = np.zeros(len(TEXT), bool)
    for c in chunks:
        covered[c.start:c.end] = True
    assert all(ch.isspace() for ch, cov in zip(TEXT, covered) if not cov)


def test_chunk_overlap_present():
    chunks = chunk_text(TEXT, DOC, size=400, overlap=80)
    assert any(b.start < a.end for a, b in zip(chunks, chunks[1:]))


def test_rrf_prefers_items_ranked_well_by_both():
    order, _ = rrf([[1, 2, 3], [2, 1, 4]])
    assert set(order[:2]) == {1, 2} and order[-1] in (3, 4)


def test_bm25_finds_assignment_clause():
    r = HybridRetriever(CFG)
    top = r.search(DOC, TEXT, "Can the agreement be assigned without consent?", k=3)
    assert "ASSIGNMENT" in top[0][0].text


def test_parse_answer_citations():
    raw = ('Assignment requires "the prior written consent of the other party" [P2]. '
           'An affiliate can receive it without consent [P2, P3]. Uncited claim here.')
    s = parse_answer(raw, n_passages=3)
    assert [x["cites"] for x in s] == [[2], [2, 3], []]
    assert "[P" not in s[0]["clean"] and s[0]["clean"].endswith(".")


def test_parse_drops_out_of_range_and_fragments():
    s = parse_answer("It renews yearly. [P9] [P1]", n_passages=2)
    assert len(s) == 1 and s[0]["cites"] == [1]


def test_not_found_and_sentences():
    assert is_not_found("NOT_FOUND") and is_not_found("  ") and not is_not_found("Yes [P1].")
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    t = "First one. Second one."
    assert [t[a:b] for a, b in sentence_spans(t)] == ["First one.", "Second one."]


def test_metrics():
    assert char_precision_recall([(0, 10)], [(5, 15)]) == (0.5, 0.5)
    assert char_precision_recall([(0, 10), (5, 10)], [(0, 10)]) == (1.0, 1.0)   # overlapping chunks counted once
    assert snippet_hit_recall([(0, 4)], [(2, 3), (8, 9)]) == 0.5
    m = prf_unsupported([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8])
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert ece([1, 0], [1.0, 0.0]) == 0.0
    cov, risk, _ = risk_coverage([0.9, 0.1], [0, 1])
    assert list(cov) == [0.5, 1.0] and list(risk) == [0.0, 0.5]


# ---- pipeline decision logic with fakes ---------------------------------
class FakeGen:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def __call__(self, system, prompt):
        self.calls += 1
        return self.answers.pop(0)


class WordOverlapVerifier:
    """'supported' if every content word of the sentence appears in a cited passage."""

    def verify(self, sentences, passages):
        out = []
        for s in sentences:
            words = {w for w in s["clean"].lower().replace('"', "").rstrip(".").split() if len(w) > 3}
            texts = [passages[c - 1].text.lower() for c in s["cites"]] or [p.text.lower() for p in passages]
            out.append(1.0 if any(all(w in t for w in words) for t in texts) else 0.0)
        return out


def make_pipe(gen):
    from vcqa.retrieval import HybridRetriever
    return Pipeline(CFG, STORE, HybridRetriever(CFG), gen, verifier=WordOverlapVerifier())


Q = "Can this agreement be assigned without consent?"
GOOD = 'Neither party may assign this Agreement without "the prior written consent of the other party" [P1].'
BAD = "Assignment is freely allowed to anyone, including competitors [P1]."


def test_supported_answer_is_shown():
    gen = FakeGen(GOOD)
    r = make_pipe(gen).answer(DOC, Q)
    assert r["status"] == "answered" and gen.calls == 1 and r["sentences"][0]["supported"]


def test_unsupported_then_fixed_by_regeneration():
    gen = FakeGen(GOOD + " " + BAD, GOOD)
    r = make_pipe(gen).answer(DOC, Q)
    assert r["regenerated"] and r["status"] == "answered" and gen.calls == 2


def test_still_unsupported_abstains():
    r = make_pipe(FakeGen(BAD, BAD)).answer(DOC, Q)
    assert r["status"] == "abstained" and r["reason"] == "unsupported_after_retry"


def test_not_found_abstains_and_verifier_off():
    assert make_pipe(FakeGen("NOT_FOUND")).answer(DOC, Q)["status"] == "abstained"
    r = make_pipe(FakeGen(BAD)).answer(DOC, Q, use_verifier=False)
    assert r["status"] == "unverified"


def test_redecide_threshold():
    r = make_pipe(FakeGen(BAD, BAD)).answer(DOC, Q)
    assert redecide(r, 0.0)["status"] == "answered"        # threshold 0 accepts everything
    assert redecide(r, 0.5)["status"] == "abstained"


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_dense_modes_without_embedder(mode):
    r = HybridRetriever(CFG)
    if mode == "dense":
        with pytest.raises(ValueError):
            r.search(DOC, TEXT, Q, mode=mode)
    else:
        assert r.search(DOC, TEXT, Q, mode=mode)       # falls back to BM25 only


# ---- Pakistan add-ons -----------------------------------------------------
def test_pakistan_samples_listed_and_hints():
    from vcqa.ingest import open_store
    from vcqa.pk_hints import find_hints, scan_contract

    docs = open_store(CFG).list()
    assert "pakistan/lahore_employment_contract.txt" in docs and DOC in docs
    emp = open_store(CFG).get("pakistan/lahore_employment_contract.txt")
    rids = {h["rid"] for h in scan_contract(emp)}
    assert {"restraint", "penalty", "arbitration", "employment"} <= rids
    assert not find_hints("The parties agree to cooperate in good faith.")


def test_urdu_helpers():
    from vcqa.lang import is_urdu_script, parse_numbered, sentences_to_urdu

    assert is_urdu_script("کرایہ کتنا ہے؟") and not is_urdu_script("Kya rent barh sakta hai?")
    assert parse_numbered("1. ایک\n2) دو\nextra", 3) == ["ایک", "دو", None]
    assert sentences_to_urdu(lambda sys, p: "1. الف\n2. ب", ["a", "b"]) == ["الف", "ب"]


def test_timings_recorded():
    r = make_pipe(FakeGen(GOOD)).answer(DOC, Q)
    assert {"retrieve", "generate", "verify"} <= set(r["timings"])


def test_dotenv_handles_notepad_encodings(tmp_path, monkeypatch):
    from vcqa.config import load_dotenv

    for i, (enc, bom) in enumerate([("utf-8", b"\xef\xbb\xbf"), ("utf-16", b"")]):
        key = f"VCQA_TEST_KEY_{i}"
        monkeypatch.delenv(key, raising=False)
        f = tmp_path / f"env{i}"
        f.write_bytes(bom + f'{key}="gsk_abc"\n'.encode(enc))
        load_dotenv(f)
        import os
        assert os.environ[key] == "gsk_abc"


def test_cloud_model_fallback(monkeypatch):
    from vcqa.generate import CloudGenerator

    monkeypatch.setenv("VCQA_FAKE_KEY", "x")
    monkeypatch.setattr(CloudGenerator, "available_models",
                        lambda self: ["whisper-large-v3", "meta-llama/llama-guard-4-12b", "openai/gpt-oss-20b",
                                      "openai/gpt-oss-120b"])
    g = CloudGenerator("https://example.invalid/v1", "llama-3.3-70b-versatile", "VCQA_FAKE_KEY")
    assert g.model == "openai/gpt-oss-120b"
