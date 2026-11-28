"""Urdu / Roman Urdu support by translation around the English pipeline.

Retrieval, answering and verification all stay in English (the contracts and the
verifier are English), so verification stays honest. Only the question is translated
in, and the already-verified sentences are translated out. The translation itself is
NOT verified, so the UI always shows the English sentence too.
"""
import re

_URDU_SCRIPT = re.compile(r"[؀-ۿ]")

TO_ENGLISH_SYS = ("Translate the user's question about a contract into clear English. The input may be Urdu "
                  "script or Roman Urdu. Output only the English question, nothing else.")
TO_URDU_SYS = ("Translate each numbered English line into simple Urdu (Urdu script). Keep the same numbering, "
               "one line per number. Keep text inside double quotes, numbers, amounts and names exactly as they are. "
               "Output only the numbered translations.")


def is_urdu_script(text):
    return bool(_URDU_SCRIPT.search(text))


def question_to_english(generate, question):
    out = generate(TO_ENGLISH_SYS, question).strip().strip('"')
    return out.splitlines()[0].strip() if out else question


def parse_numbered(text, n):
    found = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s*[.)\-:]\s*(.+)", line)
        if m and 1 <= int(m.group(1)) <= n:
            found[int(m.group(1))] = m.group(2).strip()
    return [found.get(i + 1) for i in range(n)]


def sentences_to_urdu(generate, sentences):
    """English sentences -> Urdu list (None where the translation could not be matched)."""
    if not sentences:
        return []
    prompt = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    return parse_numbered(generate(TO_URDU_SYS, prompt), len(sentences))
