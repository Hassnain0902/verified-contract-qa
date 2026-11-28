"""Download RAGTruth (MIT license per its LICENSE file) into data/ragtruth/."""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"
OUT = Path(__file__).resolve().parent / "ragtruth"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("response.jsonl", "source_info.jsonl"):
        print("Downloading", name)
        urllib.request.urlretrieve(BASE + name, OUT / name)
    print("Saved to", OUT)
