"""Download the LegalBench-RAG corpus + benchmarks (includes the CUAD contracts as .txt).

Result:  data/legalbenchrag/corpus/cuad/*.txt   and   data/legalbenchrag/benchmarks/cuad.json

The data is hosted in a Dropbox folder linked from github.com/zeroentropy-cc/legalbenchrag.
If the scripted download fails, open DROPBOX_URL in a browser, click Download, and run:
    python data/download_legalbenchrag.py --zip path/to/downloaded.zip
"""
import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DROPBOX_URL = ("https://www.dropbox.com/scl/fo/r7xfa5i3hdsbxex1w6amw/AID389Olvtm-ZLTKAPrw6k4"
               "?rlkey=5n8zrbk4c08lbit3iiexofmwg&st=0hu354cq&dl=1")
OUT = Path(__file__).resolve().parent / "legalbenchrag"


def extract(zip_path):
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        # The zip may contain nested zips (Dropbox folder downloads sometimes do).
        for inner in Path(tmp).rglob("*.zip"):
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner.parent)
        bench = next(Path(tmp).rglob("benchmarks"), None)
        corpus = next(Path(tmp).rglob("corpus"), None)
        if not bench or not corpus:
            sys.exit("Could not find 'benchmarks' and 'corpus' folders inside the zip.")
        OUT.mkdir(parents=True, exist_ok=True)
        for src, name in ((bench, "benchmarks"), (corpus, "corpus")):
            dst = OUT / name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
    n = len(list((OUT / "corpus" / "cuad").glob("*.txt")))
    print(f"Done. {n} CUAD contracts in {OUT / 'corpus' / 'cuad'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="use an already-downloaded zip instead of downloading")
    args = ap.parse_args()
    if args.zip:
        return extract(args.zip)
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "legalbenchrag.zip"
        print("Downloading LegalBench-RAG (a few hundred MB)...")
        try:
            urllib.request.urlretrieve(DROPBOX_URL, dst)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Download failed ({e}).\nOpen this link in a browser, download, then rerun with --zip:\n{DROPBOX_URL}")
        extract(dst)


if __name__ == "__main__":
    main()
