"""Load the YAML config and apply `key.sub=value` overrides."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def load_dotenv(path=None):
    """Read KEY=value lines from .env (git-ignored) into os.environ, without overriding real env vars."""
    import os

    p = Path(path) if path else ROOT / ".env"
    if not p.exists():
        p = ROOT / ".env.txt"          # Notepad often adds .txt
    if not p.exists():
        return
    raw = p.read_bytes()
    # Notepad may save UTF-8 with a BOM or UTF-16; handle both.
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip().lstrip("\ufeff"), v.strip().strip('"').strip("'")
            if v:
                os.environ.setdefault(k, v)


def load_config(path=None, overrides=()):
    load_dotenv()
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or ():
        key, value = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def resolve(path):
    """Paths in the config are relative to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def add_config_args(parser):
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="Override a setting, e.g. --set rerank.enabled=false (repeatable)")
    return parser
