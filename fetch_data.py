"""Download the SANAD Arabic news corpus (141,807 articles, 7 categories).

Source: https://huggingface.co/datasets/arbml/SANAD — public, no account needed.
"""
from __future__ import annotations

import argparse
import ssl
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/datasets/arbml/SANAD/resolve/main/"
       "data/train-00000-of-00001.parquet")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/sanad.parquet")
    args = p.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    context = None
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        context = ssl.create_default_context()
    print("downloading ~180 MB …")
    with urllib.request.urlopen(URL, timeout=600, context=context) as response:
        payload = response.read()
    out.write_bytes(payload)
    print(f"wrote {len(payload)} bytes to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
