"""Download the CMU Pronouncing Dictionary (small). Optionally the Wiktionary file (huge).

    python scripts/download_data.py              # CMU and MorphyNet
    python scripts/download_data.py --wiktionary # also Kaikki English JSONL (several GB)

Kaikki has changed how it distributes data and may mark the old per-language file as deprecated.
If the Wiktionary download fails, get an English (or the full raw Wiktextract) JSONL file by hand from
https://kaikki.org/dictionary/rawdata.html and save it in data/ (a .gz file is fine; the index builder reads
it directly and keeps only English entries). The full raw file is very large and takes a long time to index.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vbx import config  # noqa: E402

CMU_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
MORPHYNET_URL = "https://raw.githubusercontent.com/kbatsuren/MorphyNet/main/eng/eng.derivational.v1.tsv"
WIKT_URL = "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl"


def fetch(url: str, dest: Path, min_bytes: int) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "vbx-research-prototype/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total, done = int(r.headers.get("Content-Length") or 0), 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
        print()
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED: {e}\n  Download it manually from {url} and save as {dest}")
        tmp.unlink(missing_ok=True)
        return False
    if tmp.stat().st_size < min_bytes or (total and done != total):
        print(f"  File size check failed ({tmp.stat().st_size} bytes); discarded.")
        tmp.unlink(missing_ok=True)
        return False
    manifest = Path(__file__).resolve().parents[1] / "docs" / "corpus-sha256.json"
    expected = json.loads(manifest.read_bytes()).get(dest.name) if manifest.is_file() else None
    if expected:
        digest = hashlib.sha256()
        with tmp.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            print(f"  WARNING: {dest.name} differs from the documented corpus. Results may change.")
    tmp.replace(dest)
    print(f"  Saved to {dest}")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiktionary", action="store_true")
    ap.add_argument("--compressed", action="store_true", help="Download the smaller gzip Wiktionary archive")
    args = ap.parse_args()
    ok = fetch(CMU_URL, config.CMU_PATH, 1_000_000)
    ok = fetch(MORPHYNET_URL, config.MORPHYNET_PATH, 1_000_000) and ok
    if args.compressed:
        ok = fetch(WIKT_URL + ".gz", config.WIKT_JSONL.with_suffix(".jsonl.gz"), 100_000_000) and ok
        print("Next: python scripts/build_wikt_index.py data/kaikki-english.jsonl.gz")
    elif args.wiktionary:
        ok = fetch(WIKT_URL, config.WIKT_JSONL, 100_000_000) and ok
        print("Next: python scripts/build_wikt_index.py")
    sys.exit(0 if ok else 1)
