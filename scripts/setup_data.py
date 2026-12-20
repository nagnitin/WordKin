"""Install missing resources only. Verify the small dictionaries and open the local index."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from download_data import CMU_URL, MORPHYNET_URL, WIKT_URL, fetch
from vbx import config, lexicon, morphynet, wiktionary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Also install meanings and IPA (large download).")
    parser.add_argument("--check", action="store_true", help="Check existing files without downloading.")
    args = parser.parse_args()
    checks = json.loads((config.ROOT / "docs/corpus-sha256.json").read_bytes())
    files = [(CMU_URL, config.CMU_PATH, 1_000_000), (MORPHYNET_URL, config.MORPHYNET_PATH, 1_000_000)]
    archive = config.WIKT_JSONL.with_suffix(".jsonl.gz")
    if args.full and not config.WIKT_DB.exists():
        files.append((WIKT_URL + ".gz", archive, 100_000_000))
    for url, path, minimum in files:
        if not path.exists() and not args.check:
            if not fetch(url, path, minimum):
                raise SystemExit(f"Could not download {path.name}")
        if not path.is_file() or path.stat().st_size < minimum:
            raise SystemExit(f"Missing or incomplete {path.name}")
        with path.open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256").hexdigest()
        if digest != checks[path.name]:
            raise SystemExit(f"{path.name} differs from the recorded research snapshot. Check the source before use.")
        print(path.name, "verified")
    if args.full and not config.WIKT_DB.exists() and not args.check:
        subprocess.run([sys.executable, str(config.ROOT / "scripts/build_wikt_index.py"), str(archive)], check=True)
    if lexicon.load_lexicon(config.CMU_PATH).is_sample or not morphynet.MorphyNet.open_if_exists(config.MORPHYNET_PATH):
        raise SystemExit("Full pronunciation or family dictionary could not be opened")
    if args.full:
        index = wiktionary.WiktIndex.open_if_exists(config.WIKT_DB)
        if not index or not index.has_ipa or not index.lookup("remedy"):
            raise SystemExit("Missing or incomplete English index")
        print("English index readable, IPA and word lookup available")


if __name__ == "__main__":
    main()
