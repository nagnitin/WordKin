"""Score consented PCM WAV clips against independent annotations without uploading audio."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vbx import audio


def evaluate(manifest):
    correct = decided = total = 0
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            n, target = int(row["syllables"]), int(row["stress"])
            if not 1 <= target <= n or n < 2:
                raise ValueError("Each label must identify one stressed syllable of a multisyllabic word.")
            path = manifest.parent / row["file"]
            x, sr = audio.read_wav_bytes(path.read_bytes())
            _, issue = audio.check_recording(x, sr)
            answer = None if issue else audio.detect_stress(x, sr, n).position
            total += 1
            decided += int(answer is not None)
            correct += int(answer == target)
    if not total:
        raise ValueError("No annotated samples found")
    return correct, decided, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Local CSV with file,syllables,stress columns")
    hits, decisions, count = evaluate(parser.parse_args().manifest)
    print(f"Correct out of all clips {hits}/{count} ({hits/count:.2%})")
    print(f"Inconclusive {count-decisions}/{count}")
    if decisions:
        print(f"Correct among decisions {hits}/{decisions} ({hits/decisions:.2%})")
