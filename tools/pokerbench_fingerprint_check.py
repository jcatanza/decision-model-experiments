"""Check PokerBench's four training files against Hugging Face's fingerprints.

Run with the interpreter's isolated mode, from outside the data folder:

    python3 -I tools/pokerbench_fingerprint_check.py ~/data/pokerbench

The expected values come from Hugging Face's tree API for the dataset
RZ412/PokerBench at revision 7ac61f961c81a50fc0f667820b2fb0e432dfec0d,
read on 14 December 2026. A revision is a git commit, so they cannot change.

Three files are stored in Git LFS (Large File Storage), whose pointer carries
the file's SHA-256. The fourth is a plain git file, whose fingerprint is the
git blob SHA-1: the SHA-1 of b"blob <size>\\0" followed by the file's bytes.

The script writes MANIFEST.txt into the data folder and exits with status 1
if any size or fingerprint fails, or if the total differs from the plan's.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import sys
from pathlib import Path

REPO = "RZ412/PokerBench"
REVISION = "7ac61f961c81a50fc0f667820b2fb0e432dfec0d"
PLAN_TOTAL_BYTES = 709_636_483

# file name: (size in bytes, kind of fingerprint, expected value)
EXPECTED = {
    "postflop_500k_train_set_prompt_and_label.json": (
        560_607_497,
        "lfs-sha256",
        "89661dc905cbfd7f4610b8a2428b5744aa05ba80886f2c410e3c096930898123",
    ),
    "postflop_500k_train_set_game_scenario_information.csv": (
        84_093_294,
        "lfs-sha256",
        "a26f166b6cfbeb4cec5ab497016a1efaae058cd7a955ab0089603af2efb0c0b3",
    ),
    "preflop_60k_train_set_prompt_and_label.json": (
        59_245_299,
        "lfs-sha256",
        "dded3b40abf43a2db17f5c4ea721a7fffe272eb59b39f6b018fa101ffe391195",
    ),
    "preflop_60k_train_set_game_scenario_information.csv": (
        5_690_393,
        "git-blob-sha1",
        "f204e72d3f1e4ea50b9c4416645db18ae65bd517",
    ),
}

CHUNK = 1 << 20


def fingerprints(path: Path) -> tuple[int, str, str]:
    """Return the file's size, its SHA-256 and its git blob SHA-1."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            sha256.update(chunk)
            blob.update(chunk)
    return size, sha256.hexdigest(), blob.hexdigest()


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    folder = Path(sys.argv[1])
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "PokerBench training files, batch 5 (request 219)",
        f"Source: https://huggingface.co/datasets/{REPO}",
        f"Revision: {REVISION}",
        f"Checked and written: {now}",
        "Test split: NOT downloaded (batch 5's held-out policy)",
        "",
        "file | bytes | SHA-256 | Hugging Face fingerprint checked | result",
    ]
    failures = 0
    total = 0
    for name, (want_size, kind, want) in EXPECTED.items():
        path = folder / name
        if not path.is_file():
            print(f"MISSING {name}")
            failures += 1
            continue
        size, sha256, blob = fingerprints(path)
        total += size
        got = sha256 if kind == "lfs-sha256" else blob
        ok = size == want_size and got == want
        failures += not ok
        result = "PASS" if ok else f"FAIL (size {size}, got {got})"
        lines.append(f"{name} | {size} | {sha256} | {kind} {want} | {result}")
        print(f"{result:4}  {name}  {size} bytes  {kind}")
    total_ok = total == PLAN_TOTAL_BYTES
    failures += not total_ok
    lines += [
        "",
        f"Total bytes: {total} (plan: {PLAN_TOTAL_BYTES}) "
        f"{'PASS' if total_ok else 'FAIL'}",
    ]
    (folder / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"total {total} bytes, plan {PLAN_TOTAL_BYTES}: {'PASS' if total_ok else 'FAIL'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
