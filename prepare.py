import os
import json
import random
import subprocess
import sys
from pathlib import Path

from corpus import digest, key, lines, rows, summary, write


def partition(data):
    indices = {
        k: set(v) for k, v in json.loads(Path("holdout.json").read_text()).items()
    }
    buckets = {s: [] for s in ("train", "validation", "test")}
    used = set()
    for r in data:
        if r["pcm"] in used:
            raise ValueError("duplicate audio")
        used.add(r["pcm"])
        choice = [
            s for s, g in indices.items() if digest(key(r["transcript"]).encode()) in g
        ]
        if len(choice) > 1 or bool(choice) == r["seen"]:
            raise ValueError("V1 split mismatch")
        buckets[choice[0] if choice else "train"].append(r)
    for group in buckets.values():
        random.Random(3407).shuffle(group)
        if not group:
            raise ValueError("empty split")
    return buckets


def valid(r):
    words = r["words"]
    if [w["word"] for w in words] != r["transcript"].split():
        return False
    last = 0
    for w in words:
        a, b = w["start"], w["end"]
        if a is None or b is None or not last <= a < b <= r["duration"] + 0.025:
            return False
        last = b
    return len(words) >= 2


def prepare(root, ctc, limit=False):
    data = partition(rows(root / "eligible.jsonl"))
    write(root / "split.json", {s: summary(v) for s, v in data.items()})
    for s, group in data.items():
        if limit:
            group = group[: 12 if s == "train" else 4]
        src = root / f"{s}.jsonl"
        lines(src, group)
        if s == "test":
            continue
        aligned = root / f"{s}.ctc"
        stamp = digest(src.read_bytes() + str(ctc).encode())
        tag = root / f"{s}.stamp"
        if not tag.exists() or tag.read_text() != stamp:
            aligned.unlink(missing_ok=True)
            tag.write_text(stamp)
        # A preemption can leave a truncated final JSON record.
        if aligned.exists():
            with aligned.open("rb+") as handle:
                raw = handle.read()
                if raw and not raw.endswith(b"\n"):
                    handle.truncate(raw.rfind(b"\n") + 1)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "training.scripts.align_data",
                str(src),
                str(aligned),
                "--model",
                str(ctc),
                "--batch-size",
                os.getenv("ALIGN_BATCH", "4"),
                "--resume",
            ],
            check=True,
        )
        by_path = {r["path"]: r for r in rows(aligned) if valid(r)}
        good = [by_path[r["path"]] for r in group if r["path"] in by_path]
        if any(
            by_path[r["path"]]["pcm"] != r["pcm"]
            or by_path[r["path"]]["transcript"] != r["transcript"]
            for r in group
            if r["path"] in by_path
        ):
            raise ValueError("stale alignment")
        if len(good) < 0.85 * len(group):
            raise ValueError("alignment retention below 85%")
        lines(root / f"{s}_aligned.jsonl", good)
        rejected = {r["path"] for r in group} - {r["path"] for r in good}
        write(
            root / f"{s}_qc.json",
            dict(accepted=summary(good), rejected=sorted(rejected)),
        )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2], "--small" in sys.argv)
