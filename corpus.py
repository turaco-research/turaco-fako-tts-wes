import collections
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def lines(path, data):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))


def normalize(s):
    return " ".join(
        unicodedata.normalize("NFKC", s)
        .translate(str.maketrans("‘’–—", "''--"))
        .split()
    )


def key(s):
    return re.sub(r"[\W_]+", "", normalize(s).casefold())


def digest(x):
    return hashlib.sha256(x).hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def summary(data):
    return dict(
        clips=len(data),
        hours=round(sum(r["duration"] for r in data) / 3600, 6),
        speakers=len({r["speaker"] for r in data}),
        texts=len({key(r["transcript"]) for r in data}),
        pcm=len({r["pcm"] for r in data}),
        v1_seen=sum(r["seen"] for r in data),
    )


def audit(src, out):
    out.mkdir(parents=True, exist_ok=True)
    old = set(json.loads(Path("v1-train.json").read_text()))
    durations = {
        r["clip"]: int(r["duration[ms]"]) for r in table(src / "clip_durations.tsv")
    }
    files = {p.name for p in (src / "clips").glob("*.mp3")}
    found = set()
    report = {"v1_train_keys": len(old), "files": len(files)}
    allrows = []
    for group in ("validated", "invalidated", "other"):
        data = []
        for r in table(src / (group + ".tsv")):
            name = r["path"]
            if name in found or name not in files:
                raise ValueError(name)
            found.add(name)
            path = src / "clips" / name
            text = normalize(r["sentence"])
            item = dict(
                path=str(path.resolve()),
                transcript=text,
                seen=digest(key(text).encode()) in old,
                speaker=digest(r["client_id"].encode()),
                group=group,
                duration=0,
                pcm=None,
            )
            data.append(item)
            try:
                x, sr = sf.read(path, dtype="float32", always_2d=True)
            except sf.LibsndfileError:
                item["reason"] = "decode"
                continue
            x = x.mean(axis=1)
            dur = len(x) / sr
            rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0
            clip = float(np.mean(abs(x) >= 0.999)) if len(x) else 0
            item.update(
                duration=dur,
                pcm=digest(x.tobytes()),
                rms=rms,
                clipping=clip,
                delta_ms=round(dur * 1000 - durations[name], 2),
            )
            item["reason"] = next(
                (
                    reason
                    for ok, reason in [
                        (not key(text) or not r["client_id"], "metadata"),
                        (not 0.5 <= dur <= 10.1, "duration"),
                        (not np.isfinite(rms) or rms < 0.003, "quiet"),
                        (clip > 0.01, "clipped"),
                    ]
                    if ok
                ),
                None,
            )
        report[group] = summary(data)
        allrows += data
    if found != files or files != set(durations):
        raise ValueError("inventory mismatch")
    keep = []
    used = set()
    for r in allrows:
        if r["group"] == "validated" and not r["reason"]:
            if r["pcm"] in used:
                r["reason"] = "duplicate"
                continue
            used.add(r["pcm"])
            keep.append(r)
    report.update(
        total=summary(allrows),
        usable=summary(keep),
        rejected=dict(
            collections.Counter(
                r["reason"]
                for r in allrows
                if r["group"] == "validated" and r["reason"]
            )
        ),
        decoded=sum(bool(r["pcm"]) for r in allrows),
        duration_disagreement_over_100ms=sum(
            abs(r.get("delta_ms", 0)) > 100 for r in allrows
        ),
        speaker_sizes=sorted(
            collections.Counter(r["speaker"] for r in keep).values(), reverse=True
        ),
        official={s: len(table(src / (s + ".tsv"))) for s in ("train", "dev", "test")},
    )
    lines(out / "audit.jsonl", allrows)
    lines(out / "eligible.jsonl", keep)
    write(out / "audit.json", report)
    print(report)


if __name__ == "__main__":
    import sys

    audit(*map(Path, sys.argv[1:]))
