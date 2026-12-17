"""Reproduce the split hashes without redistributing Common Voice text or IDs."""

import sys
from pathlib import Path
from corpus import rows, digest, key, summary, write


def verify(src, audit, out):
    inventory = rows(audit)
    db = {Path(r["path"]).name: r for r in inventory}
    items = []
    groups = {}
    for s in ("train", "validation", "test"):
        groups[s] = set()
        for row in rows(src / f"{s}.jsonl"):
            r = db[Path(row["audio"]).name]
            if key(row["text"]) != key(r["transcript"]):
                raise ValueError("legacy text mismatch")
            items.append(r)
            groups[s].add(digest(key(row["text"]).encode()))
    all_text = {
        digest(key(r["transcript"]).encode())
        for r in inventory
        if r["group"] == "validated"
    }
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("legacy leakage")
    groups["validation"] |= all_text - set.union(*groups.values())
    out.mkdir(exist_ok=True, parents=True)
    write(out / "v1.json", summary(items))
    write(out / "v1-train.json", sorted(groups.pop("train")))
    write(out / "holdout.json", {s: sorted(g) for s, g in groups.items()})


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
