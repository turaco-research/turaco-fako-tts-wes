from pathlib import Path
from tokenizers import Tokenizer
from corpus import rows, write


def check(root, base):
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    report = {}
    for split in ["train", "validation", "test"]:
        items = rows(root / f"{split}.jsonl")
        ids = [tok.encode(x["transcript"]).ids for x in items]
        report[split] = {
            "tokens": sum(map(len, ids)),
            "words": sum(len(r["transcript"].split()) for r in items),
            "unknown": sum(seq.count(tok.token_to_id("<unk>")) for seq in ids),
        }
    write(root / "tokenization.json", report)
    return report


if __name__ == "__main__":
    import sys
    from prepare import partition
    from corpus import lines

    root = Path(sys.argv[1])
    out = root / "token-audit"
    out.mkdir(exist_ok=True)
    for name, group in partition(rows(root / "eligible.jsonl")).items():
        lines(out / f"{name}.jsonl", group)
    print(check(out, Path(sys.argv[2])))
