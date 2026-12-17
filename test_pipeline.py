import json
import tempfile
import unittest
from pathlib import Path
import yaml
from corpus import digest, key, normalize, rows, write
from prepare import valid, partition
from pipeline import target, V1, winner, release
from evaluate import ratings
from cloud import authorize
from fit import config, TRIALS
from training.args import load_args


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_normalization(self):
        self.assertEqual(normalize("  I’m  fine! "), "I'm fine!")
        self.assertEqual(key("How you dey?"), key(" HOW you dey. "))

    def test_holdout(self):
        hold = json.loads(Path("holdout.json").read_text())
        groups = [set(hold[s]) for s in ["validation", "test"]] + [
            set(json.loads(Path("v1-train.json").read_text()))
        ]
        self.assertEqual([len(s) for s in groups], [51, 50, 897])
        self.assertEqual(len(set.union(*groups)), 998)

    @unittest.skipUnless(
        Path("work/eligible.jsonl").exists(), "local CV inventory unavailable"
    )
    def test_real_inventory(self):
        data = rows(Path("work/eligible.jsonl"))
        buckets = partition(data)
        self.assertEqual([len(b) for b in buckets.values()], [8096, 467, 447])
        self.assertEqual(len(set(r["pcm"] for r in data)), 9010)
        self.assertTrue(
            all(not r["seen"] for r in buckets["test"] + buckets["validation"])
        )
        with self.assertRaises(ValueError):
            partition(data + [data[0]])

    def test_alignment(self):
        r = dict(
            transcript="We dey",
            duration=1.0,
            words=[
                dict(word="We", start=0.0, end=0.2),
                dict(word="dey", start=0.3, end=0.7),
            ],
        )
        self.assertTrue(valid(r))
        for t in (None, 0.1, 0.8):
            r["words"][1]["start"] = t
            self.assertFalse(valid(r))

    def test_approval(self):
        for approval in ["", "low-L4-4h", "high-L4-3h"]:
            with self.assertRaises(ValueError):
                authorize("low", approval, "L4")
        authorize("low", "low-L4-3h", "L4")
        with self.assertRaises(ValueError):
            authorize("teacher", "teacher-L4-3h", "L4")

    def test_configs(self):
        root = self.root
        (root / "validation_aligned.jsonl").write_text("{}\n" * 80)
        (root / "teacher").mkdir()
        write(root / "teacher/best.json", dict(file="ema.safetensors"))
        for trial in TRIALS:
            cfg = config(root, root, trial)
            path = root / "train.yaml"
            path.write_text(yaml.safe_dump(cfg))
            args = load_args(path)
            self.assertEqual(args.max_steps % args.valid_freq, 0)
            model = yaml.safe_load(Path(args.model_config).read_text())
            self.assertEqual(
                model["flow_lm"]["transformer"]["num_layers"],
                24 if trial == "teacher" else 6,
            )
            self.assertEqual(bool(args.distill_teacher_config), trial == "distill")

    def test_selection(self):
        root = self.root
        for name, value in [("low", 0.5), ("high", 0.4), ("distill", 0.01)]:
            (root / name).mkdir()
            for f in ("complete", "best"):
                write(root / name / f"{f}.json", {"loss": value})
        self.assertEqual(winner(root, "direct"), "high")
        self.assertEqual(winner(root, "teacher"), "distill")

    def test_release(self):
        root = self.root
        for bad in ["", V1, "fotiecodes/turaco-nano-tts-wes", "unqualified"]:
            with self.assertRaises(ValueError):
                target(bad)
        repo = "local/test"
        out = root / "low/eval-test"
        bundle = root / "low/bundle"
        out.mkdir(parents=True)
        (bundle / "browser").mkdir(parents=True)
        write(root / "selection.json", dict(name="low", repo=repo, best={"step": 250}))
        metrics = dict(first_ms_p50=150, rtf_p50=0.8, peak_rss_mib=600, cpu="test")
        write(
            out / "metrics.json",
            dict(prompts=50, split="test", v1=metrics, candidate=metrics),
        )
        write(out / "key.json", {"A.wav": "candidate", "B.wav": "v1"})
        sheets = [root / f"{i}.csv" for i in range(3)]
        for path in sheets:
            path.write_text(
                "file,pronunciation,naturalness,expressiveness\nA.wav,4,4,5\nB.wav,3,3,4\n"
            )
        with self.assertRaises(ValueError):
            ratings(out, sheets[:2])
        for s in ["train", "validation"]:
            write(root / f"{s}_qc.json", {"accepted": {}})
        write(root / "split.json", {})
        (root / "low/recipe.yaml").write_text("test: true")
        (bundle / "wes.yaml").write_text("test")
        write(
            bundle / "browser/manifest.json", {"wes.yaml": {"sha256": digest(b"test")}}
        )
        self.assertTrue((release(root, repo, root) / "README.md").exists())
        (bundle / "wes.yaml").write_text("changed")
        with self.assertRaises(ValueError):
            release(root, repo, root)
        sheets[0].write_text(
            "file,pronunciation,naturalness,expressiveness\nA.wav,6,2,2\n"
        )
        with self.assertRaises(ValueError):
            ratings(out, sheets)


if __name__ == "__main__":
    unittest.main()
