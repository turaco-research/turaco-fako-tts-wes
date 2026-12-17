import json
import tempfile
import unittest
from pathlib import Path
import yaml
from corpus import digest, key, normalize, rows, write
from prepare import valid, partition
from pipeline import target, V1, winner, release
from evaluate import ratings
from cloud import authorize, guard_fako, FAKO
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

    def test_fako_guard(self):
        guard_fako(FAKO, "fako-L4-direct", "L4")
        for args in [
            (V1, "fako-L4-direct", "L4"),
            (FAKO, "", "L4"),
            (FAKO, "fako-L4-direct", "H100"),
        ]:
            with self.assertRaises(ValueError):
                guard_fako(*args)

    def test_fako_controller(self):
        import cloud
        from unittest.mock import patch

        calls = []

        def record(*args):
            calls.append(args)

        with (
            patch.object(cloud, "align_fako") as align,
            patch.object(cloud, "train") as train,
            patch.object(cloud, "cpu") as cpu,
            patch.object(cloud, "publish") as publish,
        ):
            for fn in (align, train, cpu, publish):
                fn.remote.side_effect = record
            cloud.workflow.local(FAKO, "fako-L4-direct", "L4")
            self.assertEqual(
                calls,
                [
                    (FAKO, "fako-L4-direct"),
                    ("low", "low-L4-3h", "L4"),
                    ("high", "high-L4-3h", "L4"),
                    ("evaluate", "direct", FAKO),
                    (FAKO, True),
                ],
            )
            expected = calls[1:]
            calls.clear()
            align.reset_mock()
            cloud.workflow.local(FAKO, "fako-L4-direct", "L4", prepared=True)
            align.remote.assert_not_called()
            self.assertEqual(calls, expected)
            train.remote.side_effect = RuntimeError("interrupted")
            publish.reset_mock()
            with self.assertRaises(RuntimeError):
                cloud.workflow.local(FAKO, "fako-L4-direct", "L4")
            publish.remote.assert_not_called()

    def test_persistent_submission(self):
        from unittest.mock import patch
        from submit import submit
        from pipeline import CTC, UPSTREAM

        with (
            patch("modal.Function.from_name") as lookup,
            patch("modal.Volume.from_name") as vol,
        ):
            fn = lookup.return_value
            stats = fn.get_current_stats.return_value
            stats.num_running_inputs = 1
            stats.backlog = 0
            with self.assertRaises(RuntimeError):
                submit("fako-L4-direct", True)
            fn.spawn.assert_not_called()
            stats.num_running_inputs = 0
            vol.return_value.read_file.side_effect = [
                [json.dumps(dict(upstream=UPSTREAM, metrics=dict(prompts=4))).encode()],
                [json.dumps(dict(ctc=CTC)).encode()],
            ]
            vol.return_value.listdir.return_value = []
            fn.spawn.return_value.object_id = "fc-test"
            self.assertEqual(submit("fako-L4-direct", True), "fc-test")
            fn.spawn.assert_called_once_with(FAKO, "fako-L4-direct", "L4", True)
            fn.remote.assert_not_called()

    def test_visibility(self):
        from unittest.mock import Mock
        from pipeline import ensure_destination

        for private in (True, False):
            api = Mock()
            api.model_info.return_value.private = private
            self.assertEqual(ensure_destination(api, FAKO), not private)
            api.create_repo.assert_called_once_with(FAKO, private=False, exist_ok=True)
            api.update_repo_settings.assert_not_called()

    def test_flavors(self):
        from infer import FLAVORS, resolve_voice, parse_args

        for flag in ("--list-flavors", "--list-voices"):
            self.assertTrue(parse_args([flag]).list_flavors)
        for flag in ("--flavor", "--voice"):
            self.assertEqual(parse_args(["Hello", flag, "fako-03"]).flavor, "fako-03")

        self.assertEqual(len(FLAVORS), 16)
        self.assertEqual(resolve_voice(None), resolve_voice("fako-01"))
        self.assertEqual(resolve_voice("fako-03"), "voices/fako-03.safetensors")
        with self.assertRaises(ValueError):
            resolve_voice("fako-17")
        clip = self.root / "ref.wav"
        clip.touch()
        self.assertEqual(resolve_voice(clip), clip.resolve())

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
        write(
            root / "selection.json",
            dict(name="low", repo=repo, best={"step": 250, "loss": 0.5}),
        )
        metrics = dict(
            first_ms_p50=150,
            rtf_p50=0.8,
            peak_rss_mib=600,
            cpu="test",
            node="test",
            load_ms=200,
            first_ms_p95=160,
            rtf_p95=1,
            seconds_p50=2,
            english_ctc_cer=0.5,
        )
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
            write(
                root / f"{s}_qc.json",
                {"accepted": {"clips": 10, "hours": 1, "speakers": 2}},
            )
        write(root / "split.json", {"test": {"clips": 50}})
        write(root / "low/hardware.json", {"gpu": "fixture"})
        write(root / "low/architecture.json", {"parameters": 42})
        from corpus import lines

        lines(
            root / "low/progress.jsonl",
            [
                dict(type=t, step=i, metrics=dict(loss=l))
                for t in ("train", "valid")
                for i, l in [(125, 0.7), (250, 0.5)]
            ],
        )
        write(
            root / "low/recipe.yaml",
            dict(
                max_steps=250,
                optim=dict(lr=0.001, warmup_steps=2),
                batch_size=4,
                grad_accum_steps=4,
                ema_decay=0.99,
            ),
        )
        (bundle / "wes.yaml").write_text("test")
        write(
            bundle / "browser/manifest.json", {"wes.yaml": {"sha256": digest(b"test")}}
        )
        names = [
            "wes.yaml",
            "model.safetensors",
            "browser/model.q8.gguf",
            "browser/config.json",
            "voice.safetensors",
            "tokenizer.json",
        ]
        for n in names:
            (bundle / n).write_text("test")
        write(
            bundle / "browser/manifest.json",
            {k: dict(bytes=4, sha256=digest(b"test")) for k in names},
        )
        self.assertTrue((release(root, repo, root) / "README.md").exists())
        import xml.etree.ElementTree as ET

        for svg in ("training_curves.svg", "benchmark.svg"):
            ET.parse(bundle / svg)
        self.assertNotIn(
            "Kyutai", (bundle / "README.md").read_text().split("## License")[0]
        )
        with self.assertRaises(ValueError):
            release(root, repo, root, automatic=True)
        write(
            root / "selection.json",
            dict(name="low", repo=FAKO, best={"step": 250, "loss": 0.5}),
        )
        release(root, FAKO, root / "unrated", automatic=True)
        self.assertIn("ratings are pending", (bundle / "README.md").read_text())
        self.assertTrue((bundle / "infer.py").exists())
        write(
            root / "selection.json",
            dict(name="low", repo=repo, best={"step": 250, "loss": 0.5}),
        )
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
