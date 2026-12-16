import ast
from collections import defaultdict
import glob
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "lookaroundnet-modified"))
from cache import validate_splits
from run import argument_parser, execute
from splits import SPLIT_RATIOS, resolve_splits, split_by_subject


def original_split(root):
    source = ast.parse((PROJECT / "lookaroundnet-main/run.py").read_text())
    function = next(node for node in source.body
                    if isinstance(node, ast.FunctionDef) and node.name == "split_by_subject")
    namespace = dict(glob=glob, os=os, pd=pd, random=random, defaultdict=defaultdict)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "original run.py", "exec"), namespace)
    return namespace["split_by_subject"](root, SPLIT_RATIOS)


class SplitTests(unittest.TestCase):
    def test_official_and_seeded_lists_match_original(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            participants = ["participant_id\tsplit"]
            labels = ("train", "dev", "val", "eval", "test")
            for i in range(37):
                subject = f"sub-{i:03}"
                participants.append(f"{subject}\t{labels[i % len(labels)]}")
                folder = root / subject / "ses-01" / "eeg"
                folder.mkdir(parents=True)
                for suffix in ("run-2", "run-1"):
                    (folder / f"{subject}_{suffix}_eeg.edf").touch()
                (folder / f"._{subject}_eeg.edf").touch()

            (root / "participants.tsv").write_text("\n".join(participants) + "\n")
            for official in (True, False):
                if not official:
                    (root / "participants.tsv").write_text("participant_id\nsub-000\n")
                splits = resolve_splits(directory, None, None)
                validate_splits(splits)
                self.assertEqual(tuple(splits.values()), original_split(directory))
                self.assertEqual(sum(len(records) for records in splits.values()), 74)
                if not official:
                    self.assertNotEqual(splits["train"], sorted(splits["train"]))

            test_record = splits["test"][0]
            with self.assertRaisesRegex(ValueError, "more than once"):
                validate_splits(resolve_splits(directory, glob.escape(test_record), None))

    def test_empty_split_and_small_fallback_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sub-a").mkdir()
            (root / "sub-a/sub-a_eeg.edf").touch()
            with self.assertRaisesRegex(ValueError, "At least three patients"):
                split_by_subject(directory, SPLIT_RATIOS)
            (root / "participants.tsv").write_text("participant_id\tsplit\nsub-a\ttrain\n")
            with self.assertRaisesRegex(ValueError, "val split"):
                validate_splits(resolve_splits(directory, None, None))

    def test_full_uses_cuda_remaining_budget_and_explicit_resume(self):
        import torch
        args = argument_parser().parse_args(["--mode", "full", "--resume",
                                             "--max-runtime-hours", "1", "--workers", "32"])
        membership = {"train": ["a"], "val": ["b"], "test": ["c"]}
        with (patch("splits.resolve_splits", return_value=membership),
              patch("cache.preprocess_splits", return_value="cache-id") as prepare,
              patch("cache.load_cached_splits", return_value=({}, {"manifest": "cache-id"})) as load,
              patch("training.select_device", return_value=torch.device("cuda:0")) as device,
              patch("training.train") as train,
              patch("run.time.monotonic", side_effect=[100, 120, 160])):
            execute(args)
        self.assertEqual(prepare.call_args.args[1], membership)
        self.assertEqual(prepare.call_args.kwargs["deadline"], 3700)
        self.assertEqual(load.call_args.args[2], ("train", "val"))
        device.assert_called_once_with("cuda")
        self.assertEqual(train.call_args.kwargs["resume_path"], Path("checkpoints/last_checkpoint.pt"))
        self.assertAlmostEqual(train.call_args.kwargs["max_hours"], 1 - 60 / 3600)
