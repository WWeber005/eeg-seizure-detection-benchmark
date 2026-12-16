import copy
from contextlib import contextmanager
from itertools import islice
import math
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

# Spawned DataLoader workers inherit these limits before importing numerical libraries.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import schedulefree

from cache import load_cached_splits, preprocess_splits, preprocessing_config, read_json
from checkpoint import load_resume, save_checkpoint
from dataset import BlockSampler, get_data_loader
from loss import IRENE_Loss
from preprocess import events_path, preprocess_edf
from run import default_config, main
from training import get_model, train, training_step


CPU = torch.device("cpu")


def write_edf(path, channels, seconds=60):
    """Write a deterministic EDF fixture using the standard EDF header and records."""
    rate = 256
    path.parent.mkdir(parents=True, exist_ok=True)

    def fields(values, width):
        return b"".join(str(value).encode("ascii").ljust(width) for value in values)

    with path.open("wb") as file:
        count = len(channels)
        for value, width in ((0, 8), ("Synthetic", 80), ("Test", 80), ("01.01.24", 8),
                             ("00.00.00", 8), (256 * (1 + count), 8), ("", 44),
                             (seconds, 8), (1, 8), (count, 4)):
            file.write(fields([value], width))
        file.write(fields([f"EEG {ch}" for ch in channels], 16))
        for value, width in (("", 80), ("uV", 8), (-100, 8), (100, 8), (-32768, 8),
                             (32767, 8), ("", 80), (rate, 8), ("", 32)):
            file.write(fields([value] * count, width))
        samples = np.random.default_rng(53).integers(-10000, 10000, (seconds, count, rate),
                                                     dtype="<i2")
        file.write(samples.tobytes())
    events_path(path).write_text("onset\tduration\teventType\n17\t20\tsz\n", encoding="utf-8")


def write_fixture(root, config):
    channels = sorted(set(config["active"]) | set(config["reference"]))
    splits = {}
    for split in ("train", "val"):
        path = root / f"sub-{split}" / f"sub-{split}_eeg.edf"
        write_edf(path, channels)
        splits[split] = [str(path)]
    # The test EDF is deliberately unreadable as an EEG recording.
    test_path = root / "sub-test" / "sub-test_eeg.edf"
    test_path.parent.mkdir()
    test_path.touch()
    splits["test"] = [str(test_path)]
    (root / "participants.tsv").write_text(
        "participant_id\tsplit\nsub-train\ttrain\nsub-val\tdev\nsub-test\teval\n")
    return splits


def loader_data(root, channels=2, size=64):
    data = {}
    for i, patient in enumerate(("p1", "p1", "p2")):
        directory = root / str(i)
        directory.mkdir(parents=True)
        np.save(directory / "eeg.npy",
                np.random.default_rng(i).normal(size=(channels, size)), allow_pickle=False)
        np.save(directory / "targets.npy", (np.arange(size) % (2 + i) == 0).astype(np.float64),
                allow_pickle=False)
        data[f"{patient}/{i}"] = {"directory": directory, "patient": patient, "indices": {
            "sz": [range(1, 13), range(19, 20)], "non_sz": [range(25, 36)],
            "mixed": [range(40, 45), range(48, 49)][:1 + i % 2],
        }}
    return data


def reference_ids(dataset):
    ids = [(record, idx) for record, rec in dataset.data.items()
           for segments in rec["indices"].values() for segment in segments
           for idx in segment if idx % (dataset.block_size - dataset.overlap_size) == 0]
    return sorted(ids)


def reference_balancing(data, seed):
    rng = random.Random(seed)
    categories = ("sz", "non_sz", "mixed")
    samples = {category: [] for category in categories}
    counts = {category: {} for category in categories}
    for record in data.values():
        patient = record["patient"]
        for category, totals in counts.items():
            totals[patient] = totals.get(patient, 0) + len(record["indices"][category])
    for rec_id, record in data.items():
        for category, totals in counts.items():
            segments = record["indices"][category]
            if segments:
                n_patients = sum(count > 0 for count in totals.values())
                n_per_segment = max(1, int(20000 / n_patients / totals[record["patient"]]))
                for segment in segments:
                    samples[category].extend((rec_id, idx)
                                             for idx in rng.choices(segment, k=n_per_segment))
    result = [key for category in categories for key in samples[category]]
    rng.shuffle(result)
    return result


def tiny_model_config():
    config = default_config()
    config.update(active=config["active"][:8], reference=config["reference"][:8],
                  sampling_rate=2, patch_size=1, embedding_dim=8, num_heads=2,
                  hidden_dim=16, num_transformer_layers=1, num_cnn_layers=1,
                  batch_size=2, num_epochs=2)
    return config


def optimizers(model, graph, config):
    return (schedulefree.AdamWScheduleFree(list(model.parameters()) + list(graph.scorer.parameters()),
                                            lr=config["learning_rate"]),
            torch.optim.Adam(graph.critic.parameters(), lr=config["critic_lr"]))


def reference_graph_loss(graph, Z, A, targets, extra):
    """The original graph loss including its first, dimensionally valid InfoNCE term."""
    B, T, N, d = Z.shape
    flat = A.reshape(B * T, N * N)
    z = Z.mean(dim=2).reshape(B * T, d)
    pos = graph.critic(flat, z).mean()
    perm = torch.randperm(B * T, device=Z.device)
    neg = graph.critic(flat[perm], z).exp().mean()
    redundancy = pos - (neg + 1e-8).log()
    features = A[:, 85:128].mean(dim=1).reshape(B, N * N)
    y = F.one_hot(targets, num_classes=2).float()
    positive = graph.scorer(features, y).squeeze(-1)
    perm = torch.randperm(B, device=Z.device)
    negative = graph.scorer(features, y[perm]).squeeze(-1)
    info = F.cross_entropy(torch.stack((positive, negative), dim=1),
                           torch.zeros(B, dtype=torch.long, device=Z.device))
    bottleneck = extra["reconstruct"] + graph.lambda1 * redundancy + graph.lambda2 * info
    return bottleneck + graph.lambda3 * extra["smooth"]


def reference_step(model, graph, main, critic, inputs, targets, config):
    output, Z, A, extra = model(inputs, return_graph=True)
    extra = {key: value.mean() for key, value in extra.items()}
    B, T, N, d = Z.shape
    A_flat = A.detach().reshape(B * T, N * N)
    Z_flat = Z.detach().mean(dim=2).reshape(B * T, d)
    critic.zero_grad()
    pos = graph.critic(A_flat, Z_flat).mean()
    neg = graph.critic(A_flat[torch.randperm(B * T, device=Z.device)], Z_flat)
    estimate = pos - (torch.logsumexp(neg.flatten(), dim=0) - math.log(B * T))
    (-estimate).backward()
    critic.step()
    graph.critic.requires_grad_(False)
    loss = F.cross_entropy(output, targets, label_smoothing=0.1)
    loss = loss + config["lambda_graph"] * reference_graph_loss(graph, Z, A, targets, extra)
    loss.backward()
    main.step()
    main.zero_grad()
    graph.critic.requires_grad_(True)
    return output.detach(), loss.detach()


class PipelineTests(unittest.TestCase):
    def test_cache_values_resume_corruption_and_split_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            config = default_config()
            splits = write_fixture(root, config)
            with patch.dict(os.environ, BIDS=str(root)):
                main(["--mode", "preprocess", "--device", "cpu", "--workers", "2",
                      "--cache-dir", str(cache_dir)])
            cache, identity = load_cached_splits(cache_dir, config, ("train", "val"))
            pre_cfg = preprocessing_config(config)
            for split, recordings in cache.items():
                for record_id, entry in recordings.items():
                    _, reference = preprocess_edf(record_id, pre_cfg["high_pass"], pre_cfg["low_pass"],
                                                  pre_cfg["notch"], pre_cfg["sampling_rate"],
                                                  pre_cfg["active"], pre_cfg["reference"],
                                                  pre_cfg["block_size"])
                    for name in ("eeg", "targets"):
                        saved = np.load(entry["directory"] / f"{name}.npy")
                        self.assertEqual(saved.dtype, reference[name].dtype)
                        np.testing.assert_array_equal(saved, reference[name])
                    self.assertEqual(entry["indices"], reference["indices"])
                    self.assertEqual(entry["patient"], reference["patient"])
                    self.assertEqual(record_id, splits[split][0])

            manifest_path = cache_dir / "manifest.json"
            original_manifest = read_json(manifest_path)
            self.assertEqual(set(original_manifest["splits"]), {"train", "val"})
            self.assertEqual(original_manifest["split_membership"], splits)
            preprocess_splits(cache_dir, splits, config, workers=1)
            self.assertEqual(read_json(manifest_path), original_manifest)

            broken = cache["train"][splits["train"][0]]["directory"] / "eeg.npy"
            stamp = broken.stat()
            with broken.open("r+b") as handle:
                handle.seek(-1, os.SEEK_END)
                value = handle.read(1)[0] ^ 1
                handle.seek(-1, os.SEEK_END)
                handle.write(bytes([value]))
            os.utime(broken, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_cached_splits(cache_dir, config, ("train",), verify=True)
            preprocess_splits(cache_dir, splits, config, workers=2, verify=True)
            repaired, repaired_identity = load_cached_splits(cache_dir, config, ("train", "val"))
            self.assertEqual(identity, repaired_identity)
            self.assertNotEqual(repaired["train"], cache["train"])
            self.assertEqual(repaired["val"], cache["val"])

            leak = root / "sub-train" / "sub-train_second_eeg.edf"
            with self.assertRaisesRegex(ValueError, "occurs in both"):
                preprocess_splits(cache_dir, {**splits, "val": [str(leak)]}, config, workers=1)

            tsv = events_path(splits["val"][0])
            tsv.write_text("malformed\tannotations\n", encoding="utf-8")
            published = read_json(manifest_path)
            with self.assertRaisesRegex(RuntimeError, "1 recordings failed"):
                preprocess_splits(cache_dir, splits, config, workers=2)
            self.assertEqual(read_json(manifest_path), published)
            self.assertIn(splits["val"][0], read_json(cache_dir / "preprocess_report.json")["failures"])
            # Training can open compatible cached records independently of the source files.
            Path(splits["train"][0]).unlink()
            load_cached_splits(cache_dir, config, ("train",), verify=True)
            checkpoint_dir = root / "checkpoint"
            main(["--mode", "train", "--device", "cpu", "--cache-dir", str(cache_dir),
                  "--checkpoint-dir", str(checkpoint_dir), "--max-runtime-hours", "0.000001"])
            self.assertEqual(load_resume(checkpoint_dir / "last_checkpoint.pt")["completed_epoch"], -1)

    def test_deterministic_blocks_and_persistent_workers(self):
        with TemporaryDirectory() as tmp:
            data = loader_data(Path(tmp))
            config = dict(default_config(), sampling_rate=4, block_size=2, look_ahead_size=1,
                          look_behind_size=1, overlap_size=1, batch_size=512)
            loader = get_data_loader(data, "val", config, workers=2)
            expected = reference_ids(loader.dataset)
            actual = [(rec, i) for _, _, records, indices in loader
                      for rec, i in zip(records, indices)]
            self.assertEqual(actual, expected)
            self.assertEqual(loader.dataset._get_all_block_ids(), expected)
            (inputs, targets, _, _) = next(iter(loader))
            self.assertEqual(inputs.shape[1:], (2, 16))
            self.assertEqual(targets.ndim, 1)
            expected_eeg, expected_targets = zip(*(loader.dataset._get_block(*key)
                                                   for key in expected))
            self.assertTrue(torch.equal(inputs, torch.from_numpy(np.stack(expected_eeg)).float()))
            reduced = torch.from_numpy(np.stack(expected_targets)).view(len(expected), -1)
            reduced = reduced.mean(-1).round().long()
            self.assertTrue(torch.equal(targets, reduced))
            parallel = get_data_loader(data, "train", config, workers=2, persistent_workers=True)
            # Both iterations use the same worker processes, but a new global sample list.
            for seed in (42, 43):
                reference = reference_balancing(data, seed)
                for loader in (get_data_loader(data, "train", config), parallel):
                    random.seed(seed)
                    batches = [list(zip(records, indices)) for _, _, records, indices in loader]
                    actual = [sample for batch in batches for sample in batch]
                    self.assertEqual(actual, reference)
                    self.assertEqual(len(batches[-1]), len(reference) % config["batch_size"]
                                     or config["batch_size"])
                    self.assertGreater(len(actual), len(set(actual)))

    def test_fp32_model_and_two_optimizer_updates(self):
        torch.manual_seed(1)
        config = tiny_model_config()
        model = get_model(config, CPU)
        graph = IRENE_Loss(0.1, 1.0, 0.1, 64, 8, 2)
        reference_model, reference_graph = copy.deepcopy((model, graph))
        x = torch.randn(2, 8, 160)
        y = torch.tensor([0, 1])
        main, critic = optimizers(model, graph, config)
        main_ref, critic_ref = optimizers(reference_model, reference_graph, config)
        main.train()
        main_ref.train()
        torch.manual_seed(44)
        expected = reference_step(reference_model, reference_graph, main_ref, critic_ref,
                                  x, y, config)
        torch.manual_seed(44)
        result = training_step(model, graph, nn.CrossEntropyLoss(label_smoothing=0.1),
                               main, critic, torch.amp.GradScaler("cuda", enabled=False),
                               x, y, config["lambda_graph"])
        for actual, reference in ((result, expected), (model.state_dict(), reference_model.state_dict()),
                                  (graph.state_dict(), reference_graph.state_dict()),
                                  (main.state_dict(), main_ref.state_dict()),
                                  (critic.state_dict(), critic_ref.state_dict())):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_resume_matches_uninterrupted(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = tiny_model_config()
            recordings = loader_data(root / "recordings", channels=8, size=192)
            data = {"train": recordings, "val": recordings}
            identity = {"manifest": "fixture", "splits": {"train": "a", "val": "b"}}
            sampler_iter = BlockSampler.__iter__

            def small_epoch(sampler):
                blocks = sampler_iter(sampler)
                return blocks if sampler.dataset.eval else islice(blocks, 4)

            @contextmanager
            def stop_after_one_epoch(hours):
                yield lambda predicted_seconds=0: predicted_seconds > 0

            with patch.object(BlockSampler, "__iter__", small_epoch):
                output_dir = root / "full"
                self.assertTrue(train(data, identity, config, CPU, {}, output_dir, seed=71))
                interrupted_dir = root / "resumed"
                self.assertFalse(train(data, identity, config, CPU, {}, interrupted_dir,
                                       max_hours=1e-10, seed=71))
                resume_path = interrupted_dir / "last_checkpoint.pt"
                initial_state = load_resume(resume_path)
                self.assertEqual(initial_state["completed_epoch"], -1)
                self.assertFalse((interrupted_dir / "best_model.pt").exists())
                with patch("training.runtime_budget", stop_after_one_epoch):
                    self.assertFalse(train(data, identity, config, CPU, {}, interrupted_dir,
                                           resume_path=resume_path))
                state = load_resume(resume_path)
                self.assertFalse(state["optimizer"]["param_groups"][0]["train_mode"])
                previous_identity = {"manifest": "previous",
                                     "splits": {**identity["splits"], "test": "old"}}
                state["data_identity"] = previous_identity
                state["best"]["data_identity"] = previous_identity
                save_checkpoint(resume_path, state)
                (interrupted_dir / "best_model.pt").unlink()
                random.seed(987)
                np.random.seed(654)
                torch.manual_seed(321)
                self.assertTrue(train(data, identity, config, CPU, {}, interrupted_dir,
                                      resume_path=resume_path))

            full_state = load_resume(output_dir / "last_checkpoint.pt")
            resumed_state = load_resume(resume_path)
            self.assertEqual(resumed_state["data_identity"], identity)
            self.assertEqual(resumed_state["best"]["data_identity"], identity)
            for key in ("model", "graph_criterion", "optimizer", "optimizer_critic",
                        "best_f1_val", "completed_epoch"):
                torch.testing.assert_close(full_state[key], resumed_state[key], rtol=0, atol=0)
            torch.testing.assert_close(full_state["best"]["model"], resumed_state["best"]["model"],
                                       rtol=0, atol=0)
            for key in ("python", "numpy", "cuda"):
                self.assertEqual(full_state["rng"][key], resumed_state["rng"][key])
            self.assertTrue(torch.equal(full_state["rng"]["torch"], resumed_state["rng"]["torch"]))
            for first, second in zip(full_state["history"], resumed_state["history"]):
                for key in ("epoch", "train_f1", "train_loss", "val_f1", "train_batches", "val_batches"):
                    self.assertEqual(first[key], second[key])
            self.assertTrue((interrupted_dir / "best_model.pt").is_file())
            history = read_json(interrupted_dir / "training_history.json")
            self.assertEqual(history["completed_epoch"], 1)
            self.assertEqual(history["best_validation_f1"], resumed_state["best_f1_val"])
            self.assertEqual(history["history"], resumed_state["history"])

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA GPU")
    def test_cuda_amp_and_fp16_scaling(self):
        config = tiny_model_config()
        device = torch.device("cuda:0")
        dtypes = [torch.float16]
        if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            model = get_model(config, device)
            graph = IRENE_Loss(0.1, 1.0, 0.1, 64, 8, 2).to(device)
            main, critic = optimizers(model, graph, config)
            main.train()
            x = torch.randn(2, 8, 160, device=device)
            y = torch.tensor([0, 1], device=device)
            scaler = torch.amp.GradScaler("cuda", init_scale=128, growth_interval=1,
                                          enabled=dtype == torch.float16)
            output, loss = training_step(model, graph, nn.CrossEntropyLoss(label_smoothing=0.1),
                                         main, critic, scaler, x, y, config["lambda_graph"], dtype)
            self.assertEqual(output.dtype, torch.float32)
            self.assertTrue(torch.isfinite(loss).item())
            self.assertTrue(main.param_groups[0]["k"])
            self.assertTrue(critic.state)
            if dtype == torch.float16:
                self.assertEqual(scaler.get_scale(), 256)


if __name__ == "__main__":
    unittest.main()
