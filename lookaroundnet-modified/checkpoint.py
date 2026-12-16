"""Epoch checkpoints and RNG state for LookAroundNet-modified."""

import random

import numpy as np
import torch

from cache import atomic_file


CHECKPOINT_VERSION = 1


def save_checkpoint(path, checkpoint):
    with atomic_file(path) as handle:
        torch.save(checkpoint, handle)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_resume(path):
    state = load_checkpoint(path)
    if state.get("version") != CHECKPOINT_VERSION or state.get("kind") != "training":
        raise ValueError(f"{path} is not a supported training checkpoint")
    return state


def rng_state(device):
    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def model_snapshot(model, epoch, f1, config, data_identity):
    return {
        "version": CHECKPOINT_VERSION,
        "kind": "best_model",
        "epoch": epoch,
        "validation_f1": f1,
        "config": dict(config),
        "data_identity": data_identity,
        "model": {name: weight.detach().to(device="cpu", copy=True)
                  for name, weight in model.state_dict().items()},
    }
