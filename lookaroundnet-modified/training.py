"""Single-device training with the existing two-stage IRENE updates."""

from contextlib import contextmanager
from itertools import islice
import math
import random
import signal
import time

import numpy as np
import schedulefree
from sklearn.metrics import f1_score
import torch
import torch.nn as nn

from cache import exclusive_writer, peak_rss_mib, write_json
from checkpoint import (CHECKPOINT_VERSION, load_resume, model_snapshot, restore_rng, rng_state,
                        save_checkpoint)
from dataset import get_data_loader
from loss import IRENE_Loss
from models import LookAroundNet


def select_device(requested):
    device = requested
    if requested == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable. Check the GPU and NVIDIA driver.")
        device = "cuda:0"
    print(f"Using device: {device}")
    return torch.device(device)


def resolve_amp(requested, device):
    if requested == "off":
        return "off"
    if device.type != "cuda":
        raise ValueError("--amp requires a CUDA GPU")
    major, _ = torch.cuda.get_device_capability(device)
    bf16 = major >= 8 and torch.cuda.is_bf16_supported()
    if requested == "auto":
        requested = "bf16" if bf16 else "fp16"
    if requested == "bf16" and not bf16:
        raise ValueError("This GPU does not support native CUDA BF16 autocast")
    if requested == "fp16" and major < 7:
        raise ValueError("FP16 autocast here requires a GPU with compute capability 7.0 or higher")
    return requested


def get_model(config, device):
    window = config["block_size"] + config["look_behind_size"] + config["look_ahead_size"]
    max_seq_len = window * config["sampling_rate"] // config["patch_size"]
    return LookAroundNet(
        len(config["active"]), config["patch_size"], config["patch_size"],
        config["embedding_dim"], config["num_heads"], config["num_transformer_layers"],
        config["num_cnn_layers"], config["hidden_dim"], 2, max_seq_len,
    ).to(device)


def transfer_inputs(inputs, device, pin_memory):
    return inputs.to(device, dtype=torch.float32, non_blocking=pin_memory)


def training_step(model, graph_criterion, criterion, optimizer, optimizer_critic,
                  scaler, inputs, targets, lambda_graph, amp_dtype=None):
    output, Z, A, losses = model(inputs, return_graph=True, amp_dtype=amp_dtype)

    # Train the critic first, without sending its gradients into the model.
    B, T, N, d = Z.shape
    A_flat = A.detach().reshape(B * T, N * N)
    Z_flat = Z.detach().mean(dim=2).reshape(B * T, d)
    optimizer_critic.zero_grad()
    T_pos = graph_criterion.critic(A_flat, Z_flat).mean()
    idx_perm = torch.randperm(B * T, device=Z.device)
    T_neg = graph_criterion.critic(A_flat[idx_perm], Z_flat)
    L_dv = T_pos - (torch.logsumexp(T_neg.flatten(), dim=0) - math.log(B * T))
    scaler.scale(-L_dv).backward()
    scaler.step(optimizer_critic)

    # Use the updated critic for the graph loss. Its parameters stay fixed in this pass.
    graph_criterion.critic.requires_grad_(False)
    try:
        L_cls = criterion(output, targets)
        L_graph, _ = graph_criterion(Z, A, targets, losses, return_stats=False)
        loss = L_cls + lambda_graph * L_graph
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
    finally:
        graph_criterion.critic.requires_grad_(True)
    return output.detach(), loss.detach()


def epoch_f1(probabilities, labels, threshold, split):
    if not labels:
        raise ValueError(f"The {split} split has no usable windows")
    predictions = [int(p >= threshold) for p in torch.cat(probabilities).cpu().tolist()]
    return float(f1_score(torch.cat(labels).tolist(), predictions))


def train_epoch(loader, model, graph_criterion, criterion, optimizer, optimizer_critic,
                scaler, device, config, amp_dtype, stop):
    model.train()
    graph_criterion.train()
    optimizer.train()
    optimizer.zero_grad()
    probabilities, labels, losses = [], [], []
    start = time.monotonic()
    last_log = start
    for inputs, targets, _, _ in loader:
        if stop():
            return None
        output, loss = training_step(
            model, graph_criterion, criterion, optimizer, optimizer_critic, scaler,
            transfer_inputs(inputs, device, loader.pin_memory),
            targets.to(device, dtype=torch.long, non_blocking=loader.pin_memory),
            config["lambda_graph"], amp_dtype,
        )
        probabilities.append(output.softmax(dim=1)[:, 1])
        labels.append(targets)
        losses.append(loss)
        now = time.monotonic()
        if now - last_log >= 120:
            print(f"Training batch {len(labels)} after {now - start:.0f} s", flush=True)
            last_log = now

    f1 = epoch_f1(probabilities, labels, config["threshold"], "train")
    return {"train_f1": f1, "train_loss": float(torch.stack(losses).mean().cpu()),
            "train_batches": len(labels), "train_seconds": time.monotonic() - start}


@torch.no_grad()
def validate_epoch(loader, model, device, threshold, stop):
    probabilities, labels = [], []
    start = time.monotonic()
    for inputs, targets, _, _ in loader:
        if stop():
            return None
        probabilities.append(model(transfer_inputs(inputs, device, loader.pin_memory))
                             .softmax(dim=1)[:, 1])
        labels.append(targets)
    f1 = epoch_f1(probabilities, labels, threshold, "validation")
    return {"val_f1": f1, "val_batches": len(labels), "val_seconds": time.monotonic() - start}


@contextmanager
def runtime_budget(hours):
    deadline = math.inf if hours is None else time.monotonic() + hours * 3600
    terminating = False

    def request_stop(signum, frame):
        nonlocal terminating
        terminating = True

    def stop(expected_seconds=0):
        return terminating or time.monotonic() + expected_seconds >= deadline

    old_handler = signal.signal(signal.SIGTERM, request_stop)
    try:
        yield stop
    finally:
        signal.signal(signal.SIGTERM, old_handler)


def train(data, data_identity, config, device, loader_options, checkpoint_dir, *,
          resume_path=None, amp=None, seed=None, max_hours=None,
          num_epochs=None, batch_size=None):
    last_path = checkpoint_dir / "last_checkpoint.pt"
    best_path = checkpoint_dir / "best_model.pt"
    history_path = checkpoint_dir / "training_history.json"

    with exclusive_writer(checkpoint_dir / ".training.lock"), runtime_budget(max_hours) as stop:
        same_run = resume_path is not None and resume_path.resolve() == last_path.resolve()
        if not same_run and any(path.exists() for path in (last_path, best_path, history_path)):
            raise ValueError("Checkpoint directory is occupied. Resume its last_checkpoint.pt "
                             "or choose a new output directory.")
        resume = load_resume(resume_path) if resume_path is not None else None
        config = dict(config)
        if resume is not None:
            config.update({name: resume["config"][name] for name in ("num_epochs", "batch_size")})
        if num_epochs is not None:
            config["num_epochs"] = num_epochs
        if batch_size is not None:
            config["batch_size"] = batch_size
        amp = amp or (resume["amp"] if resume is not None else "off")
        return train_locked(data, data_identity, config, device, loader_options, last_path,
                            best_path, history_path, resume, amp, seed, stop)


def train_locked(data, data_identity, config, device, loader_options, last_path, best_path,
                 history_path, resume, amp, seed, stop):
    amp = resolve_amp(amp, device)
    amp_dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[amp]
    start_epoch = 0
    best, history = None, []
    if resume is not None:
        saved_config = {**resume["config"], "num_epochs": config["num_epochs"]}
        saved_splits = resume["data_identity"]["splits"]
        current_splits = data_identity["splits"]
        if saved_config != config or any(saved_splits.get(name) != identity
                                         for name, identity in current_splits.items()):
            raise ValueError("Training configuration or cache/split identity differs from checkpoint")
        if resume["amp"] != amp or resume["device_type"] != device.type:
            raise ValueError("Resume requires the checkpoint's device type and AMP mode")
        if seed is not None and seed != resume["seed"]:
            raise ValueError("--seed must match the checkpoint when resuming")
        seed = resume["seed"]
        start_epoch = resume["completed_epoch"] + 1
        best, history = resume["best"], list(resume["history"])
        if best is not None:
            best = {**best, "data_identity": data_identity}
        if config["num_epochs"] < start_epoch:
            raise ValueError("--epochs is below the number of epochs already completed")
    elif seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    model = get_model(config, device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    graph_criterion = IRENE_Loss(
        lambda1=config["lambda1"], lambda2=config["lambda2"], lambda3=config["lambda3"],
        a_dim=len(config["active"]) ** 2, z_dim=config["embedding_dim"], y_dim=2,
    ).to(device)
    optimizer = schedulefree.AdamWScheduleFree(
        list(model.parameters()) + list(graph_criterion.scorer.parameters()),
        lr=config["learning_rate"],
    )
    optimizer_critic = torch.optim.Adam(graph_criterion.critic.parameters(), lr=config["critic_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16")

    def save_last(epoch):
        # Save after optimizer.eval(). Its train_mode flag and z state allow the next
        # optimizer.train() to restore the training view exactly as in an uninterrupted run.
        save_checkpoint(last_path, {
            "version": CHECKPOINT_VERSION, "kind": "training", "completed_epoch": epoch,
            "model": model.state_dict(), "graph_criterion": graph_criterion.state_dict(),
            "optimizer": optimizer.state_dict(), "optimizer_critic": optimizer_critic.state_dict(),
            "best": best, "best_f1_val": best["validation_f1"] if best is not None else -1.0,
            "history": history, "rng": rng_state(device), "seed": seed,
            "scaler": scaler.state_dict(), "amp": amp, "device_type": device.type,
            "config": dict(config), "data_identity": data_identity,
        })
        # The checkpoint is authoritative if interruption occurs before the sidecar write.
        rows = [{k: None if isinstance(v, float) and not math.isfinite(v) else v
                 for k, v in row.items()} for row in history]
        write_json(history_path, {
            "completed_epoch": epoch,
            "best_epoch": best["epoch"] if best is not None else None,
            "best_validation_f1": best["validation_f1"] if best is not None else None,
            "history": rows,
        })

    def publish_best():
        if best is not None:
            save_checkpoint(best_path, best)

    if resume is not None:
        model.load_state_dict(resume["model"])
        graph_criterion.load_state_dict(resume["graph_criterion"])
        optimizer.load_state_dict(resume["optimizer"])
        optimizer_critic.load_state_dict(resume["optimizer_critic"])
        scaler.load_state_dict(resume["scaler"])
        restore_rng(resume["rng"], device)
    # A job that runs out of time in epoch zero can also be resumed.
    save_last(start_epoch - 1)
    if resume is not None:
        # Recreate best_model.pt if the previous run stopped after publishing last.
        publish_best()

    train_loader = get_data_loader(data["train"], "train", config, **loader_options)
    val_loader = get_data_loader(data["val"], "val", config, **loader_options)
    gpu_info = ""
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu_info = f", {props.name}, {props.total_memory / 1024 ** 3:.1f} GiB VRAM"
    print(f"Training from epoch {start_epoch + 1}/{config['num_epochs']}, "
          f"batch size {config['batch_size']}, AMP {amp}{gpu_info}", flush=True)

    previous_seconds = (history[-1]["train_seconds"] + history[-1]["val_seconds"]
                        if history else 0)
    last_completed = start_epoch - 1
    for epoch in range(start_epoch, config["num_epochs"]):
        if stop(previous_seconds):
            break
        start = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_stats = train_epoch(train_loader, model, graph_criterion, criterion, optimizer,
                                  optimizer_critic, scaler, device, config, amp_dtype, stop)
        if train_stats is None:
            break
        model.eval()
        graph_criterion.eval()
        optimizer.eval()
        val_stats = validate_epoch(val_loader, model, device, config["threshold"], stop)
        if val_stats is None:
            break
        stats = {"epoch": epoch, **train_stats, **val_stats}
        if device.type == "cuda":
            stats.update(cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024 ** 2,
                         cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 1024 ** 2)
            print(f"CUDA peak {stats['cuda_peak_allocated_mib']:.0f} MiB allocated, "
                  f"{stats['cuda_peak_reserved_mib']:.0f} MiB reserved")
        history.append(stats)
        improved = best is None or stats["val_f1"] > best["validation_f1"]
        if improved:
            best = model_snapshot(model, epoch, stats["val_f1"], config, data_identity)
        save_last(epoch)
        if improved:
            publish_best()
        last_completed = epoch
        previous_seconds = time.monotonic() - start
        print(f"Epoch {epoch + 1}: train F1 {stats['train_f1']:.4f}, "
              f"val F1 {stats['val_f1']:.4f}, train {stats['train_seconds']:.1f} s "
              f"({stats['train_batches'] / stats['train_seconds']:.2f} batches/s), "
              f"val {stats['val_seconds']:.1f} s, total {previous_seconds:.1f} s", flush=True)

    complete = last_completed + 1 == config["num_epochs"]
    if not complete:
        print(f"Stopped for the time budget or termination signal. Resume at epoch "
              f"{last_completed + 2} with --resume {last_path}", flush=True)
    return complete


def benchmark_loader(data, config, device, loader_options, batches):
    loader = get_data_loader(data, "train", config, **loader_options)
    start = time.monotonic()
    count = 0
    first_batch_at = None
    for count, _ in enumerate(islice(loader, batches), start=1):
        if first_batch_at is None:
            first_batch_at = time.monotonic()
    finished = time.monotonic()
    elapsed = finished - start
    print(f"Loader ({loader.num_workers} workers, pin_memory={loader.pin_memory}, {device}): "
          f"{count} batches in {elapsed:.2f} s ({count / elapsed:.2f} batches/s); "
          f"parent peak RSS {peak_rss_mib():.0f} MiB. Includes worker startup.", flush=True)
    if count > 1:
        print(f"First batch in {first_batch_at - start:.2f} s; "
              f"{(count - 1) / (finished - first_batch_at):.2f} batches/s thereafter.")
