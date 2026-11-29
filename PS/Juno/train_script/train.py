"""Continue training a baseline500-v2 checkpoint with or without Dynamic CLS."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import cached_episode, make_window, preprocess, validate_splits
from memorymaze_lewm.io import read_json, sha256, write_json
from memorymaze_lewm.model import create_model
from memorymaze_lewm.train import (
    checkpoint_eligible, fixed_validation_index, indexed_validation, loss_values,
    make_batch, save_checkpoint,
)
from memorymaze_lewm.vendor.sigreg import SIGReg
from model.dynamic_cls import DynamicCLS, red_patch_statistics


def diagnose_patches(dynamic, index, cfg, model):
    """Use fixed model-validation windows, independent of Probe and test data."""
    counts, mass, uniform = 0, 0.0, 0.0
    batch_size = cfg["batch_size"]
    for start in range(0, len(index), batch_size):
        images = [
            make_window(cached_episode(row["path"]), row["start"])[0]
            for row in index[start:start + batch_size]
        ]
        pixels = torch.stack([preprocess(x, cfg["image_size"]) for x in images]).to(cfg["device"])
        _, weights = dynamic.targets(pixels)
        n, weighted, area = red_patch_statistics(pixels, weights, model.encoder.config.patch_size)
        counts += n
        mass += weighted
        uniform += area
    return {
        "transitions": 3 * len(index),
        "transitions_with_red_pixels": counts,
        "mean_motion_weight_in_red_region": mass / counts if counts else None,
        "mean_uniform_weight_in_red_region": uniform / counts if counts else None,
        "region": "union of red-pixel patches and their one-patch neighbors in either frame",
    }


def train(config, splits, init_checkpoint, run, variant, *, resume=False, stop_after=None, device=None):
    cfg = read_json(config)
    if device:
        cfg["device"] = device
    device = cfg["device"]
    if cfg["history"] != 3 or cfg["frameskip"] != 1 or cfg["batch_size"] < 2:
        raise ValueError("Expected history=3, frameskip=1 and batch_size >= 2")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Request a GPU or use --device cpu for a pilot.")
    if variant == "dynamic_cls" and any(
        not math.isfinite(cfg[key]) or cfg[key] <= 0
        for key in ("dynamic_weight", "temperature", "epsilon")
    ):
        raise ValueError("Dynamic CLS weight, temperature and epsilon must be positive and finite")
    split_doc = read_json(splits)
    paths = split_doc["splits"]
    validate_splits(paths)
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    cuda_devices = list(range(torch.cuda.device_count())) if device == "cuda" else []
    source = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
    model_cfg = source["model_config"]
    stats = source["action_stats"]
    if cfg["image_size"] != source["config"]["image_size"] or model_cfg.get("_model_factory"):
        raise ValueError("Expected the original team LeWM checkpoint at the configured resolution")
    model = create_model(model_cfg)
    model.load_state_dict(source["model"], strict=True)
    model.to(device)
    dynamic = (
        DynamicCLS(model.encoder, cfg["temperature"], cfg["epsilon"])
        if variant == "dynamic_cls" else None
    )
    source_hash = sha256(init_checkpoint)
    initialization = {
        "source_checkpoint": str(init_checkpoint.resolve()), "sha256": source_hash,
        "source_update": source.get("update"), "strict_load": True,
    }
    del source
    effective_cfg = {**cfg, "variant": variant,
                     "dynamic_weight": cfg["dynamic_weight"] if dynamic else 0.0}
    signature = {"config": effective_cfg, "splits_sha256": sha256(splits), "source_sha256": source_hash}
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    regularizer = SIGReg(num_proj=cfg["sigreg_projections"]).to(device)
    checkpoints = run / "checkpoints"
    last, best_path = checkpoints / "last.pt", checkpoints / "best.pt"
    log_path = run / "training.jsonl"
    index = fixed_validation_index(paths["model_val"], cfg["seed"] + 10000)

    def validate():
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices):
            values = indexed_validation(model, index, cfg["batch_size"], stats, cfg["image_size"],
                                        device, regularizer, cfg["sigreg_weight"])
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite validation metrics")
        return values

    step, best, best_update = 0, math.inf, None
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Resume requires the same source checkpoint, split, variant and configuration")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["sampler_state"]
        torch.set_rng_state(state["torch_rng"])
        if cuda_devices:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        step, best, best_update = state["update"], state["best_mse"], state["best_update"]
        initial_std = state["initial_std"]
        if best_update == step:
            save_checkpoint(best_path, state)
        del state
        if log_path.exists():
            retained = []
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # A preempted worker may leave an incomplete final row.
                if row["update"] <= step:
                    retained.append(line + "\n")
            log_path.write_text("".join(retained), encoding="utf-8")
    else:
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f"Use a new training directory or --resume: {run}")
        checkpoints.mkdir(parents=True, exist_ok=True)
        mse, reg, initial_std = validate()
        if initial_std <= 0:
            raise FloatingPointError("Invalid initial representation: zero latent variance")
        write_json(run / "initial_validation.json", {"mse": mse, "sigreg": reg, "latent_std": initial_std})
        write_json(run / "config.json", {
            "signature": signature, "initialization": initialization, "action_stats": stats,
            "torch_version": str(torch.__version__),
        })
        write_json(run / "validation_index.json", index)
        write_json(run / "splits.json", split_doc)
        if dynamic:
            write_json(run / "red_patch_weights.json", diagnose_patches(dynamic, index, cfg, model))

    budget = cfg["updates"]
    target_update = min(budget, stop_after) if stop_after is not None else budget
    if target_update < 1 or (target_update <= step and step != budget):
        raise ValueError("Requested stopping update must exceed the completed update")
    warmup = min(100, max(1, budget // 10))
    with log_path.open("a", encoding="utf-8") as log:
        while step < target_update:
            model.train()
            pixels, actions = make_batch(paths["model_train"], rng, cfg["batch_size"], stats, cfg["image_size"])
            pixels, actions = pixels.to(device), actions.to(device)
            scale = min(1, (step + 1) / warmup) * 0.5 * (
                1 + math.cos(math.pi * max(0, step - warmup) / max(1, budget - warmup))
            )
            lr = cfg["learning_rate"] * scale
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            if dynamic:
                total, mse, reg, dyn = dynamic.loss(
                    model, pixels, actions, regularizer, cfg["sigreg_weight"], cfg["dynamic_weight"]
                )
            else:
                total, mse, reg, _ = loss_values(model, pixels, actions, regularizer, cfg["sigreg_weight"])
                dyn = total.new_zeros(())
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite loss at update {step + 1}")
            total.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError(f"Nonfinite gradient at update {step + 1}")
            optimizer.step()
            step += 1
            row = {
                "update": step, "loss": float(total.detach()), "prediction_mse": float(mse.detach()),
                "sigreg": float(reg.detach()), "dynamic_cls": float(dyn.detach()), "lr": lr,
            }
            save_due = step % cfg["validate_every"] == 0 or step == target_update
            if save_due:
                val_mse, val_reg, val_std = validate()
                row.update(validation_mse=val_mse, validation_sigreg=val_reg, validation_latent_std=val_std)
                # An interrupted pilot saves its state without adding selection opportunities.
                selection_due = step % cfg["validate_every"] == 0 or step == budget
                if selection_due and val_mse < best and checkpoint_eligible(val_mse, val_std, initial_std):
                    best, best_update = val_mse, step
                state = {
                    "model": model.state_dict(), "model_config": model_cfg, "config": effective_cfg,
                    "action_stats": stats, "initialization": initialization, "signature": signature,
                    "optimizer": optimizer.state_dict(), "update": step, "initial_std": initial_std,
                    "best_mse": best, "best_update": best_update, "sampler_state": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if cuda_devices else None,
                }
                save_checkpoint(last, state)
                if best_update == step:
                    save_checkpoint(best_path, state)
            line = json.dumps(row)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
    if step == budget and not best_path.is_file():
        raise RuntimeError("No checkpoint passed the team validation eligibility rule")
    write_json(run / "training_summary.json", {
        "updates": step, "configured_updates": budget, "completed": step == budget,
        "best_update": best_update, "best_validation_mse": best if best_update is not None else None,
        "signature": signature, "best_sha256": sha256(best_path) if best_path.is_file() else None,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "splits", "init-checkpoint", "run"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=("control", "dynamic_cls"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    train(**vars(parser.parse_args()))
