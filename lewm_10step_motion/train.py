import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import (
    cached_episode,
    make_window,
    normalize_action,
    preprocess,
    validate_splits,
)
from memorymaze_lewm.io import read_json, sha256
from memorymaze_lewm.model import create_model
from rlewm_belief_10step.train_motion import MotionHead

MOTION_WEIGHT = 0.1
POSITION_WEIGHT = 1.0
DIRECTION_WEIGHT = 1.0


OBSERVED = 3
STEPS = 10
WINDOW = OBSERVED + STEPS

SOURCE = "runs/rlewm_32frame_full_001/checkpoints/best.pt"
EGO_RUN = "runs/rlewm_belief_motion_10step"
SPLITS = f"{EGO_RUN}/splits.json"
OUT = Path("runs/lewm_10step_motion_v1")


def make_batch(paths, rng, batch_size, stats, image_size):
    pixels, actions, poses, directions = [], [], [], []
    for _ in range(batch_size):
        path = paths[int(rng.integers(len(paths)))]
        episode = cached_episode(path)
        for attempt in range(50):
            start = int(rng.integers(len(episode["image"]) - WINDOW + 1))
            try:
                images, acts = make_window(episode, start, history=WINDOW-1)
                break
            except ValueError:
                if attempt == 49:
                    raise
        pixels.append(preprocess(images, image_size))
        actions.append(normalize_action(acts, stats))
        poses.append(episode['agent_pos'][start:start+WINDOW, :2].astype(np.float32))
        directions.append(episode['agent_dir'][start:start+WINDOW, :2].astype(np.float32))
    return (torch.stack(pixels), torch.from_numpy(np.stack(actions)),
            torch.from_numpy(np.stack(poses)), torch.from_numpy(np.stack(directions)))

def loss_values(model, motion_head, pixels, actions, poses, directions):
    # This is identical to the original LeWM 10-step blind rollout.
    with torch.no_grad():
        encoded = model.encode({'pixels': pixels, 'action': actions})
        embeddings = encoded['emb'].detach()
        action_emb = encoded['act_emb'].detach()
    if embeddings.shape[1] != WINDOW or action_emb.shape[1] != WINDOW - 1:
        raise ValueError('Wrong encoded sequence length')
    if poses.shape[1:] != (WINDOW, 2) or directions.shape[1:] != (WINDOW, 2):
        raise ValueError('Wrong pose/direction sequence shape')
    states = list(embeddings[:, :OBSERVED].unbind(1))
    predictions = []
    for step in range(STEPS):
        history = torch.stack(states[-OBSERVED:], dim=1)
        action_window = action_emb[:, step:step+OBSERVED]
        next_latent = model.predict(history, action_window)[:, -1]
        states.append(next_latent)
        predictions.append(next_latent)
    predictions = torch.stack(predictions, dim=1)
    targets = embeddings[:, OBSERVED:]
    if predictions.shape != targets.shape:
        raise ValueError('Prediction/target shape mismatch')
    mse = (predictions - targets).square().mean()
    latent_std = embeddings.std(dim=(0, 1)).mean()

    # Same target as Ego 10-step: world-frame cumulative displacement
    # from the final observed frame and relative heading sin/cos.
    delta_pos = poses[:, OBSERVED:, :] - poses[:, OBSERVED-1:OBSERVED, :]
    d0 = directions[:, OBSERVED-1:OBSERVED, :]
    dk = directions[:, OBSERVED:, :]
    cosine = (d0 * dk).sum(dim=-1, keepdim=True)
    sine = d0[..., 0:1] * dk[..., 1:2] - d0[..., 1:2] * dk[..., 0:1]
    motion_target = torch.cat((delta_pos, sine, cosine), dim=-1)
    motion_pred = motion_head(predictions)  # [B, 10, 4], train-only readout
    position_mse = (motion_pred[..., :2] - motion_target[..., :2]).square().mean()
    direction_mse = (motion_pred[..., 2:] - motion_target[..., 2:]).square().mean()
    motion_loss = POSITION_WEIGHT * position_mse + DIRECTION_WEIGHT * direction_mse
    total = mse + MOTION_WEIGHT * motion_loss
    return total, mse, latent_std, motion_loss, position_mse, direction_mse

def configure_model(model, training):
    model.eval()

    for param in model.parameters():
        param.requires_grad_(False)

    for module in [model.predictor, model.pred_proj]:
        for param in module.parameters():
            param.requires_grad_(True)

    if training:
        model.predictor.train()
        model.pred_proj.train()

    return [
        param for param in model.parameters()
        if param.requires_grad
    ]


def validation_index(paths, seed):
    rng = np.random.default_rng(seed)
    result = []

    for path in paths:
        episode = cached_episode(path)

        for attempt in range(1000):
            start = int(rng.integers(
                len(episode["image"]) - WINDOW + 1
            ))
            try:
                make_window(episode, start, history=WINDOW-1)
                break
            except ValueError:
                if attempt == 999:
                    raise

        result.append((path, start))

    return result


@torch.inference_mode()
def validate(model, motion_head, entries, cfg, stats, device):
    configure_model(model, training=False)
    motion_head.eval()
    losses = []
    for begin in range(0, len(entries), cfg['batch_size']):
        group = entries[begin:begin+cfg['batch_size']]
        pixels, actions, poses, directions = [], [], [], []
        for path, start in group:
            episode = cached_episode(path)
            images, acts = make_window(episode, start, history=WINDOW-1)
            pixels.append(preprocess(images, cfg['image_size']))
            actions.append(normalize_action(acts, stats))
            poses.append(episode['agent_pos'][start:start+WINDOW, :2].astype(np.float32))
            directions.append(episode['agent_dir'][start:start+WINDOW, :2].astype(np.float32))
        vals = loss_values(
            model, motion_head, torch.stack(pixels).to(device),
            torch.from_numpy(np.stack(actions)).to(device),
            torch.from_numpy(np.stack(poses)).to(device),
            torch.from_numpy(np.stack(directions)).to(device),
        )
        losses.append((np.array([float(v) for v in vals]), len(group)))
    return np.average(
        np.stack([v for v, _ in losses]),
        axis=0, weights=[n for _, n in losses]
    ).tolist()

def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-after", type=int, default=10000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ego_cfg = read_json(f"{EGO_RUN}/config.json")["config"]
    cfg = copy.deepcopy(ego_cfg)
    cfg["purpose"] = "lewm_predictor_10step_motion"
    cfg["history"] = WINDOW - 1

    if cfg["updates"] != 10000:
        raise ValueError("Expected 10000 updates")

    if not (1 <= args.stop_after <= cfg["updates"]):
        raise ValueError("Invalid stop-after value")

    split_record = read_json(SPLITS)
    splits = split_record["splits"]
    validate_splits(splits)

    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)

    last = OUT / "checkpoints/last.pt"
    best_path = OUT / "checkpoints/best.pt"

    source = torch.load(
        SOURCE, map_location="cpu", weights_only=False
    )

    model_cfg = copy.deepcopy(source["model_config"])
    model_cfg.pop("_model_factory", None)

    model = create_model(model_cfg)
    source_weights = source["model"]

    if any(k.startswith("base.") for k in source_weights):
        source_weights = {
            k[5:]: v for k, v in source_weights.items()
            if k.startswith("base.")
        }

    model.load_state_dict(source_weights, strict=True)
    stats = source["action_stats"]

    model.to(device)
    trainable = configure_model(model, training=True)
    # Create head while restoring RNG afterward, so LeWM sampling/dropout
    # begins from the same seeded state as the no-motion baseline.
    cpu_rng_before_head = torch.get_rng_state()
    cuda_rng_before_head = torch.cuda.get_rng_state_all() if device == 'cuda' else None
    motion_head = MotionHead(hidden_dim=192).to(device)
    torch.set_rng_state(cpu_rng_before_head)
    if cuda_rng_before_head is not None:
        torch.cuda.set_rng_state_all(cuda_rng_before_head)
    trainable = trainable + list(motion_head.parameters())

    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    rng = np.random.default_rng(cfg["seed"])
    step = 0
    best = math.inf

    if args.resume:
        if not last.exists():
            raise FileNotFoundError(last)

        checkpoint = torch.load(
            last, map_location="cpu", weights_only=False
        )

        if checkpoint["source_hash"] != sha256(SOURCE):
            raise ValueError("Source checkpoint mismatch")

        if checkpoint["split_hash"] != sha256(SPLITS):
            raise ValueError("Split mismatch")

        model.load_state_dict(checkpoint["model"], strict=True)
        motion_head.load_state_dict(checkpoint['motion_head'], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])

        step = checkpoint["update"]
        best = checkpoint["best_validation_mse"]

        rng.bit_generator.state = checkpoint["sampler_state"]
        torch.set_rng_state(checkpoint["torch_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])

        if device == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    elif last.exists():
        raise FileExistsError(
            "Run exists. Use --resume instead."
        )

    # Same deterministic validation index policy as Ego.
    entries = validation_index(
        splits["model_val"], cfg["seed"] + 10000
    )

    if not args.resume:
        initial_total, initial_mse, initial_std, initial_motion, _, _ = validate(
            model, motion_head, entries, cfg, stats, device
        )

        print(
            "Initial validation MSE:", initial_mse,
            "Latent STD:", initial_std,
            flush=True,
        )

        (OUT / "config.json").write_text(
            json.dumps({
                "config": cfg,
                "source_checkpoint": SOURCE,
                "source_hash": sha256(SOURCE),
                "split_hash": sha256(SPLITS),
                "trainable_parameters": sum(
                    p.numel() for p in trainable
                ),
                "architecture": "original LeWM predictor",
                "loss": "blind 10-step MSE + 0.1 * motion loss",
                "motion_weight": MOTION_WEIGHT,
                "position_weight": POSITION_WEIGHT,
                "direction_weight": DIRECTION_WEIGHT,
                "motion_head_input": "predicted 192-dimensional latent",
            }, indent=2)
        )

    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable),
        flush=True,
    )

    print(
        "Encoder frozen:",
        not any(p.requires_grad for p in model.encoder.parameters()),
        flush=True,
    )

    print("Starting update:", step, flush=True)

    before = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }

    started = time.perf_counter()

    def snapshot():
        return {
            "model": model.state_dict(),
            "motion_head": motion_head.state_dict(),
            "model_config": model_cfg,
            "config": cfg,
            "action_stats": stats,
            "initialization": {
                "source_checkpoint": SOURCE,
                "frozen_encoder": True,
                "trainable": ["predictor", "pred_proj", "motion_head"],
            },
            "optimizer": optimizer.state_dict(),
            "update": step,
            "best_validation_mse": best,
            "motion_weight": MOTION_WEIGHT,
            "sampler_state": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all()
                if device == "cuda" else None
            ),
            "source_hash": sha256(SOURCE),
            "split_hash": sha256(SPLITS),
        }

    with (OUT / "training.jsonl").open("a") as log:
        while step < args.stop_after:
            configure_model(model, training=True)
            motion_head.train()

            pixels, actions, poses, directions = make_batch(
                splits["model_train"],
                rng,
                cfg["batch_size"],
                stats,
                cfg["image_size"],
            )

            pixels = pixels.to(device)
            actions = actions.to(device)
            poses = poses.to(device)
            directions = directions.to(device)

            warmup = 100
            scale = (
                min(1.0, (step + 1) / warmup)
                * 0.5
                * (1 + math.cos(
                    math.pi * max(0, step - warmup)
                    / max(1, cfg["updates"] - warmup)
                ))
            )

            for group in optimizer.param_groups:
                group["lr"] = cfg["learning_rate"] * scale

            optimizer.zero_grad(set_to_none=True)

            total, mse, latent_std, motion_loss, pos_mse, dir_mse = loss_values(
                model, motion_head, pixels, actions, poses, directions
            )

            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite loss")

            total.backward()

            for param in trainable:
                if param.grad is not None:
                    if not torch.isfinite(param.grad).all():
                        raise FloatingPointError(
                            "Nonfinite gradient"
                        )

            optimizer.step()
            step += 1

            row = {
                "update": step,
                "total_loss": float(total.detach()),
                "prediction_mse": float(mse.detach()),
                "motion_loss": float(motion_loss.detach()),
                "motion_pos_loss": float(pos_mse.detach()),
                "motion_dir_loss": float(dir_mse.detach()),
                "latent_std": float(latent_std.detach()),
                "lr": optimizer.param_groups[0]["lr"],
            }

            if step % cfg["validate_every"] == 0 or step == args.stop_after:
                (val_total, val_mse, val_std,
                 val_motion, val_pos, val_dir) = validate(
                    model, motion_head, entries, cfg, stats, device
                )

                row["validation_total_loss"] = val_total
                row["validation_motion_loss"] = val_motion
                row["validation_motion_pos_loss"] = val_pos
                row["validation_motion_dir_loss"] = val_dir
                row["validation_mse"] = val_mse
                row["validation_latent_std"] = val_std

                is_best = np.isfinite(val_mse) and val_mse < best

                if is_best:
                    best = val_mse

                state = snapshot()
                save_checkpoint(last, state)

                if is_best:
                    save_checkpoint(best_path, state)

            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)

    after = model.state_dict()
    changed = [
        name for name, value in after.items()
        if name in before
        and not torch.equal(value.detach().cpu(), before[name])
    ]

    print("\nChanged tensor prefixes:", sorted(set(
        name.split(".")[0] for name in changed
    )), flush=True)

    if any(
        not name.startswith(("predictor.", "pred_proj."))
        for name in changed
    ):
        raise RuntimeError("Frozen base weights changed")

    summary = {
        "updates": step,
        "configured_updates": cfg["updates"],
        "completed": step == cfg["updates"],
        "best_validation_mse": best,
        "trainable_parameters": sum(
            p.numel() for p in trainable
        ),
        "changed_tensors": changed,
        "elapsed_seconds": time.perf_counter() - started,
    }

    (OUT / "training_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nTRAINING SUMMARY", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
