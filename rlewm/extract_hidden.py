"""Extract GRU hidden states using the existing rollout protocol."""

import argparse
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.data import cached_episode
from memorymaze_lewm.io import read_json, write_json
from memorymaze_lewm.model import load_adapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--segments", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-segments", type=int, default=None)
    args = parser.parse_args()

    torch.set_num_threads(3)

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)

    adapter = load_adapter(
        args.checkpoint,
        "cpu",
        "rlewm.adapter:RLeWMAdapter",
    )

    segments = [
        s for s in read_json(args.segments)["segments"]
        if s["review_status"] == "approved"
    ]

    if args.max_segments is not None:
        segments = segments[:args.max_segments]

    groups = {
        "probe_train": [],
        "probe_val": [],
        "test": [],
    }

    failures = []

    for seg in segments:
        captured = []

        def capture_memory(module, inputs, output):
            captured.append(
                output.detach().cpu().numpy()[0].copy()
            )

        hook = adapter.model.memory.register_forward_hook(
            capture_memory
        )

        try:
            d = cached_episode(seg["path"])
            t = seg["origin"]
            oid = seg["object_id"]

            images = d["image"][t-2:t+1]
            past_actions = d["action"][t-1:t+1].astype(
                np.float32
            )
            future_actions = d["action"][t+1:t+51].astype(
                np.float32
            )

            adapter.initial_latent(images)
            future = adapter.rollout(
                images, past_actions, future_actions
            )

            if future.shape != (50, 192):
                raise ValueError("Unexpected future latent shape")

            # 2 observed transitions + 50 future transitions.
            if len(captured) != 52:
                raise ValueError(
                    f"Expected 52 GRU updates, got {len(captured)}"
                )

            # h0: after initial observed transitions.
            # h1..h50: after corresponding rollout transitions.
            hidden_states = np.stack(captured[1:])

            if hidden_states.shape != (51, 192):
                raise ValueError("Unexpected hidden shape")

            if not np.isfinite(hidden_states).all():
                raise ValueError("Nonfinite hidden state")

            for h in range(51):
                groups[seg["split"]].append({
                    "latent": hidden_states[h],
                    "target": d["targets_vec"][t+h, oid],
                    "episode": seg["episode_id"],
                    "segment": seg["segment_id"],
                    "horizon": h,
                    "source_step": t+h,
                    "object_id": oid,
                    "latent_source": (
                        "observed" if h == 0 else "predicted"
                    ),
                    "visibility": seg["visibility"][h],
                    "review_status": seg["review_status"],
                })

            print(
                f'{seg["split"]}: {seg["segment_id"]} OK',
                flush=True,
            )

        except Exception as exc:
            failures.append({
                "segment_id": seg["segment_id"],
                "error": repr(exc),
            })
            print(f"FAILED: {seg['segment_id']}: {exc}", flush=True)

        finally:
            hook.remove()

    for split, rows in groups.items():
        if not rows:
            continue

        np.savez_compressed(
            out / f"{split}.npz",
            **{
                key: np.stack([r[key] for r in rows])
                for key in rows[0]
            },
        )

    write_json(out / "failures.json", failures)
    write_json(out / "hidden_metadata.json", {
        "checkpoint": args.checkpoint,
        "segments": args.segments,
        "feature": "GRU hidden state",
        "horizon_zero": "after two observed transitions",
        "horizons": list(range(51)),
        "failures": len(failures),
    })

    print("Completed. Failures:", len(failures), flush=True)


if __name__ == "__main__":
    main()
