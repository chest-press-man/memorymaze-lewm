import argparse
from pathlib import Path

import numpy as np
import torch

from memorymaze_lewm.model import load_adapter
from memorymaze_lewm.seen_probe import extract_latents
from memorymaze_lewm.io import sha256
from rlewm_belief_10step.adapter import build_adapter
from evaluate_matched_last3 import capture


class HiddenAdapter:
    def __init__(self, adapter):
        self.adapter = adapter
        self.model = adapter.model

    def initial_latent(self, images):
        return np.zeros(
            self.model.hidden_dim,
            dtype=np.float32
        )

    def rollout(self, images, past_actions, future_actions):
        actions = np.concatenate(
            [past_actions, future_actions],
            axis=0
        )
        _, hidden = capture(
            self.adapter, images, actions
        )
        return hidden[1:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--model', required=True,
                   choices=['lewm', 'recurrent'])
    p.add_argument('--feature', default='latent',
                   choices=['latent', 'hidden'])
    p.add_argument('--manifest', required=True)
    p.add_argument('--splits', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    torch.set_num_threads(3)

    if args.model == 'lewm':
        adapter = load_adapter(
            args.checkpoint, args.device
        )
    else:
        checkpoint = torch.load(
            args.checkpoint,
            map_location='cpu',
            weights_only=False
        )
        adapter = build_adapter(
            checkpoint, args.device
        )

    if args.feature == 'hidden':
        if args.model == 'lewm':
            raise ValueError('LeWM has no recurrent hidden state')
        adapter = HiddenAdapter(adapter)

    result = extract_latents(
        adapter,
        args.manifest,
        args.splits,
        args.out,
        meta={
            'checkpoint': str(Path(args.checkpoint).resolve()),
            'checkpoint_hash': sha256(args.checkpoint),
            'device': args.device,
            'feature': args.feature,
            'h0_policy': (
                'placeholder zero; exclude from interpretation'
                if args.feature == 'hidden'
                else 'last observed latent'
            )
        }
    )
    print(result, flush=True)


if __name__ == '__main__':
    main()
