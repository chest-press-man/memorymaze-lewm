"""HERA-inspired LeWM with fixed first-frame anchors and causal memory reads.

Stage 3 integrates per-time-step memory/workspace registers into the *existing*
six-block, action-conditioned LeWM predictor. A gated cross-attention reads the
initial-image patch bank after block three. The chronological token order is
[M_t, W_t, z_t] per time step, with the stock causal self-attention mask:
this allows a predicted latent to read both registers without seeing any
future latent/action token. Anchor memory is reset per independent episode.

The six original Transformer blocks retain their parameter names so the
baseline checkpoint can warm-start the backbone through the existing trainer.
The added register and memory-reader parameters require non-strict warm-start;
strict loading is for HERA checkpoints, not baseline checkpoints.
"""

import torch
from einops import rearrange
from torch import nn

from memorymaze_lewm.vendor.lewm import LeWM
from memorymaze_lewm.vendor.module import ConditionalBlock, Predictor


class AnchorReader(nn.Module):
    """Only memory registers query the fixed initial-image ViT patch bank."""

    def __init__(self, query_dim: int, patch_dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if query_dim % heads:
            raise ValueError('Memory reader query dimension must divide head count')
        self.query_norm = nn.LayerNorm(query_dim)
        self.position_projection = nn.Linear(2, patch_dim, bias=False)
        self.bank_norm = nn.LayerNorm(patch_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=heads,
            kdim=patch_dim,
            vdim=patch_dim,
            dropout=dropout,
            batch_first=True,
        )
        # Small nonzero initial read: gradients also flow into the reader on
        # the first update (unlike a strictly zero-initialized output gate).
        self.gate_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(self, queries, bank, positions):
        if queries.ndim != 3 or bank.ndim != 3:
            raise ValueError('Expected register queries and patch bank (B, T/N, D)')
        if bank.size(0) != queries.size(0) or bank.size(1) != positions.size(0):
            raise ValueError('Anchor memory batch/position shape mismatch')
        if positions.ndim != 2 or positions.size(1) != 2:
            raise ValueError('Anchor positions must be (N,2)')
        # Spatial patch indices are retained in the ViT output and also fed
        # explicitly to the reader as coordinates in [0,1].
        coords = positions.to(device=bank.device, dtype=bank.dtype)
        denom = coords.amax(dim=0).clamp_min(1.0)
        coords = coords / denom
        keys_values = self.bank_norm(bank + self.position_projection(coords).unsqueeze(0))
        read, _ = self.attn(
            self.query_norm(queries), keys_values, keys_values,
            need_weights=False,
        )
        return torch.sigmoid(self.gate_logit) * read


class HeraLeWM(LeWM):
    """LeWM extension: unchanged encoder/backbone weights + gated anchor read."""

    def __init__(self, encoder, predictor, action_encoder, projector, pred_proj):
        super().__init__(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=pred_proj,
        )
        if not isinstance(predictor, Predictor):
            raise TypeError('HERA requires the project Predictor with ConditionalBlocks')
        layers = predictor.transformer.layers
        if len(layers) != 6 or not all(isinstance(layer, ConditionalBlock) for layer in layers):
            raise ValueError('HERA method expects six action-conditioned predictor blocks')
        patch_dim = getattr(getattr(encoder, 'config', None), 'hidden_size', None)
        if patch_dim is None:
            raise ValueError('Encoder must expose config.hidden_size for the patch reader')
        dim = predictor.hidden_dim
        self.memory_register = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.workspace_register = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.anchor_reader = AnchorReader(dim, patch_dim, heads=predictor.heads)
        # Runtime-only episode state; deliberately absent from the checkpoint.
        self._anchor_memory = None

    @property
    def anchor_memory(self):
        """None or {'patch_tokens': (B,N,D), 'positions': (N,2)}."""
        return self._anchor_memory

    def reset_episode(self):
        """Clear the first-frame bank between independent windows/segments."""
        self._anchor_memory = None

    def encode(self, info):
        """Original CLS embeddings plus patches from ONLY the first frame."""
        pixels = info['pixels']
        if pixels.ndim != 5 or pixels.size(1) < 1:
            raise ValueError('Expected pixels with shape (B, T, C, H, W), T>=1')
        batch, frames, _, height, width = pixels.shape
        pixels = pixels.to(next(self.encoder.parameters()).dtype)
        encoded = self.encoder(
            rearrange(pixels, 'b t ... -> (b t) ...'),
            interpolate_pos_encoding=True,
        ).last_hidden_state
        if encoded.ndim != 3 or encoded.size(0) != batch * frames:
            raise ValueError('Encoder must return (B*T, 1+N, D) ViT tokens')

        emb = self.projector(encoded[:, 0])
        info['emb'] = rearrange(emb, '(b t) d -> b t d', b=batch)
        if 'action' in info:
            info['act_emb'] = self.action_encoder(info['action'])

        patch_tokens = rearrange(
            encoded[:, 1:], '(b t) n d -> b t n d', b=batch, t=frames
        )[:, 0]
        patch_size = getattr(getattr(self.encoder, 'config', None), 'patch_size', None)
        if patch_size is None:
            raise ValueError('Encoder must expose config.patch_size to index patches')
        if isinstance(patch_size, int):
            patch_h = patch_w = patch_size
        else:
            patch_h, patch_w = patch_size
        if not (patch_h > 0 and patch_w > 0):
            raise ValueError('Invalid encoder patch size')
        if height % patch_h or width % patch_w:
            raise ValueError('Image dimensions must be divisible by patch size')
        grid_h, grid_w = height // patch_h, width // patch_w
        if patch_tokens.size(1) != grid_h * grid_w or grid_h == 0 or grid_w == 0:
            raise ValueError('ViT patch-token count disagrees with image/patch grid')
        rows = torch.arange(grid_h, device=patch_tokens.device)
        cols = torch.arange(grid_w, device=patch_tokens.device)
        self._anchor_memory = {
            'patch_tokens': patch_tokens,
            'positions': torch.cartesian_prod(rows, cols),
        }
        return info

    def predict(self, emb, act_emb):
        """Autoregressive latent prediction augmented by anchor memory reads.

        For each time step tokens are [memory, workspace, latent]. Stock causal
        attention permits (memory_t -> workspace_t -> latent_t) information
        flow, but NO token can attend tokens from times >t. Memory registers
        read the initial frame exactly once, after the third Transformer block.
        """
        if self._anchor_memory is None:
            raise RuntimeError('HERA predict requires encode() to establish Anchor Memory')
        if emb.ndim != 3 or act_emb.ndim != 3:
            raise ValueError('Expected embedding/action tensors shaped (B,T,D)')
        b, t, d = emb.shape
        if t < 1 or t > self.predictor.num_frames:
            raise ValueError('Predictor context exceeds configured history')
        if act_emb.shape[:2] != (b, t) or d != self.predictor.input_dim:
            raise ValueError('Latent/action dimensions are incompatible')
        bank = self._anchor_memory
        if bank['patch_tokens'].size(0) != b:
            raise ValueError('Anchor bank batch differs from predictor input')

        p = self.predictor
        transformer = p.transformer
        latents = p.dropout(emb + p.pos_embedding[:, :t])
        latents = transformer.input_proj(latents)
        cond = transformer.cond_proj(act_emb).repeat_interleave(3, dim=1)

        # Each time step has its OWN memory/workspace registers. Reusing one
        # register globally could mix future context into earlier predictions.
        memory = self.memory_register.expand(b, t, -1)
        workspace = self.workspace_register.expand(b, t, -1)
        tokens = torch.stack((memory, workspace, latents), dim=2).reshape(b, 3 * t, -1)
        for i, block in enumerate(transformer.layers):
            tokens = block(tokens, cond)  # existing causal ConditionalBlock
            if i == 2:  # after block 3 (1-indexed)
                mem_read = self.anchor_reader(
                    tokens[:, 0::3], bank['patch_tokens'], bank['positions']
                )
                # Only MEMORY registers receive the cross-attention update.
                tokens = tokens + torch.stack(
                    (mem_read, torch.zeros_like(mem_read), torch.zeros_like(mem_read)),
                    dim=2,
                ).reshape(b, 3 * t, -1)

        # Only latent slots become predicted z; auxiliary registers are internal.
        predicted = transformer.output_proj(transformer.norm(tokens)[:, 2::3])
        predicted = self.pred_proj(rearrange(predicted, 'b t d -> (b t) d'))
        return rearrange(predicted, '(b t) d -> b t d', b=b)


def build_model(config):
    """Factory: --model-factory hera_model.hera:build_model."""
    from memorymaze_lewm.model import create_model

    backbone_config = dict(config)
    backbone_config.pop('_model_factory', None)
    backbone = create_model(backbone_config)
    if not isinstance(backbone, LeWM):
        raise TypeError('HERA requires the stock LeWM backbone')
    return HeraLeWM(
        encoder=backbone.encoder,
        predictor=backbone.predictor,
        action_encoder=backbone.action_encoder,
        projector=backbone.projector,
        pred_proj=backbone.pred_proj,
    )
