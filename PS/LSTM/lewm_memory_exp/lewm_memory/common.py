from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # never leave .pyc files inside the team repository

PKG_ROOT = Path(__file__).resolve().parents[1]
ENV_KEYS = ['LEWM_REPO', 'LEWM_SPLITS', 'LEWM_MANIFEST', 'LEWM_BASELINE_CKPT', 'LEWM_OUT']
OMITTED_DENSE = ('teacher.', 'patch_predictor.', 'patch_norm.', 'patch_output.')


def log(*parts):
    print(time.strftime('[%Y-%m-%d %H:%M:%S]'), *parts, flush=True)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + '\n')
    tmp.replace(path)


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Not JSON serializable: {type(value)}')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def deep_update(base, extra):
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


class Settings:
    def __init__(self):
        missing = [k for k in ENV_KEYS if not os.environ.get(k)]
        if missing:
            raise SystemExit('config.env 에 다음 값이 비어 있습니다: ' + ', '.join(missing))
        self.repo = Path(os.environ['LEWM_REPO']).expanduser().resolve()
        self.splits = Path(os.environ['LEWM_SPLITS']).expanduser().resolve()
        self.manifest = Path(os.environ['LEWM_MANIFEST']).expanduser().resolve()
        self.baseline = Path(os.environ['LEWM_BASELINE_CKPT']).expanduser().resolve()
        self.out = Path(os.environ['LEWM_OUT']).expanduser().resolve()
        self.device = os.environ.get('LEWM_DEVICE', 'cuda')
        self.cfg = read_json(PKG_ROOT / 'configs' / 'default.json')
        override = os.environ.get('LEWM_CONFIG')
        if override:
            deep_update(self.cfg, read_json(override))
        if self.out == self.repo or self.repo in self.out.parents:
            raise SystemExit('LEWM_OUT 은 팀 레포 폴더 밖이어야 합니다 (레포는 읽기 전용으로만 사용).')
        self.out.mkdir(parents=True, exist_ok=True)

    def path(self, *parts):
        p = self.out.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def setup_repo(repo):
    """Import the team package read-only and return its modules."""
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import memorymaze_lewm  # noqa: F401
    located = Path(memorymaze_lewm.__file__).resolve()
    if Path(repo) not in located.parents:
        raise SystemExit(f'memorymaze_lewm 이 LEWM_REPO 가 아닌 곳에서 import 되었습니다: {located}')
    return memorymaze_lewm


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device):
    import torch
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('LEWM_DEVICE=cuda 인데 CUDA 를 사용할 수 없습니다. GPU/드라이버를 확인하거나 LEWM_DEVICE=cpu 로 바꾸세요.')
    return device


def build_base_model(model_config, state):
    """Build the team's world model from a checkpoint's model_config and load its weights strictly.

    Falls back to the plain LeWM class when the checkpoint was exported by spatial_dense (B arm, no
    pooling) but the checked-out branch does not contain memorymaze_lewm/spatial_dense.py."""
    from memorymaze_lewm.model import create_model
    try:
        model = create_model(model_config)
        model.load_state_dict(state, strict=True)
        return model, 'repo_factory'
    except ModuleNotFoundError as exc:
        factory = model_config.get('_model_factory', '')
        options = model_config.get('spatial_dense', {})
        if 'spatial_dense' not in factory or options.get('pooling'):
            raise SystemExit(
                f'체크포인트가 요구하는 모델 코드({factory})를 현재 레포 checkout 에서 찾을 수 없습니다: {exc}\n'
                '해당 모듈이 있는 브랜치를 checkout 하거나, pooling 을 쓰지 않는 체크포인트를 사용하세요.')
        cfg = copy.deepcopy(model_config)
        cfg.pop('_model_factory', None)
        cfg.pop('spatial_dense', None)
        model = create_model(cfg)
        result = model.load_state_dict(state, strict=False)
        extra = [k for k in result.unexpected_keys
                 if not k.startswith(OMITTED_DENSE) and k not in ('mask_token', 'aux_rng_state')]
        if result.missing_keys or extra:
            raise SystemExit(f'가중치가 기본 LeWM 구조와 맞지 않습니다. missing={result.missing_keys[:5]} unexpected={extra[:5]}')
        return model, 'plain_lewm_fallback(dense export without pooling)'


def load_baseline(path, device):
    """-> (model in eval mode, run config, action stats, model_config, info)."""
    import torch
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    for key in ['model', 'model_config', 'config', 'action_stats']:
        if key not in ckpt:
            raise SystemExit(f'{path} 는 팀 체크포인트 형식이 아닙니다 (키 {key} 없음).')
    model, how = build_base_model(ckpt['model_config'], ckpt['model'])
    model.to(device).eval()
    run_cfg = {'history': int(ckpt['config']['history']), 'image_size': int(ckpt['config']['image_size'])}
    if run_cfg['history'] != 3:
        raise SystemExit('history=3 체크포인트만 지원합니다.')
    return model, run_cfg, ckpt['action_stats'], ckpt['model_config'], {'load': how, 'update': ckpt.get('update')}


class Steps:
    """Done-markers so that a stage can be re-run and continue where it stopped."""

    def __init__(self, settings):
        self.root = settings.out / 'markers'
        self.root.mkdir(parents=True, exist_ok=True)

    def done(self, name):
        return (self.root / f'{name}.done').exists()

    def mark(self, name, payload=None):
        write_json(self.root / f'{name}.done', {'time': time.strftime('%Y-%m-%d %H:%M:%S'), **(payload or {})})

    def clear(self, name):
        p = self.root / f'{name}.done'
        if p.exists():
            p.unlink()


def set_status(settings, stage, state, message=''):
    write_json(settings.out / 'status' / f'stage_{stage}.json',
               {'stage': stage, 'state': state, 'message': message, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'pid': os.getpid()})


def progress(settings, text):
    write_json(settings.out / 'status' / 'progress.json', {'text': text, 'time': time.strftime('%Y-%m-%d %H:%M:%S')})
