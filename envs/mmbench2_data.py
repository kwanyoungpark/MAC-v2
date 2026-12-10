import glob
import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ACTIVE_PARTITIONS = [
    'active_expert', 'active_human', 'active_random', 'active_curiosity_u_r_norm',
    'active_zero', 'active_test', 'active_test_human',
]

def _decode_frames(task, part_dir, img_size):
    pngs = sorted(
        glob.glob(os.path.join(part_dir, f'{task}-*.png')),
        key=lambda p: int(os.path.basename(p).rsplit('-', 1)[1].split('.')[0]),
    )
    if not pngs:
        raise FileNotFoundError(f'no frame strips for {task} under {part_dir}')
    out = []
    for p in pngs:
        strip = np.asarray(Image.open(p).convert('RGB'))
        h = strip.shape[0]
        n = strip.shape[1] // h
        fr = strip.reshape(h, n, h, 3).transpose(1, 0, 2, 3)
        if img_size != h:
            fr = np.stack([
                np.asarray(Image.fromarray(f).resize((img_size, img_size), Image.BILINEAR))
                for f in fr
            ])
        out.append(fr)
    return np.concatenate(out, 0).astype(np.uint8)

def load_mmbench2_dataset(task, partition='active_expert',
                          data_dir='/path/to/scratch/dataset/MMBench2',
                          img_size=224, val_every=20):
    import torch
    parts = ACTIVE_PARTITIONS if partition == 'all' else [partition]
    buf = {True: {k: [] for k in ('obs', 'act', 'rew', 'term')},
           False: {k: [] for k in ('obs', 'act', 'rew', 'term')}}
    for part in parts:
        part_dir = os.path.join(data_dir, part)
        td = torch.load(os.path.join(part_dir, f'{task}.pt'), map_location='cpu', weights_only=False)
        a_inc = td['action'].numpy().astype(np.float32)
        r_inc = td['reward'].numpy().astype(np.float32)
        ep = td['episode'].numpy().astype(np.int64)
        frames = _decode_frames(task, part_dir, img_size)
        assert len(frames) == len(ep), f'{task}/{part}: frames {len(frames)} != pt rows {len(ep)}'
        for ei, e in enumerate(np.unique(ep)):
            idx = np.where(ep == e)[0]
            if len(idx) < 2:
                continue
            is_train = (ei % val_every) != (val_every - 1)
            b = buf[is_train]
            f = frames[idx]
            b['obs'].append(f[:-1])
            b['act'].append(a_inc[idx][1:]); b['rew'].append(r_inc[idx][1:])
            m = len(idx) - 1
            tm = np.zeros(m, np.float32); tm[-1] = 1.0; b['term'].append(tm)

    def _cat(b):
        return dict(
            observations=np.concatenate(b['obs'], 0),
            actions=np.concatenate(b['act'], 0),
            rewards=np.concatenate(b['rew'], 0),
            terminals=np.concatenate(b['term'], 0),
        )
    return _cat(buf[True]), _cat(buf[False])
