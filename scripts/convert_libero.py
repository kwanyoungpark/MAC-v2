"""Convert the OpenVLA LIBERO demonstrations (RLDS) into the files read by main.py.

Writes, under --out_dir:
  processed/<suite>_<image_size>.npz    all episodes, concatenated along the first axis
  lang_embeddings/<suite>_d2e.npy       environment task index of each dataset task index

Requires the LIBERO package and TensorFlow (see README.md).
"""

import argparse
import glob
import os
import re

import numpy as np
import tensorflow as tf
from libero.libero import get_libero_path

SUITES = ('libero_10_no_noops', 'libero_spatial_no_noops', 'libero_object_no_noops', 'libero_goal_no_noops')

def parse_episode(raw, image_size):
    """One SequenceExample holds one episode, with the per-step features flattened over time."""
    example = tf.train.SequenceExample()
    example.ParseFromString(raw)
    feature = example.context.feature
    num_steps = len(feature['steps/is_last'].int64_list.value)

    def floats(key):
        return np.asarray(feature[key].float_list.value, np.float32).reshape(num_steps, -1)

    def flags(key):
        return np.asarray(feature[key].int64_list.value, bool)

    def images(key):
        frames = tf.stack([tf.io.decode_jpeg(x, channels=3) for x in feature[key].bytes_list.value])
        frames = tf.image.resize(frames, (image_size, image_size), method='bilinear').numpy()
        return np.clip(frames, 0, 255).astype(np.uint8)

    episode = dict(
        image=images('steps/observation/image'),
        wrist_image=images('steps/observation/wrist_image'),
        state=floats('steps/observation/state'),
        joint_state=floats('steps/observation/joint_state'),
        actions=floats('steps/action'),
        terminals=(flags('steps/is_last') | flags('steps/is_terminal')).astype(np.float32),
    )
    return episode, feature['steps/language_instruction'].bytes_list.value[0].decode()

def env_task_names(suite):
    """Instructions in environment order (alphabetical .bddl files, as in envs/libero_env.py)."""
    bddl_dir = os.path.join(get_libero_path('bddl_files'), suite.replace('_no_noops', ''))
    stems = [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob.glob(os.path.join(bddl_dir, '*.bddl')))]
    return [re.sub(r'^[A-Z_]+SCENE\d+_', '', stem).replace('_', ' ') for stem in stems]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', default='libero_10_no_noops', choices=SUITES)
    parser.add_argument('--rlds_dir', required=True, help='Download of openvla/modified_libero_rlds.')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--image_size', type=int, default=128)
    args = parser.parse_args()

    shards = sorted(glob.glob(os.path.join(args.rlds_dir, args.suite, '1.0.0', '*.tfrecord*')))
    assert shards, f'no tfrecord shards for {args.suite} under {args.rlds_dir}'

    episodes, task_names = [], []
    for shard in shards:
        for raw in tf.data.TFRecordDataset(shard):
            episode, task_name = parse_episode(raw.numpy(), args.image_size)
            if task_name not in task_names:
                task_names.append(task_name)
            episode['task_ids'] = np.full(len(episode['actions']), task_names.index(task_name), np.int32)
            episodes.append(episode)
        print(f'{os.path.basename(shard)}: {len(episodes)} episodes', flush=True)

    env_names = env_task_names(args.suite)
    assert sorted(task_names) == sorted(env_names), f'dataset and environment tasks differ: {task_names} vs {env_names}'
    dataset_to_env = np.array([env_names.index(name) for name in task_names], np.int32)

    data = {k: np.concatenate([episode[k] for episode in episodes]) for k in episodes[0]}
    data_path = os.path.join(args.out_dir, 'processed', f'{args.suite}_{args.image_size}.npz')
    map_path = os.path.join(args.out_dir, 'lang_embeddings', f'{args.suite}_d2e.npy')
    for path in (data_path, map_path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(data_path, **data)
    np.save(map_path, dataset_to_env)
    print(f'wrote {len(data["actions"])} transitions to {data_path}')

if __name__ == '__main__':
    main()
