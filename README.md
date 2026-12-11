# MAC-v2

This repository contains the official implementation of [MAC-v2: Long-horizon model-based value expansion from pixels](https://arxiv.org/abs/2611.07245), an offline model-based RL algorithm with action chunking that learns directly from pixels. It is the successor of MAC ([Scalable Offline Model-Based RL with Action Chunking](https://github.com/kwanyoungpark/MAC)).

If you use this code for your research, please consider citing our paper:
```
@article{park2026mac,
  title={MAC-v2: Long-horizon model-based value expansion from pixels},
  author={Park, Kwanyoung and Levine, Sergey},
  journal={arXiv preprint arXiv:2611.07245},
  year={2026}
}
```

## Overview

MAC-v2 trains an actor-critic inside a learned latent space, over chunks of actions:

- **Latent dynamics**: an action-chunk world model trained to predict the latent of a slowly updated target encoder, without pixel reconstruction.
- **Policy**: a flow-matching behavioral cloning policy over action chunks. Actions are selected by rejection sampling: draw several chunks from the policy and take the one with the highest Q-value.
- **Value learning**: λ-returns on imagined rollouts, labeled by learned reward and success heads.

The same hyperparameters (`get_config()` in `agents/macv2.py`) are used for all tasks. Only the image encoder (OGBench and LIBERO) and the dataset class (LIBERO) are set per benchmark, as in the example scripts below.

```
main.py                 # Training and evaluation
agents/macv2.py         # MAC-v2 agent and hyperparameters
utils/macv2_wm.py       # Image encoders and latent dynamics model
utils/networks.py       # Policy, value, critic, reward and success networks
utils/datasets.py       # Action-chunk datasets
envs/                   # OGBench, LIBERO, MMBench2 and robomimic environments and data loaders
```

## Installation

The code was tested with Python 3.11 and CUDA 12.

```bash
pip install -r requirements.txt
```

Some benchmarks need extra steps:

- **LIBERO**: install the package from source. The first import asks where to store datasets; answering `N` is fine.
  ```bash
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
  touch LIBERO/libero/__init__.py
  pip install -e LIBERO
  python -c "import libero.libero"
  ```
- **MMBench2**: `requirements.txt` covers the DMControl, OGBench, MuJoCo and PyGame domains. The other domains (Meta-World, ManiSkill3, Box2D, RoboDesk, Atari) need the simulators listed in the [MMBench2 repository](https://github.com/nicklashansen/mmbench2).

For headless rendering, set `export MUJOCO_GL=egl` (and `export SDL_VIDEODRIVER=dummy` for the PyGame tasks).

## Datasets

**OGBench.** Use one directory per dataset, since every `.npz` file in `--dataset_dir` is treated as a shard of the same dataset.

```bash
python -c "import ogbench; ogbench.download_datasets(['visual-cube-double-play-v0'], dataset_dir='<YOUR_DATA_DIRECTORY>/visual-cube-double-play-v0')"
```

**MMBench2.** Download the `active_*` partitions from [Hugging Face](https://huggingface.co/datasets/nicklashansen/mmbench2). For a single task:

```bash
pip install huggingface_hub
hf download nicklashansen/mmbench2 --repo-type dataset --include "active_*/pygame-foraging*" --local-dir <YOUR_DATA_DIRECTORY>/MMBench2
```

**robomimic.** We use the multi-human (MH) datasets. Download the low-dimensional demonstrations, then render the 84x84 camera observations from the recorded simulator states:

```bash
python -m robomimic.scripts.download_datasets --tasks square --dataset_types mh --hdf5_types low_dim --download_dir <YOUR_DATA_DIRECTORY>/robomimic

# robomimic imports mujoco_py, which robosuite 1.4.1 does not need; the first line replaces it with a stub
python -c "
from envs.robomimic_env import _stub_mujoco_py; _stub_mujoco_py()
import runpy; runpy.run_module('robomimic.scripts.dataset_states_to_obs', run_name='__main__')
" --dataset <YOUR_DATA_DIRECTORY>/robomimic/square/mh/low_dim_v141.hdf5 --output_name image84_v141.hdf5 \
  --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84 --done_mode 2
```

For `transport`, use `--camera_names shouldercamera0 shouldercamera1`.

**LIBERO.** We use the no-op-filtered demonstrations released by OpenVLA ([modified_libero_rlds](https://huggingface.co/datasets/openvla/modified_libero_rlds)), converted into one `.npz` file per suite:

```
<YOUR_DATA_DIRECTORY>/LIBERO/
  processed/libero_10_no_noops_128.npz
  lang_embeddings/libero_10_no_noops_d2e.npy
```

The `.npz` file holds all episodes of the suite concatenated along the first axis:

| Key | Shape | Description |
|---|---|---|
| `image`, `wrist_image` | (N, 128, 128, 3), uint8 | Agent-view and wrist cameras, resized from 256x256 |
| `state` | (N, 8) | `observation/state` |
| `joint_state` | (N, 7) | `observation/joint_state` |
| `actions` | (N, 7) | Actions |
| `terminals` | (N,) | 1 at the last step of each episode |
| `task_ids` | (N,) | Task index (0-9) in dataset order |

`*_d2e.npy` is an integer array of length 10 that maps each dataset task index to its environment task index (the position of the task's `.bddl` file in alphabetical order).

## Example training scripts

```bash
# OGBench
python main.py --env_suite=ogbench --env_name=visual-cube-double-play-singletask-task2-v0 \
    --dataset_dir=<YOUR_DATA_DIRECTORY>/visual-cube-double-play-v0 --offline_steps=1000000 \
    --agent.encoder_type=impala_small

# MMBench2
python main.py --env_suite=mmbench2 --env_name=pygame-foraging \
    --mmbench2_dir=<YOUR_DATA_DIRECTORY>/MMBench2 --offline_steps=1000000

# robomimic (lift, can, square, transport)
python main.py --env_suite=robomimic --env_name=square \
    --robomimic_dir=<YOUR_DATA_DIRECTORY>/robomimic --offline_steps=500000

# LIBERO-10 (one policy per task; --libero_task_id selects the task, 0-9)
python main.py --env_suite=libero --env_name=libero_10_no_noops --libero_task_id=0 \
    --dataset_dir=<YOUR_DATA_DIRECTORY>/LIBERO/processed/libero_10_no_noops_128.npz --offline_steps=300000 \
    --agent.encoder_type=libero_resnet18 --agent.dataset_class=LIBERODataset
```

Hyperparameters can be overridden with `--agent.<name>=<value>`. Logs (`train.csv`, `eval.csv`) and the latest checkpoint are saved under `exp/`, and metrics are also logged to [Weights & Biases](https://wandb.ai) (set `WANDB_MODE=offline` to run without an account).

robosuite may print `Exception ignored in ... __del__` EGL errors when a LIBERO or robomimic run exits. These are harmless.

## Acknowledgement

This codebase is built on top of [Horizon Reduction Makes RL Scalable](https://github.com/seohongpark/horizon-reduction)'s codebase. The MMBench2 simulators in `third_party/mmbench2` are from the [MMBench2 repository](https://github.com/nicklashansen/mmbench2).
