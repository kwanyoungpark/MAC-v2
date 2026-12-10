import glob
import json
import os
import random
import time
import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags
from agents import agents
from utils.datasets import Dataset, ACDataset, LIBERODataset
from utils.evaluation import evaluate, libero_evaluate
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb
FLAGS = flags.FLAGS
flags.DEFINE_string('job_id', '', 'Job id; lets a requeued job reattach to the same wandb run.')
flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_suite', 'ogbench', 'Suite name: ogbench, libero, mmbench2, or robomimic.')
flags.DEFINE_string('env_name', None, 'Environment (dataset) name.')
flags.DEFINE_string('dataset_dir', None, 'OGBench: directory of *.npz shards. LIBERO: path to the .npz.')
flags.DEFINE_string('mmbench2_dir', '/path/to/scratch/dataset/MMBench2', 'MMBench2 data dir.')
flags.DEFINE_integer('mmbench2_img_size', 64, 'Obs resolution for MMBench2 (dataset frames are 224).')
flags.DEFINE_string('mmbench2_partition', 'all', "Data partition ('all' merges every active_* partition).")
flags.DEFINE_string('robomimic_dir', '/path/to/scratch/dataset/robomimic', 'Robomimic data dir (<task>/mh/*.hdf5).')
flags.DEFINE_integer('dataset_replace_interval', 10000000, 'OGBench: swap to the next shard every this many steps.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')
flags.DEFINE_integer('offline_steps', 1500000, 'Number of offline steps.')
flags.DEFINE_integer('log_interval', 10000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 200000, 'Evaluation interval (0 disables evaluation).')
flags.DEFINE_integer('save_interval', 100000, 'Saving interval.')
flags.DEFINE_integer('eval_episodes', 50, 'Number of episodes for each task.')
flags.DEFINE_integer('video_episodes', 1, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_integer('libero_task_id', -1, 'If >=0, restrict LIBERO dataset + env to a single task id (0..9). -1 = use all tasks.')
flags.DEFINE_integer('libero_image_size', 128, 'LIBERO image edge length. Must match the .npz that was converted at that resolution (128 or 256).')
flags.mark_flag_as_required('env_name')
config_flags.DEFINE_config_file('agent', 'agents/macv2.py', lock_config=False)

def main(_):
    if FLAGS.job_id and os.path.exists(f'wandb_id/{FLAGS.job_id}'):
        with open(f'wandb_id/{FLAGS.job_id}', 'r') as F:
            wandb_id, exp_name = F.read().split(' ')
        setup_wandb(project='scalembrl', group=FLAGS.run_group, wandb_id=wandb_id)
    else:
        exp_name = get_exp_name(FLAGS.seed)
        run = setup_wandb(project='scalembrl', group=FLAGS.run_group, name=exp_name)
        wandb_id = run.id
    if FLAGS.job_id:
        os.makedirs('wandb_id', exist_ok=True)
        with open(f'wandb_id/{FLAGS.job_id}', 'w') as F:
            F.write(f'{wandb_id} {exp_name}')
    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)
    config = FLAGS.agent

    datasets = []
    if FLAGS.env_suite == 'ogbench':
        from envs.env_utils import make_env_and_datasets
        datasets = [file for file in sorted(glob.glob(f'{FLAGS.dataset_dir}/*.npz')) if '-val.npz' not in file]
        env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, dataset_path=datasets[0])
    elif FLAGS.env_suite == 'libero':
        from envs.env_utils import libero_make_env_and_datasets
        env, train_dataset, val_dataset = libero_make_env_and_datasets(FLAGS.env_name, dataset_path=FLAGS.dataset_dir, image_size=FLAGS.libero_image_size, task_id=None if FLAGS.libero_task_id < 0 else FLAGS.libero_task_id)
    elif FLAGS.env_suite == 'mmbench2':
        from envs.mmbench2_env import mmbench2_make_env_and_datasets
        env, train_dataset, val_dataset = mmbench2_make_env_and_datasets(FLAGS.env_name, img_size=FLAGS.mmbench2_img_size, partition=FLAGS.mmbench2_partition, data_dir=FLAGS.mmbench2_dir, seed=FLAGS.seed)
        train_dataset, val_dataset = Dataset.create(**train_dataset), Dataset.create(**val_dataset)
        if FLAGS.eval_interval == 0:
            env.close()
            env = None
    elif FLAGS.env_suite == 'robomimic':
        from envs.robomimic_env import robomimic_make_env_and_datasets
        env, train_dataset, val_dataset = robomimic_make_env_and_datasets(FLAGS.env_name, FLAGS.robomimic_dir)
        train_dataset, val_dataset = Dataset.create(**train_dataset), Dataset.create(**val_dataset)
    else:
        raise ValueError(f'unknown env_suite: {FLAGS.env_suite!r}')
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    dataset_class = {'ACDataset': ACDataset, 'LIBERODataset': LIBERODataset}[config['dataset_class']]
    train_dataset = dataset_class(train_dataset, config)
    val_dataset = dataset_class(val_dataset, config)

    example_batch = train_dataset.sample(1)
    agent = agents[config['agent_name']].create(FLAGS.seed, example_batch, config)
    epoch = 0
    ckpt_steps = sorted((int(os.path.basename(p)[len('params_'):-len('.pkl')]) for p in glob.glob(os.path.join(FLAGS.save_dir, 'params_*.pkl'))))
    if ckpt_steps:
        epoch = ckpt_steps[-1]
        agent = restore_agent(agent, FLAGS.save_dir, epoch)
        print(f'[resume] restored agent from epoch={epoch} in {FLAGS.save_dir}', flush=True)
        if FLAGS.job_id:
            with open(f'wandb_id/step_{FLAGS.job_id}', 'w') as F:
                F.write(f'{epoch}')
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)
    resuming = epoch > 0
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'), append=resuming)
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'), append=resuming)
    first_time = time.time()
    last_time = time.time()
    metric_rng = jax.random.PRNGKey(FLAGS.seed)
    dataset_idx = 0
    for i in tqdm.tqdm(range(epoch + 1, FLAGS.offline_steps + 1), smoothing=0.1, dynamic_ncols=True):
        batch = train_dataset.sample(config['batch_size'])
        agent, update_info = agent.update(batch)
        if i == 1 or i % FLAGS.log_interval == 0:
            metric_rng, key = jax.random.split(metric_rng)
            add_metrics = agent.compute_metrics(batch, rng=key)
            update_info.update({f'metrics/{k}': v for k, v in add_metrics.items()})
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            val_batch = val_dataset.sample(config['batch_size'])
            _, val_info = agent.total_loss(val_batch, grad_params=None)
            train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)
        if FLAGS.eval_interval != 0 and i % FLAGS.eval_interval == 0:
            eval_metrics = {}
            if FLAGS.env_suite == 'libero':
                eval_info, renders = libero_evaluate(agent=agent, env=env, num_eval_episodes=FLAGS.eval_episodes, num_video_episodes=FLAGS.video_episodes, video_frame_skip=FLAGS.video_frame_skip)
                eval_metrics.update({f'evaluation/{k}': v for k, v in eval_info.items()})
                if FLAGS.video_episodes > 0 and len(renders) > 0:
                    eval_metrics['video'] = get_wandb_video(renders=renders, n_cols=5)
            else:
                eval_info, renders, value_plots = evaluate(agent=agent, env=env, env_name=FLAGS.env_name, num_eval_episodes=FLAGS.eval_episodes, num_video_episodes=FLAGS.video_episodes, video_frame_skip=FLAGS.video_frame_skip)
                eval_metrics.update({f'evaluation/{k}': v for k, v in eval_info.items() if k in ('success', 'score', 'normalized_score')})
                if FLAGS.video_episodes > 0:
                    eval_metrics['video'] = get_wandb_video(renders=renders, n_cols=1)
                    if len(value_plots) > 0:
                        eval_metrics['value_plot'] = wandb.Video(np.transpose(value_plots[0], (0, 3, 1, 2)), fps=5, format='mp4')
            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)
        if i == 1 or i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)
            if FLAGS.job_id:
                with open(f'wandb_id/step_{FLAGS.job_id}', 'w') as F:
                    F.write(f'{i}')
        if FLAGS.dataset_replace_interval != 0 and i % FLAGS.dataset_replace_interval == 0 and len(datasets) > 1:
            dataset_idx = (dataset_idx + 1) % len(datasets)
            train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, dataset_path=datasets[dataset_idx], dataset_only=True, cur_env=env)
            train_dataset = dataset_class(train_dataset, config)
            val_dataset = dataset_class(val_dataset, config)
    train_logger.close()
    eval_logger.close()
if __name__ == '__main__':
    app.run(main)
