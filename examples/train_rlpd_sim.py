#!/usr/bin/env python3

import glob
import time
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
import signal
import gc
from absl import app, flags
from flax.training import checkpoints
import os
import copy
import pickle as pkl
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING

from franka_sim.utils.viewer_utils import DualMujocoViewer

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_boolean("save_video", False, "Save video.")

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging


devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


##############################################################################


def actor(agent, data_store, intvn_data_store, env, sampling_rng):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []

        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=ckpt)

        for episode in range(FLAGS.eval_n_trajs):
            obs, _ = env.reset()
            done = False
            start_time = time.time()
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    argmax=False,
                    seed=key
                )
                actions = np.asarray(jax.device_get(actions))

                next_obs, reward, done, truncated, info = env.step(actions)
                obs = next_obs

                if done:
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        print(dt)

                    success_counter += reward
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return  # after done eval, return and exit
    
    start_step = (
        int(os.path.basename(natsorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")))[-1])[12:-4]) + 1
        if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        else 0
    )

    datastore_dict = {
        "actor_env": data_store,
        "actor_env_intvn": intvn_data_store,
    }

    client = None
    pbar = None

    try:
        client = TrainerClient(
            "actor_env",
            FLAGS.ip,
            make_trainer_config(),
            data_stores=datastore_dict,
            wait_for_server=True,
            timeout_ms=3000,
        )

        def update_params(params):
            nonlocal agent
            agent = agent.replace(state=agent.state.replace(params=params))

        client.recv_network_callback(update_params)

        transitions = []
        demo_transitions = []

        obs, _ = env.reset()

        timer = Timer()
        running_return = 0.0
        already_intervened = False
        intervention_count = 0
        intervention_steps = 0

        training_start_time = time.time()
        episode_count = 0
        ema_alpha = 2.0 / 21.0
        ema_success_rate = 0.0
        ema_autonomous_success_rate = 0.0
        ema_assisted_success_rate = 0.0
        ema_cycle_time = 0.0
        ema_autonomous_cycle_time = 0.0
        ema_assisted_cycle_time = 0.0
        ema_intervention_rate = 0.0
        bootstrap_episodes = 5
        success_history = []
        autonomous_success_history = []
        assisted_success_history = []
        cycle_time_history = []
        intervention_rate_history = []
        episode_start_time = time.time()
        episode_steps = 0

        dual_viewer = DualMujocoViewer(
            env.model,
            env.data,
            camera_ids=getattr(env.unwrapped, "camera_id", None),
        )

        pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
        with dual_viewer as viewer:
            for step in pbar:
                timer.tick("total")
                viewer.sync()
                if not viewer.is_running():
                    raise KeyboardInterrupt

                with timer.context("sample_actions"):
                    if step < config.random_steps:
                        actions = env.action_space.sample()
                    else:
                        sampling_rng, key = jax.random.split(sampling_rng)
                        actions = agent.sample_actions(
                            observations=jax.device_put(obs),
                            seed=key,
                            argmax=False,
                        )
                        actions = np.asarray(jax.device_get(actions))

                with timer.context("step_env"):
                    next_obs, reward, done, truncated, info = env.step(actions)
                    episode_steps += 1

                    if "left" in info:
                        info.pop("left")
                    if "right" in info:
                        info.pop("right")

                    if "intervene_action" in info:
                        actions = info.pop("intervene_action")
                        intervention_steps += 1
                        if not already_intervened:
                            intervention_count += 1
                        already_intervened = True
                    else:
                        already_intervened = False

                    running_return += reward
                    transition = dict(
                        observations=obs,
                        actions=actions,
                        next_observations=next_obs,
                        rewards=reward,
                        masks=1.0 - done,
                        dones=done,
                    )
                    if "grasp_penalty" in info:
                        transition["grasp_penalty"] = info["grasp_penalty"]
                    data_store.insert(transition)
                    transitions.append(copy.deepcopy(transition))
                    if already_intervened:
                        intvn_data_store.insert(transition)
                        demo_transitions.append(copy.deepcopy(transition))

                    obs = next_obs
                    if done or truncated:
                        episode_count += 1
                        cycle_time = time.time() - episode_start_time
                        intervention_rate = intervention_steps / max(episode_steps, 1)
                        episode_info = info.setdefault("episode", {})
                        episode_reward = episode_info.get("r", 0.0)
                        success = episode_reward > 0
                        autonomous_success = success and intervention_steps == 0
                        assisted_success = success and intervention_steps > 0

                        if episode_count <= bootstrap_episodes:
                            success_history.append(float(success))
                            autonomous_success_history.append(float(autonomous_success))
                            assisted_success_history.append(float(assisted_success))
                            cycle_time_history.append(cycle_time)
                            intervention_rate_history.append(intervention_rate)

                            ema_success_rate = np.mean(success_history)
                            ema_autonomous_success_rate = np.mean(
                                autonomous_success_history
                            )
                            ema_assisted_success_rate = np.mean(
                                assisted_success_history
                            )
                            ema_cycle_time = np.mean(cycle_time_history)
                            ema_intervention_rate = np.mean(intervention_rate_history)

                            if intervention_steps == 0:
                                n_auto = sum(
                                    1 for h in intervention_rate_history if h == 0
                                )
                                if n_auto > 0:
                                    ema_autonomous_cycle_time = (
                                        sum(
                                            cycle_time_history[i]
                                            for i, h in enumerate(
                                                intervention_rate_history
                                            )
                                            if h == 0
                                        )
                                        / n_auto
                                    )
                            else:
                                n_assist = sum(
                                    1 for h in intervention_rate_history if h > 0
                                )
                                if n_assist > 0:
                                    ema_assisted_cycle_time = (
                                        sum(
                                            cycle_time_history[i]
                                            for i, h in enumerate(
                                                intervention_rate_history
                                            )
                                            if h > 0
                                        )
                                        / n_assist
                                    )
                        else:
                            ema_success_rate = ema_alpha * float(success) + (
                                1 - ema_alpha
                            ) * ema_success_rate
                            ema_autonomous_success_rate = ema_alpha * float(
                                autonomous_success
                            ) + (1 - ema_alpha) * ema_autonomous_success_rate
                            ema_assisted_success_rate = ema_alpha * float(
                                assisted_success
                            ) + (1 - ema_alpha) * ema_assisted_success_rate
                            ema_cycle_time = ema_alpha * cycle_time + (
                                1 - ema_alpha
                            ) * ema_cycle_time
                            ema_intervention_rate = ema_alpha * intervention_rate + (
                                1 - ema_alpha
                            ) * ema_intervention_rate

                            if intervention_steps == 0:
                                if ema_autonomous_cycle_time == 0:
                                    ema_autonomous_cycle_time = cycle_time
                                else:
                                    ema_autonomous_cycle_time = (
                                        ema_alpha * cycle_time
                                        + (1 - ema_alpha) * ema_autonomous_cycle_time
                                    )
                            else:
                                if ema_assisted_cycle_time == 0:
                                    ema_assisted_cycle_time = cycle_time
                                else:
                                    ema_assisted_cycle_time = (
                                        ema_alpha * cycle_time
                                        + (1 - ema_alpha) * ema_assisted_cycle_time
                                    )

                        training_time_minutes = (time.time() - training_start_time) / 60.0

                        episode_info["intervention_count"] = intervention_count
                        episode_info["intervention_steps"] = intervention_steps
                        episode_info["intervention_rate"] = intervention_rate
                        episode_info["cycle_time"] = cycle_time
                        episode_info["success"] = float(success)
                        episode_info["autonomous_success"] = float(autonomous_success)
                        episode_info["assisted_success"] = float(assisted_success)

                        info["figure4_metrics"] = {
                            "success_rate_ema": ema_success_rate,
                            "autonomous_success_rate_ema": ema_autonomous_success_rate,
                            "assisted_success_rate_ema": ema_assisted_success_rate,
                            "cycle_time_ema": ema_cycle_time,
                            "autonomous_cycle_time_ema": ema_autonomous_cycle_time,
                            "assisted_cycle_time_ema": ema_assisted_cycle_time,
                            "intervention_rate_ema": ema_intervention_rate,
                            "training_time_minutes": training_time_minutes,
                            "episode_count": episode_count,
                        }

                        stats = {"environment": info}
                        client.request("send-stats", stats)
                        pbar.set_description(
                            f"return: {running_return:.1f} | auto: {ema_autonomous_success_rate:.0%} "
                            f"| total: {ema_success_rate:.0%} | int: {ema_intervention_rate:.0%} "
                            f"| t: {training_time_minutes:.1f}m"
                        )

                        running_return = 0.0
                        intervention_count = 0
                        intervention_steps = 0
                        episode_steps = 0
                        episode_start_time = time.time()
                        already_intervened = False
                        client.update()
                        obs, _ = env.reset()

                if (
                    step > 0
                    and config.buffer_period > 0
                    and step % config.buffer_period == 0
                ):
                    buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
                    demo_buffer_path = os.path.join(
                        FLAGS.checkpoint_path, "demo_buffer"
                    )
                    if not os.path.exists(buffer_path):
                        os.makedirs(buffer_path)
                    if not os.path.exists(demo_buffer_path):
                        os.makedirs(demo_buffer_path)
                    with open(
                        os.path.join(buffer_path, f"transitions_{step}.pkl"),
                        "wb",
                    ) as f:
                        pkl.dump(transitions, f)
                        transitions = []
                    with open(
                        os.path.join(demo_buffer_path, f"transitions_{step}.pkl"),
                        "wb",
                    ) as f:
                        pkl.dump(demo_transitions, f)
                        demo_transitions = []

                timer.tock("total")

                if step % config.log_period == 0:
                    stats = {"timer": timer.get_average_times()}
                    client.request("send-stats", stats)

    except KeyboardInterrupt:
        print("\n[INFO] Actor interrupted by user")
    except Exception as e:
        print(f"\n[ERROR] Actor unexpected error: {e}")
        raise
    finally:
        print("\n[INFO] Actor cleanup starting...")
        if pbar is not None:
            try:
                pbar.close()
            except Exception as e:
                print(f"[WARNING] Error closing progress bar: {e}")
        if client is not None:
            try:
                client.stop()
                print("[INFO] TrainerClient stopped")
            except Exception as e:
                print(f"[WARNING] Error stopping client: {e}")
        if env is not None and hasattr(env, "close"):
            try:
                env.close()
                print("[INFO] Environment closed")
            except Exception as e:
                print(f"[WARNING] Error closing environment: {e}")
        print("[INFO] Actor cleanup completed")


##############################################################################


def learner(rng, agent, replay_buffer, demo_buffer, wandb_logger=None):
    """
    The learner loop, which runs when "--learner" is set to True.
    """
    server = None
    pbar = None
    try:
        start_step = (
            int(
                os.path.basename(
                    checkpoints.latest_checkpoint(
                        os.path.abspath(FLAGS.checkpoint_path)
                    )
                )[11:]
            )
            + 1
            if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
            else 0
        )
        step = start_step

        def stats_callback(type: str, payload: dict) -> dict:
            """Callback for when server receives stats request."""
            assert type == "send-stats", f"Invalid request type: {type}"
            if wandb_logger is not None:
                if (
                    "environment" in payload
                    and "figure4_metrics" in payload["environment"]
                    and "training_time_minutes"
                    in payload["environment"]["figure4_metrics"]
                ):
                    figure_metrics = payload["environment"]["figure4_metrics"]
                    time_minutes = figure_metrics["training_time_minutes"]
                    wandb_logger.log(
                        {"training_time_minutes": time_minutes}, step=step
                    )
                    wandb_logger.log(
                        {
                            "figure4_metrics/" + k: v
                            for k, v in figure_metrics.items()
                        },
                        step=step,
                    )
                    other_env = {
                        k: v
                        for k, v in payload["environment"].items()
                        if k != "figure4_metrics"
                    }
                    if other_env:
                        wandb_logger.log({"environment": other_env}, step=step)
                    other_payload = {
                        k: v for k, v in payload.items() if k != "environment"
                    }
                    if other_payload:
                        wandb_logger.log(other_payload, step=step)
                else:
                    wandb_logger.log(payload, step=step)
            return {}

        server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
        server.register_data_store("actor_env", replay_buffer)
        server.register_data_store("actor_env_intvn", demo_buffer)
        server.start(threaded=True)

        pbar = tqdm.tqdm(
            total=config.training_starts,
            initial=len(replay_buffer),
            desc="Filling up replay buffer",
            position=0,
            leave=True,
        )
        while len(replay_buffer) < config.training_starts:
            pbar.update(len(replay_buffer) - pbar.n)
            time.sleep(1)
        pbar.update(len(replay_buffer) - pbar.n)
        pbar.close()
        pbar = None

        server.publish_network(agent.state.params)
        print_green("sent initial network to actor")

        replay_iterator = replay_buffer.get_iterator(
            sample_args={
                "batch_size": config.batch_size // 2,
                "pack_obs_and_next_obs": True,
            },
            device=sharding.replicate(),
        )
        demo_iterator = demo_buffer.get_iterator(
            sample_args={
                "batch_size": config.batch_size // 2,
                "pack_obs_and_next_obs": True,
            },
            device=sharding.replicate(),
        )

        timer = Timer()

        if isinstance(agent, SACAgent):
            train_critic_networks_to_update = frozenset({"critic"})
            train_networks_to_update = frozenset(
                {"critic", "actor", "temperature"}
            )
        else:
            train_critic_networks_to_update = frozenset(
                {"critic", "grasp_critic"}
            )
            train_networks_to_update = frozenset(
                {"critic", "grasp_critic", "actor", "temperature"}
            )

        for step in tqdm.tqdm(
            range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
        ):
            for _ in range(config.cta_ratio - 1):
                with timer.context("sample_replay_buffer"):
                    batch = next(replay_iterator)
                    demo_batch = next(demo_iterator)
                    batch = concat_batches(batch, demo_batch, axis=0)

                with timer.context("train_critics"):
                    agent, _ = agent.update(
                        batch,
                        networks_to_update=train_critic_networks_to_update,
                    )

            with timer.context("train"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)
                agent, update_info = agent.update(
                    batch,
                    networks_to_update=train_networks_to_update,
                )

            if step > 0 and step % (config.steps_per_update) == 0:
                agent = jax.block_until_ready(agent)
                server.publish_network(agent.state.params)

            if step % config.log_period == 0 and wandb_logger:
                wandb_logger.log(update_info, step=step)
                wandb_logger.log({"timer": timer.get_average_times()}, step=step)

            if (
                step > 0
                and config.checkpoint_period
                and step % config.checkpoint_period == 0
            ):
                checkpoints.save_checkpoint(
                    os.path.abspath(FLAGS.checkpoint_path),
                    agent.state,
                    step=step,
                    keep=100,
                )

    except KeyboardInterrupt:
        print("\n[INFO] Learner interrupted by user")
    except Exception as e:
        print(f"\n[ERROR] Learner unexpected error: {e}")
        raise
    finally:
        print("\n[INFO] Learner cleanup starting...")
        if server is not None:
            try:
                server.stop()
                print("[INFO] TrainerServer stopped")
            except Exception as e:
                print(f"[WARNING] Error stopping server: {e}")
        if pbar is not None:
            try:
                pbar.close()
            except Exception as e:
                print(f"[WARNING] Error closing replay fill bar: {e}")
        try:
            jax.clear_caches()
            gc.collect()
            print("[INFO] JAX memory cleared")
        except Exception as e:
            print(f"[WARNING] Error clearing JAX memory: {e}")
        print("[INFO] Learner cleanup completed")


##############################################################################


def main(_):
    global config
    cleanup_in_progress = False

    def signal_handler(signum, frame):
        nonlocal cleanup_in_progress
        if not cleanup_in_progress:
            print("\n\n[INFO] Interrupt received. Cleaning up...")
            cleanup_in_progress = True
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    config = CONFIG_MAPPING[FLAGS.exp_name]()

    assert config.batch_size % num_devices == 0
    # seed
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=False,
    )
    env = RecordEpisodeStatistics(env)

    rng, sampling_rng = jax.random.split(rng)
    
    if config.setup_mode == 'single-arm-fixed-gripper' or config.setup_mode == 'dual-arm-fixed-gripper':   
        agent: SACAgent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = False
    elif config.setup_mode == 'single-arm-learned-gripper':
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    elif config.setup_mode == 'dual-arm-learned-gripper':
        agent: SACAgentHybridDualArm = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(
        jax.tree.map(jnp.array, agent), sharding.replicate()
    )

    if FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path):
        input("Checkpoint path already exists. Press Enter to resume training.")
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        ckpt_number = os.path.basename(
            checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        )[11:]
        print_green(f"Loaded previous checkpoint at step {ckpt_number}.")

    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )
        # set up wandb and logging
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )
        return replay_buffer, wandb_logger

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()

        if wandb_logger is not None:
            import wandb

            wandb.define_metric("training_time_minutes")
            wandb.define_metric(
                "figure4_metrics/*", step_metric="training_time_minutes"
            )

        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )

        assert FLAGS.demo_path is not None
        for path in FLAGS.demo_path:
            with open(path, "rb") as f:
                transitions = pkl.load(f)
                for transition in transitions:
                    if 'infos' in transition and 'grasp_penalty' in transition['infos']:
                        transition['grasp_penalty'] = transition['infos']['grasp_penalty']
                    demo_buffer.insert(transition)
        print_green(f"demo buffer size: {len(demo_buffer)}")
        print_green(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            for file in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(transition)
            print_green(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}"
            )

        # learner loop
        print_green("starting learner loop")
        learner(
            sampling_rng,
            agent,
            replay_buffer,
            demo_buffer=demo_buffer,
            wandb_logger=wandb_logger,
        )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        data_store = QueuedDataStore(50000)  # the queue size on the actor
        intvn_data_store = QueuedDataStore(50000)

        # actor loop
        print_green("starting actor loop")
        actor(
            agent,
            data_store,
            intvn_data_store,
            env,
            sampling_rng,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
