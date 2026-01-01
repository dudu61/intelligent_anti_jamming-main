import argparse
import json
import os
import numpy as np
from matplotlib import pyplot as plt

from agent.deeplearning import AgentDQN
from agent.deeplearning_dqn import AgentDQNClassic
from linklayer.linklayer_tdd import LinkLayerTDD, SlotScheme, LinkDirection
from net.node import connect
from net.simpletrafficnode import SimpleTrafficNode
from net.smartnodes import SmartNode
from phylayer.environment import Environment
from phylayer.jammers import ControlledJammer
from phylayer.moniter import Sensor
from phylayer.receiver import Receiver
from phylayer.transmitter import Transmitter
from utils.types import DevParam, Pos


def _repo_relative_path(path: str) -> str:
    """Resolve relative paths against the repository root, not the current working directory."""
    if os.path.isabs(path):
        return path
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    return os.path.abspath(os.path.join(repo_root, path))


def _load_agent_model(agent, base_path: str) -> None:
    """Load model from either Keras v3-friendly file or legacy directory path."""
    keras_path = base_path + '.keras'
    if os.path.exists(keras_path):
        agent.loadModel(keras_path)
        return
    agent.loadModel(base_path)


def build_pair(env, pos_a, pos_b, uplink_scheme, downlink_scheme, power, smart=False, twl=100):
    tx_a = Transmitter(env)
    rx_a = Receiver(env)
    link_a = LinkLayerTDD(tx_a, rx_a, env)
    link_a.setSlotScheme(uplink_scheme)

    tx_b = Transmitter(env)
    rx_b = Receiver(env)
    link_b = LinkLayerTDD(tx_b, rx_b, env)
    link_b.setSlotScheme(downlink_scheme)

    if smart:
        node_a = SmartNode(pos_a, env)
        node_b = SimpleTrafficNode(pos_b, env)
    else:
        node_a = SimpleTrafficNode(pos_a, env)
        node_b = SimpleTrafficNode(pos_b, env)

    node_a.addLink(link_a)
    node_b.addLink(link_b)
    node_a.setTrafficMode(SimpleTrafficNode.CONT, uplink_scheme.duration)
    node_b.setTrafficMode(SimpleTrafficNode.CONT, downlink_scheme.duration)

    node_a.setParam(DevParam(power, 0, 1), DevParam(0, 0, 1), 0)
    node_b.setParam(DevParam(power, 0, 1), DevParam(0, 0, 1), 0)
    connect(node_a, 0, node_b, 0)

    sensor = None
    if smart:
        sensor = Sensor(env)
        sensor.setTWL(twl)
        node_a.addSensor(sensor)
        sensor.setExcludedDevList([link_a.tx_dev])
        node_a.enableLearning()

    return node_a, node_b, link_a, link_b, sensor


def ema(values, alpha):
    if len(values) == 0 or alpha <= 0:
        return np.asarray(values, dtype=float)
    ema_vals = np.empty(len(values), dtype=float)
    ema_vals[0] = values[0]
    for i in range(1, len(values)):
        ema_vals[i] = alpha * values[i] + (1.0 - alpha) * ema_vals[i - 1]
    return ema_vals




def build_jammers(env, slot_duration, power, seq0, seq1):
    jammer0 = ControlledJammer(env)
    jammer0.setParam(DevParam(power, 0, 1))
    jammer0.setPos(Pos(600, 400))
    jammer0.setSlotDuration(slot_duration)

    jammer1 = ControlledJammer(env)
    jammer1.setParam(DevParam(power, 0, 1))
    jammer1.setPos(Pos(400, 600))
    jammer1.setSlotDuration(slot_duration)

    return jammer0, jammer1, seq0, seq1


def trigger_jammers(jammer_mode, jammer0, jammer1, seq0, seq1, slot_idx, num_channels):
    if jammer_mode == 'random':
        f0 = np.random.randint(0, num_channels)
        f1 = np.random.randint(0, num_channels)
    else:
        f0 = seq0[slot_idx % len(seq0)]
        f1 = seq1[slot_idx % len(seq1)]
    jammer0.setAction(f0)
    jammer0.trigger()
    jammer1.setAction(f1)
    jammer1.trigger()
    return f0, f1


def set_pair_freq(uplink_link, downlink_link, freq, num_channels):
    freq = int(freq) % num_channels
    for link in (uplink_link, downlink_link):
        link.tx_dev.param.setFreq(freq)
        link.rx_dev.param.setFreq(freq)


def run_dqn_variant(algo, args, mode, model_dir):
    env = Environment(args.channels)
    uplink_scheme = SlotScheme(args.slot_period, args.uplink_range, LinkDirection.UPLINK)
    downlink_scheme = SlotScheme(args.slot_period, args.downlink_range, LinkDirection.DOWNLINK)

    node0, node1, uplink0, downlink0, _ = build_pair(
        env,
        Pos(0, 0),
        Pos(1000, 1000),
        uplink_scheme,
        downlink_scheme,
        power=100,
        smart=True,
        twl=args.twl,
    )

    shape = (args.twl, args.channels, 1)
    if algo == 'dqn':
        agent0 = AgentDQNClassic(shape, env.num_of_channels, args.gamma, args.alpha)
        if mode == 'train':
            agent0.setExploration(
                args.epsilon_decay, min_epsilon=args.epsilon_min, initial=args.epsilon_start
            )
            agent0.setUpdateInterval(args.update_interval)
        else:
            agent0.setExploration(0.0, min_epsilon=0.0, initial=0.0)
            agent0.enableLearning(False)
    else:
        agent0 = AgentDQN(shape, env.num_of_channels, args.gamma, args.alpha)
        if mode == 'train':
            agent0.setExploration(
                args.epsilon_decay, min_epsilon=args.epsilon_min, initial=args.epsilon_start
            )
            agent0.setTargetSyncInterval(args.target_sync)
            agent0.setUpdateInterval(args.update_interval)
        else:
            agent0.setExploration(0.0, min_epsilon=0.0, initial=0.0)
            agent0.enableLearning(False)

    if mode == 'eval':
        algo_dir = os.path.join(model_dir, algo)
        _load_agent_model(agent0, os.path.join(algo_dir, 'agent0'))

    node0.addAgent(agent0)

    jammer0, jammer1, seq0, seq1 = build_jammers(
        env, args.uplink_duration, args.jam_power, args.jam_seq0, args.jam_seq1
    )

    scenario = {
        'defender': (node0.pos.x, node0.pos.y),
        'partner': (node1.pos.x, node1.pos.y),
        'jammer0': (jammer0.pos.x, jammer0.pos.y),
        'jammer1': (jammer1.pos.x, jammer1.pos.y),
    }

    jammer_steps = []
    jammer_freq0 = []
    jammer_freq1 = []
    defender_steps = []
    defender_freq = []

    for t in range(args.simu_times):
        if t % args.slot_period == 0:
            slot_idx = t // args.slot_period
            f0, f1 = trigger_jammers(
                args.jammer, jammer0, jammer1, seq0, seq1, slot_idx, args.channels
            )
            jammer_steps.append(slot_idx)
            jammer_freq0.append(f0)
            jammer_freq1.append(f1)
        env.work(t)
        if t % args.slot_period == 0:
            # SmartNode chooses the next slot's channel during env.work(t) when time_in_slot==0,
            # so reading the link's frequency after env.work(t) gives the action applied for this slot.
            defender_steps.append(slot_idx)
            defender_freq.append(int(uplink0.rx_dev.param.freq) % args.channels)

    if mode == 'train':
        algo_dir = os.path.join(model_dir, algo)
        os.makedirs(algo_dir, exist_ok=True)
        # Keras 3 requires a file extension for saving; keep legacy load fallback above.
        agent0.saveModel(os.path.join(algo_dir, 'agent0.keras'))

    success = np.array(node0.throughput_records)
    reward = 2 * success - 1
    interference = np.array(node0.interference_records)
    switch_rate = np.array(node0.freq_switch_records)
    selected_freq = np.array(defender_freq)
    loss_trace = np.array(node0.loss_trace)
    epsilon_trace = np.array(node0.epsilon_trace)

    return {
        'reward': reward,
        'success': success,
        'interference': interference,
        'switch_rate': switch_rate,
        'selected_freq': selected_freq,
        'loss': loss_trace,
        'epsilon': epsilon_trace,
        'defender_steps': np.array(defender_steps),
        'jammer_steps': np.array(jammer_steps),
        'jammer_freq0': np.array(jammer_freq0),
        'jammer_freq1': np.array(jammer_freq1),
        'scenario': scenario,
    }


def plot_metrics(metrics, out_dir, prefix, smooth_alpha):
    os.makedirs(out_dir, exist_ok=True)
    length = len(metrics['reward'])
    steps = np.arange(length)
    success = metrics['success'][:length]
    interference = metrics['interference'][:length]
    switch_rate = metrics['switch_rate'][:length]

    reward_s = ema(metrics['reward'], smooth_alpha)
    success_s = ema(success, smooth_alpha)
    interference_s = ema(interference, smooth_alpha)
    switch_s = ema(switch_rate, smooth_alpha)

    fig, axs = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
    axs[0].plot(steps, reward_s, label='Reward (EMA)')
    axs[0].set_ylabel('Reward')
    axs[0].grid(True, ls='--', alpha=0.4)
    axs[0].legend()

    axs[1].plot(steps, success_s, label='Success Rate (EMA)', color='tab:green')
    axs[1].set_ylabel('Success Rate')
    axs[1].grid(True, ls='--', alpha=0.4)
    axs[1].legend()

    axs[2].plot(steps, interference_s, label='Interference (dB, EMA)', color='tab:red')
    axs[2].set_ylabel('Interference (dB)')
    axs[2].grid(True, ls='--', alpha=0.4)
    axs[2].legend()

    axs[3].plot(steps, switch_s, label='Switch Rate (EMA)', color='tab:orange')
    axs[3].set_xlabel('Slot')
    axs[3].set_ylabel('Switch Rate')
    axs[3].set_ylim(-0.05, 1.05)
    axs[3].grid(True, ls='--', alpha=0.4)
    axs[3].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'{prefix}_metrics.png'), dpi=200)
    plt.close(fig)

    if metrics.get('selected_freq') is not None and len(metrics['selected_freq']) > 0:
        fig = plt.figure(figsize=(8, 4))
        counts = np.bincount(metrics['selected_freq'], minlength=metrics['num_channels'])
        usage = counts / max(1, counts.sum())
        plt.bar(np.arange(metrics['num_channels']), usage)
        plt.xlabel('Channel Index')
        plt.ylabel('Usage Ratio')
        plt.title('Channel Selection Distribution')
        plt.grid(True, axis='y', ls='--', alpha=0.4)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'{prefix}_channel_usage.png'), dpi=200)
        plt.close(fig)

        fig = plt.figure(figsize=(10, 4))
        plt.step(
            metrics.get('defender_steps', np.arange(len(metrics['selected_freq']))),
            metrics['selected_freq'],
            where='post',
            label='Defender',
            color='tab:green',
        )
        plt.xlabel('Slot')
        plt.ylabel('Channel Index')
        plt.title('Defender Channel Selection')
        plt.grid(True, ls='--', alpha=0.4)
        plt.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'{prefix}_defender_actions.png'), dpi=200)
        plt.close(fig)

    if metrics.get('jammer_steps') is not None and len(metrics['jammer_steps']) > 0:
        fig = plt.figure(figsize=(10, 4))
        plt.step(
            metrics['jammer_steps'],
            metrics['jammer_freq0'],
            where='post',
            label='Jammer 1',
            color='tab:blue',
        )
        plt.step(
            metrics['jammer_steps'],
            metrics['jammer_freq1'],
            where='post',
            label='Jammer 2',
            color='tab:red',
        )
        plt.xlabel('Slot')
        plt.ylabel('Channel Index')
        plt.title('Jammer Channel Selection')
        plt.grid(True, ls='--', alpha=0.4)
        plt.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'{prefix}_jammer_actions.png'), dpi=200)
        plt.close(fig)

    if (
        metrics.get('jammer_steps') is not None
        and len(metrics['jammer_steps']) > 0
        and metrics.get('defender_steps') is not None
        and len(metrics['defender_steps']) > 0
    ):
        max_slots = min(len(metrics['jammer_steps']), len(metrics['defender_steps']))
        slot_axis = metrics['jammer_steps'][:max_slots]
        jammer0 = metrics['jammer_freq0'][:max_slots]
        jammer1 = metrics['jammer_freq1'][:max_slots]
        defender = metrics['selected_freq'][:max_slots]

        collide0 = defender == jammer0
        collide1 = defender == jammer1
        collide_any = collide0 | collide1

        fig = plt.figure(figsize=(10, 4))
        plt.step(slot_axis, defender, where='post', label='Defender', color='tab:green')
        plt.step(slot_axis, jammer0, where='post', label='Jammer 1', color='tab:blue', alpha=0.85)
        plt.step(slot_axis, jammer1, where='post', label='Jammer 2', color='tab:red', alpha=0.85)
        if np.any(collide0):
            plt.scatter(
                slot_axis[collide0],
                defender[collide0],
                s=18,
                color='tab:blue',
                edgecolors='k',
                linewidths=0.3,
                label='Collision w/ Jammer 1',
                zorder=3,
            )
        if np.any(collide1):
            plt.scatter(
                slot_axis[collide1],
                defender[collide1],
                s=18,
                color='tab:red',
                edgecolors='k',
                linewidths=0.3,
                label='Collision w/ Jammer 2',
                zorder=3,
            )

        plt.xlabel('Slot')
        plt.ylabel('Channel Index')
        plt.title('Channel Selection Overlay (Aligned by Slot)')
        plt.grid(True, ls='--', alpha=0.4)
        plt.legend(ncol=2, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'{prefix}_actions_overlay.png'), dpi=200)
        plt.close(fig)

        fig = plt.figure(figsize=(10, 3.5))
        plt.plot(
            slot_axis,
            ema(collide_any.astype(float), smooth_alpha),
            label='Collision Rate (EMA)',
            color='k',
        )
        plt.plot(
            slot_axis,
            ema(collide0.astype(float), smooth_alpha),
            label='Collide w/ Jammer 1 (EMA)',
            color='tab:blue',
            alpha=0.8,
        )
        plt.plot(
            slot_axis,
            ema(collide1.astype(float), smooth_alpha),
            label='Collide w/ Jammer 2 (EMA)',
            color='tab:red',
            alpha=0.8,
        )
        plt.ylim(-0.05, 1.05)
        plt.xlabel('Slot')
        plt.ylabel('Rate')
        plt.title('Channel Collision Rate (Defender vs Jammers)')
        plt.grid(True, ls='--', alpha=0.4)
        plt.legend(ncol=3, fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'{prefix}_collision_rate.png'), dpi=200)
        plt.close(fig)

    if metrics.get('scenario') is not None:
        sc = metrics['scenario']
        fig = plt.figure(figsize=(7, 6))
        plt.scatter([sc['defender'][0]], [sc['defender'][1]], s=120, c='tab:green', label='Defender')
        plt.scatter([sc['partner'][0]], [sc['partner'][1]], s=120, c='tab:gray', label='Partner')
        plt.scatter([sc['jammer0'][0]], [sc['jammer0'][1]], s=120, c='tab:blue', label='Jammer 1')
        plt.scatter([sc['jammer1'][0]], [sc['jammer1'][1]], s=120, c='tab:red', label='Jammer 2')
        plt.plot([sc['defender'][0], sc['partner'][0]], [sc['defender'][1], sc['partner'][1]], 'k--', lw=1)
        plt.title('Scenario Layout (1 Defender vs 2 Jammers)')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.axis('equal')
        plt.grid(True, ls='--', alpha=0.4)
        plt.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'{prefix}_scenario.png'), dpi=200)
        plt.close(fig)

    if 'loss' in metrics and np.any(metrics['loss']):
        fig = plt.figure(figsize=(8, 4))
        loss_s = ema(metrics['loss'], smooth_alpha)
        plt.plot(np.arange(len(loss_s)), loss_s, label='Loss (EMA)')
        if 'epsilon' in metrics and len(metrics['epsilon']) > 0:
            ax1 = plt.gca()
            ax2 = ax1.twinx()
            ax2.plot(
                np.arange(len(metrics['epsilon'])),
                metrics['epsilon'],
                label='Epsilon',
                color='tab:gray',
            )
            ax2.set_ylabel('Epsilon')
            lines, labels = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines + lines2, labels + labels2, loc='upper right')
            ax1.set_ylabel('Loss')
        else:
            plt.legend()
        plt.xlabel('Slot')
        plt.title('Training Loss / Epsilon')
        plt.grid(True, ls='--', alpha=0.4)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'{prefix}_loss.png'), dpi=200)
        plt.close(fig)

def plot_compare(results, out_dir, name_suffix, smooth_alpha):
    os.makedirs(out_dir, exist_ok=True)
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for name, metrics in results.items():
        reward = metrics['reward']
        success = metrics['success'][:len(reward)]
        steps = np.arange(len(reward))
        reward_s = ema(reward, smooth_alpha)
        success_s = ema(success, smooth_alpha)
        axs[0].plot(steps, reward_s, label=f'{name.upper()} Reward (EMA)')
        axs[1].plot(steps, success_s, label=f'{name.upper()} Success Rate (EMA)')
    axs[0].set_ylabel('Reward')
    axs[1].set_ylabel('Success Rate')
    axs[1].set_xlabel('Slot')
    for ax in axs:
        ax.grid(True, ls='--', alpha=0.4)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'compare_reward_success_{name_suffix}.png'), dpi=200)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description='1 defender vs 2 jammers: DQN/DDQN with fixed or random jammers'
    )
    parser.add_argument('--algo', default='all', choices=['dqn', 'ddqn', 'all'])
    parser.add_argument('--mode', default='train', choices=['train', 'eval'])
    parser.add_argument('--jammer', default='fixed', choices=['fixed', 'random'])
    parser.add_argument('--simu-times', type=int, default=20000, help='total simulation steps')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument('--channels', type=int, default=10, help='number of channels')
    parser.add_argument('--slot-period', type=int, default=10, help='slot period length')
    parser.add_argument('--uplink-start', type=int, default=0, help='uplink slot start')
    parser.add_argument('--uplink-duration', type=int, default=4, help='uplink slot duration')
    parser.add_argument('--downlink-start', type=int, default=5, help='downlink slot start')
    parser.add_argument('--downlink-duration', type=int, default=4, help='downlink slot duration')
    parser.add_argument('--twl', type=int, default=100, help='sensor time window length')
    parser.add_argument('--output-dir', default='results/compare_2v2', help='output directory')
    parser.add_argument(
        '--model-dir',
        default='results/models_2v2',
        help='directory for saved models',
    )
    parser.add_argument('--smooth-alpha', type=float, default=0.05, help='EMA smoothing factor')

    parser.add_argument('--gamma', type=float, default=0.9, help='discount factor')
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.25,
        help='learning mixing factor for DQN targets',
    )
    parser.add_argument('--epsilon-start', type=float, default=0.6, help='initial epsilon')
    parser.add_argument('--epsilon-min', type=float, default=0.05, help='minimum epsilon')
    parser.add_argument('--epsilon-decay', type=float, default=2e-3, help='epsilon decay per step')
    parser.add_argument('--target-sync', type=int, default=60, help='DDQN target sync interval')
    parser.add_argument('--update-interval', type=int, default=1, help='DQN update interval')

    parser.add_argument('--jam-power', type=float, default=120.0, help='jammer power')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.channels < 2:
        raise SystemExit('Please use --channels >= 2.')

    uplink_end = args.uplink_start + args.uplink_duration - 1
    downlink_end = args.downlink_start + args.downlink_duration - 1
    if uplink_end >= args.slot_period or downlink_end >= args.slot_period:
        raise SystemExit('Slot ranges must fit inside the slot period.')

    args.uplink_range = [args.uplink_start, uplink_end]
    args.downlink_range = [args.downlink_start, downlink_end]

    if args.seed is not None:
        np.random.seed(args.seed)
        try:
            import tensorflow as tf  # type: ignore

            tf.random.set_seed(args.seed)
        except Exception:
            pass

    args.model_dir = _repo_relative_path(args.model_dir)
    args.output_dir = _repo_relative_path(args.output_dir)

    if args.mode == 'train':
        os.makedirs(args.model_dir, exist_ok=True)
    elif args.mode == 'eval' and not os.path.isdir(args.model_dir):
        raise SystemExit(f'Model directory not found: {args.model_dir}')

    args.jam_seq0 = [0, 3, 6, 1, 4, 7, 2, 5, 8, 9]
    args.jam_seq1 = [9, 6, 3, 8, 5, 2, 7, 4, 1, 0]

    results = {}
    algos = ['dqn', 'ddqn'] if args.algo == 'all' else [args.algo]
    for algo in algos:
        metrics = run_dqn_variant(algo, args, args.mode, args.model_dir)

        metrics['num_channels'] = args.channels
        results[algo] = metrics

        out_dir = os.path.join(args.output_dir, f'{algo}_{args.jammer}_{args.mode}')
        os.makedirs(out_dir, exist_ok=True)
        summary = {
            'algo': algo,
            'mode': args.mode,
            'jammer': args.jammer,
            'seed': args.seed,
            'channels': args.channels,
            'slot_period': args.slot_period,
            'simu_times': args.simu_times,
            'slots': int(len(metrics['success'])),
            'mean_success': float(np.mean(metrics['success'])) if len(metrics['success']) else 0.0,
            'mean_reward': float(np.mean(metrics['reward'])) if len(metrics['reward']) else 0.0,
            'mean_interference_db': float(np.mean(metrics['interference'])) if len(metrics['interference']) else 0.0,
            'mean_switch_rate': float(np.mean(metrics['switch_rate'])) if len(metrics['switch_rate']) else 0.0,
            'unique_channels': int(len(np.unique(metrics['selected_freq']))) if len(metrics['selected_freq']) else 0,
        }
        if (
            metrics.get('jammer_steps') is not None
            and metrics.get('defender_steps') is not None
            and len(metrics['jammer_steps']) > 0
            and len(metrics['defender_steps']) > 0
        ):
            max_slots = min(len(metrics['jammer_steps']), len(metrics['defender_steps']))
            defender = metrics['selected_freq'][:max_slots]
            jammer0 = metrics['jammer_freq0'][:max_slots]
            jammer1 = metrics['jammer_freq1'][:max_slots]
            collide0 = defender == jammer0
            collide1 = defender == jammer1
            summary['collision_rate_any'] = float(np.mean(collide0 | collide1))
            summary['collision_rate_jammer0'] = float(np.mean(collide0))
            summary['collision_rate_jammer1'] = float(np.mean(collide1))
        with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
            f.write(
                'algo={algo}\nmode={mode}\njammer={jammer}\nseed={seed}\n'
                'slots={slots}\nmean_success={mean_success:.4f}\nmean_reward={mean_reward:.4f}\n'
                'mean_interference_db={mean_interference_db:.4f}\nmean_switch_rate={mean_switch_rate:.4f}\n'.format(
                    **summary
                )
            )
        np.savez(
            os.path.join(out_dir, 'metrics.npz'),
            reward=metrics['reward'],
            success=metrics['success'],
            interference=metrics['interference'],
            switch_rate=metrics['switch_rate'],
            selected_freq=metrics['selected_freq'],
            loss=metrics.get('loss'),
            epsilon=metrics.get('epsilon'),
            jammer_steps=metrics.get('jammer_steps'),
            defender_steps=metrics.get('defender_steps'),
            jammer_freq0=metrics.get('jammer_freq0'),
            jammer_freq1=metrics.get('jammer_freq1'),
        )
        plot_metrics(metrics, out_dir, algo, args.smooth_alpha)

    if len(results) > 1:
        name_suffix = f'{args.jammer}_{args.mode}'
        plot_compare(results, args.output_dir, name_suffix, args.smooth_alpha)


if __name__ == '__main__':
    main()
