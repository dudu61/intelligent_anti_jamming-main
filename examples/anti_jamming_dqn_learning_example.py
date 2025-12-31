# add a jamming device
import argparse
import os
import sys
import numpy as np
from matplotlib import pyplot as plt

from agent.deeplearning import AgentDQN
from agent.deeplearning_dqn import AgentDQNClassic
from linklayer.linklayer_tdd import LinkLayerTDD, SlotScheme, LinkDirection
from net.simpletrafficnode import SimpleTrafficNode
from net.smartnodes import SmartNode
from phylayer.device import Device
from phylayer.environment import Environment
from phylayer.jammers import SimpleJammer, JamMode
from phylayer.moniter import Sensor
from phylayer.receiver import Receiver
from phylayer.transmitter import Transmitter
from utils.logger import logout
from utils.types import DevParam, Pos
from net.node import connect


def addTDDNode(pos: Pos, scheme, envi: Environment):
    tx = Transmitter(envi)
    rx = Receiver(envi)
    link = LinkLayerTDD(tx, rx, envi)  # for physic simulation only
    link.setSlotScheme(scheme)
    node = SmartNode(pos, envi)
    node.addLink(link)
    return node


def addJammer(env):
    # Deterministic hopping jammer
    hopper = SimpleJammer(env)
    hopper.setParam(DevParam(100, 2, 0))
    hopper.setPos(Pos(600, 400))
    hopper.setSlotDuration(2)
    hopper.setJammingMode(JamMode.HOP, False)
    hopper.setHopSequence([0, 3, 6, 1, 4, 7, 2, 5, 8, 9])


def createScenario(env):
    # allocate slot scheme
    ul_scheme = SlotScheme(10, [0, 3], LinkDirection.UPLINK)
    dl_scheme = SlotScheme(10, [5, 8], LinkDirection.DOWNLINK)

    node0 = addTDDNode(Pos(0, 0), ul_scheme, env)
    node1 = addTDDNode(Pos(1000, 1000), dl_scheme, env)

    node0.setTrafficMode(SimpleTrafficNode.CONT, ul_scheme.duration)
    node1.setTrafficMode(SimpleTrafficNode.CONT, dl_scheme.duration)

    power = 100
    freq = 1
    node0.setParam(DevParam(power, freq, 1), DevParam(0, freq, 1), 0)
    node1.setParam(DevParam(power, freq, 1), DevParam(0, freq, 1), 0)

    # connect nodes
    connect(node0, 0, node1, 0)

    addJammer(env)

    sensor = Sensor(env)
    sensor.setTWL(100)
    node0.addSensor(sensor)
    node0.enableLearning()  # node0 is the master
    node0.showInfo()
    node1.showInfo()

    shape = [100, env.num_of_channels, 1]  # tell agent the input shape

    return [node0, node1, shape]


def build_agent(agent_type, shape, env, gamma, alpha, eps_decay, eps_min, eps_start, target_sync, update_interval):
    agent_type = agent_type.lower()
    if agent_type == 'dqn':
        agent = AgentDQNClassic(shape, env.num_of_channels, gamma, alpha)
        agent.setExploration(eps_decay, min_epsilon=eps_min, initial=eps_start)
        agent.setUpdateInterval(update_interval)
    elif agent_type == 'ddqn':
        agent = AgentDQN(shape, env.num_of_channels, gamma, alpha)
        agent.setExploration(eps_decay, min_epsilon=eps_min, initial=eps_start)
        agent.setTargetSyncInterval(target_sync)
        agent.setUpdateInterval(update_interval)
    else:
        raise ValueError(f'Unsupported agent type: {agent_type}')
    return agent


def parse_args():
    parser = argparse.ArgumentParser(description='Anti-jamming DQN/DDQN training and visualization')
    parser.add_argument('agent', nargs='?', default='ddqn', help='ddqn (default) or dqn')
    parser.add_argument('output_dir', nargs='?', default=None, help='directory to save figures; if omitted, show figures')
    parser.add_argument('--simu-times', type=int, default=20000, help='number of simulation steps')
    parser.add_argument('--seed', type=int, default=None, help='random seed for numpy/tensorflow')
    parser.add_argument('--channels', type=int, default=10, help='number of channels (>=10 for default jammer/slot config)')
    parser.add_argument('--epsilon-start', type=float, default=0.6, help='initial epsilon for epsilon-greedy')
    parser.add_argument('--epsilon-min', type=float, default=0.0, help='minimum epsilon')
    parser.add_argument('--epsilon-decay', type=float, default=2e-3, help='epsilon decay per step')
    parser.add_argument('--target-sync', type=int, default=60, help='target network sync interval (for ddqn)')
    parser.add_argument('--update-interval', type=int, default=1, help='update interval for network training')
    parser.add_argument('--gamma', type=float, default=0.9, help='discount factor')
    parser.add_argument('--alpha', type=float, default=0.25, help='learning mixing factor for target values')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.channels < 10:
        raise SystemExit('Please use --channels >= 10 for the default slot/jammer setup.')

    if args.seed is not None:
        np.random.seed(args.seed)
        try:
            import tensorflow as tf  # type: ignore

            tf.random.set_seed(args.seed)
        except Exception:
            pass

    env = Environment(args.channels)
    [node0, node1, shape] = createScenario(env)  # create anti-jamming scenario

    agent_choice = args.agent.lower()
    if agent_choice not in ('dqn', 'ddqn'):
        raise SystemExit('Agent must be "dqn" or "ddqn".')
    output_dir = args.output_dir

    agent = build_agent(
        agent_choice,
        shape,
        env,
        gamma=args.gamma,
        alpha=args.alpha,
        eps_decay=args.epsilon_decay,
        eps_min=args.epsilon_min,
        eps_start=args.epsilon_start,
        target_sync=args.target_sync,
        update_interval=args.update_interval
    )
    if agent_choice == 'dqn':
        logout.info('Running simulation with DQN agent.')
    else:
        logout.info('Running simulation with DDQN agent.')
    node0.addAgent(agent)

    # start the engine
    simu_times = args.simu_times
    logout.info('start simulation....')
    for t in range(0, simu_times):
        env.work(t)

    rewards = np.array(node0.reward_records)
    throughput = np.array(node0.throughput_records)
    freq_switch = np.array(node0.freq_switch_records)
    interference = np.array(node0.interference_records)
    freq_selected = np.array(node0.selected_freq_records)
    snr_records = np.array(node0.snr_records)
    loss_trace = np.array(node0.loss_trace)
    epsilon_trace = np.array(node0.epsilon_trace)
    steps = np.arange(len(rewards))

    def moving_average(data, window):
        if len(data) == 0 or window <= 1:
            return data
        kernel = np.ones(window) / window
        return np.convolve(data, kernel, mode='same')

    cumulative_throughput = np.divide(
        np.cumsum(throughput),
        np.arange(len(throughput)) + 1,
        out=np.zeros_like(throughput, dtype=float),
        where=(np.arange(len(throughput)) + 1) != 0
    )
    switch_ma = moving_average(freq_switch, 50)
    interference_ma = moving_average(interference, 50)

    fig_main, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    axs[0].plot(steps, rewards, label='Success Rate (EMA)')
    axs[0].set_ylabel('Success')
    axs[0].grid(True, ls='--', alpha=0.5)
    axs[0].legend()

    axs[1].plot(steps, cumulative_throughput, label='Cumulative Throughput', color='tab:green')
    axs[1].set_ylabel('Throughput')
    axs[1].grid(True, ls='--', alpha=0.5)
    axs[1].legend()

    axs[2].plot(steps, switch_ma, label='Freq Switch Rate (MA)', color='tab:orange')
    axs[2].plot(steps, interference_ma, label='Interference (dB, MA)', color='tab:red', alpha=0.7)
    axs[2].set_xlabel('Timestep')
    axs[2].set_ylabel('Rate / dB')
    axs[2].grid(True, ls='--', alpha=0.5)
    axs[2].legend()
    fig_main.tight_layout()

    fig_usage = None
    if len(freq_selected) > 0:
        fig_usage = plt.figure(figsize=(8, 4))
        counts = np.bincount(freq_selected, minlength=env.num_of_channels)
        usage = counts / max(1, counts.sum())
        plt.bar(np.arange(env.num_of_channels), usage)
        plt.xlabel('Channel Index')
        plt.ylabel('Usage Ratio')
        plt.title('Channel Selection Distribution')
        plt.grid(True, axis='y', ls='--', alpha=0.5)

    fig_interf = None
    if len(interference) > 0:
        fig_interf = plt.figure(figsize=(8, 4))
        plt.plot(steps, interference, alpha=0.3, label='Instant Interference (dB)')
        plt.plot(steps, interference_ma, color='tab:red', label='Interference (MA)')
        plt.xlabel('Timestep')
        plt.ylabel('dB')
        plt.title('Interference Level on Selected Channel')
        plt.grid(True, ls='--', alpha=0.5)
        plt.legend()

    fig_snr_hist = None
    fig_snr_evo = None
    if len(snr_records) > 0:
        fig_snr_hist = plt.figure(figsize=(8, 4))
        plt.hist(snr_records, bins=20, alpha=0.7, color='tab:purple')
        plt.xlabel('SNR (dB)')
        plt.ylabel('Count')
        plt.title('SNR Distribution of Received Frames')
        plt.grid(True, axis='y', ls='--', alpha=0.5)

        fig_snr_evo = plt.figure(figsize=(8, 4))
        snr_ma = moving_average(snr_records, 50)
        snr_steps = np.arange(len(snr_records))
        plt.plot(snr_steps, snr_records, alpha=0.3, label='SNR (dB)')
        plt.plot(snr_steps, snr_ma, color='tab:purple', label='SNR (MA)')
        plt.xlabel('Successful Frame Index')
        plt.ylabel('SNR (dB)')
        plt.title('SNR Evolution')
        plt.grid(True, ls='--', alpha=0.5)
        plt.legend()

    fig_loss_eps = None
    if len(loss_trace) > 0 or len(epsilon_trace) > 0:
        fig_loss_eps = plt.figure(figsize=(10, 4))
        ax1 = plt.gca()
        if len(loss_trace) > 0:
            ax1.plot(np.arange(len(loss_trace)), loss_trace, label='Training Loss', color='tab:blue')
            ax1.set_ylabel('Loss')
        ax1.grid(True, ls='--', alpha=0.5)
        ax2 = ax1.twinx()
        if len(epsilon_trace) > 0:
            ax2.plot(np.arange(len(epsilon_trace)), epsilon_trace, label='Epsilon', color='tab:gray')
            ax2.set_ylabel('Epsilon')
        ax1.set_xlabel('Timestep')
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        if lines or lines2:
            ax1.legend(lines + lines2, labels + labels2, loc='upper right')
        plt.title('Training Loss and Exploration Rate')

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        prefix = agent_choice

        fig_main.savefig(os.path.join(output_dir, f'{prefix}_01_reward_throughput_switch.png'), dpi=200)
        if fig_usage is not None:
            fig_usage.savefig(os.path.join(output_dir, f'{prefix}_02_channel_usage.png'), dpi=200)
        if fig_interf is not None:
            fig_interf.savefig(os.path.join(output_dir, f'{prefix}_03_interference.png'), dpi=200)
        if fig_snr_hist is not None:
            fig_snr_hist.savefig(os.path.join(output_dir, f'{prefix}_04_snr_hist.png'), dpi=200)
        if fig_snr_evo is not None:
            fig_snr_evo.savefig(os.path.join(output_dir, f'{prefix}_05_snr_evolution.png'), dpi=200)
        if fig_loss_eps is not None:
            fig_loss_eps.savefig(os.path.join(output_dir, f'{prefix}_06_loss_epsilon.png'), dpi=200)

        plt.close('all')
        print(f'Saved anti-jamming figures to {output_dir}')
    else:
        plt.show()
