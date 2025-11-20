# add a jamming device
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


def build_agent(agent_type, shape, env):
    agent_type = agent_type.lower()
    if agent_type in ('classic', 'dqn'):
        agent = AgentDQNClassic(shape, env.num_of_channels, 0.9, 0.25)
        agent.setExploration(2e-3, min_epsilon=0.0, initial=0.6)
        agent.setUpdateInterval(1)
    else:
        agent = AgentDQN(shape, env.num_of_channels, 0.9, 0.25)
        agent.setExploration(2e-3, min_epsilon=0.0, initial=0.6)
        agent.setTargetSyncInterval(60)
        agent.setUpdateInterval(1)
    return agent


if __name__ == '__main__':
    scenario_index = 2

    env = Environment(10)
    [node0, node1, shape] = createScenario(env)  # create anti-jamming scenario

    agent_choice = 'ddqn'
    if len(sys.argv) > 1:
        agent_choice = sys.argv[1].lower()
    agent = build_agent(agent_choice, shape, env)
    if agent_choice in ('classic', 'dqn'):
        logout.info('Running simulation with classic DQN agent.')
    else:
        logout.info('Running simulation with DDQN agent.')
    node0.addAgent(agent)

    # start the engine
    simu_times = 20000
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

    fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    axs[0].plot(steps, rewards, label='Success Rate')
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
    plt.tight_layout()

    if len(freq_selected) > 0:
        plt.figure(figsize=(8, 4))
        counts = np.bincount(freq_selected, minlength=env.num_of_channels)
        usage = counts / max(1, counts.sum())
        plt.bar(np.arange(env.num_of_channels), usage)
        plt.xlabel('Channel Index')
        plt.ylabel('Usage Ratio')
        plt.title('Channel Selection Distribution')
        plt.grid(True, axis='y', ls='--', alpha=0.5)

    if len(interference) > 0:
        plt.figure(figsize=(8, 4))
        plt.plot(steps, interference, alpha=0.3, label='Instant Interference (dB)')
        plt.plot(steps, interference_ma, color='tab:red', label='Interference (MA)')
        plt.xlabel('Timestep')
        plt.ylabel('dB')
        plt.title('Interference Level on Selected Channel')
        plt.grid(True, ls='--', alpha=0.5)
        plt.legend()

    if len(snr_records) > 0:
        plt.figure(figsize=(8, 4))
        plt.hist(snr_records, bins=20, alpha=0.7, color='tab:purple')
        plt.xlabel('SNR (dB)')
        plt.ylabel('Count')
        plt.title('SNR Distribution of Received Frames')
        plt.grid(True, axis='y', ls='--', alpha=0.5)

        plt.figure(figsize=(8, 4))
        snr_ma = moving_average(snr_records, 50)
        snr_steps = np.arange(len(snr_records))
        plt.plot(snr_steps, snr_records, alpha=0.3, label='SNR (dB)')
        plt.plot(snr_steps, snr_ma, color='tab:purple', label='SNR (MA)')
        plt.xlabel('Successful Frame Index')
        plt.ylabel('SNR (dB)')
        plt.title('SNR Evolution')
        plt.grid(True, ls='--', alpha=0.5)
        plt.legend()

    if len(loss_trace) > 0 or len(epsilon_trace) > 0:
        plt.figure(figsize=(10, 4))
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

    plt.show()
