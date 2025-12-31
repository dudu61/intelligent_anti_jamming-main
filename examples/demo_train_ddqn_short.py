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
from phylayer.environment import Environment
from phylayer.jammers import SimpleJammer, JamMode
from phylayer.moniter import Sensor
from phylayer.receiver import Receiver
from phylayer.transmitter import Transmitter
from utils.logger import logout
from utils.types import DevParam, Pos
from net.node import connect


def add_tdd_node(pos, scheme, env):
    tx = Transmitter(env)
    rx = Receiver(env)
    link = LinkLayerTDD(tx, rx, env)
    link.setSlotScheme(scheme)
    node = SmartNode(pos, env)
    node.addLink(link)
    return node


def add_jammer(env):
    jammer = SimpleJammer(env)
    jammer.setParam(DevParam(100, 2, 0))
    jammer.setPos(Pos(600, 400))
    jammer.setSlotDuration(2)
    jammer.setJammingMode(JamMode.HOP, False)
    jammer.setHopSequence([0, 3, 6, 1, 4, 7, 2, 5, 8, 9])


def create_scenario(env):
    ul_scheme = SlotScheme(10, [0, 3], LinkDirection.UPLINK)
    dl_scheme = SlotScheme(10, [5, 8], LinkDirection.DOWNLINK)

    node0 = add_tdd_node(Pos(0, 0), ul_scheme, env)
    node1 = add_tdd_node(Pos(1000, 1000), dl_scheme, env)

    node0.setTrafficMode(SimpleTrafficNode.CONT, ul_scheme.duration)
    node1.setTrafficMode(SimpleTrafficNode.CONT, dl_scheme.duration)

    power = 100
    freq = 1
    node0.setParam(DevParam(power, freq, 1), DevParam(0, freq, 1), 0)
    node1.setParam(DevParam(power, freq, 1), DevParam(0, freq, 1), 0)

    connect(node0, 0, node1, 0)

    add_jammer(env)

    sensor = Sensor(env)
    sensor.setTWL(100)
    node0.addSensor(sensor)
    node0.enableLearning()

    shape = [100, env.num_of_channels, 1]
    return node0, node1, shape


def build_agent(agent_type, shape, env, gamma, alpha, eps_decay, eps_min, eps_start, target_sync, update_interval):
    agent_type = agent_type.lower()
    if agent_type == "dqn":
        agent = AgentDQNClassic(shape, env.num_of_channels, gamma, alpha)
        agent.setExploration(eps_decay, min_epsilon=eps_min, initial=eps_start)
        agent.setUpdateInterval(update_interval)
    elif agent_type == "ddqn":
        agent = AgentDQN(shape, env.num_of_channels, gamma, alpha)
        agent.setExploration(eps_decay, min_epsilon=eps_min, initial=eps_start)
        agent.setTargetSyncInterval(target_sync)
        agent.setUpdateInterval(update_interval)
    else:
        raise ValueError(f"Unsupported agent type: {agent_type}")
    return agent


def moving_average(data, window):
    if len(data) == 0 or window <= 1:
        return data
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="same")


def main():
    parser = argparse.ArgumentParser(description="Short anti-jamming DDQN/DQN demo with plotting")
    parser.add_argument("agent", nargs="?", default="ddqn", help="ddqn (default) or dqn")
    parser.add_argument("output_dir", nargs="?", default=None, help="directory to save figure; if omitted, show figure")
    parser.add_argument("--simu-times", type=int, default=5000, help="number of simulation steps")
    parser.add_argument("--seed", type=int, default=42, help="random seed for numpy/tensorflow")
    parser.add_argument("--channels", type=int, default=10, help="number of channels (>=10 for default jammer/slot config)")
    parser.add_argument("--epsilon-start", type=float, default=0.6, help="initial epsilon for epsilon-greedy")
    parser.add_argument("--epsilon-min", type=float, default=0.0, help="minimum epsilon")
    parser.add_argument("--epsilon-decay", type=float, default=2e-3, help="epsilon decay per step")
    parser.add_argument("--target-sync", type=int, default=40, help="target network sync interval (for ddqn)")
    parser.add_argument("--update-interval", type=int, default=1, help="update interval for network training")
    parser.add_argument("--gamma", type=float, default=0.9, help="discount factor")
    parser.add_argument("--alpha", type=float, default=0.25, help="learning mixing factor for target values")
    args = parser.parse_args()

    if args.channels < 10:
        raise SystemExit("Please use --channels >= 10 for the default slot/jammer setup.")

    if args.seed is not None:
        np.random.seed(args.seed)
        try:
            import tensorflow as tf  # type: ignore

            tf.random.set_seed(args.seed)
        except Exception:  # pragma: no cover
            pass

    env = Environment(args.channels)
    node0, node1, shape = create_scenario(env)

    agent_choice = args.agent.lower()
    if agent_choice not in ("dqn", "ddqn"):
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
        update_interval=args.update_interval,
    )
    node0.addAgent(agent)

    logout.info("start short training demo....")
    simu_times = args.simu_times
    for t in range(simu_times):
        env.work(t)

    rewards = np.array(node0.reward_records)
    throughput = np.array(node0.throughput_records)
    freq_switch = np.array(node0.freq_switch_records)

    steps = np.arange(len(rewards))
    reward_ma = moving_average(rewards, 100)
    throughput_ma = moving_average(throughput, 200)
    switch_ma = moving_average(freq_switch, 200)

    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axs[0].plot(steps, rewards, alpha=0.3, label="Reward raw")
    axs[0].plot(steps, reward_ma, label="Reward MA")
    axs[0].set_ylabel("Reward")
    axs[0].legend()
    axs[0].grid(True, ls="--", alpha=0.5)

    axs[1].plot(steps, throughput_ma, label="Success rate MA", color="tab:green")
    axs[1].set_ylabel("Success")
    axs[1].legend()
    axs[1].grid(True, ls="--", alpha=0.5)

    axs[2].plot(steps, switch_ma, label="Freq switch MA", color="tab:orange")
    axs[2].set_xlabel("Timestep")
    axs[2].set_ylabel("Switch rate")
    axs[2].legend()
    axs[2].grid(True, ls="--", alpha=0.5)

    plt.tight_layout()

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{agent_choice}_short_reward_success_switch.png"
        path = os.path.join(output_dir, filename)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"Saved short demo figure to {path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
