import random

import numpy as np

from agent.deeplearning import AgentDQN
from net.simpletrafficnode import SimpleTrafficNode
from phylayer.environment import Environment
from phylayer.moniter import Sensor
from utils.logger import logout
from utils.types import Msg, MsgName


class SmartNode(SimpleTrafficNode):
    def __init__(self, pos, env):
        SimpleTrafficNode.__init__(self, pos, env)
        self._agent: AgentDQN = None  # learning agent
        self._sensor: Sensor = None  # sensing device
        self._s = None  # sensing state
        self._env: Environment = env  # specify the class of _env
        self._average_r = 0
        self._reward_records = []
        self._throughput_records = []
        self._freq_switch_records = []
        self._selected_freq_records = []
        self._interference_records = []
        self._snr_records = []
        self._loss_trace = []
        self._epsilon_trace = []
        self._last_freq = None

    def addAgent(self, agent):
        self._agent = agent

    def addSensor(self, sensor: Sensor):  # add an agent and sensor for learning
        self._sensor: Sensor = sensor
        self._sensor.setPos(self._pos)  # assign pos to the sensor
        self._sensor.setEnablePlot(False)  # plotting will significantly affect the running speed
        # you can activate it if you want see the detail process.

    def work(self, time_stamp):
        SimpleTrafficNode.work(self, time_stamp)

    def doAction(self, port):
        if self._learning is not True:
            return
        logout.info('TS_%d Node%d do action', self._time_stamp, self.id)

        # training
        link = self.getLink(port)
        wf = self._sensor.waterfall  # get the current waterfall
        a = link.rx_dev.param.freq  # get current action
        if link.getReceiveResult():
            r = 1
        else:
            r = -1

        self._average_r = self._average_r * 0.95 + 0.05 * (r + 1) / 2
        print('TS_%s Node(%d,%d),r=%d, average_r=%f' % (self._time_stamp, self._id, link.id, r, self._average_r))
        self.reward_records.append(self._average_r)

        success = 1 if r == 1 else 0
        self._throughput_records.append(success)
        interference_power = self._env.sense(self._pos, a, self._env.getTransmitterList([link.tx_dev]))
        interference_db = 10 * np.log10(max(interference_power, 1e-12))
        self._interference_records.append(interference_db)
        self._selected_freq_records.append(a)
        epsilon = getattr(self._agent, 'epsilon', getattr(self._agent, '_epsilon', 0.0))
        self._epsilon_trace.append(epsilon)
        loss_records = getattr(self._agent, 'loss_records', [])
        last_loss = loss_records[-1] if len(loss_records) > 0 else 0.0
        self._loss_trace.append(last_loss)

        sp = wf.copy().reshape(self._agent.input_shape)  # change the data format
        if self._s is not None:
            self._agent.learning(self._s, a, r, sp)
        self._s = sp

        # make a new decision
        a_new = self._agent.getAction(self._s)
        freq_changed = (self._last_freq is None) or (a_new != self._last_freq)
        self._freq_switch_records.append(1 if freq_changed else 0)
        self._last_freq = a_new
        link.rx_dev.param.setFreq(a_new)
        link.tx_dev.param.setFreq(a_new)

        # inform its partner
        msg = Msg(MsgName.SET_TRX_FREQ, self._time_stamp, link.dst, a_new)
        self._env.msgSwitch(msg)

    @property
    def reward_records(self):
        return self._reward_records

    @property
    def throughput_records(self):
        return self._throughput_records

    @property
    def freq_switch_records(self):
        return self._freq_switch_records

    @property
    def selected_freq_records(self):
        return self._selected_freq_records

    @property
    def interference_records(self):
        return self._interference_records

    @property
    def snr_records(self):
        return self._snr_records

    @property
    def loss_trace(self):
        return self._loss_trace

    @property
    def epsilon_trace(self):
        return self._epsilon_trace

    def record_rx(self, sig):
        port = sig.packet.dst.port
        link = self.getLink(port)
        if link is None:
            return
        snr = self._env.getRxSnr(link.rx_dev, sig)
        snr_db = 10 * np.log10(max(snr, 1e-12))
        self._snr_records.append(snr_db)
