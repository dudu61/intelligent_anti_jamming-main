from enum import Enum
from random import random, randint

import numpy as np

from phylayer.device import Device, DevType, DevState
from phylayer.devicebase import DeviceBase
from phylayer.transmitter import Transmitter
from utils.types import SigInfo, Packet, Data
from utils.timer import Timer


class JamMode(Enum):
    RAND = 1
    COMB = 2
    SWEEP = 3
    HOP = 4


class SimpleJammer(Transmitter):

    def __init__(self, env):
        DeviceBase.__init__(self, DevType.JAM, env)
        self._tx_timer = Timer('Jammer')  # timer for sending signal
        self._radiation = True
        self._packet = None
        self._jamming_mode = JamMode.SWEEP
        self._freq_list = [1]
        self._count = 0
        self._speed = 1
        self._offset = 0
        self._dynamic = False
        self._hop_sequence = []
        self._hop_index = 0

    def setOffset(self, offset):
        self._offset = offset

    def setJammingMode(self, jm, dynamic):
        self._dynamic = dynamic
        self._jamming_mode = jm
        if jm == JamMode.HOP and len(self._hop_sequence) == 0:
            self._hop_sequence = list(range(self._env.num_of_channels))
            self._hop_index = 0

    def setHopSequence(self, sequence):
        if len(sequence) == 0:
            return
        self._hop_sequence = [freq % self._env.num_of_channels for freq in sequence]
        self._hop_index = 0

    def randomJamming(self):
        num_channels = self._env.num_of_channels
        max_pick = min(4, num_channels)
        num = randint(1, max_pick)
        base = np.arange(num_channels)
        if self._dynamic and self._count == 0:
            self._offset = randint(0, max(0, num_channels - 1))
        freq_candidates = (base + self._offset) % num_channels
        self._freq_list = np.random.choice(freq_candidates, num, replace=False)
        self.send()

    def sweepJamming(self):
        freq = self._freq_list[0]
        freq = (freq + self._speed)
        if freq == self._env.num_of_channels - 1:
            self._speed = -1
        if freq == 0:
            self._speed = 1

        self._param.setFreq(freq)
        self.send()
        self._freq_list[0] = freq

    def combJamming(self):
        self._freq_list = [2, 5, 8]
        self.send()

    def hopJamming(self):
        if len(self._hop_sequence) == 0:
            self._hop_sequence = list(range(self._env.num_of_channels))
        if self._dynamic and self._hop_index == 0:
            np.random.shuffle(self._hop_sequence)
        freq = self._hop_sequence[self._hop_index % len(self._hop_sequence)]
        self._hop_index = (self._hop_index + 1) % len(self._hop_sequence)
        self._freq_list = [freq]
        self._param.setFreq(freq)
        self.send()

    def work(self, time_stamp):
        self._time_stamp = time_stamp
        self._tx_timer.work()
        if self._tx_timer.timeout:  # catch the timeout event
            self._state = DevState.IDLE
            self._tx_timer.reset()
            self._output_power = 0.0

        if self._state == DevState.IDLE:  #

            if self._dynamic:
                self._count = (self._count + 1) % 4
                # if self._count == 0:
                # self._offset = (1 - self._offset / 5) * 5

            if self._jamming_mode == JamMode.RAND:
                self.randomJamming()
                return

            if self._jamming_mode == JamMode.SWEEP:
                self.sweepJamming()
                return

            if self._jamming_mode == JamMode.COMB:
                self.combJamming()
                return

            if self._jamming_mode == JamMode.HOP:
                self.hopJamming()

    def setSlotDuration(self, duration):
        data = Data(None, None, duration)
        self._packet = Packet(data, None, None, 0, False)
        # noise signal is regard as the modulation of a special packet

    def send(self):
        if self._packet is None:
            return
        duration = self._packet.data.duration  # signal duration is determined by the data
        self._tx_timer.setDuration(duration)
        self._tx_timer.start()
        self._output_power = self._param.power  # turn on the transmitter so that all receiver can receive it's signal
        self._state = DevState.SEND
        return

    def getOutputPower(self, freq):
        if freq >= self._env.num_of_channels:  # beyond the number of channel of the environment
            return 0.0

        if freq in self._freq_list:
            return self._output_power
        else:
            return 0.0


class ControlledJammer(SimpleJammer):
    def __init__(self, env):
        super().__init__(env)
        self._pending_freq = None

    def setAction(self, freq):
        self._pending_freq = int(freq) % self._env.num_of_channels

    def trigger(self):
        if self._pending_freq is None or self._packet is None:
            return
        self._freq_list = [self._pending_freq]
        self._param.setFreq(self._pending_freq)
        self.send()

    def work(self, time_stamp):
        self._time_stamp = time_stamp
        self._tx_timer.work()
        if self._tx_timer.timeout:
            self._state = DevState.IDLE
            self._tx_timer.reset()
            self._output_power = 0.0
