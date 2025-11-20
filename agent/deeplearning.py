import numpy as np
import tensorflow as tf

from agent.policy import getPolicy, executePolicy


def Create_CNN(shape, out_dim):
    inputs = tf.keras.Input(shape=shape)

    cn = tf.keras.layers.Conv2D(filters=16, kernel_size=(10, 4), strides=2,
                                padding='same', activation='tanh')(inputs)

    fl = tf.keras.layers.Flatten()(cn)
    fl = tf.keras.layers.Dense(512, activation='sigmoid')(fl)
    outputs = tf.keras.layers.Dense(out_dim, activation='linear')(fl)  # for q learning, linear is very important
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam',
                  loss='mse')  # categorical_cross entropy
    return model


class AgentDQN:
    Batch_Size = 64
    Max_Record_Size = 5000

    def __init__(self, shape, na, gama, alpha):
        self._input_shape = shape
        self._num_of_actions = na
        self._gama = gama
        self._alpha = alpha
        self._records = []
        self._input_shape = shape
        self._model = Create_CNN(self._input_shape, self._num_of_actions)
        self._target_model = tf.keras.models.clone_model(self._model)
        self._target_model.set_weights(self._model.get_weights())
        self._target_model.trainable = False
        self._count = 0
        self._update_interval = 1
        self._epsilon = 0.8
        self._min_epsilon = 0.05
        self._delta = 5e-3
        self._loss_records = []
        self._ref = 1.0
        self._average_r = 0.0
        self._updated = True
        self._target_sync_interval = 200
        self._train_steps = 0

    def enableLearning(self, updated):
        self._updated = False

    def setExploration(self, delta, min_epsilon=None, initial=None):
        self._delta = delta
        if min_epsilon is not None:
            self._min_epsilon = min_epsilon
        if initial is not None:
            self._epsilon = initial

    def setTargetSyncInterval(self, interval):
        self._target_sync_interval = max(1, int(interval))

    def setUpdateInterval(self, interval):
        self._update_interval = max(1, int(interval))

    def syncTargetNetwork(self):
        self._target_model.set_weights(self._model.get_weights())

    def get_greed_action(self, s):
        q_sa = self._model.predict(s.reshape([1] + self._input_shape), verbose=0)
        a = np.argmax(q_sa)
        return a

    def getRandomAction(self):
        a = np.random.randint(0, self._num_of_actions)
        return a

    def getAction(self, s):
        seed = np.random.rand()
        if seed < self._epsilon:
            a = self.getRandomAction()
        else:
            a = self.get_greed_action(s)
        return a

    def getPolicyAction(self, s):
        q_sa = self._model.predict(s.reshape([1] + self._input_shape), verbose=0)
        policy = getPolicy(q_sa, self._ref)
        a = executePolicy(policy)
        return a

    def updateDNN(self):
        record_size = len(self._records)

        s_batch = np.zeros(([self.Batch_Size] + self._input_shape))
        a_batch = np.zeros((self.Batch_Size, 1), dtype='int32')
        r_batch = np.zeros((self.Batch_Size, 1))
        sp_batch = np.zeros(([self.Batch_Size] + self._input_shape))

        # select samples randomly
        index = np.random.choice(record_size, self.Batch_Size, replace=False)
        for n in range(0, self.Batch_Size):
            [s, a, r, sp] = self._records[index[n]]
            s_batch[n] = s
            a_batch[n] = a
            r_batch[n] = r
            sp_batch[n] = sp

        # double dqn target calculation
        next_online = self._model.predict(sp_batch, verbose=0)
        best_actions = np.argmax(next_online, axis=1)
        next_target = self._target_model.predict(sp_batch, verbose=0)
        target = self._model.predict(s_batch, verbose=0)

        for n in range(0, self.Batch_Size):
            a = a_batch[n, 0]
            chosen_action = best_actions[n]
            q_next = next_target[n, chosen_action]
            target_value = r_batch[n, 0] + self._gama * q_next
            target[n, a] = target[n, a] * (1 - self._alpha) + target_value * self._alpha

        hist = self._model.fit(s_batch, target, batch_size=32, epochs=5, verbose=0)
        loss = hist.history['loss'][-1]

        self._loss_records.append(loss)
        self._train_steps += 1
        if self._train_steps % self._target_sync_interval == 0:
            self.syncTargetNetwork()

        return loss

    def learning(self, s, a, r, sp):  #
        if not self._updated:
            self._ref = 0.5
            return

        exp = [s, a, r, sp]
        self._average_r = 0.99 * self._average_r + 0.01 * r
        self._ref = 0.5 / max(self._average_r, 0.1)
        print('ref=', self._ref)

        loss = 0
        self._records.append(exp)
        if self.getRecordSize() > self.Max_Record_Size:
            self._records.pop(0)

        if self.getRecordSize() >= self.Batch_Size:
            if self._count == 0:
                loss = self.updateDNN()
            self._count = (self._count + 1) % self._update_interval

        self._epsilon = max(self._min_epsilon, self._epsilon - self._delta)
        return loss

    def getRecordSize(self):
        return len(self._records)

    def saveModel(self, name):
        self._model.save(name)

    def loadModel(self, name):
        self._model = tf.keras.models.load_model(name)

    def saveRecord(self, name):
        N = self.getRecordSize()
        s_batch = np.zeros(([N] + self._input_shape))
        for n in range(0, N):
            [s, a, r, sp] = self._records[n]
            s_batch[n] = s
        np.savez(name, N=N, M=self._num_of_actions, s=s_batch)

    @property
    def input_shape(self):
        return self._input_shape

    @property
    def loss_records(self):
        return self._loss_records

    @property
    def epsilon(self):
        return self._epsilon
