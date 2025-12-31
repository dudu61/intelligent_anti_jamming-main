# 训练与评测流程说明（DQN / DDQN，1 抗干扰方 vs 2 干扰方）

本文档解释本仓库当前如何进行 **训练（train）** 与 **评测（eval）**，以及输出图表/指标各自代表什么。面向读者：希望复现实验、理解“成功率/奖励/TD-loss/碰撞率”等曲线含义，并用于对外展示 DQN 与 DDQN 的效果差异。

---

## 1. 环境与依赖（先确认能跑起来）

本项目为 Python 仿真 + 深度强化学习（TensorFlow）：
- 运行 `examples/compare_anti_jamming_2v2.py` 需要 `tensorflow`、`numpy`、`matplotlib`。
- 若你在 macOS 上看到 Matplotlib 缓存目录不可写（例如 `~/.matplotlib`），可临时设置：

```bash
MPLCONFIGDIR=.mplconfig
```

---

## 2. 入口脚本与输出目录

推荐入口（会依次跑 DQN/DDQN 的训练与评测）：

```bash
./run_experiments_2v2.sh
```

快速模式（更快出图）：

```bash
QUICK=1 ./run_experiments_2v2.sh
```

核心脚本（可单独运行）：

```bash
python examples/compare_anti_jamming_2v2.py --algo ddqn --mode train --jammer fixed
python examples/compare_anti_jamming_2v2.py --algo ddqn --mode eval  --jammer random
```

输出默认写入：
- 指标/图表：`results/compare_2v2/<algo>_<jammer>_<mode>/`
- 模型：`results/models_2v2/<algo>/agent0`

其中 `<algo>` 为 `dqn` 或 `ddqn`；`<jammer>` 为 `fixed` 或 `random`；`<mode>` 为 `train` 或 `eval`。

---

## 3. 场景：1 名抗干扰方 vs 2 名干扰方

脚本 `examples/compare_anti_jamming_2v2.py` 构建如下实体：

### 3.1 抗干扰方（Defender）
- 使用 `net/smartnodes.py` 中的 `SmartNode`。
- `SmartNode` 绑定一个学习智能体（DQN 或 DDQN），每个 slot 做一次“选频点”决策。
- 频点动作会同时设置发射端与接收端的频率（同一链路上收发同频）。

### 3.2 干扰方（Jammer 1 / Jammer 2）
- 使用 `phylayer/jammers.py` 中的 `ControlledJammer`，在每个 slot 开始时被触发一次。
- 两个干扰方彼此独立：各自选择一个干扰信道并发射干扰。
- 干扰模式：
  - `fixed`：按预设序列跳频（周期性、可复现）。
  - `random`：每个 slot 随机选择干扰信道（非确定性，但可用 `--seed` 控制随机数种子）。

### 3.3 观测（Waterfall）要能“看到干扰”

Defender 的状态输入来自 `Sensor.waterfall`（频谱瀑布图窗口）。为了确保 waterfall 观测中包含干扰器：
- `Sensor` 会在每次 `work()` 时刷新可感知的发射机列表，避免“先创建 sensor、后创建 jammer”导致感知列表缺失（`phylayer/moniter.py`）。

---

## 4. 时间组织：什么是 slot（时隙）？

仿真主循环是按“时间步”推进的：`for t in range(simu_times): env.work(t)`。

TDD 链路（`linklayer/linklayer_tdd.py`）使用 `slot_period` 把时间步分组：
- `slot_period` 个时间步构成一个 slot 周期。
- 当 `t % slot_period == 0`，表示一个新的 slot 开始：此时会触发一次决策与（本脚本中）一次干扰器动作。

直观理解：**一个 slot≈一次“通信尝试回合（episode step）”**，对应一次“上一回合是否接收成功”的结果反馈。

---

## 5. 训练（train）到底在做什么？

训练是在线进行的：**每个 slot 都会产生一次交互样本，并可能触发一次网络更新**。

以 `SmartNode.doAction()`（`net/smartnodes.py`）为主线：

1) **读取上一 slot 的接收结果**  
`link.getReceiveResult()` 表示“上一 slot 是否成功收到包”。成功则 `r=+1`，失败则 `r=-1`。

2) **记录成功/失败（成功率原始数据）**  
把 `r` 映射成 `success`：成功记 `1`，失败记 `0`，追加到 `throughput_records`。  
这串 0/1 序列就是后续所有“成功率曲线/平均成功率”的原始来源。

3) **构造状态 s 与下一状态 s'**  
状态来自传感器 `waterfall`（频谱/能量随时间的窗口），并 reshape 成网络输入。

4) **学习更新（DQN / DDQN）**  
调用 `agent.learning(s, a, r, s')`，将经验放入 replay buffer；当 buffer 足够大时触发 `updateDNN()`：
- DQN（`agent/deeplearning_dqn.py`）使用 `y = r + γ * max_a Q(s',a)` 作为目标。
- DDQN（`agent/deeplearning.py`）用 online 网络选动作、target 网络评估动作（降低 Q 高估）：  
  `a* = argmax_a Q_online(s',a)`，`y = r + γ * Q_target(s', a*)`。

5) **选择下一 slot 的动作（探索/利用）**  
`getAction(s)` 使用 epsilon-greedy：以概率 `epsilon` 随机探索，否则选 `argmax Q(s,·)`。

训练期的重要点：
- 成功率曲线不一定单调上升：因为探索（epsilon>0）会故意随机选动作，且干扰/环境带随机性。
- TD-loss（网络拟合误差）更接近“优化目标”的变化趋势，但也可能抖动（采样/自举目标导致）。

---

## 6. 评测（eval）怎么做？为什么它更能代表“方法效果”？

评测模式的目的：**用固定策略（不学习、不探索）测量最终性能**。

`examples/compare_anti_jamming_2v2.py` 在 `--mode eval` 时做了三件关键事：
1) 加载已训练模型：`agent0.loadModel(...)`
2) 关闭探索：`setExploration(0.0, initial=0.0, min_epsilon=0.0)`
3) 关闭学习更新：`enableLearning(False)`

因此 eval 过程仍然会跑完整个 `simu_times`，但智能体只做推理决策，不再更新参数；得到的平均成功率更适合用来对外对比 DQN vs DDQN。

---

## 7. 指标定义（脚本里如何计算）

### 6.1 `success`（成功率序列，0/1）
来源：`SmartNode.throughput_records`。每个 slot 一条：
- 成功接收：1
- 失败：0

### 6.2 `mean_success`（评测平均成功率）
对 `success` 求平均：

```text
mean_success = (sum(success)) / N_slots
```

该值会写入：
- `results/compare_2v2/.../summary.json`
- `results/compare_2v2/.../summary.txt`

### 6.3 `reward`
脚本里把 `success` 映射成 `reward = 2*success - 1`，即：
- 成功：+1
- 失败：-1

它用于展示“回报趋势”，本质上与成功率等价（线性变换）。

### 6.4 `interference`（干扰强度，dB）
每个 slot 记录一次“在当前选择信道上的干扰功率（dB）”，来自 `SmartNode.interference_records`。

### 6.5 `switch_rate`（切频率）
每个 slot 记录一次“本 slot 选择的频点是否与上一次不同”，不同则 1，否则 0。

### 6.6 `loss` / `epsilon`
- `loss`：agent 最近一次训练更新得到的 MSE loss（可理解为 TD-error 的平方的 batch 平均），用于观察收敛/稳定性。
- `epsilon`：探索率随训练逐步衰减的轨迹。

### 6.7 `selected_freq`（Defender 实际生效动作）
本脚本中 `selected_freq` 表示 Defender 在每个 slot **实际生效**的信道选择（而不是“上一 slot 的旧频点”）。  
因此它更适合用于：
- 统计 `channel_usage.png`
- 与 jam 轨迹对齐，计算碰撞率

### 6.8 `collision_rate_*`（对外展示很有用）
在 `summary.json/.txt` 中会给出：
- `collision_rate_any`：Defender 与任意 Jammer 同信道的比例
- `collision_rate_jammer0` / `collision_rate_jammer1`：分别与 Jammer1/2 同信道比例

该指标用于量化“是否在有效避开干扰”。

---

## 8. 图表说明：每张图展示什么？

在每个输出目录（例如 `results/compare_2v2/ddqn_fixed_train/`）通常会生成：

### 7.1 `<algo>_metrics.png`
四行子图（横轴为 slot）：
- Reward（EMA）：回报的指数滑动平均趋势
- Success Rate（EMA）：成功率的指数滑动平均趋势（更易读）
- Interference（dB, EMA）：Defender 当前所选信道上的干扰功率趋势（越高表示干扰越强）
- Switch Rate（EMA）：换频率趋势（0 表示几乎不换频，1 表示几乎每 slot 都换频）

说明：EMA 只是为了“看趋势更平滑”，并不改变原始定义。

### 7.2 `<algo>_channel_usage.png`
信道选择分布图：统计 Defender 每个 slot 实际选择的信道（`selected_freq`）在各信道上的使用比例，用于观察策略是否集中到少数信道/是否频繁跳频。

### 7.3 `<algo>_loss.png`
训练期会出现：展示 loss 的 EMA（并可能叠加 epsilon 轨迹），用于解释“TD 拟合是否稳定/是否收敛”。

### 7.4 `<algo>_jammer_actions.png`（新增）
干扰方动作随 slot 的变化（阶梯图）：
- Jammer 1：蓝色（tab:blue）
- Jammer 2：红色（tab:red）

用于直观展示干扰过程是“固定序列”还是“随机跳频”，以及两名干扰方是否覆盖不同信道。

### 7.5 `<algo>_actions_overlay.png`（新增，推荐用于展示“1v2”结构）
同一张图叠加：
- Defender（绿色）
- Jammer 1（蓝色）
- Jammer 2（红色）

并用散点标记“Defender 与 Jammer 在同一信道”的碰撞点，便于一眼看出对抗关系（是否在躲避/是否被命中）。

### 7.6 `<algo>_collision_rate.png`（新增）
碰撞率曲线：统计 Defender 在每个 slot 是否与 Jammer 1/2 选中了同一信道（0/1），并绘制其 EMA 平滑趋势。用于量化“是否在有效避开干扰”。

### 7.7 `<algo>_scenario.png`（新增）
场景布局示意图：显示 Defender/Partner/两名 Jammer 的位置与链路连线，用于对外报告或答辩配图。

### 7.8 `<algo>_defender_actions.png`（新增）
Defender 的信道选择轨迹（阶梯图）。与 `<algo>_jammer_actions.png` 或 overlay 图配合，可直接观察“是否在躲避”。

### 7.9 `compare_reward_success_<jammer>_<mode>.png`
当同时跑 `dqn` 与 `ddqn` 时，会在 `results/compare_2v2/` 根目录生成对比图：
- 同一张图里叠加 DQN 与 DDQN 的 reward / success（EMA）曲线
- 用于对外展示“DDQN 是否比 DQN 在成功率上更高/更稳定”

---

## 9. 结果文件（便于复用/二次统计）

每个运行目录包含：
- `metrics.npz`：包含 `success/reward/interference/switch_rate/selected_freq/loss/epsilon/jammer_*` 等数组
- `summary.json` / `summary.txt`：包含均值指标（`mean_success` 等），适合直接引用到报告/论文

---

## 10. 推荐的展示方式（写报告/答辩）

建议用“评测指标 + 训练解释”两条线组合讲清楚贡献：
1) **效果对比（主证据）**：引用 `eval` 下的 `mean_success`（固定干扰、随机干扰各一组），并配 `compare_reward_success_*` 图。
2) **机制解释（辅助证据）**：用训练期 `loss/epsilon` 曲线说明 DDQN 的 TD 拟合更稳定/更快收敛（如果实验结果支持）。
3) **对抗关系可解释性**：用 `*_actions_overlay.png` + `*_collision_rate.png` 说明“两个干扰方如何命中/Defender 是否在躲避”，并用 `*_scenario.png` 强化“1v2”结构。
4) **避免误读**：训练期成功率会因探索而抖动；对外主结论建议使用 `eval` 指标。
