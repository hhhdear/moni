# 远海多跳中继仿真与在线重规划

**[RelayCue-PPO 与 T7 轮换通知实验](RELAYCUE.md)** 通过交换备用机任务排班，检验提前接替和利用任务信息的价值。默认离线核对，真实模型小试最多 9 次请求。

**[S11 全机群长期角色与更新时机](FLEET_UPDATE.md)** 比较单次分工、定期重分工和事件触发重分工，包含冻结 CFPPO 参数、无接口对照和真实 LLM 运行命令。

**[S11 推理强度实验与离线复核](S11_EFFORT.md)** 已有 low 回复时运行 `python s11_effort_audit.py`，无需再次请求接口。

本项目用 8 架 UAV、12 艘 USV 和 1 艘指挥舰检验三个问题：关键中继能否在失效前完成接替；相同调用预算下，事件触发比周期刷新少损失多少艇秒；在相同初始模型下，历史经验和在线选择器更新分别带来多少收益。

**默认只使用合成场景，不发网络请求。** 本地规则搜索用于验证程序和作为对照。任何使用规则教师、短训练或单个随机种子的结果都不能用于宣称真实大模型取得提升。实际接入需要自己在运行时指定同济平台模型和调用上限。

**[S12 抗干扰机动与 S13 被动接收评估](RESILIENCE.md)** 使用独立离线入口，保留 S11 对照。文档包含合成压力标定、断连恢复、保密速率假设、配对数据和复现命令。

**[一条命令跑完 S11 的 48 组实验](ONLINE_QOS.md#一条命令跑完-s11-的-48-组实验)**。新增 `--low-kind all`，把 MRLMN、Energy、QIPPO、原版与增强 CFPPO（A3、A4、A6、A6-H1）分别接入四种在线方法。以下命令自动补训缺失权重，使用本地规则，输出统一对照表。真实接口的命令、预算与续跑方法见链接。

```powershell
python run_s0_all.py --scenario S11 --randomize --low-kind all --models results/s11_test/models11 --provider rule
```

## 快速开始

建议使用 Python 3.10–3.12，在仓库根目录 `moni/` 下运行。PowerShell 示例：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python -m relay static
python -m relay.demo --out results/demo --plot
```

Bash 环境把激活命令换成 `source .venv/bin/activate`。仅用 CPU 时可以先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装 CPU 版 torch，再安装其余依赖。当前实验用 CPU，每个进程使用一个 PyTorch 线程。

## 合成通信压力测试与在线权重

**[S11 负载均衡、前瞻和提前接替实验](ABLATION.md)**。先用 `python -m relay.ablation --help` 查看本地配对运行方式。已训练的 CFPPO 可直接试 A3、A4、A6 和 A6-H1，原版保留为 A1。`--cf-executor` 仅用于选择器训练和 `run`，不用于 `relay train cfppo`。

**[S11 在线实验与 P2 指标说明](ONLINE_QOS.md)**。运行 `run_s0_all.py --scenario S11 --low-kind both` 时，QIPPO 与 CFPPO 分别配对评估自主策略及四种在线方法。首次使用已有低层模型时，加 `--models <检查点目录> --train-selector`。默认使用本地规则，真实调用需显式启用。

见 [模型、仿真对照与复现方法](PRESSURE.md)。以下命令不访问大模型接口。第一条关闭教师运行 S9–S11 和六种对照，第二条用规则教师让四个在线组与 MRLMN 共用同一低层检查点。

```powershell
python -m relay.stress --episodes 8 --train-seeds 11 31 51 --seed 300 --repeats 5 --out results/pressure
python run_s0_all.py --train --low-kind mrlmn --kd-schedule constant --mix-schedule constant --scenario S0 --provider rule --seed 300 --repeats 3
```

在 Energy 和 MRLMN 实验中，`run_s0_all.py --train` 默认固定所选底座的蒸馏系数。QIPPO 与 CFPPO 的低层训练不使用蒸馏。复现原九组设置请加 `--low-kind energy --kd-schedule linear --mix-schedule exp`。已有权重不会被自动修改。用旧选择器切换底座会因检查点不匹配而被拒绝。

## 先核对静态结果，再跑动态接替

S0 固定初始位置和海况，悬停即能保持全覆盖。建议用它检查策略能否维持已有链路。S8 加入低电量关键机、海况突变和两簇持续分离，适合联合检查提前接替与跟踪。见 [S0 诊断、S8 可行性与本地复现实验](DIAGNOSIS.md)。

```powershell
python -m relay run --scenarios S0 S6 S8 --methods hover greedy uniform --seed 300 --repeats 10 --randomize --out results/baselines
python run_s0_all.py --scenario S8 --seed 300 --models results/demo --provider rule --plot
```

第一条无需检查点。第二条使用快速开始中的演示权重跑九种方法，省略 `--scenario` 时仍跑 S0。要看不同 S8 轨迹可加 `--randomize --repeats 10`。训练时用 `--config` 指定的配置也会传给各训练阶段。演示流程的 4 回合只用于联调。

## S11 场景设置

S11 复用 **S8 的物理轨迹**（`PRESSURE["S11"] = "S8"`），并额外施加每艇吞吐需求；`ship_loss_db = 0`，不叠加 S10 的机舰链路损耗。它主要检验低电量关键机退出、海况突变、两簇 USV 持续分离与共享回传容量约束同时存在时的接替和负载均衡能力。

### 顶层配置

| 参数 | 值 | 含义 |
|---|---:|---|
| `slots` | 240 | 仿真时隙数 |
| `dt` | 5 s | 每时隙时长，总时长 1200 s |
| UAV / USV / 指挥舰 | 8 / 12 / 1 | 节点数量 |
| `lower` / `upper` | `[0,-6000,60]` / `[24000,6000,300]` | 空域边界，m |
| `safe` | 80 m | UAV 最小安全间距 |
| `horizontal_mps` / `vertical_mps` | 20 / 3 m/s | 最大水平/垂直速度 |
| `capacity` / `critical` | 210000 / 21000 J | 电池容量与低电量退出阈值 |
| `hover_w` / `joule_per_m` / `duty` | 150 W / 0.6 J/m / 0.5 | 悬停功率、每米能耗、通信占空比 |

### 需求与压力事件

- **每艇需求**：`reference(c)` 在默认初始几何、波高 0.2 m、`ship_loss_db=0` 下，用 12 艘 USV 的平均接入速率除以艇数，得到 `demand_bps = 6702762.714800835`（约 `6.7028 Mbps`）。该值只由初始配置推导，所有方法共用同一需求；可用 `--demand-mbps` 或配置顶层 `demand_mbps` 覆盖。
- **海况变化**：初始及区间外波高为 0.20 m；在 `boundary(71)` 到 `boundary(171)` 之间升至 0.60 m，之后回落至 0.20 m。非随机时约为第 71–170 时隙；`--randomize` 时两个边界各自随机偏移 10–20 个时隙。
- **U1 低电量**：`energy[0] *= 0.6`，U1 初始电量约 126000 J，其余 UAV 为 210000 J；电量不高于 `critical=21000 J` 时退出。
- **两簇 USV 持续分离**：初始按 `y >= 0` 分成两簇（各 6 艘），从 `boundary(101)` 后开始沿相反方向持续分离；代码固定速度 5 m/s，即每时隙 25 m，`y` 坐标在 `[-6000,6000]` 内折叠反射。`--randomize` 时初始 USV 位置额外扰动 ±200 m。
- **无强制断网/节点故障**：S11 不设置 `outage`，`failed` 默认为全 `False`。压力来自 U1 低电量退出、海况突变和艇簇分离，而不是人为断链。

### S11 的 QoS 指标

S11 有非零需求，使用共享链路容量模型：

- 每条有向回传链路容量由香农公式计算，经过该链路的艇数均分该链路容量；每条流预留 `C_e / n_e`，不回收闲置份额。
- 每艘艇可用速率 = `min(接入速率, 路径各跳预留速率的最小值)`，断连为 0。
- `qos_met`：可用速率达到需求的艇比例；`qos_fill`：`mean(min(shared / demand, 1))`。
- `qos_score = objective + 0.5 * (qos_met + qos_fill)`；`objective` 仍为原 P2 目标，不因 QoS 指标改变。无需求（如 S0）时 `qos_met`/`qos_fill` 退化为连通率，`qos_score = objective`。
- 默认初始状态每艇平均可用约 4.240 Mbps，低于 6.703 Mbps，因此初始 `qos_met=0`、`qos_fill≈0.633`；移动可增加连舰出口和共享容量。

## 命令一览：什么命令运行什么实验

所有主实验都通过 `python -m relay <子命令>` 或 `python -m relay.demo` / `python -m relay.report` 运行。`--out` 默认必须指向不存在或为空的目录；中途停止后可在原命令末尾加 `--resume` 续跑（见[进度条与断点续跑](#进度条与断点续跑)）。

### 1. `static`：静态链路核对

```powershell
python -m relay static
```

打印默认 S0 坐标下波高 0.2 m 和 0.6 m 时各 UAV 至指挥舰的 SNR、跳数、覆盖率，以及逐个移除每架 UAV 后的覆盖率。不依赖神经网络，也不发网络请求。默认配置下波高 0.2 m 和 0.6 m 时 12 艘艇都可连接；单独移除 U1 后分别剩 12 艘和 0 艘。

### 2. `probe`：真实大模型接口探测

```powershell
python -m relay probe --model "DeepSeek-V4.1-Flash" --max-calls 1
```

只发送 1 条固定 S0 状态到同济平台，报告解析状态、候选方案数、通过安全校验的提案数和 token 数。`--max-calls` 只能为 1。需要环境变量 `TONGJI_API_KEY`。

### 3. `train`：分组训练

```powershell
python -m relay train <kind> --episodes N --seed S --scenarios ... --out <新目录> [选项]
```

`train` 的子命令顺序是 `train <kind> [选项]`；`--help` 里 `{ippo,qippo,cfppo,mrlmn,energy,selector}` 是必填位置参数，其他选项可放在其后。

训练类型如下

| kind | 作用 | 是否需要 `--provider` | 备注 |
|---|---|---|---|
| `ippo` | 独立 PPO 基线 | 否 | 完整观测；11 个离散动作；无离线蒸馏 |
| `qippo` | 独立网络 PPO | 否 | 完整观测；训练奖励使用下一步服务变化、扣除相对悬停的移动能耗，并叠加逐机反事实贡献 `difference(w, action)`；无离线蒸馏 |
| `cfppo` | 集中式 Counterfactual PPO | 否 | 使用 `qos.candidates(w)`；每时隙全体悬停或一架 UAV 做合法动作；actor 学习 6 个非负特征权重，critic 为 MLP；无离线蒸馏；原版为 A1 |
| `mrlmn` | 低层 MRLMN | 是 | 使用 baseline 观测，不含完整能量/寿命/风险/波高/时隙；使用教师指导和离线蒸馏；支持 `--kd-schedule constant\|linear`；`rule` 下 `event` 与 `memory` 相同是预期行为；是海上环境适配实现，不是原论文数值复现 |
| `energy` | 能量感知低层 | 是 | 使用完整观测；使用教师指导、蒸馏和备份监督；支持 `--kd-schedule constant\|linear`、`--fused`、`--mix-schedule exp\|constant`；`--fused` 仅用于 energy 训练 |
| `selector` | 高层 SMDP actor-critic | 是 | 必须指定 `--low <对应低层.pt>`；`--low-kind` 可选 `energy`（默认）、`mrlmn`、`qippo`、`cfppo`；检查点绑定低层 SHA、低层类型、动作模式、CFPPO 执行方式；支持 `--qos-planning`、`--action-mode sample\|argmax`、`--mix-schedule exp\|constant`、`--cf-executor A3\|A4\|A6\|A6-H1` |

补充说明：

- `--qos-planning` 只用于 `mrlmn` / `energy` 的选择器训练和在线评估，不能用于低层训练；QIPPO/CFPPO 默认就是 QoS 规划。
- `--cf-executor` 只用于 `selector` 训练和 `run`，不能用于 `relay train cfppo`，且必须同时满足 `--low-kind cfppo --action-mode argmax`。
- 原 P2 高层使用 14 维状态、6 维方案特征；QoS 高层使用 17 维状态、8 维方案特征。`mrlmn` / `energy` 在独立训练和旧入口中默认使用原 P2 高层，加 `--qos-planning` 后改为 QoS 高层。
- 统一 48 组入口 `--low-kind all` 中，`relay/suite.py` 会自动为 `mrlmn` / `energy` 传入 `--qos-planning`，因此统一实验中的 MRLMN/Energy 使用 QoS 高层；`qippo` / `cfppo` 默认使用 QoS 高层。
- 增强 CFPPO 选择器奖励为 `planning_score = qos_score - 0.5 * overload`。
- 已有检查点不会被自动修改；用旧选择器切换底座会因检查点不匹配而被拒绝。

本地规则流程示例（对应 `relay.demo` 的步骤）：

```powershell
python -m relay train ippo --episodes 4 --seed 11 --randomize --scenarios S1 S3 S6 S4 --out results/check/ippo
python -m relay train mrlmn --episodes 4 --seed 11 --randomize --scenarios S1 S3 S6 S4 --provider rule --out results/check/mrlmn
python -m relay train energy --episodes 4 --seed 11 --randomize --fused --scenarios S1 S3 S6 S4 --provider rule --out results/check/energy
python -m relay train selector --episodes 4 --seed 25 --randomize --scenarios S3 S6 --low results/check/energy/energy.pt --provider rule --out results/check/selector
```

真实大模型教师流程：把 `--provider rule` 换成 `--provider tongji --model "<模型ID>" --max-calls <预算>`，并为每个阶段使用新的 `--out`。不要把规则组结果并入真实 LLM 组。

### 4. `run`：在相同外生输入下比较方法

```powershell
python -m relay run --seed 300 --scenarios S1 S3 S4 S6 `
  --methods hover greedy ippo mrlmn energy periodic event memory online `
  --models results/check --selector results/check/selector/selector.pt `
  --provider rule --out results/comparison
```

可用方法与可选对照

| 方法 | 说明 |
|---|---|
| `hover` | 悬停基线，无需模型 |
| `greedy` | 单机反事实同步贪心，无需模型 |
| `qos_greedy` | 在同一单机候选集上最大化含需求的 QoS 服务评分，无需模型 |
| `uniform` | 均匀采样合法动作的诊断对照，不加入默认九组 |
| `ippo` | 加载 `ippo.pt`，部署期间无外部规划器 |
| `qippo` / `cfppo` | 加载对应自主学习低层模型，详见 [压力测试](PRESSURE.md) |
| `mrlmn` | 加载 `mrlmn.pt`，无外部规划器 |
| `energy` | 加载 `energy.pt`，无外部规划器 |
| `periodic` | 所选低层 + 冻结 `selector.pt`，每 30 步周期刷新 |
| `event` | 事件触发，关闭记忆，选择器冻结 |
| `memory` | 事件触发 + 最多 3 条相似历史，选择器冻结 |
| `online` | `memory` + 选择器在线更新（SMDP TD） |

`periodic`/`event`/`memory`/`online` 都需要 `--provider` 和 `--selector`，默认共享 `energy.pt`，也可用 `--low-kind` 切换到 `mrlmn`、`qippo` 或 `cfppo`，每个低层检查点对应自己的选择器。`hover`、`greedy`、`qos_greedy` 和 `uniform` 无需模型目录。`relay run` 默认采样；`--action-mode argmax` 用于确定性动作消融，高层选择器仍采样。

### 5. `relay.demo`：一条命令跑本地完整流程

```powershell
python -m relay.demo --out results/demo-new --plot
```

依次执行 `static`、4 组训练（每组 4 回合）、9 种方法 × S1/S3/S4/S6 评估、`relay.report --plot`。它**强制使用 `--provider rule`**，即使机器上有密钥也不会请求同济服务。用于验证流程，不适合作为正式大模型结果。`--out` 必须是空目录。

### 6. `relay.report`：配对统计与绘图

```powershell
python -m relay.report results/comparison results/check/energy --out results/figures --plot
```

读取已生成的 `summary.csv`，输出 `paired.csv` 和图片。`paired.csv` 计算 `periodic` 与所选底座、`event-periodic`、`memory-event`、`online-memory` 的差值；启用 QoS 规划时，还会额外计算 `event-<base>`、`memory-<base>`、`online-<base>`，用于衡量整套在线机制相对自主底座的增益。QIPPO/CFPPO 默认启用 QoS 规划，MRLMN/Energy 加 `--qos-planning` 后进入 QoS 配对；统一 `--low-kind all` 中的 MRLMN/Energy 也使用 QoS 高层。不同配置、不同轨迹、不同低层或选择器检查点的结果不能合并，`report.py` 会拒绝。

### 7. 旧版四机仿真

```powershell
python simulate.py --config scenario.json --out results/legacy
```

只依赖标准库，生成 `hover.csv` 和 `greedy.csv`。这是早期四机算例，与主项目 `relay` 的参数和输出结构不同。

### 8. 一次性跑完所有实验类型

根目录的 `run_s0_all.py` 是统一实验入口，可一次完成低层训练（缺失时自动补训）、选择器训练、评估、配对统计和绘图：

| 选项 | 作用 |
|---|---|
| `--low-kind all` | 完整 48 组统一实验：5 组基准、3 组本地消融、8 个自主控制器、32 个在线组 |
| `--low-kind both` | 只跑 QIPPO 和 CFPPO 两组旧式流程 |
| `--low-kind mrlmn --qos-planning` | 只跑 MRLMN 的 5 组（自主 + 四种在线方法） |
| `--low-kind energy --qos-planning` | 只跑 Energy 的 5 组 |
| `--provider rule\|tongji\|replay` | 在线方法使用的教师后端；默认 `rule`，不访问网络 |
| `--dry-run` | 只打印计划和预算，不训练、不发请求、不写文件 |
| `--resume` | 按原输出目录续跑 |
| `--plot` | 生成配对统计和图像 |

统一入口的默认行为：

- 自动补训缺失低层和选择器；已有检查点按路径复用，不覆盖。传入新的空 `--models` 目录可重新训练缺失模型。
- 选择器自动使用本地规则教师训练，因此 `--provider tongji` 只影响在线评估阶段的教师请求。
- 默认低层场景 `S1 S9 S10 S6`、低层 8 回合、低层训练种子 11；默认选择器场景 `S9 S10 S6 S3`、选择器 4 回合、选择器种子 25。
- 统一实验默认 `--mix-schedule constant`（旧入口默认 `exp`），默认 `--kd-schedule constant`。
- 统一入口无需额外加 `--train`。

48 组构成：

| 类别 | 数量 | 内容 |
|---|---:|---|
| 基准 | 5 | `hover`、`greedy`、`qos_greedy`、`uniform`、`ippo` |
| 本地消融 | 3 | `A2-H3`、`A5-H1`、`A5-H3` |
| 自主控制 | 8 | `mrlmn`、`energy`、`qippo`、`cfppo`、`cfppo-A3`、`cfppo-A4`、`cfppo-A6`、`cfppo-A6-H1` |
| 在线控制 | 32 | 以上 8 个底层 × `periodic`、`event`、`memory`、`online` |

真实请求预算按以下方式分配：

```text
count = controllers * 4 * repeats
limit = min(planner.budget, floor(max_calls / count))
group_limit = 4 * repeats * limit
total_cost = group_limit * controllers  # provider=tongji 时
```

当 `max_calls=256`、`repeats=1`、8 个控制器时，每种在线方法每条轨迹最多 8 次请求，每个控制器最多 32 次，整批最多 256 次真实请求。

真实接口示例：

```powershell
python run_s0_all.py --scenario S11 --randomize --seed 300 `
  --low-kind all --models results/s11_test/models11 `
  --provider tongji --model "DeepSeek-V4.1-Flash" --max-calls 256 `
  --out results/s11_full_llm --plot
```

本地规则示例：

```powershell
python run_s0_all.py --scenario S11 --randomize --seed 300 `
  --low-kind all --models results/s11_test/models11 `
  --provider rule --out results/s11_full_rule --plot
```

真实调用单次可能耗时 1–4 分钟，建议先加 `--dry-run` 核对预算，再小规模验证后扩大。

## 模拟代码架构

主系统位于 `relay/` 包，执行链路如下：

```text
maritime.json / scenarios.py
        │  生成外生轨迹（USV 位置、波高、故障、初始电量、中断）
        ▼
world.py ── 每时隙状态：位置、电量、风险、可行动作掩码、网络质量
        │
        ├── radio.py：双径信道 SNR、多跳可达、USV 接入速率、单点移除影响
        ├── routing.py：链路容量、路径负载、过载与负载均衡
        ├── qos.py：共享链路容量、QoS 指标、CFPPO 单机候选与反事实评估
        ├── plans.py：候选方案分配（匈牙利算法）、路径可达性、安全与覆盖校验
        ├── provider.py：候选来源（none / rule / tongji / replay）
        ├── online.py：事件触发、历史检索、请求延迟、选择器决策与反馈归属
        ├── learning.py：IPPO / QIPPO、MRLMN、Energy、高层 SMDP 选择器
        ├── cfppo.py：集中式 Counterfactual PPO
        ├── lookahead.py：冻结 CFPPO 的执行期束搜索与 Planner
        └── handover.py：提前接替和备份选址
        │
        ▼
experiment.py：单回合循环，记录 slots 和 events，计算指标
        │
        ├── __main__.py：CLI 子命令（static / probe / train / run）
        ├── demo.py：本地完整流程封装
        ├── report.py：配对统计、训练曲线、热图、三维轨迹与电量图
        ├── suite.py：统一 48 组实验、预算分配、汇总与配对
        ├── stress.py：S9–S11 本地通信压力测试
        └── ablation.py：A1–A6 配对消融实验
```

| 文件 | 职责 |
|---|---|
| `maritime.json` | 主实验参数、信道参数、能量参数、训练超参、规划器参数 |
| `relay/scenarios.py` | S0–S11 合成轨迹、随机扰动、外部 JSON 轨迹加载 |
| `relay/radio.py` | 双径信道、指向指挥舰的多跳路由、覆盖/速率/移除影响 |
| `relay/routing.py` | 链路容量、路径负载、过载与负载均衡 |
| `relay/qos.py` | 共享链路容量、QoS 指标、`qos_score`、CFPPO 单机候选与反事实评估 |
| `relay/world.py` | 动作空间（11 个动作）、安全间距、能量扣费、P2 奖励、风险与训练监督 |
| `relay/learning.py` | IPPO/QIPPO actor/critic、GAE、掩码混合分布、MRLMN/Energy 蒸馏与 Selector actor/critic |
| `relay/cfppo.py` | 集中式 Counterfactual PPO |
| `relay/lookahead.py` | 冻结 CFPPO 的执行期束搜索与 `Planner` |
| `relay/handover.py` | 提前接替和备份选址 |
| `relay/plans.py` | 教师候选、匈牙利分配、可达性检查、覆盖校验、规则搜索 |
| `relay/online.py` | 事件触发器、周期触发器、历史检索、请求/响应/反馈事件 |
| `relay/provider.py` | `rule`、`tongji`、`replay` 三种候选后端 |
| `relay/experiment.py` | 单回合执行、指标统计 |
| `relay/report.py` | 配对统计和绘图 |
| `relay/__main__.py` | 命令行入口 |
| `relay/demo.py` | 本地规则版一键流程 |
| `relay/suite.py` | 统一 48 组实验、预算分配、汇总与配对 |
| `relay/stress.py` | S9–S11 本地通信压力测试 |
| `relay/ablation.py` | A1–A6 配对消融实验 |
| `run_s0_all.py` | 根目录统一实验入口 |

## 可调整参数

主配置是 `maritime.json`，也可以用 `--config 另一份.json` 传入完整配置。修改观测维数、动作空间或网络结构后需要重新训练对应 `.pt`。

**参数在哪里改：**

| 想改什么 | 改哪里 |
|---|---|
| 场景规模、信道、能量、训练超参、规划器阈值 | `maritime.json`（或 `--config` 指定的 JSON） |
| 场景、种子、随机化、中断时段、方法、教师后端、调用预算 | 命令行参数（见本节末尾） |
| 11 个离散动作及每步位移 | `relay/world.py` 的 `actions()` |
| 观测向量、角色分组、势函数塑形、监督标签 | `relay/world.py` 的 `World.observation()`、`potential()`、`labels()` |
| 候选校验、匈牙利代价、提案特征、规则搜索 | `relay/plans.py` 的 `verify()`、`check_path()`、`search()` |
| 周期/事件触发、记忆检索、请求延迟与超时 | `relay/online.py` 的 `Trigger`、`Controller` |
| IPPO / Selector 网络结构与损失 | `relay/learning.py` |
| 同济接口地址、请求提示词、响应解析 | `relay/provider.py` 的 `ENDPOINT`、`payload()` |

改动 `uav`/`usv` 数量、观测字段或隐藏层宽度后必须重新训练；只调规划器阈值、调用预算、事件阈值或评分权重不需要重训低层模型。

### 场景与运动（顶层）

| 参数 | 当前值 | 含义 |
|---|---|---|
| `slots` | 240 | 仿真时隙数 |
| `dt` | 5 | 每时隙秒数 |
| `uav` | 8 个坐标 | UAV 初始位置 `[x,y,z]`，单位 m |
| `usv` | 12 个坐标 | USV 初始位置 |
| `ships` | 1 个坐标 | 指挥舰位置 |
| `lower` / `upper` | `[0,-6000,60]` / `[24000,6000,300]` | 空域边界 |
| `safe` | 80 | UAV 最小安全间距，m |
| `horizontal_mps` / `vertical_mps` | 20 / 3 | 水平/垂直最大速度 |

### 信道与速率

| 参数 | 当前值 | 含义 |
|---|---|---|
| `fc` | 2.4e9 | 载频 Hz |
| `bandwidth` | 10e6 | 带宽 Hz |
| `nf_db` | 6 | 噪声系数 dB |
| `epsilon` | `[70,-40]` | 海水复相对介电常数 |
| `a` / `b` | 2 / 0.2 | 视距概率模型参数 |
| `loss_db` | `[1,20]` | LOS/NLOS 附加损耗 dB |
| `tx_uav` / `tx_usv` | 1 / 1 | 发射功率 W |
| `gain_tx` / `gain_rx` | 1 / 1 | 线性增益 |
| `threshold_db` | 15 | 链路 SNR 门限 dB |

### 能量与评分

| 参数 | 当前值 | 含义 |
|---|---|---|
| `capacity` | 210000 | 电池容量 J |
| `critical` | 21000 | 低电量退出阈值 J |
| `hover_w` | 150 | 悬停功率 W |
| `joule_per_m` | 0.6 | 每米飞行能耗 J/m |
| `duty` | 0.5 | 通信占空比 |
| `weights` | `[1e-8,0.25,10]` | P2 权重：速率、在线比例、能耗 |

### 风险

| 参数 | 当前值 | 含义 |
|---|---|---|
| `risk.window` | 10 | 平均能耗历史窗口 |
| `risk.warn` | 90 | 续航紧迫度时间尺度 |
| `risk.reset` | 0.35 | 触发器重置阈值 |
| `risk.critical` | 0.5 | 风险/预警触发阈值 |

### 训练 `learning`

| 参数 | 含义 |
|---|---|
| `gamma`、`gae` | 折扣因子与 GAE λ |
| `clip` | PPO 裁剪系数 |
| `hidden`、`high_hidden` | 低层/高层隐藏层宽度 |
| `epochs`、`batch`、`rollouts` | 更新轮数、批大小、每几回合更新 |
| `lr` | 低层学习率区间 |
| `value`、`entropy`、`grad` | 值损失权重、熵系数、梯度裁剪 |
| `kd`、`bc` | 蒸馏与行为克隆权重区间 |
| `role` | 三类 UAV 角色塑形权重 |
| `risk_weight`、`shaping`、`ref_bps` | 风险惩罚、塑形系数、速率归一化基准 |
| `actor_lr`、`critic_lr`、`temperature` | 高层选择器学习率与采样温度 |

### 规划器 `planner`

| 参数 | 含义 |
|---|---|
| `delay`、`timeout`、`http_timeout` | 仿真请求延迟、仿真超时阈值、HTTP 超时秒数 |
| `cooldown`、`max_gap`、`budget` | 冷却步数、强制刷新间隔、每回合调用上限 |
| `period`、`teacher_period` | 周期刷新间隔、教师刷新间隔 |
| `wave_change`、`coverage_drop`、`distribution_change`、`reward_drop` | 事件触发阈值 |
| `window`、`history`、`retrieve` | 近期奖励窗口、历史容量、检索条数 |
| `candidates`、`horizon` | 候选方案数、规划时域步数 |
| `cost`、`grid`、`heights` | 分配代价权重、网格尺寸、候选高度 |
| `tolerance`、`distill_temp` | 目标容差、教师蒸馏温度 |
| `mix`、`decay` | 教师指导混合系数与衰减 |
| `generation_temp` | 大模型生成温度 |

### 命令行可调选项

`train` 和 `run` 共用：

- `--config`、`--out`、`--seed`、`--scenarios S0..S11`、`--randomize`
- `--trace 文件.json`、`--outage START END`
- `--provider none|rule|tongji|replay`、`--model`、`--replay`、`--max-calls`
- `--measured`（仅 `tongji`，用真实 HTTP 延迟换算仿真延迟）
- `--resume`（续跑已有输出目录）、`--no-progress`（关闭进度条）

`train` 额外：`--episodes`、`--low`、`--fused`

`run` 额外：`--methods`、`--models`、`--selector`、`--repeats`、`--battery-trigger`

## 进度条与断点续跑

`run` 和 `train` 默认显示终端进度条，格式为：

```text
[########----------------] 3/9  33.3% | run | S0 seed=300 event | done | elapsed 12:30 | P2=1.4413 loss=4290 boat-s
```

- 在交互式终端（TTY）中原地刷新；重定向到文件或日志时逐行输出，便于保留记录。
- 每个任务开始前显示 `running`，完成后显示指标和总耗时。
- 加 `--no-progress` 可关闭进度条，只保留原有的结果输出。

断点续跑（`--resume`）：

```powershell
python -m relay run --scenarios S0 --seed 300 `
  --methods hover greedy ippo mrlmn energy periodic event memory online `
  --models results/demo --selector results/demo/selector/selector.pt `
  --provider tongji --model "DeepSeek-V4.1-Flash" --max-calls 20 `
  --out results/s0-all-tongji --resume
```

- 续跑时必须使用与首次运行**完全相同**的参数（`--out`、场景、种子、方法、provider、模型、检查点等）；程序会与输出目录中的 `settings.json` 逐项比对，不一致会直接报错，避免混入不同实验条件。
- `run` 以 `summary.csv` 中已有的 `(场景, 种子, 方法)` 为完成标记：已完成的项直接跳过；未完成的方法会清理其残留目录（如只有 `events.jsonl` 没有 `slots.csv`）后重新运行。
- 尚未完成的方法无法从单个时隙恢复，会从该方法开头重跑；已经完成的方法不会重复调用大模型。
- `train` 续跑要求输出目录中已有检查点 `<kind>.pt`，程序会加载模型、优化器与随机状态，并从检查点记录的已完成回合之后继续（`training.jsonl`/`events.jsonl` 中该回合之后的残留记录会被截断）。
- 真实大模型的 `--max-calls` 按**每个进程**计数，续跑会重新计数；请根据平台剩余额度设置本次续跑的上限。

## 同济平台接入

密钥只放在运行 Python 的进程环境变量 **TONGJI_API_KEY**，代码不读取 `.env`，也不要写进源码、配置、命令行参数或 Git。PowerShell 可在当前窗口用以下命令隐藏输入，提示出现后只输入密钥。运行实验时在 `--model` 后直接写模型 ID。

```powershell
$env:TONGJI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "同济 API Key" -AsSecureString)).Password
```

如果曾在 `--model` 后误填真实密钥，请立即在平台撤销并更换。旧版日志和实验目录的 `settings.json` 可能包含该值。请勿分享这些文件。

接口地址硬编码在 `relay/provider.py`：`https://agi.tongji.edu.cn/v1/chat/completions`。真实调用需要显式指定 `--provider tongji --model "<模型ID>" --max-calls <正数>`。调用上限按**每条命令的整个进程**计算，包含所有方法、场景和回合；每次新命令重新计数。上限是请求数，不限制平台资费。程序拒绝 HTTP 重定向，默认不重试。可在配置中显式设置 `planner.http_retries`，每次尝试均计入调用上限。详见[请求统计](ABLATION.md#接入在线实验)。

真实调用示例：

```powershell
python -m relay run --scenarios S6 --methods online --seed 300 `
  --models results/demo --selector results/demo/selector/selector.pt `
  --provider tongji --model "DeepSeek-V4.1-Flash" --max-calls 8 `
  --out results/tongji-test-2
```

注意：

- 同济模式会发送位置、业务状态、风险和所选历史摘要，使用外部数据前需确认传输授权。
- `--provider rule` 使用确定性几何搜索，不读取历史记忆；`event` 与 `memory` 在 rule 下结果相同是预期行为。
- `--provider replay --model "<模型ID>" --replay 路径/events.jsonl` 仅回放已有同济响应，请求哈希必须完全匹配，缺失直接报错。
- 真实模型响应通常需要 1–4 分钟；`maritime.json` 中 `planner.http_timeout=300` 控制 HTTP 超时，`planner.timeout=60` 控制仿真中方案最多允许延迟 60 个时隙生效。

## 结果目录与字段

### 训练目录

```text
<out>/
├─ settings.json      # 完整配置、命令行参数、软件版本
├─ training.jsonl     # 每回合一行，追加写入
├─ training.csv       # 汇总表，每 100 回合或末次更新写出
├─ events.jsonl       # 教师请求/响应/反馈事件
└─ <kind>.pt          # 模型检查点
```

### 评估目录

```text
<out>/
├─ settings.json
├─ summary.csv
└─ <场景>/<种子>/<方法>/
   ├─ slots.csv       # 每时隙状态与动作
   └─ events.jsonl    # 请求/响应/反馈事件
```

`run` 每完成一个场景/种子/方法就刷新 `summary.csv`，进度条同时显示 `P2=... loss=... boat-s`；中途停止时已完成的组仍会保留，之后可用 `--resume` 跳过已完成项继续运行。

### 报告目录

```text
<out>/
├─ paired.csv         # 四组配对差值
└─ <索引>/
   ├─ <场景>-<种子>.png
   ├─ <场景>-<种子>-<方法>.png
   └─ training.png
```

主要指标：`coverage`、`mbps`、`eta`、`objective`（P2）、`worst`、`bottleneck_mbps`、`peak_risk`、`cost_j`、`loss_boat_seconds`、`requests`、`tokens`、`latency_p50_s`、`latency_p95_s`。详细字段解释见 [实验操作手册](EXPERIMENTS.md)。

## 场景与复现限制

S9–S11 见 [压力测试](PRESSURE.md)。S0–S8 定义见 [实验操作手册](EXPERIMENTS.md) 第 3 节。`--randomize` 对位置、速度和突变时刻加扰动；`--outage START END` 模拟控制信道中断；`--trace` 使用外部 JSON 轨迹；`--battery-trigger` 做触发器消融；`--measured` 用真实接口耗时影响仿真延迟。

本仓库默认只做合成场景验证。规则教师、短训练、单随机种子的结果不能用于宣称真实大模型取得提升。建议正式实验至少 5 个独立训练种子，各 30 条配对测试轨迹，训练、调参与测试严格分离。不同配置或不同 provider 的结果不要混入同一次 `relay.report` 配对统计。

## 测试

```powershell
python -m unittest -v
```

测试覆盖控制器、实验指标、配对统计、信道与场景，包括 S8 默认轨迹的可行接替路线。根目录 `test.py` 只有手动执行才会发出真实请求。

方法参照 Xu 等的 [Scalable UAV Multi-Hop Networking via Multi-Agent Reinforcement Learning With Large Language Models](https://doi.org/10.1109/TMC.2026.3669346) 第 IV 节。这里的 MRLMN 是面向共同海上环境的适配实现，采用统一信道、动作与安全条件。尚未做原论文陆地实验的数值复现。
