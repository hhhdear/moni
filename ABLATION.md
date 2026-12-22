# S11 的路由、前瞻和中继接替实验

先看每艇吞吐达标率时，建议试 **A3**。优先减少断连时，建议试 **A6-H1**。两个配置都能复用已有 CFPPO 低层权重。原版 CFPPO 仍是默认配置。所有下列数据来自合成 S11，未请求真实 LLM。

## 从已有权重开始

在已激活 Python 环境的仓库根目录运行。下面假设模型在 `results/s11_test/models11/cfppo/cfppo.pt` 或 `results/s11_test/models11/cfppo.pt`。模型在别处时替换 `--models`。如果只有代码，直接用下节带 `--train` 的命令。

```powershell
git switch codex/qos-ppo
git pull --ff-only origin codex/qos-ppo
python -m relay.ablation --scenario S11 --models results/s11_test/models11 --groups A1 A3 A5 A6 --horizons 1 --seed 501 --repeats 5
```

这条命令复用训练种子 11 的一个模型。运行器总是开启外生轨迹随机化。默认创建 `results/ablation-日期_时间`，指定 `--out` 时应使用新目录。加 `--summary-only` 可省去逐时隙文件。

## 两批合成实验

保持 [maritime.json](maritime.json) 的固定复介电常数、8 机 12 艇、每步 5 秒、共 240 步。每艇需求约为 6.703 Mbit/s，按[合成压力模型](PRESSURE.md)计算。训练时在 S1、S9、S10、S6 上循环 8 回合，关闭教师。评估时冻结同一批训练种子 11、31、51 的权重，按相同外生轨迹配对。

先用 401–405 比较各方案，再用新轨迹 501–505 复核单步方案。每批 5 条轨迹，各学习组有 15 次运行。A5 与训练种子无关，每条轨迹只算一次。不同模型在同一条轨迹上的结果具有相关性，不能当作 15 条独立轨迹。这里的百分比是艇时隙平均值，断连按每次仿真累计的艇秒取均值。

| 执行方式 | 401–405 达标 | 401–405 覆盖 | 501–505 达标 | 501–505 覆盖 | 501–505 断连艇秒 |
|---|---:|---:|---:|---:|---:|
| A1 原版 CFPPO | 59.88% | 88.12% | 62.94% | 90.91% | 1308.3 |
| A2 三步前瞻 | 60.00% | 91.72% | — | — | — |
| A3 单步负载均衡 | **62.48%** | 91.71% | **64.06%** | 91.31% | 1250.7 |
| A4 负载均衡加三步前瞻 | 55.53% | 88.42% | — | — | — |
| A5 单步 QoS 贪心加负载均衡 | 55.52% | 91.67% | 63.91% | 91.33% | 1249.0 |
| A5 三步 QoS 贪心加负载均衡 | 55.51% | 86.83% | — | — | — |
| A6-H1 单步负载均衡加提前接替 | 61.52% | **99.96%** | 63.45% | **99.98%** | **2.7** |
| A6 三步前瞻加负载均衡和提前接替 | 59.49% | 96.13% | — | — | — |

横线表示该批没有跑这一组。[逐次记录](benchmarks/s11_ablation.csv)和[均值](benchmarks/s11_ablation_means.csv)保留了未四舍五入的数据。用 `split`、`group`、`horizon` 和 `overload_weight` 区分各组。表中的 A3 使用权重 0.5，另有一组权重为 0 的对照。各列可按 `seed`、`trace` 和学习组的 `train_seed`、`low_sha` 核对配对。

- A3 相对 A1 在两批各 15 个配对中均提高了达标率，平均增幅分别为 2.60 和 1.12 个百分点。第一批把过载惩罚系数设为 0，15 个达标率都与 0.5 时相同，支持路由调整起了作用。
- 第二批 A3 比单步 A5 高 0.16 个百分点，9 胜 3 平 3 负。A5 的平均吞吐缺口还略小。当前结果不足以断言强化学习稳定优于同样做负载均衡的贪心策略。
- 第二批 A6-H1 比 A3 少 0.61 个百分点的达标率，平均吞吐缺口从 16879 降到 11930 Mbit，平均机队能耗从 1395.4 增到 1397.0 kJ。接替优先保住连通性，单一出口仍可能出现容量不足。
- 三步前瞻能恢复部分局部状态，但从初始状态运行时会改变整条轨迹。例如评估种子 405、训练种子 11 时，A4 达标率只有 21.25%，A3 为 55.42%。暂不把三步设为默认。

### 复现实验

下面依次跑首批三步对照、首批单步补充、关闭 A3 过载惩罚、第二批复核。首条命令在新目录训练三份模型，后续复用。已有 `models11`、`models31` 和 `models51` 时，可把首条的 `--train --episodes 8` 换成 `--models <三个模型目录的父目录>`，后续也指向该父目录。基准使用 NumPy 2.3.5、PyTorch 2.16.0+cpu。不同平台或版本重新训练可能有差异。

```powershell
python -m relay.ablation --scenario S11 --train --episodes 8 --train-seeds 11 31 51 --seed 401 --repeats 5 --groups A1 A2 A3 A4 A5 A6 --horizons 3 --out results/ablation401 --summary-only
python -m relay.ablation --models results/ablation401 --train-seeds 11 31 51 --groups A5 A6 --horizons 1 --seed 401 --repeats 5 --summary-only
python -m relay.ablation --models results/ablation401 --train-seeds 11 31 51 --groups A3 --overload-weight 0 --seed 401 --repeats 5 --summary-only
python -m relay.ablation --models results/ablation401 --train-seeds 11 31 51 --groups A1 A3 A5 A6 --horizons 1 --seed 501 --repeats 5 --summary-only
```

## 各组具体做了什么

1. **A1** 直接调用原版 CFPPO 的 `argmax`。**A2** 在此基础上加入[束搜索](relay/lookahead.py)。H 是前瞻步数，H=1 时只执行单步选择。H>1 时，在未全部达标或风险达到临界值时搜索。默认束宽 6，搜索间隔 10 个时隙。束中优先保留累计分高、策略优先级高及有机会打开第二出口的动作。搜索近似求解，不保证全局最优。
2. **A3** 用[负载均衡路由](relay/routing.py)。每条回传边按流数均分容量，过载损失为 `L = Σ max(0, 流数 × 每艇需求 / 链路容量 − 1)²`。保持艇的接入机和最少跳数不变，在允许的父节点中尝试整棵子树改道。每轮接受全树损失下降最多的一次迁移，最多迭代无人机数量次。动作预测和环境执行共用此规则。
3. **A4** 在 A3 上加前瞻。**A5** 将 CFPPO 的动作排序换成 QoS 贪心，其余路由、搜索参数和单机移动约束与 A4 一致。A3–A6 在动作排序及搜索评分中扣除 `λL`，搜索累计折扣后的 `qos_score − λL`。默认 `--overload-weight 0.5` 为待检验的超参数。设为 0 可保留改道并移除额外惩罚。原始 P2、QoS 指标和低层训练奖励保持不变。
4. **A6** 在 A4 上加入[提前接替](relay/handover.py)。仅当唯一的直连机达到风险阈值时，枚举其他飞机沿近舰方向及候选高度的离散航线。检查剩余电量、飞行时间、安全间距和原出口退出后的终点覆盖，优先选择覆盖高且时间短的方案。A6-H1 只关闭常规多步搜索，接替仍可连续飞行多步。终点可达不代表沿途服务始终达标。

预测使用当前可见的艇位、海况和存活状态，逐步更新电量，不读取后续随机轨迹。每步最多移动一架机。控制中断、海况变化或存活集合改变时，未执行路径会被取消。每次执行前重新检查动作合法性。搜索间隔、束宽和系数均为实验设置，未按实测数据标定。

## 回放第 187 步的瓶颈

用仓库里种子 300 的[原始在线日志](results/s11-all-20261221_195830/cfppo/S11/300/online/slots.csv)重放前 186 步动作。程序核对机艇位置、剩余电量、海况、存活状态和共享速率。第 187 步起改由本地策略接管。不会调用 LLM，也不使用原日志的后续动作。若已按上节重训，`--models` 可改为 `results/ablation401/models11`。

```powershell
python -m relay.ablation --models results/s11_test/models11 --seed 300 --groups A1 A2 A3 A4 A5 --horizons 1 2 3 5 10 --prefix results/s11-all-20261221_195830/cfppo/S11/300/online/slots.csv --start 187
```

第 187 步全部艇连通，只有一个实际承载流量的出口，达标率为 0。A2、A4、A5 的三步方案均在第 190 步恢复两个承载出口，12 艘艇全部达标。第 187–240 步平均达标率，A1 为 0，A4 三步为 94.44%。算入前 186 步后分别为 21.67% 和 42.92%。这条轨迹用于定位问题，不加入上面的两批统计。分支回放只检验局部可恢复性，无法据此推断 LLM 的贡献。

## 输出

- `settings.json` 保存配置、种子、版本、前缀文件摘要。`summary.csv` 每次运行一行，`comparison.csv` 按组和深度求均值。
- `paired.csv` 只在同一次命令包含可配对组时生成。差值按左组减右组计算。达标率和覆盖率的差值乘 100 得到百分点。`pairs` 为配对数量，`traces` 为不同外生轨迹的数量。
- `<评估种子>/<组>-h<深度>-s<训练种子>/slots.csv` 记录每步动作、各边流数与负载率、实际使用出口数、搜索量和备份移动。`qos_met` 和 `coverage` 统计全程，`evaluated_met` 和 `evaluated_coverage` 仅统计接管后的时隙。服务在时隙初测量，本步移动到下一步生效。

## 接入在线实验

只在需要时加 `--cf-executor A3`、`A4`、`A6` 或 `A6-H1`。每种执行方式首次运行用规则教师单独训练配套选择器。下面的命令会比较自主 CFPPO、periodic、event、memory、online 五组，使用同一个增强底层，指导混合权重固定。再次使用同一选择器时去掉 `--train-selector`。

```powershell
python run_s0_all.py --scenario S11 --randomize --seed 300 --models results/s11_test/models11 --low-kind cfppo --cf-executor A6-H1 --train-selector --mix-schedule constant --provider rule --plot
```

例如 A6-H1 的选择器保存在 `models11/selector-cfppo-A6-H1/selector.pt`。增强配置使用 `argmax`，高层按 `planning_score = qos_score − 0.5 L` 学习。普通单步决策可接受指导，已选定的多步路径和接替动作优先执行。查看 `guide_changed_slots` 可核实指导改变了多少次首选动作。

[本地规则教师的端到端校验](benchmarks/s11_executor_rule.csv)只跑了评估种子 300，低层种子 11，选择器种子 25，选择器各训练 4 回合。A3 自主达标率 44.34%，接入 online 后为 22.08%。A6-H1 自主为 42.50%，接入 online 后为 44.58%。两个配置的 online 指导各改变 10 个时隙的首选动作。单条轨迹不能证明在线更新普遍有效，也未测试实际平台的输出质量。

[同济接入说明](README.md#同济平台接入)仍要求显式启用、指定模型和调用上限。可在配置文件的 `planner` 中选择设置 `max_tokens` 和 `http_retries`。后者默认 0，只对网络错误及 HTTP 502、503、504 重试，每次实际尝试都消耗调用预算。若启用 `--measured`，重试等待时间也计入延迟。

核对真实接口时先查看 `requests`（逻辑请求）、`api_attempts`（真实尝试）、`requests_ok`（成功解析）、`selections`（有有效候选并选择）、`adopted`（选中外部候选）、`updates`（完成高层更新）。`transport_timeouts` 是网络超时次数，`timeouts` 是仿真超时次数。`known_tokens` 只累计已返回的用量，缺失用量时不能用它估算完整费用。
