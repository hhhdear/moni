# 实验操作手册

## 1. 先做分组训练

每条命令使用不同的空输出目录。以下是合成数据上的本地流程示例，种子用于复现调用流程和数据划分。回合数用于联调，正式实验请先做验证集学习曲线检查。

```bash
python -m relay train ippo --episodes 4 --seed 11 --randomize \
  --scenarios S1 S3 S6 S4 --out results/check/ippo
python -m relay train mrlmn --episodes 4 --seed 11 --randomize \
  --scenarios S1 S3 S6 S4 --provider rule --out results/check/mrlmn
python -m relay train energy --episodes 4 --seed 11 --randomize --fused \
  --scenarios S1 S3 S6 S4 --provider rule --out results/check/energy
python -m relay train selector --episodes 4 --seed 25 --randomize \
  --scenarios S3 S6 --low results/check/energy/energy.pt \
  --provider rule --out results/check/selector
```

正式 LLM 组对 mrlmn、energy、selector 和在线评估分别使用 `--provider tongji --model "$MODEL" --max-calls "$LIMIT"`，按阶段分配请求预算并另选输出目录。ippo 无需教师。不要把规则组的结果并入真实 LLM 组。所有调用均在执行命令的机器上发生。

- 低层每机独立权重，用批量矩阵计算各机分布。Actor 与 Critic 分离。每 4 回合更新一次，末批不足也更新。使用同一合法动作集重算 PPO 概率比，终止时截断 GAE。退出服务的 UAV 不再提供动作梯度。energy 开启 `--fused` 后训练中按真实混合策略采样并计算新旧概率比，关闭时只用辅助交叉熵。
- mrlmn 按本文海上适配分组，用归一化接入与转发贡献直接塑形、直连恢复、欧氏距离匹配。energy 用能量调节势函数、双径恢复、备用路径监督和能量感知匹配。统一 11 个动作、分组配置和 P2 绩效计分，不把训练用塑形计入报告。
- 教师缓存每 60 步刷新，在线目标的匹配在答复后按最新状态计算。匈牙利成本含移动距离、预计耗能占可用电量比例和目标位置移除损失。验证器用保守的逐步离散运动检查间距、目标容差与能量，再检查当前海况与艇位置下的预计终点覆盖。它不会保证中间每步通信畅通，也不保证低层一定到达指定目标。拒绝时保留仍有效的历史指导或回退自主控制。
- 选择器对每个可行提案和自主 IPPO 选项打分。以实际生效区间内的 P2 累计奖励和跨区间折扣更新 Actor、Critic。训练期间跨回合保留参数，重置每回合记忆。检查点绑定所用低层权重的 SHA-256。评估时每个方法、测试种子、场景均重新加载同一初始检查点。在线更新只在本回合生效。
- `training.jsonl` 每回合追加一条记录，`training.csv` 和推理检查点在每百回合的可更新边界与末次更新写出。检查点仅含权重和来源，未保存优化器续训状态。若全部教师输出都失效，训练拒绝生成该阶段新检查点。
- 讨论稿建议预训练先试 500 回合，再根据验证集决定是否扩展到 3,000。240 步、教师间隔 60 步，每种低层教师训练每个种子最多消耗 4 × 回合数个请求。高层训练每局最多 8 次，检查 total_decisions 是否积累到计划的有效区间数。3,000 回合或 2,000 个有效区间均是设计目标，仓库没有预置已经达标的权重。

## 2. 在相同外生输入下比较

```bash
python -m relay run --seed 300 --repeats 1 --scenarios S0 S1 S2 S3 S4 S5 S6 S7 \
  --methods hover greedy ippo mrlmn energy periodic event memory online \
  --models results/check --selector results/check/selector/selector.pt \
  --provider rule --out results/comparison
python -m relay.report results/comparison results/check/energy --plot --out results/figures
```

|方法|差异|
|---|---|
|hover / greedy|悬停或单机反事实同步贪心，只看当前艇位置和海况|
|ippo / mrlmn / energy|分别加载对应低层模型，部署期间均无外部规划器|
|periodic|energy 权重与冻结选择器，每 30 步尝试刷新|
|event|改用事件触发，关闭记忆，冻结选择器|
|memory|加入最多 3 条已结束的相似历史，选择器冻结|
|online|在 memory 基础上启用高层 Actor 和 Critic 的更新|

在相同场景下成对运行各方法。单次 `run` 共享同一外生轨迹，控制器不读取未来海况、故障和艇位置。每个测试种子重置低层与高层的随机采样流。命令中的种子每个重复递增一次。为各独立训练种子分别设置训练目录，再将多个评估目录一起传给 `python -m relay.report 目录1 目录2 --out 汇总目录`。应保持各组训练计划一致，测试时使用共同的外生扰动与测试种子。

**问题一，是否更有效地预警。** 用相同检查点和种子重复 event 或 online，加 `--battery-trigger` 并另设目录。唯一改变的是风险触发器由拓扑风险改用剩余续航紧迫度。后者为 exp(−L/90)，前者将它乘以移除节点造成的覆盖损失。由于乘数不超过 1，相同门限和同一轨迹下拓扑风险不会先越线。重点比较无影响节点占用的预警时隙、实际请求数、接替率和失联艇秒。可由 slots.csv 中的 urgency 与 removed 逐机复核。比较不同门限时保持匹配的预警预算。

**问题二，调用时机是否改善结果。** 看 event − periodic 的累计失联艇秒和请求数。触发器看波高变化、关键机风险、覆盖下降、100 m 网格上的艇分布总变差及近期奖励下降，设有冷却、迟滞、强制刷新和单一在途请求。每回合调用上限与实际次数分别记录。无合格目标机、控制信道中断、请求未完成或预算耗尽都会阻止调用。若两组实际请求次数不同，应在验证集调节固定周期后补做近似等实耗对照。

**问题三，反馈学习是否改善结果。** 依次看 memory − event、online − memory。检索只使用调用当时已结算的区间，按电量分位、海况、覆盖、风险、剩余时长与艇位置分布摘要的欧氏距离选取。真实模型接收历史状态、目标、回报与覆盖。rule 对照不使用检索内容。检查每条记录的有效候选数和选择概率，不能把选择器更新次数视作模型效果。

## 3. 输入与场景

默认 [maritime.json](maritime.json) 采用 240 个 5 s 时隙，8 架 UAV、12 艘 USV、1 艘指挥舰。距离 m、功率 W、能量 J、线性增益、SNR 门限 dB。配置 `epsilon` 依次为实部和虚部，固定为 70 − 40j。波高为均方根值，单位 m。参数未经海试标定。可用 `--config` 指定另一份完整配置。改变观测维数后须重新训练。

|场景|默认变化，时隙从 1 起|
|---|---|
|S0|静止艇、波高 0.20。两档静态核对请用 static|
|S1|0.20，簇内同速，初始速度 1–3 m/s，航向由种子给出|
|S2|第 71 步 0.20 → 0.60，第 171 步回到 0.20|
|S3|固定 0.60，U1 初始 60% 电量|
|S4|固定 0.60，第 121 步强制 U1 退出|
|S5|第 81 步起上方艇簇沿 y 正向以 5 m/s 运行 80 步|
|S6|S2 的海况，U1 初始 60%，第 101 步起上方艇簇转向|
|S7|0.35 与 0.80 的留出海况、位置扰动。可传入 --outage 开始步 结束步模拟控制信道中断，两个端点都包含|

S2–S4 默认静止艇以分离故障原因。加 `--randomize` 后，除静态 S0 外，每艇在初始位置上各轴扰动 ±200 m，簇按种子运动，S1 保持初始航向，其他场景每 60 步重新采样速度与航向。预设突变时刻前后平移 10–20 步。越界做镜面反射。中断时屏蔽网络共享摘要和教师指导，假定本机链路测量与近邻安全感知仍可用。S7 中未指定的丢失时段不自行补造。

**外部数据**　传 `--trace 文件.json` 可替代合成输入。文件含 boats [T,M,3]、wave [T]、energy [U] 初始焦耳数，可选布尔 failed [T,U]、outage [T]。掉机按永久退出处理。固定参数、初始 UAV 和指挥舰坐标仍由配置给出。单次外部评估仅允许一个场景标签和一次重复。记录 source=external 只表示用户给定输入，不表示经过测量或校准。

## 4. 输出与解释

- settings.json 保存输入配置、非密钥命令行选项及软件版本。summary.csv 逐组记录来源、种子、轨迹指纹、检查点标识与指标。每个场景 / 种子 / 方法目录分别保存 slots.csv 和 events.jsonl。数组是 JSON，机号从 0 起，owner = −1 表示断连，parent ≥ U 表示指挥舰索引加 U，parent = −1 表示无路径。
- coverage 为全部艇连通率，mbps 为含断连零值的平均最高合格接入速率，bottleneck_mbps 为所选路径最小链路速率的平均值。两者均未实现多业务竞争、排队与调度，不能当作实际送达吞吐量。eta 以全部初始 UAV 数量为分母。worst 为每时隙单点移除后的最小覆盖再取时间平均。
- P2 使用覆盖率 + 1e−8 × 平均 bit/s + 0.25 × 可用机比例 − 10 × 平均单机耗能 / 额定电量。每步按时隙初的连接情况计服务和通信费用，再执行移动并更新电量。主实验固定占空比。低电量或失效节点退出移动与服务，保留位置作避障，并继续按悬停近似扣费到零。cost_j 含此项，active_cost_j 只计退出前的能耗。不包含返航或回收模型。
- loss_boat_seconds 累加所有断连艇的时间。first_failure_s 为首次节点失效时间。lifetime_s 是首次连续 3 步覆盖低于 90% 的起点。recovery_s 在 U1 退出后找连续 3 步覆盖至少 90% 的起点，持续在线计 0，未恢复则留空并设 recovery_censored。handover 检查 U1 退出前连续 3 步移除它后是否仍有至少 90% 覆盖。无相应失效时这些事件指标允许为空。warning_lead_s、battery_lead_s 分别对应 U1 的两类预警提前量。
- requests 为规划请求次数，规则对照同样计数。tokens 缺报时留空。运行时默认通过离散事件模拟 2 步延迟，超过 6 步丢弃。真实 HTTP 调用在墙钟上同步执行，仿真中到期前仍由旧目标或自主策略控制。`--measured` 用真实接口等待时间向上取整换成延迟步数，未含外部机载系统的真实传输与执行开销。feedback 中的 start 和 end 为实际生效区间，等待期不向新方案记功。
- paired.csv 逐指标记录前一组减后一组的均值，按训练种子等权。单个训练种子不报告置信区间。多种子按训练种子和组内配对测试轨迹两层重采样 2,000 次，取 2.5% 和 97.5% 分位。建议正式实验至少 5 个独立训练种子，各 30 条配对测试轨迹，训练、调参与测试严格分离。
