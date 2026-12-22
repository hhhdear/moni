# S11 的 QIPPO 与 CFPPO 在线对照

可选的 [A3 负载均衡与 A6-H1 提前接替](ABLATION.md#接入在线实验) 已接入 CFPPO 在线对照。下文未加 `--cf-executor` 的命令仍使用原版底层。

## P2 和吞吐达标率衡量什么

`objective` 是原模型优化问题 P2 的目标值，越大越好，允许超过 1。按 [默认配置](maritime.json)，对 8 架无人机和 240 个时隙取平均后，可从 `summary.csv` 重算：

```text
P2 = coverage + 0.01 × mbps + 0.25 × eta − 10 × cost_j / (8 × 240 × 210000)
```

- `coverage` 是有连舰路径的艇时隙占比。`mbps` 是共享回传前的艇到机平均接入速率，未覆盖艇计零。
- `eta` 是能直连或多跳连舰的无人机比例。`cost_j` 是全机队累计能耗，210000 J 是单机电池容量。
- `qos_met` 按共享回传后的可用速率判定。S11 的合成需求约为每艇 6.703 Mbit/s，12 艘艇共计 2880 个艇时隙。`qos_fill` 是每个艇时隙的可用速率除以需求、上限截为 1 后的平均值。计算见 [链路模型](relay/radio.py)、[共享容量](relay/qos.py) 和 [时隙指标](relay/world.py)。

例如评估种子 300、训练种子 11 时，CFPPO 的 P2 约为 0.80174 + 0.73354 + 0.19505 − 0.03459 = 1.69574，达标率 43.09%。同一轨迹的 Greedy 平均接入速率有 80.94 Mbit/s，分摊回传后平均只有 3.42 Mbit/s，实际达标率为 0，P2 却达到 1.7781。评估吞吐保障时先看达标率，再核对 `shortfall_mbit`、覆盖和能耗。

## 复用已有权重，只评估 S11

在仓库根目录执行。示例假定先前用 `relay.stress --out results/s11_test --train-seeds 11` 生成了 `models11/qippo/qippo.pt` 和 `models11/cfppo/cfppo.pt`。若目录不同，请替换 `--models`。也支持直接放在该目录下的同名文件。

### 首次使用

```powershell
python run_s0_all.py --scenario S11 --randomize --seed 300 --low-kind both --models results/s11_test/models11 --train-selector --mix-schedule constant --provider rule --out results/s11_qos_rule
```

`--train-selector` 仅训练高层选择器，默认用本地规则在 S9、S10、S6、S3 各训练一回合，起始种子 25。两个选择器分别保存在模型目录的 `selector-qippo/selector.pt` 和 `selector-cfppo/selector.pt`。已有选择器时去掉该参数，程序会校验模型类型和低层文件哈希。若尚未训练低层，可换一个空的模型目录，将 `--train-selector` 换成 `--train --train-episodes 8`。此时低层和高层均训练 8 回合，与下面 4 回合选择器的试跑有别。

### 使用本地已配置的同济接口

仅在接受调用预算后运行。程序从环境变量 [TONGJI_API_KEY](README.md#同济平台接入) 读取密钥。`--model` 只填平台提供的模型 ID，示例名称请按账号可用模型替换。下面的 64 是一次完整评估的调用次数上限示例。若跳过上面的本地试跑且尚无选择器，在本命令中加 `--train-selector`。

```powershell
python run_s0_all.py --scenario S11 --randomize --seed 300 --low-kind both --models results/s11_test/models11 --mix-schedule constant --provider tongji --model "DeepSeek-V4.1-Flash" --max-calls 64 --plot
```

- `both` 分开运行两组，每组含自主基线、`periodic`、`event`、`memory`、`online`。单独运行时改为 `--low-kind cfppo` 或 `--low-kind qippo`。两组均无需原 IPPO 权重。与压力测试一致，默认低层取最大概率动作，高层按策略采样。
- 默认每个在线方法每条轨迹最多请求 8 次。两组平分总上限，奇数向下取整。一次评估两组上限为 2 × 4 × 8 = 64，单组上限为 32。若调低预算，下一次请求会在超过上限前终止实验。增加 `--repeats` 时按预算决定是否相应提高总上限。默认模拟延迟 2 个时隙，实测延迟加 `--measured`。
- 省略 `--out` 会自动新建 `results/s11-all-时间戳/`。在输出目录下分别查看 `cfppo/summary.csv`、`qippo/summary.csv` 及各自的 `report/paired.csv`。只运行一种底座时直接在输出目录下查看。可加 `--plot` 绘图。
- 判断整体效果，对照 `online-cfppo` 或 `online-qippo`。判断在线学习的额外贡献，对照 `online-memory`。例如 `qos_met` 的差值乘以 100 得到达标率相差的百分点。还应检查请求数、有效方案数、选择次数和更新次数。

### 接口出错后如何重跑

若两个选择器均已生成，保留原 `--models`，去掉 `--train-selector` 和 `--out`，用上面的命令重跑即可。每次命令的请求计数会重新开始。不要将已有权重的路径换成空目录。

若误把密钥传给 `--model`，请在平台撤销并更换密钥。旧版本可能已在终端输出和评估目录的 `settings.json` 中记录该参数，请勿上传含密钥的日志或设置。新版会在启动实验前拦截与环境变量一致或形似常见密钥的模型名。

## 指导如何生效

模型根据当前拓扑、每艇可用速率、吞吐需求、能量和动作约束提出目标位置。候选要通过安全间距、路径、能量和预计覆盖检查。高层选择器可选自主执行。若没有有效指导则使用原低层策略。

- **QIPPO** 对分配到目标的无人机分别混合合法动作概率，可多机同步移动。
- **CFPPO** 在路径验证和执行时都限制每时隙最多一架机移动。将逐机指导概率的乘积在合法联合动作中归一化，只重新分配全体悬停与受指导机移动的概率，保留未分配机的移动概率。指导与约束冲突时回退原分布。
- `--mix-schedule constant` 使有效指导的混合系数 β 保持 0.30。两种底座都不使用离线蒸馏项。低层与 LLM 权重固定，只有 `online` 在单次评估轨迹内更新选择器。选择器反馈和事件触发的近期奖励使用 `qos_score = P2 + 0.5 × (qos_met + qos_fill)`，没有吞吐需求时使用 P2。
- `guide_changed_slots` 记录同一状态下混合前后最高概率动作发生变化的时隙数。在采样模式下它不能代表实际采样动作改变次数。整条轨迹的收益需看配对结果。

## 合成 S11 本地验证

[50 行逐轨迹数据](benchmarks/synthetic_s11_rule_online.csv) 来自一个训练种子 11、低层 8 回合、高层 4 回合、评估种子 300–304。复现时给首次本地命令加 `--repeats 5`。所有指导均来自本地规则，真实 LLM 调用为零。

|方法|平均达标率|平均覆盖率|平均 P2|
|---|---:|---:|---:|
|CFPPO 自主|51.90%|82.60%|1.7868|
|CFPPO + online|30.75%|91.56%|1.9174|
|QIPPO 自主|2.97%|9.20%|0.1635|
|QIPPO + online|2.08%|36.42%|0.7113|

两种底座在本次规则指导下的平均覆盖率均上升，达标率均下降。规则规划器不读取历史提示，本批次的 event、memory、online 三组主指标相同。以上数据只能检验流程与指标差异。真实 LLM 的效果仍需在相同初始权重、相同轨迹、相同预算下独立评估，并增加训练种子。
