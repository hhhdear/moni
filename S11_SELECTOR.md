# S11 推理档位选择实验

[30 条轨迹验证结果与复现](S11_EVAL30.md) 包含冻结规则、分事件表现和配对区间。

## 这次先固定哪些决策

开发数据使用 [7 条轨迹](results/s11_multiscale/20261229_104755_607223/summary.csv)。按种子整体留一，每次只用另 6 条轨迹拟合一层决策树。每个叶子最少 2 条，允许整棵树只选一个动作。训练用各候选策略在同一轨迹上的完整回放结果，预测只看首次触发时的状态。观测从两档相同的原始提示中提取，包括全艇失联、最大跳数、断开无人机数、最短剩余寿命、次优直连余量、需求满足度与波高。模型不能访问当前请求耗时、回复内容或未来收益。

通信效用取 relay/qos.py 中三项服务分数之和，即覆盖率 + 0.5 × 达标率 + 0.5 × 需求满足度，理论上限 2。训练按累计效用最大化，同分优先调用次数少的选择。真实请求延迟通过回放影响服务，能耗和 Token 单独报告。该指标没有包括原奖励中的其他项。所有时隙等权。每条任务包含 14400 艇秒。

- selector 在 local、Low、High 之间选择。hybrid 额外允许物理控制。两者均使用完整的首轮 multi 回放，包含截断、拒绝和回退。Max 只在两条开发轨迹有档案，因此留作新批次的固定对照。
- event_rule 是简单手工对照，失联用 recovery、过载用 Low。physical 在失联时用 recovery，过载时用 screened。
- 训练使用全部 7 条开发轨迹后，selector 的分割条件为最短剩余寿命不超过 67.5 个时隙时选 Low，否则选 High。hybrid 在失联时选 physical，过载时选 High。这是训练结果，不能解读为通信系统的物理临界值。新批次不再重新选特征、档位或阈值。

[开发集逐条结果](benchmarks/s11_selector_paired.csv)和[汇总](benchmarks/s11_selector_summary.csv)中，selector 留出效用 1.7122，hybrid 为 1.6984，固定 High 为 1.7244，event_rule 为 1.7217。开发案例参与过方法设计，暂时没有证据表明学习选择器优于固定档位。calls、tokens 是单独部署该策略的历史回放估算，不能合并作为账单。

## 新批次

S11 固定 1001–1030，不按结果挑选。预检得到 27 次过载和 3 次失联。使用原始 s11_llm_paths.py 的 run_seed 且 levels 为空，已在云端跑完 [本地控制及物理对照](benchmarks/s11_selector_controls.csv)。两者平均达标率 58.94% 和 66.79%，平均断连 467.67 和 26.83 艇秒。1019 的物理组多了 10 断连艇秒。该批次已查看基线，适合前瞻性验证档位选择，最终论文仍应留全新独立轨迹。云端权重文件摘要 f2518a4f…，上传的开发数据为 5647215c…，版本和文件摘要可能不同。正式比较以同批次本地对照为准。

在已有 TONGJI_API_KEY 的 PowerShell 窗口运行以下命令。保留每个档位一次首轮与至多一次反思，最多 180 次 API 请求，使用同一输出目录可复用已完成请求。首轮截断或不可解析时跳过修正。首次采集请用空目录，保留全部 JSON、CSV 与请求标记。遇到不确定的在途请求请核对平台记录，避免重复扣费。详见 [调用说明](S11_LLM_PATHS.md)。

```powershell
$seeds = 1001..1030
python s11_llm_paths.py --seeds @seeds --model GLM-5.3-Flash --levels low high max --reflect --live --max-calls 180 --max-tokens 8192 --timeout 120 --out results/s11_eval_1001_1030
```

完成后只需提交 results/s11_eval_1001_1030 这一目录。请勿上传 .env、凭证或模型文件。使用旧版单轮反馈提示是为了保持与开发档案可比；本批验证已有候选的多尺度筛选与反思停止，不检验向模型发送全新多尺度反馈的效果。

## 云端离线复核

以下操作不访问同济。第一条命令生成开发集留出结果。后续命令需要新批次采集完成。运行时应确认 30 个种子齐全，动作、提示及基准服务一致。新样本不进入训练。分组比较原始等待与等延迟结果，避免将延迟差异直接解释为推理能力。

```bash
python s11_selector.py
python s11_multiscale.py --batch results/s11_eval_1001_1030 --out results/s11_eval_replay
python s11_selector.py --batch results/s11_eval_1001_1030 --test results/s11_eval_replay/<时间戳>/summary.csv
```

如权重目录不同，第二条命令追加 --models 指定目录。选择器输出 paired.csv、summary.csv 和 rules.json。测试只接受与开发种子无重叠且每条有本地、物理、Low、High 结果的档案。Max 全部存在时也汇总。反思与等延迟对照在多尺度结果单独报告。新增预测开销尚未纳入时延。当前为离线策略学习验证，没有将选择器部署到在线 API 调用链。
