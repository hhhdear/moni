# S11 真实 LLM 角色选择小规模验证

在仓库根目录使用原 Python 环境。依赖见 requirements.txt。使用本地环境变量 TONGJI_API_KEY 和同济平台 https://agi.tongji.edu.cn/v1/chat/completions。请勿将密钥写进命令、文件或提交记录。已包含 15 个冻结快照和候选评分表，无需训练、模型权重、云端缓存或重新仿真。

## 运行

```powershell
python final_llm.py --live --max-calls 45
```

只检查输入或从缓存重建报告可执行 `python final_llm.py`。默认 GLM-5.3-Flash，温度 0.2，max_tokens 4096（含推理），HTTP 超时参数 120 秒，串行发送一次，不重试。真实调用可能消耗服务额度。可先用 `--live --max-calls 3` 跑第一个三档组，之后改为 45 补齐。模型、超时或输出上限如需改变，请指定新目录并单独分析。

同一目录只运行一份。上限按目录累计，失败和中断也占一次。继续运行使用原命令。每次发送前独占创建 .reserved，响应后原子保存 JSON。仅有占位文件时视为未知，不重复扣费，计回退并标记报告不完整。HTTP 错误和网络错误会暂停新增请求，处理连接后原命令继续其余任务。超时、截断和格式错误保留失败，不补采。请勿删除请求记录。Excel 占用 CSV 时可关闭后执行离线命令重新汇总。

## 数据与评分

选取上一轮 T2–T6 按编号最前的三个环境 3401、3402、3403，分别对应训练种子 11、31、51。三档在各快照内轮换请求次序，每档每个快照只取一次。模型仅收到时隙和候选可见信息，包括机动、位置、能量、当前条件下末端直达舰 SINR、覆盖贡献和 10/60/120 步预测。benchmarks/topology_v1/pilot_inputs.json 不含真实未来结果。candidates.csv 只用于本地计分。每次仅决定首架中继，从原分支缓存读取整回合表现，后续执行重复重连。

选档先于模型请求。Repeat、最大电量、最大 SINR 和三个窗口共六票。全票一致走本地。五票一致用 low。两架分票且最高不足五票用 high。三架及以上分票用 max。该启发式规则未训练，选档分布为本地 6、low 7、high 1、max 1。adaptive 复用相应档的记录，不增加费用。其调用次数及 token 是模拟单独部署时的用量，不能加到实际请求总数中。

仅在返回合法候选编号且耗时不超过 10 秒时采用回复，否则执行 Repeat。该时限来自原 2 步指导延迟，HTTP 超时是独立参数。耗时只含接口请求和解析，不含预计算。迟到的有效建议保留在 proposed 列，不能算作实际收益。平台是否实际遵从 reasoning_effort 需结合返回用量判断。

## 输出

默认目录 results/final_llm_v1，受 Git 忽略规则保护。

- requests.csv 记录 45 个计划位置、实际状态、回复、延迟及各项 token。pending 尚未发送，unknown 表示中断后结果未知，空白用量表示平台未报告。
- paired.csv 只纳入三档均已尝试的快照。每组含 Repeat、sinr、60、low、high、max、adaptive。delta 相对 Repeat，达标率为百分点，失联为艇秒，能量为 kJ。
- summary.csv 提供七种策略均值。ok 为有效回复数，timely 为按时有效数，fallback 为请求后回退数，changed 为相对 Repeat 真正更换中继次数。P50/P95 按有耗时记录的请求计算，包含失败。known_total_tokens 只累加已知用量。
- progress.json 的 complete 表示无待发或未知请求，不保证回复成功。完整时 paired_snapshots 为 15，paired.csv 有 105 条记录。需要分享时只提交上述三张表和进度文件。

本轮用真实请求评估冻结候选的时限回放。三个环境在上轮已经分析过，结果用于探索性验证，不能独立证明新拓扑泛化、在线闭环性能或策略收敛。
