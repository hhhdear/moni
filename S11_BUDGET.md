# S11 推理预算对照实验

检验 Prompt 中的预算要求能否改变实际推理量、减少截断，并在考虑响应延迟后改善中继服务。固定 GLM-5.3-Flash、温度 0.2，使用仓库中 `results/s11_eval_1001_1030` 的 30 个首轮决策快照。只读原始请求消息，所有组均重新请求。每个种子内随机排列 7 组 × low/high/max 三档，默认每个条件一次，共 630 次。每组每档有 30 个配对样本。这是固定快照实验，未覆盖整段任务的连续多次更新。

|组|请求 max_tokens|系统提示中的推理目标|
|---|---:|---:|
|B0|8192|无|
|B1|省略，由平台决定|无|
|B2|32768|无|
|B3|32768|1000|
|B4|32768|2000|
|B5|32768|4000|
|B6|32768|8000|

B0、B1、B2 比较接口上限。B3–B6 与 B2 相比只在系统提示末尾加一句 `Target at most N reasoning tokens before returning the JSON.`。目标可能被忽略，需用实际 reasoning_tokens 验证。接口上限可能同时包含推理和正文。B1 仍受平台限制，费用和有效上限未知。

## 本机采集

在仓库根目录使用已有仿真 Python 环境和本机 TONGJI_API_KEY。采集不加载训练权重。先检查计划，再用第一个种子检验平台是否支持省略上限和 32768。

```powershell
python s11_budget.py
python s11_budget.py --live --max-calls 21
Import-Csv results/s11_budget_v1/requests.csv | Format-Table group,level,status,seconds,reasoning_tokens,within_soft
```

确认接口可用后执行完整实验。也可直接执行下方命令。每次真实调用可能消耗额度，630 是该目录的累计请求上限，包含之前的 21 次。

```powershell
python s11_budget.py --live --max-calls 630
```

- 中断后重跑同一命令。只运行一个进程。每次调用前写入 .reserved，完成后保存 JSON。仅有 .reserved 的任务记为 unknown，占用预算且不会自动重发。不要手动删除标记。
- 默认串行，间隔 1 秒，网络超时参数 300 秒。HTTP 或传输错误会停止，检查 requests.csv 后再决定是否继续。已有失败记录不重试。若平台明确拒绝 32768，另开目录重新对照，例如追加 `--large 16384 --out results/s11_budget_16k`。若拒绝省略上限，可另开目录追加 `--groups B0 B2 B3 B4 B5 B6 --out results/s11_budget_no_b1`。不同设计分开分析。
- 结果中保留请求摘要、使用量、时延和结构化路径，不保存密钥及推理原文。Windows 占用 CSV 时会写入 .latest.csv，关闭文件后重跑原命令可重新汇总。

## 上传和离线回放

请上传整个采集目录，回放需要 settings.json 和各个种子的 JSON。

```powershell
git add -f results/s11_budget_v1
git commit -m "Collect S11 reasoning budget trials"
git push
```

以下步骤可交给云端，无需 API。使用种子 11、8 回合的 CFPPO 权重目录。回放核对快照和本地基线逐时隙动作、达标数、失联数，若不一致会停止。历史验证模式还核对原筛选器逐时隙结果。

```powershell
python s11_budget_replay.py --batch results/s11_budget_v1 --models results/s11_test
python s11_budget_replay.py --history --models results/s11_test --seeds 1001 1002 1007
```

- 采集 requests.csv 逐次记录，summary.csv 按组和档位统计。ok 仅表示存在格式合法的路径。soft_rate 在有推理计数的样本上计算，含截断。ok_soft_rate 仅统计其中格式合格的样本。缺报留空。unknown 计入采集记录但不计为成功。
- 回放默认输出到 results/budget_replay 下的新时间目录。每条回复分别运行 original 和 multi，使用请求耗时向上取整到仿真时隙，等待期间由本地控制器执行。筛选与回放的计算耗时单列，未加入仿真延迟。超时、截断、无有效路径或拒绝时回退本地。未发送及状态未知的记录进入 missing.csv，排除在回放之外。
- paired.csv 中 delta_met 和 delta_lost 分别为相对本地控制器的达标艇秒和失联艇秒变化，前者越大越好，后者越小越好。summary.csv 中 accepted_rate 为全部已回放请求的采纳率，accepted_given_ok 只看有效回复。每千 token 收益使用全组变化总和除以全组总 token 数再乘 1000，缺报时留空。两个筛选器共享同一批请求，勿重复计算费用。
- 比较时在同一档位、同一筛选器下按种子和重复编号配对。先看截断和延迟，再看真实采纳、达标与失联。历史种子已用于探索，选定预算策略后应使用独立种子验证。
