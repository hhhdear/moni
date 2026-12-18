# 远海多跳中继仿真与在线重规划

本项目用 8 架 UAV、12 艘 USV 和 1 艘指挥舰检验三个问题。关键中继能否在失效前完成接替？相同调用预算下，事件触发比周期刷新少损失多少艇秒？在相同初始模型下，历史经验和在线选择器更新分别带来多少收益？

**默认只使用合成场景，不发网络请求。** 本地规则搜索用于验证程序和作为对照。任何使用规则教师、短训练或单个随机种子的结果都不能用于宣称真实大模型取得提升。实际接入需要自己在运行时指定同济平台模型和调用上限。

## 本地复现

建议使用 Python 3.11 或 3.12。在仓库根目录运行，示例使用 Linux 或 macOS 的 Bash。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m relay static
python -m relay.demo --plot
```

Windows PowerShell 激活命令为 `.\.venv\Scripts\Activate.ps1`。仅用 CPU 时可以先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装 CPU 版 torch，再安装剩余依赖。当前实验用 CPU，每个进程使用一个 PyTorch 线程。

- `static` 打印两个波高下各机至舰 SNR、跳数和逐个移除后的覆盖率。默认坐标下，波高 0.2 m 和 0.6 m 时 12 艘艇都可连接。单独移除 U1 后分别剩 12 艘和 0 艘。该验证不依赖神经网络。
- `relay.demo` 依次训练 3 组低层网络与 1 组高层选择器，每组各 4 回合。用独立测试种子在 S1、S3、S4、S6 运行 9 种方法，共 36 个评估回合。它强制使用本地规则对照，即使机器上已有密钥也不会请求同济服务。
- 查看 `results/demo/eval/summary.csv` 和 `results/demo/report/paired.csv`。带 `--plot` 时，报告目录内生成各场景热图、失联艇秒对照、各机三维轨迹、能量曲线与训练曲线。再次运行请加 `--out results/demo2` 选择空目录。
- [实验操作手册](EXPERIMENTS.md) 列出了各训练阶段、S0–S7、外部轨迹、对照实验、数据字段、统计方法和复现限制。原有四机算例仍可用 `python simulate.py --config scenario.json --out results/legacy` 运行，仅依赖标准库。

## 同济平台的密钥放在哪里

密钥仅放在运行 Python 的进程环境变量 **TONGJI_API_KEY**。在已激活虚拟环境的 Bash 终端中，按以下步骤输入自己的密钥、模型 ID 和本次调用次数上限。输入密钥时终端不会回显。不要写进源码、配置、命令行参数或 Git。

```bash
read -rsp 'Tongji API Key: ' TONGJI_API_KEY
echo
export TONGJI_API_KEY
read -rp 'Model ID: ' MODEL
read -rp 'Maximum requests per process: ' LIMIT
```

在服务器或云端运行时，通过该运行环境的密钥管理功能注入同名变量，确认运行阶段可以读取。代码不自动读取 .env 文件。结束后可执行 `unset TONGJI_API_KEY`。

**以下命令会产生真实请求。** 适配器按照 OpenAI 兼容的 Chat Completions 协议，对用户提供的基址拼接 `https://agi.tongji.edu.cn/v1/chat/completions`，使用 Bearer 鉴权。仓库未预设模型 ID。提交时仅在本地验证了协议格式，未向该站发出请求。先确认平台文档和授权，再决定是否单独用 1 次预算检查接口。

```bash
python -m relay probe --model "$MODEL" --max-calls 1
```

探测使用固定 S0 合成状态，报告解析状态、候选数、验证通过数和平台返回的 token 数。若要在本地演示的检查点上测试真实提案，可以运行下列命令。此时低层和选择器仍由规则教师预训练，结果是混合实验。

```bash
python -m relay run --scenarios S6 --methods online --seed 300 \
  --models results/demo --selector results/demo/selector/selector.pt \
  --provider tongji --model "$MODEL" --max-calls "$LIMIT" --out results/tongji-test
```

- 调用上限按**每条命令的整个进程**计算，包含所有方法、场景和回合。每次新启动命令会重新计数。探测单独消耗一次。上限是请求数，不限制平台实际资费。需要再发一次请求却已达上限时停止该实验，已完成的回合保留。代码没有自动重试。
- 同济模式会向平台发送位置、业务状态、风险及所选历史摘要，使用外部数据前需确认传输授权。程序拒绝 HTTP 重定向。运行目录可含位置、候选方案和模型权重，不应公开上传。
- `--provider rule` 使用确定性几何搜索，不读取历史记忆。若 `event` 与 `memory` 在此模式得到相同结果，这是预期行为。真实模型对检索内容的反应需单独验证。
- `--provider replay --model "$MODEL" --replay 路径/events.jsonl` 仅回放已有同济响应。模型、提示、状态、历史组成的请求哈希必须完全匹配，缺失立即报错，不会转到线上请求或捏造响应。重复相同请求若产生不同结果，当前字典以最后一条为准。

## 代码结构

|文件|用途|
|---|---|
|[maritime.json](maritime.json)|海上实验参数和网络训练参数。固定海水复相对介电常数 [70, −40]|
|[scenarios.py](relay/scenarios.py)、[radio.py](relay/radio.py)|外生轨迹、双径信道、路径选择与节点移除|
|[world.py](relay/world.py)|动作约束、能量状态、P2、风险与训练监督|
|[learning.py](relay/learning.py)|独立 PPO、GAE、掩码混合分布、半马尔可夫高层选择器|
|[plans.py](relay/plans.py)、[online.py](relay/online.py)|匈牙利分配、可达性检查、事件、历史检索与反馈归属|
|[provider.py](relay/provider.py)|同济、回放和显式规则对照|
|[experiment.py](relay/experiment.py)、[report.py](relay/report.py)|控制循环、失效和恢复指标、配对统计与绘图|

方法参照 Xu 等的 [Scalable UAV Multi-Hop Networking via Multi-Agent Reinforcement Learning With Large Language Models](https://doi.org/10.1109/TMC.2026.3669346) 第 IV 节。这里的 MRLMN 是面向共同海上环境的适配实现，采用统一信道、动作与安全条件。尚未做原论文陆地实验的数值复现。
