# 正式实验 v1

## 本机一条命令

在原环境使用 Python 3.10+ 和 requirements.txt。沿用本机 TONGJI_API_KEY，同济 GLM-5.3-Flash，low，温度 0.2，4096 输出 token，HTTP 超时 120 秒，10 秒生效期限。不要上传凭据。

```powershell
git switch codex/s11-interference
git pull --ff-only origin codex/s11-interference
python formal_run.py --live --max-calls 870
```

不加参数仅预检。若想分批可先给 90，之后改成 870。都是同一个目录的累计上限。先运行 T7 共 90 次，然后 T5 和 T6 最多 780 次。三种更新策略共用首轮，后续各自闭环，按独立请求记账。每组至多 1+6+6 次，不自动重试。保持单进程，关闭占用结果文件的 Excel。正常中断后用原命令继续。每次请求前会写入占位，若进程在接收期间中断，未知请求不重发，保留回退，并标为不完整。不要删缓存。HTTP 和传输异常会暂停，角色错误和超时保留在样本中。运行期间避免更新依赖、脚本或换目录。

结果在 results/formal_v1。progress.json 的 complete 指采集记录齐全且无未知请求。timely 为及时且有效，实际应用见 updates.csv 的 applied。必要时在原机使用 python formal_run.py --report 重建采集表格。对照表齐备时自动生成 analysis。也可单独执行 python formal_analysis.py，完全离线，通过可分享的顶层结果文件复算。

## 上传结果

```powershell
git add -f -- results/formal_v1/settings.json results/formal_v1/progress.json results/formal_v1/notices.csv results/formal_v1/requests.csv results/formal_v1/online.csv results/formal_v1/updates.csv
git commit -m "Upload formal paired role study"
git push origin codex/s11-interference
```

如果远端已有新的对照表提交，可在本地提交完成后运行 git pull --rebase origin codex/s11-interference 再推送。不要上传缓存、原始请求、模型权重和密钥。

## 冻结实验方案

全部为合成 S11 压力测试。旧开发数据和小样本复核不计入正式样本。8 机、12 艇、1 舰，240 步，每步 5 秒，使用原固定介电常数和两倍临界移动干扰。沿用 [全机群机制](FLEET_UPDATE.md) 与 [接替机制](RELAYCUE.md)。两项实验分别报告。

- T5、T6 各 30 条轨迹，共用环境种子 4101 至 4130。每个种子配一个冻结训练种子，11、31、51 循环，各 10 个。三种 LLM 更新策略为一次、周期和事件，共 180 条在线轨迹。10 个离线对照为悬停、原环境贪心、单机重复重连、双机 Max-SINR、A6-H1 CFPPO、规则事件分工、IPPO、QIPPO、规则教师 MRLMN、MAPPO。共 780 条。不同方法的附加重连能力有差异，评估角色生成贡献优先比较 rule_event。
- T7 环境种子 4201 至 4230，每个种子交换两机静默日程，产生 60 个场景。每对共享一次遮蔽请求，另有两个带日程请求。模型只能看第 43 步的观测。离线穷举 480 条分支后按响应取值，10 种方法共 600 条评分，共用分支不能当成独立轨迹。日程规则作为同信息对照。延迟执行重放同一个选择。此项只测单次备用机选择。
- 主指标为全程失联艇秒。预先指定三个双侧对比，分别是 T7 的 llm_notice 对 llm_masked、T5/T6 的 llm_event 对 rule_event 及 llm_periodic。差值均为前者减后者，失联为负有利，达标率为正有利。同步报告能耗、达标率、全艇失联时长及调用成本。不得根据结果更换主指标。
- 每个种子先平均同一对的两个场景。按训练种子分层，在层内对环境种子做 10000 次有放回抽样，使用均值差百分位 95% 区间。对非平局种子的胜负做双侧精确符号检验，三个主检验用 Holm 校正。符号检验考察胜负方向，不检验均值。其他比较为探索性。固定三个训练检查点不支持对所有训练随机性外推。留一均值和分场景结果用于敏感性分析。
- analysis/summary.csv 为均值，contrasts.csv 为置信区间、胜平负和检验，pairs.csv 为配对差，costs.csv 为去重调用与耗时统计，fleet.csv 为全机群明细，t7/switches.csv 为角色切换。汇总的各方法调用数包含共享的首次回复，实际合计看 progress.json。

## 云端复算

本地真实调用无需训练。formal_inputs.py 分块缓存离线轨迹，--views-only 可只生成采集所需的 60 个观测。formal_learned.py 从 study_train.py 训练的 64 回合检查点读取 IPPO、QIPPO 与规则教师 MRLMN，并训练同样场景和回合数的 MAPPO。模型种子和文件摘要见 checkpoints.json。MAPPO 沿用 IPPO 的每机独立 actor、环境观测（含网络信息）、团队奖励和 PPO 更新，将价值网络改为读取拼接观测并广播同一团队价值。属于本仓库 CTDE 实现。MRLMN 为规则教师近似，不能标作原论文完整复现。训练 64 回合是固定预算，未据此声称收敛。
