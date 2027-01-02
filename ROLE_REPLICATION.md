# 长期角色规划的小规模独立复核

在仓库根目录使用原 Python 环境与本机 TONGJI_API_KEY。沿用同济 GLM-5.3-Flash、low、温度 0.2、4096 token、HTTP 超时 120 秒和 10 秒生效期限。所有环境都是合成压力测试。无需训练或下载额外权重。

```powershell
python replicate_roles.py --live --max-calls 87
```

同一目录只运行一个进程。上限按目录累计，两阶段共用。仅跑 T7 可先填 9，再用 87 续跑。中断后原命令继续，已经占位但未保存回复的请求记为 unknown，不会重发。网络或 HTTP 异常可能暂停，检查接口后续跑。若 T7 无及时有效回复则停止，避免继续调用。不要删缓存或切换输出目录来续跑。无参数为离线自检。若 Excel 占用 CSV，关闭后执行 `python replicate_roles.py --report` 从本地记录重建表格，上传以正常文件名为准。

## 先看 T7

[任务日程与备用接替](RELAYCUE.md)沿用六个预计算场景和九次请求。查看 t7/switches.csv 和 summary.csv。检查同一对场景交换静默日程后模型是否调整备用机，再看 llm_notice 相对 llm_masked 的失联艇秒变化。llm_boundary 和 llm_reactive 复用相同选择以检验执行时机。calendar 获得相同日程。超时回退也计入结果。此项是单次二选一诊断，不能解释为八机连续分工的收益。

## 再看 T5/T6

[原全机群机制](FLEET_UPDATE.md)保持冻结。环境种子 3701、3702、3703 分别配训练种子 11、31、51，各跑 T5 和 T6。三个 LLM 组共享每条轨迹的首轮回复，后续沿各自状态更新，每条最多 13 次独立请求。共 18 条在线轨迹，最多 78 次。不能将各方法 calls 相加作为账单，实际占用见 requests.csv。

云端已算好 36 条无 API 对照，保存在 benchmarks/replication_v1/controls.json。可用 `python fleet_controls.py` 在空目录默认路径 results/control_check 独立复算。hover 为悬停，greedy 为原环境贪心，cfppo 为冻结的 A6-H1 执行器且未额外调用失联搜索。repeat 和 sinr2 共享相同底层，分别使用单机重连和最多双机的候选末端直达舰 SINR 排序。rule_event 使用同一角色空间、执行器和触发逻辑。规则分工模拟相同的两步交付等待。

- 主指标为累计失联艇秒，越低越好。同步报告达标率、全艇失联秒、能耗和请求开销。summary.csv 按轨迹均值汇总。
- paired.csv 为 llm_event 减各对照。优先看 rule_event 检验角色生成方式，llm_periodic 检验更新方式，llm_once 检验重规划。和 cfppo 的差异包含重连机制，不能全部归因于 LLM。
- sensitivity.csv 先在同一环境种子内平均两种拓扑，再统计失联胜平负与每次去掉一个种子后的均值范围。若均值为负但 leave_one_out_max 非负，优势依赖样本。三个配对种子无法支持显著性或训练随机性独立推断。
- progress.json 中 complete 表示记录齐全且无未知请求，仍需结合 timely、updates.csv 的 applied 检查实际生效。不要删除超时或负收益样本。

## 上传复核数据

```powershell
git add -f -- 'results/role_replication_v1/*/*.csv' 'results/role_replication_v1/*/settings.json' 'results/role_replication_v1/*/progress.json'
git commit -m "Upload paired role replication results"
git push origin codex/s11-interference
```

保留本地 cache、requests 和轨迹 JSON 供续跑。避免上传密钥和原始请求。
