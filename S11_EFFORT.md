# S11 推理强度实验与离线复核

[多步动作规划与物理反馈实验](S11_LLM_PATHS.md) 支持同济平台三个推理档位的全程配对回放。

[S11 双出口物理搜索与离线试飞](S11_PHYSICS.md) 提供不调用大模型的局部配对对照。

在仓库根目录使用原仿真环境。默认权重为 `results/s11_test/models11/cfppo/cfppo.pt`，训练种子 11，共 8 回合。若路径不同，在命令后加 `--models "含 cfppo.pt 的目录"`。

## 已有 low 结果时直接离线回放

```powershell
python s11_effort_audit.py
```

默认只读 `results/effort_pilot` 下最新的含 `overload_low.json` 的日期目录。可用 `--run "原实验目录"` 指定其他一次运行。需要保留该目录中的 settings.json、summary.csv 和 overload_low.json。程序核对权重、请求状态与原结果，在 `results/effort_audit` 的新目录中写入 audit.csv、slots.csv 和 controls.json。无历史回复时可运行 `python s11_effort_audit.py --demo`。

- local 是纯本地控制。low 使用原候选集。candidate_1 至 candidate_3 逐个提供候选，仍需通过复核与采纳门槛。
- endpoint_met_estimate 是按回复到达时的观测估计的终点达标艇数。changed_steps 统计指导改变当下首选动作的次数。moves_after_wait 统计等待后实际发生机动的步数。
- multi_exit_s 统计有至少两个出口实际承载流量的秒数。met_boat_s 和 lost_boat_s 分别为达标与断连艇秒。delta_ 前缀表示相对 local 的增量。
- reference_split 是在合成轨迹 300 的第 55 步过载状态上通过离线搜索找到的诊断对照。第 5、6 架机的目标高度为 75、60 米，符合空域限制，超出提示推荐的高度集合。reference_90 仅把这两处高度改为 90 米。两组均为本地构造，不能计为大模型实验成果或泛化证据。

## 新建实验

默认离线，只用本地规则候选对照。输出写入 `results/effort_pilot`。

```powershell
python s11_effort_pilot.py
```

仅在已配置环境变量 `TONGJI_API_KEY` 且愿意消耗额度时运行以下命令。不要提交密钥。最多 3 次请求，不重试。

```powershell
python s11_effort_pilot.py --live --model GLM-5.3-Flash --states overload --max-tokens 8192 --max-calls 3
```

同一快照依次测试随机排序的 low、high、max。平台实际采用的推理强度仍需核实。请求耗时向上取整到 5 秒时隙。冻结 CFPPO 和 A6-H1，等待时执行本地控制，到达后按覆盖率、达标率和需求满足度依次选择，平局保留本地控制。观察请求后 60 步，包含等待。instant_ 列复用同一回复做零等待对照。截断与超时保留为失败记录。单次结果仅供诊断。

## 核对第 77 步的分流过程

```powershell
python s11_effort_links.py
```

专用于 [S11 种子 300 的审计档案](results/effort_audit/20261228_171753_628138)。使用原 CFPPO 权重恢复第 55 步，随后执行 slots.csv 已记录的动作，逐步核对服务、能耗与出口流量。默认要求权重摘要一致。若只有相同种子与训练回合的另一份权重，可显式使用 `--verify-trace`，仍须通过逐步核对。该模式仅验证已记录动作对应的轨迹。两种模式都不发网络请求。

新目录 `results/effort_links/时间戳` 中有四张表。无人机编号从 1 开始。

- links.csv 记录第 5 架机到舰、第 6 到第 5 架机、第 8 到第 3 架机的信噪比和出口分流。第 76 到 77 步，最后一条链路跨过 15 dB，reference_split 从 0+12 变为 6+6。
- heights.csv 在第 57 至 115 步分别固定当时的艇位、海况、寿命、水平位置和其余无人机高度，仅改变第 5、6 架机高度。每架取 60 至 300 米、间隔 15 米，重新计算路由和共享速率。每步 289 种组合，重复出现的布局不能当成独立样本。
- revert.csv 在 reference_split 第 77 步的布局中，每次只将一架移动过的无人机放回第 57 步位置。
- neighbors.csv 在同一布局上枚举动作掩码允许的所有单机非悬停动作，固定外部状态，计算改变位置后的达标艇数。

后三项都是静态诊断，不模拟移动过程或代价。合成对照在同一条开发轨迹上找到，不用于估计未见轨迹成功率。
