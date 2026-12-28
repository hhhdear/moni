# S11 推理强度实验与离线复核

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
