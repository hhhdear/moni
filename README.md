# 远海能量受限多跳回传仿真

Python 3.10+，仅用标准库。在项目目录运行

```bash
python3 -m unittest -v
python3 simulate.py --config scenario.json --out results
```

终端给出各指标的时间平均值。hover.csv 为固定悬停，greedy.csv 为滚动搜索。每行一个时隙，数组按配置中的节点顺序排列，支持 JSON 解析。

- coverage 为连通艇比例，usv_bps 为各艇最高合格接入速率，mean_bps 含断连艇的零值。依原文第 4 节，不计多跳瓶颈和资源竞争。
- uav 为时隙起点三维位置，hops 为至任意指挥舰的最少跳数，0 表示不可用。eta 为接入指挥舰的 UAV 比例。
- start_j 和 end_j 为电量，mean_cost_j 为单机平均耗能。objective 的时间均值为 P2。weights 依次对应 κ1、κ2、κ3，速率单位为 bit/s。

## 模型与补充假设

scenario.json 为演示参数，未做实测标定。位置用米，dt 用秒。ships 固定，usv 按一一对应的水平 velocity (m/s) 匀速运动。waves 为逐时隙循环的均方根波高 (m)。可增减三类节点，每类至少保留一个。

1. link 对所有链路使用复数双径、菲涅尔系数及 Ament 衰减。epsilon 按实部、虚部配置。仅艇到机使用 a、b 和 loss_db（LoS、NLoS）加权。fc 和 bandwidth 用 Hz，增益为线性值，功率用 W，噪声由 dBm 转为 W。threshold_db 转为线性门限后比较。
2. network 从所有指挥舰反向搜索，只允许电量严格大于 critical 的飞机参与。evaluate 使用时隙开始状态，transition 在时隙结束扣费。
3. 单机消耗为 hover_w × dt + joule_per_m × 位移，已联网飞机另计 tx_uav × duty × dt。扣费上限为剩余电量。临界及以下停止移动和中继，继续扣悬停能耗至零。耗尽后位置仅作占位，未模拟返航和降落。
4. plan 逐机比较原地及沿三轴正负方向移动 step 米的候选，以下一时隙前三项收益减当前能耗惩罚选优。已知下一步海况与艇位置，末时隙悬停。检查 lower、upper 和时隙端点安全距离 safe。该启发式不保证 P2 全局最优，也不检查时隙内连续航迹碰撞。

默认 120 时隙下，悬停和搜索的 P2 分别约为 1.674906 和 2.032757。可将 slots 增至 160 观察电量不足后的掉线。
