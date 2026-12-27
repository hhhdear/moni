"""S13。只在 S11 动作确定后做被动接收风险评估，不改变合法网络或策略观测。"""

import numpy as np

from .qos import fair_rates
from .radio import links, snr
from .routing import capacities, edge_capacity


def observer_snr(x, boats, wave, c, xyz):
    """单个海面观察点，接收端归一化到合法端同噪声、同增益。"""
    point = np.asarray(xyz, float)
    # 空海路径按互易信道计算仰角，发射功率来自无人机。海海用原双径模型。
    air = snr(point, x, wave, c, True, tx_w=c["tx_uav"])
    sea = snr(boats, point, wave, c, tx_w=c["tx_usv"])
    return air, sea


def critical_gain(w, xyz, tx, main, need):
    """参考路由上，首条承载边的保密余量耗尽时的等效接收增益倍率。"""
    air, sea = observer_snr(w.x, w.boats, w.wave, w.c, xyz)
    eve = np.r_[air[tx], sea]
    headroom = (1 + main) / np.exp2(need / w.c["bandwidth"]) - 1
    ratios = np.divide(headroom, eve, out=np.full_like(eve, np.inf), where=eve > 0)
    first = float(ratios.min())
    if first <= 0 or not np.isfinite(first):
        raise ValueError("参考树没有有效的正保密余量")
    return first


def confidential_rates(row, c, xyz, gains):
    """可信中继逐跳独立编码、单个不合并各跳观测的被动接收端。"""
    if c.get("cochannel"):
        raise ValueError("S13 只接受无外部干扰的 S11 航迹")
    gain = np.asarray(gains, float).reshape(-1, 1)
    if not np.isfinite(gain).all() or (gain < 0).any():
        raise ValueError("接收增益倍率必须非负且有限")
    x, boats, wave = row["uav"], row["usv"], row["wave_m"]
    ship, air, _ = links(x, boats, wave, c)
    capacity = edge_capacity(capacities(ship, air, c), row["parent"])
    e_air, e_sea = observer_snr(x, boats, wave, c, xyz)
    back = np.maximum(0, capacity - c["bandwidth"] * np.log2(1 + gain * e_air))
    access = np.maximum(
        0, row["rates_bps"] - c["bandwidth"] * np.log2(1 + gain * e_sea)
    )
    owner = np.broadcast_to(row["owner"], access.shape)
    parent = np.broadcast_to(row["parent"], back.shape)
    return fair_rates(owner, parent, access, back)


def audit(c, ref, rows, scales, method):
    """在同一时刻启用观察点。第一项为零增益一致性检验，末项为同规格接收机。"""
    gain0 = ref["critical_gain"]
    gains = [0.0, *[scale * gain0 for scale in scales], 1.0]
    demand = ref["demand_mbps"] * 1e6
    clean = np.array([r["shared_bps"] for r in rows])
    begin = ref["onset"] - 1
    rates = np.broadcast_to(
        clean[:, None, :], (len(rows), len(gains), clean.shape[1])
    ).copy()
    for t in range(begin, len(rows)):
        rates[t] = confidential_rates(rows[t], c, ref["xyz"], gains)
    if not np.allclose(rates[:, 0], clean, rtol=1e-10, atol=1e-5) or np.any(
        rates > clean[:, None] + 1e-5
    ):
        raise ValueError("保密速率与原始吞吐不一致")
    met = rates >= demand
    for i, g in enumerate(gains[1:], 1):
        yield {
            "scenario": "S13",
            "method": method,
            "setting": "critical_multiple" if i <= len(scales) else "matched",
            "scale": g / gain0,
            "gain": g,
            "qos_met": (clean >= demand).mean(),
            "secure_met": met[:, i].mean(),
            "post_met": (clean[begin:] >= demand).mean(),
            "post_secure_met": met[begin:, i].mean(),
            "post_secure_mbps": rates[begin:, i].mean() / 1e6,
            "post_security_gap": ((clean[begin:] >= demand) & ~met[begin:, i]).mean(),
        }
