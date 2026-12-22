"""场景均采用 SI 单位。所有外生扰动独立于控制器随机数。"""

import hashlib
import json
from pathlib import Path

import numpy as np

from .radio import network

NAMES = tuple(f"S{i}" for i in range(12))
PRESSURE = {"S9": "S5", "S10": "S7", "S11": "S8"}


def reference(c):
    """从默认初始几何和静水海况推导压力标尺，不使用测试轨迹。"""
    x, boats = np.array(c["uav"], float), np.array(c["usv"], float)
    net = network(x, boats, 0.2, dict(c, ship_loss_db=0.0), np.ones(len(x), bool), np.ones(len(x)))
    demand = net.rates.mean() / len(boats)
    margin = 10 * np.log10(net.ship.max()) - c["threshold_db"]
    return float(demand), float(max(0, margin))


def config(path=None):
    c = json.loads(
        Path(path or Path(__file__).resolve().parents[1] / "maritime.json").read_text(
            encoding="utf8"
        )
    )
    p = c["planner"]
    if not (0 < c["critical"] < c["capacity"] and 0 <= p["mix"] <= 1 and c["slots"] > 0):
        raise ValueError("检查电量、时长和混合系数")
    if (
        min(
            p["period"],
            p["teacher_period"],
            p["max_gap"],
            p["horizon"],
            p["grid"],
            p["decay"],
            p["timeout"],
        )
        <= 0
        or min(p["delay"], p["budget"]) < 0
    ):
        raise ValueError("无效的请求参数")
    timeout = p.get("http_timeout", 300)
    if type(timeout) not in (int, float) or not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("planner.http_timeout 必须为正且有限")
    for key, lower in (("http_retries", 0), ("max_tokens", 1)):
        if key in p and (type(p[key]) is not int or p[key] < lower):
            raise ValueError(f"planner.{key} 必须是至少为 {lower} 的整数")
    if c["critical"] < (c["hover_w"] + c["tx_uav"] * c["duty"]) * c["dt"]:
        raise ValueError("临界电量必须足以悬停一个时隙")
    if c["learning"].get("kd_schedule", "linear") not in ("constant", "linear") or p.get(
        "mix_schedule", "exp"
    ) not in ("exp", "constant"):
        raise ValueError("无效的蒸馏或指导系数计划")
    for key in ("demand_mbps", "ship_loss_db"):
        if key in c and not (np.isfinite(c[key]) and c[key] >= 0):
            raise ValueError(f"{key} 必须是非负有限数")
    return c


class Trace:
    """只向控制器公布当前切片。可选外部 JSON 完整替代合成数据。"""

    def __init__(self, c, scenario, seed, randomize=False, trace=None):
        n = c["slots"]
        self.name = scenario
        self.source = "synthetic"
        # 外部输入仅使用显式指定的业务量/衰减，场景标签不改变物理条件。
        demand, loss = reference(c) if scenario in PRESSURE and not trace else (0.0, 0.0)
        self.demand_bps = (
            c["demand_mbps"] * 1e6
            if "demand_mbps" in c
            else demand
            if scenario in ("S9", "S11")
            else 0.0
        )
        self.ship_loss_db = c.get("ship_loss_db", loss if scenario == "S10" else 0.0)
        scenario = PRESSURE.get(scenario, scenario)
        self.boats = np.tile(np.array(c["usv"], float), (n, 1, 1))
        self.wave = np.full(n, 0.2)
        self.outage = np.zeros(n, bool)
        self.failed = np.zeros((n, len(c["uav"])), bool)
        self.energy = np.full(len(c["uav"]), float(c["capacity"]))
        if trace:
            data = json.loads(Path(trace).read_text(encoding="utf8"))
            self.source = "external"
            for key in ("boats", "wave", "energy", "outage", "failed"):
                if key in ("outage", "failed") and key not in data:
                    continue
                old = getattr(self, key)
                arr = np.asarray(data[key], dtype=old.dtype)
                if arr.shape != old.shape or not np.isfinite(arr).all():
                    raise ValueError(f"{key} 应为 {old.shape} 的有限数组")
                setattr(self, key, arr)
            if (
                self.wave.min() < 0
                or self.energy.min() < 0
                or self.energy.max() > c["capacity"]
                or self.boats[:, :, 2].min() <= 0
            ):
                raise ValueError("外部输入的波高、电量或天线高度越界")
            self.failed = np.logical_or.accumulate(self.failed, axis=0)
            return
        if scenario not in NAMES:
            raise ValueError(scenario)
        rng = np.random.default_rng(seed)

        def boundary(slot):
            shift = rng.choice([-1, 1]) * rng.integers(10, 21) if randomize else 0
            return max(0, slot - 1 + shift)

        if scenario in ("S3", "S4"):
            self.wave[:] = 0.6
        if scenario in ("S3", "S6", "S8"):
            self.energy[0] *= 0.6
        if scenario == "S4":
            self.failed[boundary(121) :, 0] = True
        if scenario in ("S2", "S6", "S7", "S8"):
            lo, hi = (0.35, 0.80) if scenario == "S7" else (0.20, 0.60)
            self.wave[:] = lo
            self.wave[boundary(71) : boundary(171)] = hi
        if scenario == "S0":
            return
        if randomize or scenario == "S7":
            self.boats[0, :, :2] += rng.uniform(-200, 200, self.boats[0, :, :2].shape)
        if scenario == "S8":
            # 沿用 S6 的转向时刻和艇速。两簇从静止开始持续分离，海况和退出均独立于动作。
            turn = boundary(101)
            lo, hi = c["lower"][1], c["upper"][1]
            sign = np.where(self.boats[0, :, 1] >= 0, 1, -1)
            distance = np.maximum(0, np.arange(n) - turn) * 5 * c["dt"]
            self.boats[:] = self.boats[0].copy()
            y = self.boats[0, :, 1] + distance[:, None] * sign
            self.boats[:, :, 1] = lo + np.abs((y - hi) % (2 * (hi - lo)) - (hi - lo))
            return
        if not randomize and scenario not in ("S1", "S5", "S6", "S7"):
            return
        turn = boundary(81 if scenario == "S5" else 101) if scenario in ("S5", "S6") else n
        group = (self.boats[0, :, 1] >= 0).astype(int)
        lo, hi = np.array(c["lower"][:2]), np.array(c["upper"][:2])
        for t in range(n - 1):
            if t == 0 or (t % 60 == 0 and randomize and scenario != "S1"):
                angle = rng.uniform(-np.pi, np.pi, 2)
                v = (np.stack([np.cos(angle), np.sin(angle)], axis=1) * rng.uniform(1, 3, (2, 1)))[
                    group
                ]
            if turn <= t < turn + 80:
                v[group == 1] = [0, 5]
            if t == turn + 80:
                v[group == 1] = 0
            pos = self.boats[t, :, :2] + v * c["dt"]
            v[(pos < lo) | (pos > hi)] *= -1
            self.boats[t + 1, :, :2] = lo + np.abs((pos - hi) % (2 * (hi - lo)) - (hi - lo))

    def fingerprint(self):
        pressure = (
            np.array([self.demand_bps, self.ship_loss_db], dtype="<f8").tobytes()
            if self.demand_bps or self.ship_loss_db
            else b""
        )
        data = (self.boats, self.wave, self.failed, self.energy, self.outage)
        return hashlib.sha256(pressure + b"".join(a.tobytes() for a in data)).hexdigest()
