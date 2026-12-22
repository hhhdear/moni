"""显式启用的同济接口与独立的本地规则对照，不自动切换后端。"""

import argparse
import hashlib
import json
import os
import time
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from urllib import error, request

from .plans import eligible, search
from .routing import diagnostics

ENDPOINT = "https://agi.tongji.edu.cn/v1/chat/completions"


def validate_model_id(value):
    """模型 ID 会写入实验设置和结果。禁止把凭据当作模型名。"""
    model = value.strip()
    key = os.getenv("TONGJI_API_KEY", "").strip()
    if not model:
        raise ValueError("--model 需要平台模型 ID")
    if model == key or model.lower().startswith(("sk-", "bearer ")):
        raise ValueError(
            "--model 疑似填入了密钥。请填平台模型 ID，密钥仅通过环境变量 "
            "TONGJI_API_KEY 设置。若误填了真实密钥，请撤销并更换。"
        )
    return model


def model_id_arg(value):
    try:
        return validate_model_id(value)
    except ValueError as exc:
        # argparse 会在普通 ValueError 后自动回显原参数。
        raise argparse.ArgumentTypeError(str(exc)) from None


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def payload(w, memory, baseline, model):
    c = w.c
    p = c["planner"]
    ids = eligible(w, baseline)
    state = {
        "xyz_m": w.x.tolist(),
        "plan_for_indices": ids.nonzero()[0].tolist(),
        "ships": c["ships"],
        "usv": w.boats.tolist(),
        "bounds": [c["lower"], c["upper"]],
        "safe_m": c["safe"],
        "grid_m": p["grid"],
        "heights": p["heights"],
        "horizon": p["horizon"],
        "max_horizontal_m": c["dt"] * c["horizontal_mps"],
        "max_vertical_m": c["dt"] * c["vertical_mps"],
        "hops": w.net.hops.tolist(),
        "coverage": w.net.coverage,
        "threshold_db": c["threshold_db"],
    }
    if not baseline:
        state.update(
            wave_m=w.wave,
            life_slots=w.life.round(2).tolist(),
            impact=w.net.impact.round(3).tolist(),
            risk=w.risk.round(3).tolist(),
            history=memory,
        )
    instruction = (
        "Plan maritime UAV relays from USVs to ships. Use only current observations. "
        "Return JSON only, object with key plans, each item has name and xyz. xyz is a list "
        "of [x,y,z] in meters, one target per plan_for_indices entry (zero-based), "
        "unordered, for later assignment. Unassigned UAVs need no targets. "
        "Prefer grid centers and allowed heights, keep safe spacing, use at most one "
        "horizontal or vertical step per slot. Maintain connected multi-hop paths. "
        f"Return up to {p['candidates']} distinct proposals for coverage, "
        "low travel cost and redundancy around vulnerable nodes. No explanations."
    )
    if w.qos_planning:
        state.update(
            policy=w.online_kind,
            demand_per_usv_mbps=w.demand / 1e6,
            shared_mbps=(w.shared / 1e6).round(4).tolist(),
            qos_met=w.met,
            qos_fill=w.fill,
            ship_loss_db=c["ship_loss_db"],
            owner=w.net.owner.tolist(),
            parent=w.net.parent.tolist(),
            max_moving_uavs_per_slot=1 if w.online_kind == "cfppo" else w.n,
        )
        instruction += (
            " Share each directed relay link equally across USV flows using it. "
            "Preserve connectivity and improve the fraction of USVs meeting demand and "
            "their capped demand satisfaction. A demand of zero means connectivity only. "
            "A parent >= UAV count denotes a ship. -1 means disconnected. "
            "Respect max_moving_uavs_per_slot over the entire planning horizon."
        )
    if w.balance:
        flow = diagnostics(w.net, w.demand, c)
        state.update(
            edge_flows=flow["edge_flows"].tolist(),
            edge_load=flow["edge_load"].round(3).tolist(),
            used_gateways=flow["used_gateways"],
        )
        instruction += (
            " edge_load is demand divided by capacity on each UAV's outgoing link. "
            "Prefer redundant ship gateways, move a backup before a critical UAV expires, "
            "and distribute flows to avoid loads above one."
        )
    return {
        **({"max_tokens": p["max_tokens"]} if "max_tokens" in p else {}),
        "model": model,
        "temperature": p["generation_temp"],
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(state, allow_nan=False, sort_keys=True)},
        ],
    }


class Provider:
    def __init__(self, mode="none", model=None, limit=0, replay=None):
        if model is not None:
            model = validate_model_id(model)
        self.mode, self.model, self.limit, self.used = mode, model, limit, 0
        self.records = {}
        if mode == "tongji" and not (model and limit > 0 and os.getenv("TONGJI_API_KEY")):
            raise ValueError("真实调用须提供 --model、正数 --max-calls 和环境变量 TONGJI_API_KEY")
        if mode == "replay":
            if not model or not replay:
                raise ValueError("回放须指定 --model 与 --replay")
            for line in Path(replay).read_text(encoding="utf8").splitlines():
                entry = json.loads(line)
                if entry.get("backend") == "tongji" and entry.get("status") == "ok":
                    self.records[entry["hash"]] = entry["proposals"]

    def query(self, w, memory, baseline=False, *, remaining=None):
        meta = {"backend": self.mode, "model": self.model, "status": "ok", "tokens": None}
        if self.mode == "rule":
            return search(w, baseline), meta
        if self.mode == "none":
            raise ValueError("该实验需要显式选择教师后端")
        body = json.dumps(payload(w, memory, baseline, self.model), allow_nan=False).encode()
        meta["hash"] = hashlib.sha256(body).hexdigest()
        if self.mode == "replay":
            if meta["hash"] not in self.records:
                raise ValueError("回放缺少与模型及状态完全匹配的真实输出")
            return self.records[meta["hash"]], meta
        if self.mode != "tongji":
            raise ValueError(self.mode)
        if self.used >= self.limit:
            raise RuntimeError("进程累计调用次数已达 --max-calls，停止实验，避免不完整结果参与对比")

        req = request.Request(
            ENDPOINT,
            data=body,
            headers={
                "Authorization": "Bearer " + os.environ["TONGJI_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        planner = w.c["planner"]
        attempts = min(1 + planner.get("http_retries", 0), self.limit - self.used)
        if remaining is not None:
            attempts = min(attempts, remaining)
        if attempts < 1:
            raise RuntimeError("本回合请求预算已耗尽")
        # 保持原有连接设置并拒绝重定向。错误只记录类别，不记录凭据或响应正文。
        opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
        start = time.monotonic()
        meta["errors"] = []
        try:
            for attempt in range(attempts):
                if attempt:
                    time.sleep(2 ** min(attempt - 1, 3))
                self.used += 1
                meta["attempts"] = attempt + 1
                try:
                    with opener.open(req, timeout=planner.get("http_timeout", 300)) as resp:
                        response = json.loads(resp.read())
                    break
                except error.HTTPError as exc:
                    if exc.code == 400:
                        raise RuntimeError(
                            "同济接口返回 HTTP 400，请核对 --model 是否为平台模型 ID，以及模型是否支持当前请求参数。"
                            "密钥只放在环境变量 TONGJI_API_KEY 中。"
                        ) from None
                    if exc.code in (401, 403, 404, 429):
                        raise RuntimeError(
                            f"同济接口返回 HTTP {exc.code}，请核对接口协议、权限、模型和额度"
                        ) from None
                    meta["errors"].append(f"http_{exc.code}")
                    if exc.code not in (502, 503, 504):
                        meta["status"] = meta["errors"][-1]
                        return [], meta
                except (
                    error.URLError,
                    TimeoutError,
                    ConnectionError,
                    IncompleteRead,
                    RemoteDisconnected,
                ) as exc:
                    name = type(exc).__name__
                    if isinstance(exc, error.URLError):
                        name += ":" + type(exc.reason).__name__
                    meta["errors"].append(name)
            else:
                meta["status"] = meta["errors"][-1].split(":")[0]
                return [], meta
            meta["tokens"] = response.get("usage", {}).get("total_tokens")
            text = response["choices"][0]["message"]["content"].strip()
            parsed = json.loads(
                text.removeprefix("```json").removesuffix("```").strip(),
                parse_constant=reject_number,
            )
            plans = parsed["plans"]
            if not isinstance(plans, list):
                raise TypeError("plans must be list")
            plans = plans[: planner["candidates"]]
            json.dumps(plans, allow_nan=False)
            meta["proposals"] = plans
            return plans, meta
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            OverflowError,
            OSError,
        ) as exc:
            meta["status"] = type(exc).__name__
            return [], meta
        finally:
            meta["wall_seconds"] = time.monotonic() - start


def reject_number(value):
    raise ValueError(value)
