"""Optional local-only LLM role selection on cached synthetic recovery candidates."""

import argparse
import json
import os
from pathlib import Path

import s11_budget as io
import s11_llm_paths as sim

ARCHIVE = Path("benchmarks/expand")
SEEDS = (2301, 2302, 2303)


def payload(r, model):
    # Never send actual outcomes, seed, scenario label, or future source trajectory.
    options = []
    for name, f in zip(r["names"][1:], r["forecast"][1:], strict=True):
        _, u, a, n = name.split("_")
        options.append(
            {
                "uav": int(u),
                "movement": int(a),
                "slots": int(n),
                "predicted": [
                    (
                        f[str(h)]["lost_boat_s"],
                        round(f[str(h)]["mean_fill"], 4),
                        round(f[str(h)]["energy_kj"], 2),
                    )
                    for h in (30, 60, 120)
                ],
            }
        )
    return {
        "model": model,
        "temperature": 0.2,
        "reasoning_effort": "low",
        "max_tokens": 4096,
        "messages": [
            {
                "role": "system",
                "content": 'Select the first relay UAV for a simulated maritime network blackout, assuming repeated local recovery later. Minimize lost boat seconds first, then improve demand satisfaction and conserve energy. The cochannel source may remain still or move. Predictions freeze external conditions and list [lost boat seconds, demand fill, energy kJ] for 150, 300 and 600 seconds. Movement codes 1..8 represent horizontal moves, 9 up, 10 down. Reply only with JSON {"plans":[uav_id]} using one integer from the options.',
            },
            {"role": "user", "content": json.dumps(options, sort_keys=True)},
        ],
    }


def run(a):
    jobs = []
    for seed in SEEDS:
        pair = [io.read(ARCHIVE / f"{seed}_{m}.json") for m in ("static", "moving")]
        body = payload(pair[0], a.model)
        if body != payload(pair[1], a.model):
            raise ValueError("unpaired observations")
        ids = [int(name.split("_")[1]) for name in pair[0]["names"][1:]]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("ambiguous roles")
        jobs.append((seed, ids, body))
    print("3 个配对快照，预测预先计算，仅衡量模型响应延迟")
    if not a.live and not a.out.exists():
        print("仅检查输入，未发送请求")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    remaining = a.max_calls
    for seed, ids, body in jobs:
        path = a.out / f"{seed}.json"
        if path.exists() and io.read(path)["sha"] != io.digest(body):
            raise ValueError("请更换目录")
        if path.exists() or path.with_suffix(".reserved").exists():
            remaining -= 1
    rows = []
    for seed, ids, body in jobs:
        path = a.out / f"{seed}.json"
        lock = path.with_suffix(".reserved")
        if path.exists():
            result = io.read(path)
        elif lock.exists():
            print(seed, "请求状态未知，跳过")
            continue
        elif a.live and remaining > 0:
            remaining -= 1
            lock.touch(exist_ok=False)

            def parse(raw, _, allowed=ids):
                return (
                    raw
                    if isinstance(raw, list)
                    and len(raw) == 1
                    and type(raw[0]) is int
                    and raw[0] in allowed
                    else []
                )

            choice, meta = sim.query(
                body, len(ids), 120, parse=parse, invalid="bad_role"
            )
            result = {
                "sha": io.digest(body),
                "body": body,
                "choice": choice,
                "meta": meta,
            }
            sim.save(path, result)
            if (
                meta["status"].startswith("http_")
                or meta["status"] == "transport_error"
            ):
                remaining = 0
        else:
            continue
        meta = result["meta"]
        on_time = meta["status"] == "ok" and meta["seconds"] <= 10
        index = ids.index(result["choice"][0]) if on_time else 0
        print(
            seed,
            meta["status"],
            round(meta["seconds"], 2),
            "s",
            "采用回复" if on_time else "回退",
        )
        for mode in ("static", "moving"):
            ref = io.read(ARCHIVE / f"{seed}_{mode}_repeat0.json")
            chosen = io.read(ARCHIVE / f"{seed}_{mode}_repeat{index}.json")
            rows.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "status": meta["status"],
                    "seconds": meta["seconds"],
                    "on_time": on_time,
                    "uav": ids[index],
                    "changed": index != 0,
                    "delta_met": chosen["met_boat_s"] - ref["met_boat_s"],
                    "delta_lost": chosen["lost_boat_s"] - ref["lost_boat_s"],
                }
            )
        io.csv_file(a.out / "paired.csv", rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=sim.model_id_arg, default=sim.MODEL)
    p.add_argument("--live", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/role_pilot"))
    a = p.parse_args()
    key = os.getenv("TONGJI_API_KEY", "").strip()
    if a.live != (a.max_calls > 0) or not 0 <= a.max_calls <= 3:
        p.error("真实请求需要 --live --max-calls 1 到 3")
    if a.live and (
        not key
        or not key.isascii()
        or not key.isprintable()
        or any(ch.isspace() for ch in key)
    ):
        p.error("检查本机 TONGJI_API_KEY")
    run(a)


if __name__ == "__main__":
    main()
