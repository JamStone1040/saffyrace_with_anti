"""실차 프로브 원시 CSV를 맥북 Step 1 검증용 경량 요약 JSON/MD로 집계."""

import csv
import glob
import json
import math
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO_ROOT, "telemetry", "raw")
SUM_DIR = os.path.join(REPO_ROOT, "telemetry", "summaries")


def _load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _stats(vals):
    if not vals:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def _percentile(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 5)


def _compact_row(r):
    return {
        "t": round(float(r["race_t"]), 3),
        "dt": round(float(r["dt_ctrl"]), 4),
        "prog": round(float(r["progress"]), 3),
        "spd": round(float(r["speed"]), 2),
        "tm": round(float(r["to_middle"]), 3),
        "ma": round(float(r["moving_angle"]), 2),
        "str": round(float(r["steering"]), 3),
        "thr": round(float(r["throttle"]), 3),
        "brk": round(float(r["brake"]), 3),
        "col": int(r["collided"]),
        "pen": int(r["penalty_expected"]),
        "gear": int(r["gear"]),
        "rpm": round(float(r["rpm"]), 1),
        "x": round(float(r["pos_x"]), 3),
        "y": round(float(r["pos_y"]), 3),
        "z": round(float(r["pos_z"]), 3),
        "pitch": round(float(r["pitch_deg"]), 2),
        "roll": round(float(r["roll_deg"]), 2),
        "yaw": round(float(r["yaw_deg"]), 2),
    }


def summarize_start_disp():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "start_disp_s*.csv")))
    runs = []
    at_t0 = {"speed": [], "rpm": [], "yaw_deg": [], "to_middle": []}
    checkpoints = {1.0: [], 2.0: [], 3.0: [], 4.0: [], 5.0: []}
    dt_all = []

    for p in files:
        rows = _load_csv(p)
        started = [r for r in rows if int(r["race_started"]) == 1]
        if not started:
            continue
        for r in started[1:]:
            if float(r["dt_ctrl"]) > 0:
                dt_all.append(float(r["dt_ctrl"]))

        r0 = started[0]
        at_t0["speed"].append(float(r0["speed"]))
        at_t0["rpm"].append(float(r0["rpm"]))
        at_t0["yaw_deg"].append(float(r0["yaw_deg"]))
        at_t0["to_middle"].append(float(r0["to_middle"]))

        for t_target in checkpoints:
            best = min(started, key=lambda r: abs(float(r["race_t"]) - t_target))
            checkpoints[t_target].append(best)

        runs.append({
            "run": os.path.basename(p),
            "ticks": [_compact_row(r) for r in started if float(r["race_t"]) <= 5.2],
        })

    cp_summary = {}
    for t_target, rlist in checkpoints.items():
        cp_summary["t_{:.0f}s".format(t_target)] = {
            "speed": _stats([float(r["speed"]) for r in rlist]),
            "rpm": _stats([float(r["rpm"]) for r in rlist]),
            "to_middle": _stats([float(r["to_middle"]) for r in rlist]),
            "yaw_deg": _stats([float(r["yaw_deg"]) for r in rlist]),
        }

    return {
        "count": len(runs),
        "dt_ctrl_p50": _percentile(dt_all, 0.50),
        "dt_ctrl_p95": _percentile(dt_all, 0.95),
        "at_t0": {k: _stats(v) for k, v in at_t0.items()},
        "checkpoints": cp_summary,
        "runs": runs,
    }


def summarize_normal_corner():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "normal_corner_s*.csv")))
    runs = []
    rep_series = []
    for idx, p in enumerate(files):
        rows = [r for r in _load_csv(p) if int(r["race_started"]) == 1]
        if not rows:
            continue
        dts = [float(r["dt_ctrl"]) for r in rows[1:] if float(r["dt_ctrl"]) > 0]
        spds = [float(r["speed"]) for r in rows]
        cols = sum(int(r["collided"]) for r in rows)
        pens = sum(int(r["penalty_expected"]) for r in rows)
        runs.append({
            "run": os.path.basename(p),
            "ticks": len(rows),
            "duration_s": round(float(rows[-1]["race_t"]), 2),
            "max_speed": round(max(spds), 2),
            "end_progress": round(float(rows[-1]["progress"]), 2),
            "collision_ticks": cols,
            "penalty_ticks": pens,
            "dt_ctrl_p50": _percentile(dts, 0.50),
            "dt_ctrl_p95": _percentile(dts, 0.95),
        })
        if idx == 0:
            rep_series = [_compact_row(r) for r in rows if float(r["race_t"]) <= 35.0]
    return {"count": len(runs), "runs": runs, "sample_open_loop_s00_35s": rep_series}


def summarize_curb():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "curb_s*.csv")))
    runs = []
    for p in files:
        rows = [r for r in _load_csv(p) if int(r["race_started"]) == 1]
        if not rows:
            continue
        peak_i = max(range(len(rows)), key=lambda i: abs(float(rows[i]["roll_deg"])))
        z_vals = [float(r["pos_z"]) for r in rows]
        lo = max(0, peak_i - 20)
        hi = min(len(rows), peak_i + 21)
        runs.append({
            "run": os.path.basename(p),
            "peak_abs_roll_deg": round(abs(float(rows[peak_i]["roll_deg"])), 3),
            "peak_roll_t": round(float(rows[peak_i]["race_t"]), 2),
            "peak_abs_pitch_deg": round(max(abs(float(r["pitch_deg"])) for r in rows), 3),
            "z_min": round(min(z_vals), 3),
            "z_max": round(max(z_vals), 3),
            "max_abs_to_middle": round(max(abs(float(r["to_middle"])) for r in rows), 3),
            "collision_ticks": sum(int(r["collided"]) for r in rows),
            "window_around_peak_roll": [_compact_row(r) for r in rows[lo:hi]],
        })
    return {"count": len(runs), "runs": runs}


def summarize_collision():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "collision_s*.csv")))
    runs = []
    for p in files:
        rows = [r for r in _load_csv(p) if int(r["race_started"]) == 1]
        if not rows:
            continue
        col_idxs = [i for i, r in enumerate(rows) if int(r["collided"]) == 1]
        pen_idxs = [i for i, r in enumerate(rows) if int(r["penalty_expected"]) == 1]
        anchor = col_idxs[0] if col_idxs else (pen_idxs[0] if pen_idxs else None)
        window = []
        if anchor is not None:
            lo = max(0, anchor - 30)
            hi = min(len(rows), anchor + 31)
            window = [_compact_row(r) for r in rows[lo:hi]]
        runs.append({
            "run": os.path.basename(p),
            "collision_ticks": len(col_idxs),
            "first_collision_t": round(float(rows[col_idxs[0]]["race_t"]), 2) if col_idxs else None,
            "penalty_ticks": len(pen_idxs),
            "first_penalty_t": round(float(rows[pen_idxs[0]]["race_t"]), 2) if pen_idxs else None,
            "max_speed": round(max(float(r["speed"]) for r in rows), 2),
            "max_abs_to_middle": round(max(abs(float(r["to_middle"])) for r in rows), 3),
            "window_around_first_event": window,
        })
    return {"count": len(runs), "runs": runs}


def main():
    os.makedirs(SUM_DIR, exist_ok=True)
    map_cmp_path = os.path.join(SUM_DIR, "map_61_vs_71_check.json")
    map_cmp = {}
    if os.path.exists(map_cmp_path):
        with open(map_cmp_path, "r", encoding="utf-8") as f:
            map_cmp = json.load(f)

    summary = {
        "map_61_vs_71": map_cmp,
        "start_disp": summarize_start_disp(),
        "normal_corner": summarize_normal_corner(),
        "curb": summarize_curb(),
        "collision": summarize_collision(),
    }

    out_json = os.path.join(SUM_DIR, "probe_summary_20261208.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    sd = summary["start_disp"]
    nc = summary["normal_corner"]
    cb = summary["curb"]
    cl = summary["collision"]

    lines = [
        "# 공식 Windows Algo.exe 1배속 실차 프로브 요약 (2026-12-08)",
        "",
        "## 1. 맵 61 vs 71 비교",
        "- 동일 웨이포인트 여부: `{}` / 동일 장애물 여부: `{}`".format(
            map_cmp.get("same_waypoints"), map_cmp.get("same_obstacles")
        ),
        "- Map 61 `half_road_limit`: `{}` / Map 71 `half_road_limit`: `{}`".format(
            map_cmp.get("map_61", {}).get("half_road_limit"),
            map_cmp.get("map_71", {}).get("half_road_limit"),
        ),
        "",
        "## 2. 정지 출발 산포 ({}판)".format(sd["count"]),
        "- 제어 주기 `dt_ctrl`: p50 = `{} s`, p95 = `{} s`".format(
            sd["dt_ctrl_p50"], sd["dt_ctrl_p95"]
        ),
        "- `t=0` 속도 평균/표준편차: `{}` / `{}` km/h, RPM: `{}` / `{}`".format(
            sd["at_t0"].get("speed", {}).get("mean"),
            sd["at_t0"].get("speed", {}).get("std"),
            sd["at_t0"].get("rpm", {}).get("mean"),
            sd["at_t0"].get("rpm", {}).get("std"),
        ),
        "- `t=5s` 속도 평균/표준편차: `{}` / `{}` km/h, `to_middle` 표준편차: `{}` m".format(
            sd["checkpoints"].get("t_5s", {}).get("speed", {}).get("mean"),
            sd["checkpoints"].get("t_5s", {}).get("speed", {}).get("std"),
            sd["checkpoints"].get("t_5s", {}).get("to_middle", {}).get("std"),
        ),
        "",
        "## 3. 정상·고속 코너 ({}판)".format(nc["count"]),
    ]
    for r in nc["runs"]:
        lines.append(
            "- `{}`: 최고속 `{} km/h`, 진행도 `{}%`, 충돌 `{}`, 페널티 `{}`, `dt p50/p95 = {}/{}`".format(
                r["run"],
                r["max_speed"],
                r["end_progress"],
                r["collision_ticks"],
                r["penalty_ticks"],
                r["dt_ctrl_p50"],
                r["dt_ctrl_p95"],
            )
        )

    lines.extend(["", "## 4. 연석 탑승 프로브 ({}판)".format(cb["count"])])
    for r in cb["runs"]:
        lines.append(
            "- `{}`: 피크 `|roll| = {} deg` (t={}s), `|pitch| = {} deg`, `|to_middle| max = {} m`, 충돌틱 `{}`".format(
                r["run"],
                r["peak_abs_roll_deg"],
                r["peak_roll_t"],
                r["peak_abs_pitch_deg"],
                r["max_abs_to_middle"],
                r["collision_ticks"],
            )
        )

    lines.extend(["", "## 5. 충돌·이탈 프로브 ({}판)".format(cl["count"])])
    for r in cl["runs"]:
        lines.append(
            "- `{}`: 충돌틱 `{}` (최초 {}s), 페널티틱 `{}` (최초 {}s), 최고속 `{} km/h`, `|tm| max = {} m`".format(
                r["run"],
                r["collision_ticks"],
                r["first_collision_t"],
                r["penalty_ticks"],
                r["first_penalty_t"],
                r["max_speed"],
                r["max_abs_to_middle"],
            )
        )

    out_md = os.path.join(SUM_DIR, "probe_report_20261208.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[summarize_probe] 생성 완료:", out_json, out_md)


if __name__ == "__main__":
    main()
