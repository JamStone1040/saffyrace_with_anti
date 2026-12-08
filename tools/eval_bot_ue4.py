"""공식 Windows UE4 Algo.exe 1배속 실차 봇 평가기.

DrivingInterface/를 수정하지 않고 대상 봇(my_car*.py)의 DrivingClient를
동적 로드해 1배속 단독 실행으로 완주 여부, UE4 랩타임, 충돌/페널티,
진행률 및 실패 양상을 측정합니다.
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO_ROOT, "telemetry", "raw", "eval_ue4")
SUM_DIR = os.path.join(REPO_ROOT, "telemetry", "summaries")

PYTHON_EXE = r"C:\Users\yws1040\Desktop\ssafy_race_yws_work\.venv\Scripts\python.exe"
BOT_PYTHON_DIR = (
    r"C:\Users\yws1040\Desktop\ssafy_race_yws_work\mycar\MyCar_20261113"
    r"\Template_Python\Bot_Python"
)
SIM_DIR = r"C:\Users\yws1040\Desktop\ssafy_race_yws_work\simulator"
ALGO_EXE = os.path.join(SIM_DIR, "Algo.exe")
SETTINGS_PATH = r"C:\Users\yws1040\Documents\AirSim\settings.json"
SETTINGS_BAK = SETTINGS_PATH + ".orig_bak"


def kill_algo():
    for exe in ("Algo-Win64-Shipping.exe", "Algo.exe"):
        subprocess.run(
            ["taskkill", "/F", "/IM", exe],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def write_settings(map_num="61"):
    os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
    data = {
        "SettingsVersion": 1.2,
        "SimMode": "Car",
        "BGM": False,
        "EngineSound": False,
        "Algo": {"Map": str(map_num)},
        "Vehicles": {
            "Car1": {
                "VehicleType": "PhysXCar",
                "X": 0,
                "Y": 0,
                "Z": 0,
            }
        },
    }
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _port_open(host="127.0.0.1", port=41451, timeout=0.4):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def wait_for_rpc_ready(timeout_sec=65.0, required_streak=4.0):
    deadline = time.time() + timeout_sec
    streak_start = None
    while time.time() < deadline:
        if _port_open():
            if streak_start is None:
                streak_start = time.time()
            elif time.time() - streak_start >= required_streak:
                time.sleep(2.0)
                return True
        else:
            streak_start = None
        time.sleep(0.25)
    return False


def _classify_failure(rows, max_prog, completed):
    if completed:
        return "완주"
    if not rows:
        return "주행 시작 전 종료"

    # 마지막 정체/충돌 구간 또는 최대 진행 시점 부근 분석
    col_rows = [r for r in rows if r["col"] == 1]
    peak_roll = max(abs(r["roll"]) for r in rows)
    last = rows[-1]

    # 마지막 30틱(약 3초) 또는 최초 심각 정체/충돌 시점 찾기
    anchor_idx = len(rows) - 1
    for i, r in enumerate(rows):
        if r["prog"] >= max_prog - 0.15:
            anchor_idx = i
            break
    lo = max(0, anchor_idx - 25)
    hi = min(len(rows), anchor_idx + 15)
    win = rows[lo:hi]

    win_max_roll = max(abs(r["roll"]) for r in win) if win else 0.0
    win_max_ma = max(abs(r["ma"]) for r in win) if win else 0.0
    win_max_tm = max(abs(r["tm"]) for r in win) if win else 0.0
    win_min_obs = min((r["obs_d"] for r in win if r["obs_d"] > -10), default=999.0)
    win_any_brk = any(r["brk"] > 0.2 for r in win)
    win_spd_before = max((r["spd"] for r in win[: max(1, len(win) // 2)]), default=0.0)
    win_rev = any(r["fwd"] == 0 for r in win)

    tags = []
    if win_max_roll >= 8.0 or peak_roll >= 12.0:
        tags.append("연석 튐(roll {:.1f}°)".format(win_max_roll))
    if win_max_ma >= 45.0 or win_rev:
        tags.append("스핀/역방향(|ma| {:.1f}°)".format(win_max_ma))
    if win_min_obs <= 6.0 and col_rows:
        tags.append("장애물 접촉(obs {:.1f}m)".format(win_min_obs))
    if win_max_tm >= 11.5:
        if win_spd_before >= 110.0 and not win_any_brk:
            tags.append("브레이크 늦음/언더스티어 밀림(v {:.0f}km/h, |tm| {:.1f}m)".format(win_spd_before, win_max_tm))
        else:
            tags.append("언더스티어 외측 밀림/벽 접촉(|tm| {:.1f}m)".format(win_max_tm))
    if not tags:
        tags.append("정체/이탈(v {:.1f}km/h, |tm| {:.1f}m)".format(last["spd"], abs(last["tm"])))
    return ", ".join(tags)


def _worker_main(bot_path, out_json, out_csv, max_race_sec):
    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"

    if BOT_PYTHON_DIR not in sys.path:
        sys.path.insert(0, BOT_PYTHON_DIR)

    from DrivingInterface import airsim

    spec = importlib.util.spec_from_file_location("candidate_bot", bot_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    BaseClient = mod.DrivingClient

    rows = []
    state = {
        "prev_t": None,
        "race_t0": None,
        "race_started": False,
        "last_car_state": None,
        "pending_tick": None,
        "completed": False,
        "return_code": None,
        "ue4_lap_time": None,
        "timed_out": False,
        "max_infer_ms": 0.0,
    }

    class EvalStop(Exception):
        pass

    class EvalClient(BaseClient):
        def __init__(self):
            super().__init__()
            self._install_zero_overhead_hooks()

        def _install_zero_overhead_hooks(self):
            orig_get_car_state = self.client.getCarState
            orig_get_admin_api = self.client.getAlgoAdminAPI
            orig_set_car_controls = self.client.setCarControls
            player_name = self.player_name
            rad2deg = 180.0 / math.pi

            def wrapped_get_car_state(vehicle_name=""):
                cs = orig_get_car_state(vehicle_name)
                if vehicle_name == player_name:
                    state["last_car_state"] = cs
                return cs

            def wrapped_get_admin_api(*args, **kwargs):
                admin = orig_get_admin_api(*args, **kwargs)
                if not state["race_started"] and bool(getattr(admin, "ac_RaceStart_YN", False)):
                    state["race_started"] = True
                return admin

            def wrapped_set_car_controls(controls, vehicle_name=""):
                # 1. 실제 대회 루프와 동일한 지연 유지를 위해 제어 명령을 최우선 전송
                ret = orig_set_car_controls(controls, vehicle_name)

                # 2. setCarControls 전송 이후(추가 RPC 0회) 캐시된 상태로만 로깅
                pending = state["pending_tick"]
                if pending is not None and vehicle_name == player_name:
                    state["pending_tick"] = None
                    if state["race_started"]:
                        t_in = pending["t_in"]
                        if state["race_t0"] is None:
                            state["race_t0"] = t_in
                        race_t = t_in - state["race_t0"]

                        roll_deg = 0.0
                        pitch_deg = 0.0
                        cs = state["last_car_state"]
                        if cs is not None:
                            pitch, roll, _ = airsim.to_eularian_angles(
                                cs.kinematics_estimated.orientation
                            )
                            pitch_deg = pitch * rad2deg
                            roll_deg = roll * rad2deg

                        rows.append({
                            "t": round(race_t, 3),
                            "dt": round(pending["dt_ctrl"], 4),
                            "prog": pending["prog"],
                            "spd": pending["spd"],
                            "tm": pending["tm"],
                            "ma": pending["ma"],
                            "fwd": pending["fwd"],
                            "str": round(float(controls.steering), 3),
                            "thr": round(float(controls.throttle), 3),
                            "brk": round(float(controls.brake), 3),
                            "col": pending["col"],
                            "pen": pending["pen"],
                            "roll": round(roll_deg, 2),
                            "pitch": round(pitch_deg, 2),
                            "obs_d": pending["obs_d"],
                        })

                        if race_t >= max_race_sec:
                            state["timed_out"] = True
                            raise EvalStop("max_race_sec reached")
                return ret

            self.client.getCarState = wrapped_get_car_state
            self.client.getAlgoAdminAPI = wrapped_get_admin_api
            self.client.setCarControls = wrapped_set_car_controls

        def control_driving(self, car_controls, sensing_info):
            t_in = time.perf_counter()
            dt_ctrl = 0.0 if state["prev_t"] is None else (t_in - state["prev_t"])
            state["prev_t"] = t_in

            res = super().control_driving(car_controls, sensing_info)
            infer_ms = (time.perf_counter() - t_in) * 1000.0
            if infer_ms > state["max_infer_ms"]:
                state["max_infer_ms"] = infer_ms

            # control_driving 내부에서는 추가 RPC를 전혀 호출하지 않고 메모리 스냅샷만 저장
            obs = sensing_info.track_forward_obstacles or []
            obs_d = float(obs[0]["dist"]) if obs else -999.0
            hrl = float(getattr(self, "half_road_limit", 12.25))
            spd = float(sensing_info.speed)
            tm = float(sensing_info.to_middle)
            pen = int(abs(tm) > hrl and abs(spd) > 40.0)

            state["pending_tick"] = {
                "t_in": t_in,
                "dt_ctrl": dt_ctrl,
                "prog": round(float(sensing_info.lap_progress), 2),
                "spd": round(spd, 2),
                "tm": round(tm, 3),
                "ma": round(float(sensing_info.moving_angle), 2),
                "fwd": int(bool(sensing_info.moving_forward)),
                "col": int(bool(sensing_info.collided)),
                "pen": pen,
                "obs_d": round(obs_d, 2),
            }
            return res

    client = EvalClient()
    try:
        rc = client.run()
        state["return_code"] = rc
        user_api = client.client.getAlgoUserAPI(client.player_name)
        admin_api = client.client.getAlgoAdminAPI()
        state["completed"] = bool(user_api.ac_RaceComplete_YN)
        lap_t = float(getattr(admin_api, "ac_player_first_lap_time", 0.0) or 0.0)
        if lap_t <= 0.0:
            times = getattr(admin_api, "ac_PlayerRaceTimes", None) or []
            if times:
                lap_t = float(times[0])
        state["ue4_lap_time"] = lap_t if lap_t > 0.0 else None
    except EvalStop:
        state["return_code"] = 99
        state["completed"] = False

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # 충돌/페널티 이벤트 카운트 (연속 틱은 1회 이벤트)
    col_events = 0
    col_ticks = 0
    pen_events = 0
    pen_ticks = 0
    prev_c = 0
    prev_p = 0
    for r in rows:
        if r["col"]:
            col_ticks += 1
            if not prev_c:
                col_events += 1
        prev_c = r["col"]
        if r["pen"]:
            pen_ticks += 1
            if not prev_p:
                pen_events += 1
        prev_p = r["pen"]

    max_prog = max((r["prog"] for r in rows), default=0.0)
    wall_lap_t = rows[-1]["t"] if rows else 0.0
    dts = sorted(r["dt"] for r in rows[1:] if r["dt"] > 0)
    dt_p50 = dts[len(dts) // 2] if dts else 0.0
    dt_p95 = dts[int(len(dts) * 0.95)] if dts else 0.0

    summary = {
        "bot": os.path.basename(bot_path),
        "completed": bool(state["completed"]),
        "return_code": state["return_code"],
        "timed_out": bool(state["timed_out"]),
        "ue4_lap_time_s": round(state["ue4_lap_time"], 3) if state["ue4_lap_time"] else None,
        "wall_race_time_s": round(wall_lap_t, 3),
        "max_progress_pct": round(max_prog, 2),
        "end_progress_pct": rows[-1]["prog"] if rows else 0.0,
        "collision_events": col_events,
        "collision_ticks": col_ticks,
        "penalty_events": pen_events,
        "penalty_ticks": pen_ticks,
        "peak_abs_roll_deg": round(max((abs(r["roll"]) for r in rows), default=0.0), 2),
        "max_speed_kmh": round(max((r["spd"] for r in rows), default=0.0), 2),
        "dt_ctrl_p50": round(dt_p50, 4),
        "dt_ctrl_p95": round(dt_p95, 4),
        "max_infer_ms": round(state["max_infer_ms"], 2),
        "failure_diagnosis": _classify_failure(rows, max_prog, bool(state["completed"])),
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[EvalWorker] RESULT:", json.dumps(summary, ensure_ascii=False), flush=True)


def run_one_eval(bot_path, run_idx, map_num, max_race_sec, out_json, out_csv, retries=1):
    last_err = None
    for attempt in range(retries + 1):
        kill_algo()
        time.sleep(1.0)
        write_settings(map_num)

        env_sim = os.environ.copy()
        env_sim["OPENSSL_ia32cap"] = ":~0x20000000"
        proc_sim = subprocess.Popen(
            [ALGO_EXE, "-ResX=640", "-ResY=480", "-windowed", "-nosound", "-unattended"],
            cwd=SIM_DIR,
            env=env_sim,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not wait_for_rpc_ready(65.0, required_streak=4.0):
                raise RuntimeError("Algo.exe RPC(41451) 준비 타임아웃")

            res = subprocess.run(
                [
                    PYTHON_EXE,
                    os.path.abspath(__file__),
                    "--worker",
                    "--bot",
                    bot_path,
                    "--out-json",
                    out_json,
                    "--out-csv",
                    out_csv,
                    "--max-race-sec",
                    str(max_race_sec),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=int(max_race_sec) + 90,
                check=False,
            )
            if res.returncode == 0 and os.path.isfile(out_json):
                with open(out_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                print(
                    "[eval_ue4] {} run={} done={} lap={}s wall={}s prog={}% col={}({}) pen={} diag={}".format(
                        os.path.basename(bot_path),
                        run_idx,
                        data["completed"],
                        data["ue4_lap_time_s"],
                        data["wall_race_time_s"],
                        data["max_progress_pct"],
                        data["collision_events"],
                        data["collision_ticks"],
                        data["penalty_events"],
                        data["failure_diagnosis"],
                    ),
                    flush=True,
                )
                return data
            last_err = RuntimeError(
                "worker failed rc={} stdout={} stderr={}".format(
                    res.returncode, res.stdout[-300:], res.stderr[-300:]
                )
            )
        except Exception as exc:
            last_err = exc
        finally:
            kill_algo()
            try:
                proc_sim.wait(timeout=5)
            except Exception:
                pass
            time.sleep(1.5)
        print("[eval_ue4] 재시도 (attempt={}): {}".format(attempt + 1, last_err), flush=True)
    raise last_err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--bot", type=str, default="")
    parser.add_argument("--bots", nargs="+", default=[])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--map", type=str, default="61")
    parser.add_argument("--max-race-sec", type=float, default=220.0)
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--out-csv", type=str, default="")
    parser.add_argument("--summary-out", type=str, default="")
    args = parser.parse_args()

    if args.worker:
        _worker_main(args.bot, args.out_json, args.out_csv, args.max_race_sec)
        return

    if not os.path.exists(SETTINGS_BAK) and os.path.exists(SETTINGS_PATH):
        shutil.copy2(SETTINGS_PATH, SETTINGS_BAK)

    all_results = {}
    try:
        for bot_rel in args.bots:
            bot_abs = bot_rel if os.path.isabs(bot_rel) else os.path.join(REPO_ROOT, bot_rel)
            bot_name = os.path.splitext(os.path.basename(bot_abs))[0]
            bot_runs = []
            for r_idx in range(1, args.runs + 1):
                out_json = os.path.join(RAW_DIR, "{}_r{:02d}.json".format(bot_name, r_idx))
                out_csv = os.path.join(RAW_DIR, "{}_r{:02d}.csv".format(bot_name, r_idx))
                if os.path.isfile(out_json):
                    with open(out_json, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    print("[eval_ue4] skip existing:", out_json, flush=True)
                else:
                    data = run_one_eval(
                        bot_abs, r_idx, args.map, args.max_race_sec, out_json, out_csv
                    )
                bot_runs.append(data)
            all_results[os.path.basename(bot_abs)] = bot_runs
    finally:
        kill_algo()
        if os.path.exists(SETTINGS_BAK):
            shutil.copy2(SETTINGS_BAK, SETTINGS_PATH)
            os.remove(SETTINGS_BAK)
        print("[eval_ue4] settings.json 원복 및 시뮬레이터 정리 완료", flush=True)

    summary_path = args.summary_out or os.path.join(SUM_DIR, "ue4_eval_ppo_r9_fast_20261209.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print("[eval_ue4] 전체 요약 저장:", summary_path, flush=True)


if __name__ == "__main__":
    main()
