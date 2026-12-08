"""공식 Windows Algo.exe 1배속 실차 프로브 오케스트레이터.

실행 전 AirSim/settings.json 원본을 백업하고, 종료 시 반드시 복원하며
Algo 프로세스를 정리합니다.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO_ROOT, "telemetry", "raw")
SUM_DIR = os.path.join(REPO_ROOT, "telemetry", "summaries")
PROBE_BOT = os.path.join(REPO_ROOT, "tools", "probe_bot.py")

PYTHON_EXE = r"C:\Users\yws1040\Desktop\ssafy_race_yws_work\.venv\Scripts\python.exe"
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


def write_settings(map_num):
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


def run_single_probe(map_num, mode, duration, seed, out_csv="", meta_json="", retries=1):
    last_err = None
    for attempt in range(retries + 1):
        try:
            _run_single_probe_once(map_num, mode, duration, seed, out_csv, meta_json)
            return
        except Exception as exc:
            last_err = exc
            print("[run_probes] 재시도 준비 (attempt={}): {}".format(attempt + 1, exc), flush=True)
            time.sleep(2.0)
    raise last_err


def _run_single_probe_once(map_num, mode, duration, seed, out_csv="", meta_json=""):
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
        if not wait_for_rpc_ready(55.0):
            raise RuntimeError(
                "Algo.exe RPC(41451)가 55초 내 준비되지 않았습니다 (mode={}, seed={})".format(
                    mode, seed
                )
            )

        env_bot = os.environ.copy()
        env_bot["PROBE_MODE"] = mode
        env_bot["PROBE_OUT"] = out_csv
        env_bot["PROBE_META_OUT"] = meta_json
        env_bot["PROBE_DURATION"] = str(duration)
        env_bot["PROBE_SEED"] = str(seed)

        try:
            res = subprocess.run(
                [PYTHON_EXE, PROBE_BOT],
                cwd=REPO_ROOT,
                env=env_bot,
                capture_output=True,
                text=True,
                timeout=int(duration * 2.2 + 50),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            print("TIMEOUT STDOUT:", exc.stdout)
            print("TIMEOUT STDERR:", exc.stderr)
            raise
        print(
            "[run_probes] map={} mode={} seed={} rc={}".format(
                map_num, mode, seed, res.returncode
            )
        )
        if res.returncode != 0:
            print("STDOUT:", res.stdout[-500:])
            print("STDERR:", res.stderr[-500:])
            raise RuntimeError(
                "probe_bot 실패 (mode={}, seed={}, rc={})".format(
                    mode, seed, res.returncode
                )
            )
    finally:
        kill_algo()
        try:
            proc_sim.wait(timeout=5)
        except Exception:
            pass
        time.sleep(1.5)


def suite_map_check():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(SUM_DIR, exist_ok=True)
    meta71 = os.path.join(RAW_DIR, "meta_map71.json")
    meta61 = os.path.join(RAW_DIR, "meta_map61.json")
    run_single_probe("71", "map_check", 1.0, 0, meta_json=meta71)
    run_single_probe("61", "map_check", 1.0, 0, meta_json=meta61)

    with open(meta71, "r", encoding="utf-8") as f:
        m71 = json.load(f)
    with open(meta61, "r", encoding="utf-8") as f:
        m61 = json.load(f)

    comp = {
        "map_61": m61,
        "map_71": m71,
        "same_half_road_limit": m61["half_road_limit"] == m71["half_road_limit"],
        "same_waypoints": m61["waypoint_sha256"] == m71["waypoint_sha256"],
        "same_obstacles": m61["obstacle_sha256"] == m71["obstacle_sha256"],
    }
    out_path = os.path.join(SUM_DIR, "map_61_vs_71_check.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(comp, f, indent=2, ensure_ascii=False)
    print("[map_check] 저장 완료:", out_path)
    print(
        "same_waypoints={}, same_obstacles={}, half_road_limit(61/71)={}/{}".format(
            comp["same_waypoints"],
            comp["same_obstacles"],
            m61["half_road_limit"],
            m71["half_road_limit"],
        )
    )


def suite_start_disp(skip_existing=True):
    os.makedirs(RAW_DIR, exist_ok=True)
    for seed in range(10):
        csv_path = os.path.join(RAW_DIR, "start_disp_s{:02d}.csv".format(seed))
        meta_path = os.path.join(RAW_DIR, "start_disp_s{:02d}_meta.json".format(seed))
        if skip_existing and os.path.isfile(csv_path) and os.path.getsize(csv_path) > 500:
            print("[run_probes] skip existing:", csv_path, flush=True)
            continue
        run_single_probe("61", "start_disp", 5.5, seed, out_csv=csv_path, meta_json=meta_path)


def suite_driving(skip_existing=True):
    os.makedirs(RAW_DIR, exist_ok=True)
    for seed in range(3):
        csv_path = os.path.join(RAW_DIR, "normal_corner_s{:02d}.csv".format(seed))
        if skip_existing and os.path.isfile(csv_path) and os.path.getsize(csv_path) > 500:
            print("[run_probes] skip existing:", csv_path, flush=True)
            continue
        run_single_probe("61", "normal_corner", 55.0, seed, out_csv=csv_path)
    for seed in range(3):
        csv_path = os.path.join(RAW_DIR, "curb_s{:02d}.csv".format(seed))
        if skip_existing and os.path.isfile(csv_path) and os.path.getsize(csv_path) > 500:
            print("[run_probes] skip existing:", csv_path, flush=True)
            continue
        run_single_probe("61", "curb", 25.0, seed, out_csv=csv_path)
    for seed in range(5):
        csv_path = os.path.join(RAW_DIR, "collision_s{:02d}.csv".format(seed))
        if skip_existing and os.path.isfile(csv_path) and os.path.getsize(csv_path) > 500:
            print("[run_probes] skip existing:", csv_path, flush=True)
            continue
        run_single_probe("61", "collision", 22.0, seed, out_csv=csv_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        required=True,
        choices=["map_check", "start_disp", "driving", "all"],
    )
    args = parser.parse_args()

    if not os.path.exists(SETTINGS_BAK) and os.path.exists(SETTINGS_PATH):
        shutil.copy2(SETTINGS_PATH, SETTINGS_BAK)

    try:
        if args.suite in ("map_check", "all"):
            suite_map_check()
        if args.suite in ("start_disp", "all"):
            suite_start_disp()
        if args.suite in ("driving", "all"):
            suite_driving()
    finally:
        kill_algo()
        if os.path.exists(SETTINGS_BAK):
            shutil.copy2(SETTINGS_BAK, SETTINGS_PATH)
            os.remove(SETTINGS_BAK)
        print("[run_probes] settings.json 원복 및 시뮬레이터 정리 완료")


if __name__ == "__main__":
    main()
