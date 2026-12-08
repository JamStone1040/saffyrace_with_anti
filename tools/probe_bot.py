"""공식 Windows Algo.exe 1배속 실차 프로브 계측 봇.

주의: 로컬 실차 데이터 계측 전용 스크립트이며, 제출용 봇이 아닙니다.
DrivingInterface/ 폴더를 수정하지 않고 read-only import로 사용합니다.
"""

import os

for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import csv
import hashlib
import json
import math
import sys
import time

BOT_PYTHON_DIR = (
    r"C:\Users\yws1040\Desktop\ssafy_race_yws_work\mycar\MyCar_20261113"
    r"\Template_Python\Bot_Python"
)
if BOT_PYTHON_DIR not in sys.path:
    sys.path.insert(0, BOT_PYTHON_DIR)

from DrivingInterface import airsim  # noqa: E402
from DrivingInterface.drive_controller import DrivingController  # noqa: E402


class ProbeDone(Exception):
    pass


def _clamp(val, lo, hi):
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


class ProbeClient(DrivingController):
    def __init__(self):
        self.mode = os.environ.get("PROBE_MODE", "start_disp")
        self.out_csv = os.environ.get("PROBE_OUT", "")
        self.meta_out = os.environ.get("PROBE_META_OUT", "")
        self.duration = float(os.environ.get("PROBE_DURATION", "6.0"))
        self.seed = int(os.environ.get("PROBE_SEED", "0"))

        self.enable_api_control = True
        print("[ProbeBot] set_enable_api_control...", flush=True)
        super().set_enable_api_control(True)
        print("[ProbeBot] super().__init__()...", flush=True)
        super().__init__()
        print("[ProbeBot] super().__init__() done.", flush=True)

        self._save_meta()
        if self.mode == "map_check":
            raise ProbeDone("map_check complete")

        if not self.out_csv:
            raise RuntimeError("PROBE_OUT environment variable is required")
        os.makedirs(os.path.dirname(self.out_csv), exist_ok=True)
        self._csv_file = open(self.out_csv, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow([
            "tick",
            "wall_t",
            "race_t",
            "race_started",
            "dt_ctrl",
            "progress",
            "speed",
            "to_middle",
            "moving_angle",
            "moving_forward",
            "steering",
            "throttle",
            "brake",
            "collided",
            "penalty_expected",
            "gear",
            "rpm",
            "pos_x",
            "pos_y",
            "pos_z",
            "pitch_deg",
            "roll_deg",
            "yaw_deg",
            "vx",
            "vy",
            "vz",
            "wx",
            "wy",
            "wz",
            "nearest_obs_dist",
            "nearest_obs_tm",
            "fwd_ang_0",
            "fwd_ang_1",
            "fwd_ang_2",
        ])

        self._tick = 0
        self._t_start = time.perf_counter()
        self._prev_wall_t = None
        self._race_t0 = None
        self._curb_stage = 0

    def _save_meta(self):
        if not self.meta_out:
            return
        os.makedirs(os.path.dirname(self.meta_out), exist_ok=True)
        wp = self.way_points
        obs = self.all_obstacles
        wp_list = [[round(float(r[0]), 4), round(float(r[1]), 4)] for r in wp]
        obs_list = [
            [int(o[0]), int(o[1]), round(float(o[2]), 4), round(float(o[3]), 4)]
            for o in obs
        ]
        wp_hash = hashlib.sha256(json.dumps(wp_list).encode("utf-8")).hexdigest()
        obs_hash = hashlib.sha256(json.dumps(obs_list).encode("utf-8")).hexdigest()

        meta = {
            "map_num": str(self.map_num),
            "half_road_limit": float(self.half_road_limit),
            "road_half_width": float(self.half_road_limit) - 1.25,
            "waypoint_count": len(wp_list),
            "waypoint_first": wp_list[0] if wp_list else None,
            "waypoint_last": wp_list[-1] if wp_list else None,
            "waypoint_sha256": wp_hash,
            "obstacle_count": len(obs_list),
            "obstacle_first": obs_list[0] if obs_list else None,
            "obstacle_last": obs_list[-1] if obs_list else None,
            "obstacle_sha256": obs_hash,
        }
        with open(self.meta_out, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def _compute_controls(self, sensing_info, race_started, race_t):
        spd = float(sensing_info.speed)
        tm = float(sensing_info.to_middle)
        ma = float(sensing_info.moving_angle)
        angs = sensing_info.track_forward_angles or [0] * 20
        obs = sensing_info.track_forward_obstacles or []

        if not race_started:
            return 0.0, 0.0, 0.0

        if self.mode == "start_disp":
            return 0.0, 1.0, 0.0

        if self.mode == "normal_corner":
            target_vmax = [105.0, 125.0, 145.0][self.seed % 3]
            look_idx = min(19, max(1, int(spd / 28.0)))
            ref_ang = float(angs[look_idx])

            # 단순 결정론적 장애물 회피 목표 오프셋
            target_tm = 0.0
            for ob in obs:
                if -2.0 <= ob["dist"] <= 65.0:
                    if abs(ob["to_middle"] - target_tm) < 3.4:
                        if ob["to_middle"] >= 0:
                            target_tm = -4.2
                        else:
                            target_tm = 4.2
                        break

            tm_err = target_tm - tm
            steer = (ref_ang - ma) / max(35.0, spd * 0.72) + tm_err * 0.032
            steer = _clamp(steer, -1.0, 1.0)

            max_fwd = max(abs(float(angs[i])) for i in range(min(10, max(2, int(spd / 18.0)))))
            corner_vmax = target_vmax
            if max_fwd > 25:
                corner_vmax = min(corner_vmax, 115.0)
            if max_fwd > 50:
                corner_vmax = min(corner_vmax, 88.0)
            if max_fwd > 75:
                corner_vmax = min(corner_vmax, 70.0)

            if spd > corner_vmax + 6.0:
                throttle, brake = 0.0, 0.65
            elif spd > corner_vmax:
                throttle, brake = 0.25, 0.0
            else:
                throttle, brake = 1.0, 0.0
            return steer, throttle, brake

        if self.mode == "curb":
            # 초반 4초 직진 가속 후 좌/우 연석(±10.5m) 또는 커브 연석으로 진입
            side = -1.0 if (self.seed % 2 == 0) else 1.0
            if race_t < 4.0:
                target_tm = 0.0
                target_spd = 90.0
            elif race_t < 14.0:
                target_tm = side * 10.6
                target_spd = 78.0
            else:
                # 14초 이후 반대쪽 또는 더 깊게 ±11.5m 타보기
                target_tm = side * 11.4
                target_spd = 75.0

            ref_ang = float(angs[min(19, max(1, int(spd / 35.0)))])
            steer = (ref_ang - ma) / max(35.0, spd * 0.75) + (target_tm - tm) * 0.055
            steer = _clamp(steer, -1.0, 1.0)
            if spd > target_spd + 5.0:
                throttle, brake = 0.0, 0.35
            elif spd < target_spd:
                throttle, brake = 0.85, 0.0
            else:
                throttle, brake = 0.4, 0.0
            return steer, throttle, brake

        if self.mode == "collision":
            # seed 0, 1, 2: 전방 장애물 조준 / seed 3, 4: 도로 외측 가드레일·이탈 페널티 진입
            if self.seed % 5 < 3:
                target_tm = 0.0
                for ob in obs:
                    if ob["dist"] > 0.0:
                        target_tm = float(ob["to_middle"])
                        break
                target_spd = [75.0, 95.0, 110.0][self.seed % 3]
                ref_ang = float(angs[1])
                steer = (ref_ang - ma) / max(35.0, spd * 0.7) + (target_tm - tm) * 0.08
                steer = _clamp(steer, -1.0, 1.0)
                if spd > target_spd + 5.0:
                    throttle, brake = 0.2, 0.25
                else:
                    throttle, brake = 1.0, 0.0
                return steer, throttle, brake
            else:
                side = 1.0 if self.seed == 3 else -1.0
                target_tm = side * 14.2 if race_t > 3.5 else 0.0
                ref_ang = float(angs[1])
                steer = (ref_ang - ma) / max(35.0, spd * 0.75) + (target_tm - tm) * 0.075
                steer = _clamp(steer, -1.0, 1.0)
                return steer, 1.0, 0.0

        return 0.0, 0.0, 0.0

    def control_driving(self, car_controls, sensing_info):
        now = time.perf_counter()
        dt_ctrl = 0.0 if self._prev_wall_t is None else (now - self._prev_wall_t)
        self._prev_wall_t = now
        wall_t = now - self._t_start

        car_state = self.client.getCarState(self.player_name)
        race_started = bool(self.client.getAlgoAdminAPI().ac_RaceStart_YN)
        if race_started and self._race_t0 is None:
            self._race_t0 = now
        race_t = 0.0 if self._race_t0 is None else (now - self._race_t0)

        steer, throttle, brake = self._compute_controls(
            sensing_info, race_started, race_t
        )
        car_controls.steering = float(steer)
        car_controls.throttle = float(throttle)
        car_controls.brake = float(brake)

        kin = car_state.kinematics_estimated
        pos = kin.position
        lv = kin.linear_velocity
        av = kin.angular_velocity
        pitch, roll, yaw = airsim.to_eularian_angles(kin.orientation)
        rad2deg = 180.0 / math.pi

        obs = sensing_info.track_forward_obstacles or []
        nearest_dist = float(obs[0]["dist"]) if obs else -999.0
        nearest_tm = float(obs[0]["to_middle"]) if obs else -999.0
        angs = sensing_info.track_forward_angles or [0, 0, 0]
        penalty_expected = (
            abs(float(sensing_info.to_middle)) > float(self.half_road_limit)
            and abs(float(sensing_info.speed)) > 40.0
        )

        self._writer.writerow([
            self._tick,
            round(wall_t, 5),
            round(race_t, 5),
            int(race_started),
            round(dt_ctrl, 5),
            round(float(sensing_info.lap_progress), 4),
            round(float(sensing_info.speed), 3),
            round(float(sensing_info.to_middle), 4),
            round(float(sensing_info.moving_angle), 3),
            int(bool(sensing_info.moving_forward)),
            round(float(steer), 4),
            round(float(throttle), 4),
            round(float(brake), 4),
            int(bool(sensing_info.collided)),
            int(penalty_expected),
            int(car_state.gear),
            round(float(car_state.rpm), 2),
            round(float(pos.x_val), 4),
            round(float(pos.y_val), 4),
            round(float(pos.z_val), 4),
            round(pitch * rad2deg, 4),
            round(roll * rad2deg, 4),
            round(yaw * rad2deg, 4),
            round(float(lv.x_val), 4),
            round(float(lv.y_val), 4),
            round(float(lv.z_val), 4),
            round(float(av.x_val) * rad2deg, 4),
            round(float(av.y_val) * rad2deg, 4),
            round(float(av.z_val) * rad2deg, 4),
            round(nearest_dist, 3),
            round(nearest_tm, 3),
            int(angs[0]) if len(angs) > 0 else 0,
            int(angs[1]) if len(angs) > 1 else 0,
            int(angs[2]) if len(angs) > 2 else 0,
        ])
        self._tick += 1

        if race_started and race_t >= self.duration:
            self._csv_file.flush()
            self._csv_file.close()
            raise ProbeDone("duration reached")

        return car_controls

    def set_player_name(self):
        return ""

    def close_logs(self):
        if hasattr(self, "_csv_file") and self._csv_file and not self._csv_file.closed:
            self._csv_file.flush()
            self._csv_file.close()


if __name__ == "__main__":
    client = None
    try:
        client = ProbeClient()
        client.run()
    except ProbeDone as exc:
        print("[ProbeBot] Done:", exc)
        if client is not None:
            client.close_logs()
        sys.exit(0)
    except Exception as exc:
        print("[ProbeBot] Error:", exc)
        if client is not None:
            client.close_logs()
        sys.exit(1)
