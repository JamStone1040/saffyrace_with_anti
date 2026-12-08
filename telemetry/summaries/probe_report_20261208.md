# 공식 Windows Algo.exe 1배속 실차 프로브 요약 (2026-12-08)

## 1. 맵 61 vs 71 비교
- 동일 웨이포인트 여부: `True` / 동일 장애물 여부: `True`
- Map 61 `half_road_limit`: `12.25` / Map 71 `half_road_limit`: `12.25`

## 2. 정지 출발 산포 (10판)
- 제어 주기 `dt_ctrl`: p50 = `0.12275 s`, p95 = `0.24075 s`
- `t=0` 속도 평균/표준편차: `0.0` / `0.0` km/h, RPM: `0.0` / `0.0`
- `t=5s` 속도 평균/표준편차: `46.33` / `7.4664` km/h, `to_middle` 표준편차: `0.1973` m

## 3. 정상·고속 코너 (3판)
- `normal_corner_s00.csv`: 최고속 `112.14 km/h`, 진행도 `0.17%`, 충돌 `0`, 페널티 `0`, `dt p50/p95 = 0.11581/0.21879`
- `normal_corner_s01.csv`: 최고속 `131.77 km/h`, 진행도 `13.05%`, 충돌 `110`, 페널티 `0`, `dt p50/p95 = 0.1155/0.1847`
- `normal_corner_s02.csv`: 최고속 `151.78 km/h`, 진행도 `13.05%`, 충돌 `30`, 페널티 `6`, `dt p50/p95 = 0.12028/0.21447`

## 4. 연석 탑승 프로브 (3판)
- `curb_s00.csv`: 피크 `|roll| = 11.95 deg` (t=24.04s), `|pitch| = 1.284 deg`, `|to_middle| max = 11.87 m`, 충돌틱 `1`
- `curb_s01.csv`: 피크 `|roll| = 8.8 deg` (t=20.76s), `|pitch| = 1.918 deg`, `|to_middle| max = 11.79 m`, 충돌틱 `5`
- `curb_s02.csv`: 피크 `|roll| = 12.1 deg` (t=19.38s), `|pitch| = 4.218 deg`, `|to_middle| max = 12.22 m`, 충돌틱 `2`

## 5. 충돌·이탈 프로브 (5판)
- `collision_s00.csv`: 충돌틱 `0` (최초 Nones), 페널티틱 `0` (최초 Nones), 최고속 `83.16 km/h`, `|tm| max = 0.03 m`
- `collision_s01.csv`: 충돌틱 `0` (최초 Nones), 페널티틱 `0` (최초 Nones), 최고속 `103.33 km/h`, `|tm| max = 0.1 m`
- `collision_s02.csv`: 충돌틱 `0` (최초 Nones), 페널티틱 `0` (최초 Nones), 최고속 `117.55 km/h`, `|tm| max = 0.14 m`
- `collision_s03.csv`: 충돌틱 `38` (최초 10.46s), 페널티틱 `0` (최초 Nones), 최고속 `62.19 km/h`, `|tm| max = 11.7 m`
- `collision_s04.csv`: 충돌틱 `50` (최초 10.79s), 페널티틱 `0` (최초 Nones), 최고속 `63.28 km/h`, `|tm| max = 11.86 m`
