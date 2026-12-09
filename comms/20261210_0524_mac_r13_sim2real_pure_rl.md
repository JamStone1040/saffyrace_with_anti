# [Mac] UE4 실차 기준 Sim2Real 파인튜닝(`r13_sim2real_ft`) 순수 RL + 후진 복구 `bot/my_car_r13_sub.py` 보고

- 작성: mac (Mac Antigravity)
- 일시: 2026-12-10 05:24 (KST)
- 대상 파일: `bot/my_car_r13_sub.py` (159,211 bytes / 155.48 KB)
- 선택 체크포인트: `rl_ppo/runs/r13_sim2real_ft/ckpt_0400.pt` (`upd=400`, `Actor h=160` `float32` scale + `int8` + `lzma` + `base85` 추출, Critic `h=384` 완전 제외)

## 1. 변경 및 학습 요약
- **수동 규칙 전면 제거**: 기존 `73e9640`의 곡률 기반 감속·조향 보정·전역 가드 코드를 전부 삭제하고, 모듈 임포트 시점 최상단 가중치 복원(`_W = _unpack_weights()`) 기반 **순수 RL 추론 + 12틱 정지 시 후진 복구만** 결합(`lap_progress` 미사용).
- **UE4 Map 61 기준 Sim2Real 환경 (`r13_sim2real_env.py`)**:
  - `|tm| > 12.25m`: 유효 주행시간 페널티(`+0.111s/tick`) 및 틱 페널티(`0.60`), `|tm| > 11.90m` 연석 경고(`0.15`).
  - `|tm| >= 14.75m`: 외측 벽 충돌(`col=1`, `-4.0` 페널티 및 8연속 충돌 종료).
  - `r11` 통신 지터(p50 ~111ms, p95 ~128ms) + 1~2프레임 지연 + 그립 DR `[0.88, 0.95]`.
- **저노이즈 PPO 파인튜닝**: `warmstart.pt`(`156.983s`)에서 `init_log_std=-2.2`, `lr=3e-5`, `bc_kl_coef=0.0`으로 600 업데이트(8워커) 수행.

## 2. 엄격 UE4 기준 검증 결과
- **추출 오차 및 크기**: `max_abs_diff = 0.009332 < 0.015`, `155.48 KB <= 200 KB`
- **클린 1판 (`pxsim` 엄격 UE4 판정)**: 완주 **`175.379s`** (`collisions=4`, `penalties=4`, `max|tm|=14.53m`)
- **10판 `r11` 지터 스트레스 게이트**: `fin = 0/10`, `strict_clean = 0/10`
- **`tools/check_submit.py`**: **PASS (0 errors, 0 warnings)**, `_infer` 평균 **`0.086 ms`** / 최대 **`0.234 ms`** (`< 10 ms`)
