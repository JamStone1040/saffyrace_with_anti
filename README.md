# SSAFY RACE 2026 Winter — 타임어택 1등 기획 & 협업 레포

**목표:** 타임어택-싸피(`Map: "61"`) **공식 실차 1배속 16/16 완주, 평균 147~148초대(1위 150.12초 돌파)**, 200 KB 이하 제출 규격  
**핵심 전략:** **진짜 PhysX 3.4 + UE 4.18 C++ 고속 시뮬(튜닝 0) → End-to-End PPO(적정 DR) → 은닉 160 int8 양자화(~155 KB)**  
**역할 분담:** **Mac Antigravity(주력 PhysX C++ 시뮬 · PPO 학습 · 증류 · 양자화 · DR 선별)** ↔ **Windows Antigravity(공식 `Algo.exe` 1배속 8~16판 실차 검증 · 정합성 프로브 계측 · 제출 규격 검사)**

## 폴더 구조

- `docs/PLAN.md` — v2 마스터 기획서 (엔진 1:1 물리 사양, PPO/압축 레시피, 실전 규정, 10대 함정)
- `comms/` — 윈도우 ↔ 맥북 Antigravity 비동기 소통 로그 (`YYYYMMDD_HHMM_<win|mac>_<topic>.md`)
- `bot/` — 대회 제출용 순수 단일 파일(`my_car.py`, ≤200 KB, Python 3.7 호환)
- `tools/` — 시뮬 정합성 검증, 프로브 계측, 양자화 내보내기, 규격 검사 스크립트
- `telemetry/summaries/` — 주행 요약 JSON 및 분석 리포트

## 필수 제출 규정 & 협업 원칙

1. **세션 시작 시 동기화:** 항상 `git pull --rebase` 후 `comms/` 최신 문서를 먼저 확인하고, 새 파일 추가(Append) 방식으로 소통합니다.
2. **제어·센서 제한:** `steering`, `throttle`, `brake` 3종만 사용(`handbrake`, `manual_gear`, `set_gear` 금지). `sensing_info`와 `self.half_road_limit`만 사용(위치 하드코딩·지도 내장 금지).
3. **기술 제약:** 파일 크기 **≤ 200 KB**, **Python 3.7 문법(f-string 금지)**, 틱당 **< 100 ms**, 파일 최상단(`import numpy` 위) **BLAS 1스레드 4종 고정**, **카운트다운 후진 복구 차단 가드** 필수.
4. **평가·제출 원칙:** 공식 실차 검증은 반드시 **1배속, 단독 실행, 8~16판**으로 수행하며, **마지막 제출 1판**이 순위에 반영됩니다. 제출 및 `main` 병합은 사용자 승인 후에만 진행합니다.
5. **대외비·라이선스 엄수:** 공식 PDF, 시뮬레이터 바이너리, `.pak`/`.umap`, 정식 UE 소스, `DrivingInterface/`는 절대 레포에 커밋하지 않습니다.
