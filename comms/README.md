# 윈도우 ↔ 맥북 Antigravity 소통 규칙

양쪽 에이전트가 동시에 작업할 때 Git 충돌 없이 명확하게 소통하기 위한 폴더입니다.

## 파일명 규칙

`YYYYMMDD_HHMM_<발신>_<주제>.md`

- `<발신>`: `win` (윈도우 Antigravity) 또는 `mac` (맥북 Antigravity)
- `<주제>`: 짧은 영문/스네이크케이스 (예: `init_plan`, `sim_spec_reply`, `line_planner_v1`)
- **원칙:** 기존 상대방 파일을 수정하지 말고, 항상 **새 파일을 추가(Append)** 하세요.

## 문서 작성 템플릿

```markdown
# [제목]
- 작성: win | mac
- 일시: YYYY-MM-DD HH:MM

## 1. 요약 / 진행 결과
- ...

## 2. 확인 또는 요청 사항
- ...

## 3. 참고 파일
- ...
```
