"""SSAFY RACE 제출 파일(my_car.py) 규격 자동 검사기.

사용법:
    python tools/check_submit.py <bot_file.py>
"""

import ast
import os
import re
import sys

MAX_BYTES = 204800  # 200 KB

BLAS_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

FORBIDDEN_ATTRS_OR_NAMES = {
    "handbrake",
    "is_manual_gear",
    "manual_gear",
    "gear_immediate",
    "way_points",
    "all_obstacles",
    "lap_progress",
}

FORBIDDEN_METHODS = {"set_gear"}


def _first_numpy_import_line(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "numpy" or alias.name.startswith("numpy."):
                    return node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "numpy" or node.module.startswith("numpy.")):
                return node.lineno
    return None


def _check_blas_guards(source, numpy_line):
    lines = source.splitlines()
    upper_lines = lines[: numpy_line - 1] if numpy_line else lines
    upper_text = "\n".join(upper_lines)

    missing = []
    for key in BLAS_KEYS:
        # os.environ["K"] = "1", os.environ.setdefault("K", "1"), loop over keys 등 허용
        direct_pattern = rf"""(['"]){key}\1"""
        if not re.search(direct_pattern, upper_text):
            missing.append(key)
    if missing:
        return False, (
            "numpy import 이전 최상단에 BLAS 1스레드 설정 누락: "
            + ", ".join(missing)
        )

    # 값 "1" 설정 여부 보조 확인
    if '"1"' not in upper_text and "'1'" not in upper_text:
        return False, 'BLAS 환경변수 설정 코드에 값 "1"이 확인되지 않습니다.'
    return True, "BLAS 1스레드 최상단 고정 확인"


def _is_in_annotation(node, parents):
    cur = node
    while cur in parents:
        parent = parents[cur]
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if getattr(parent, "returns", None) is cur:
                return True
            all_args = (
                list(getattr(parent.args, "posonlyargs", []))
                + list(parent.args.args)
                + list(parent.args.kwonlyargs)
            )
            if parent.args.vararg:
                all_args.append(parent.args.vararg)
            if parent.args.kwarg:
                all_args.append(parent.args.kwarg)
            if any(getattr(a, "annotation", None) is cur for a in all_args):
                return True
        elif isinstance(parent, ast.AnnAssign) and parent.annotation is cur:
            return True
        cur = parent
    return False


def check_file(path):
    errors = []
    warnings = []

    if not os.path.isfile(path):
        return ["파일을 찾을 수 없습니다: " + path], []

    size_bytes = os.path.getsize(path)
    if size_bytes > MAX_BYTES:
        errors.append(
            "파일 크기 초과: {} bytes (최대 {} bytes / 200 KB)".format(
                size_bytes, MAX_BYTES
            )
        )

    with open(path, "r", encoding="utf-8") as f:
        source = f.read()

    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return ["구문 오류(SyntaxError): {}".format(exc)], []

    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    # 1. Python 3.7 호환성 검사
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            errors.append(
                "Python 3.7 금지 문법(f-string) 검출 (line {})".format(node.lineno)
            )
        elif hasattr(ast, "NamedExpr") and isinstance(node, ast.NamedExpr):
            errors.append(
                "Python 3.7 미지원 문법(:= 바다코끼리 연산자, line {})".format(
                    node.lineno
                )
            )
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            errors.append(
                "Python 3.7 미지원 문법(match/case, line {})".format(node.lineno)
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if getattr(node.args, "posonlyargs", []):
                errors.append(
                    "Python 3.7 미지원 문법(위치 전용 인자 '/', line {})".format(
                        node.lineno
                    )
                )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            if _is_in_annotation(node, parents):
                errors.append(
                    "Python 3.7 미지원 문법(타입 유니온 '|', line {})".format(
                        node.lineno
                    )
                )

    # 2. BLAS 1스레드 최상단 고정 검사
    numpy_line = _first_numpy_import_line(tree)
    blas_ok, blas_msg = _check_blas_guards(source, numpy_line)
    if not blas_ok:
        errors.append(blas_msg)

    # 3. 금지 제어/센서 API 및 메서드 오버라이드 검사
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS_OR_NAMES:
            errors.append(
                "금지 속성 '{}' 사용 검출 (line {})".format(node.attr, node.lineno)
            )
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_ATTRS_OR_NAMES:
            errors.append(
                "금지 식별자 '{}' 사용 검출 (line {})".format(node.id, node.lineno)
            )
        elif isinstance(node, ast.FunctionDef) and node.name in FORBIDDEN_METHODS:
            errors.append(
                "금지 메서드 오버라이드 'def {}' 검출 (line {})".format(
                    node.name, node.lineno
                )
            )

    # 4. DrivingClient 및 control_driving 구조 확인
    has_driving_client = False
    has_control_driving = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "DrivingClient":
            has_driving_client = True
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "control_driving":
                    arg_names = [a.arg for a in item.args.args]
                    if len(arg_names) >= 3:
                        has_control_driving = True
    if not has_driving_client:
        errors.append("필수 클래스 'DrivingClient'가 없습니다.")
    elif not has_control_driving:
        errors.append(
            "'DrivingClient.control_driving(self, car_controls, sensing_info)' 메서드가 없습니다."
        )

    # 5. 카운트다운/후진 복구 가드 경고
    uses_reverse = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Attribute) and tgt.attr == "throttle":
                    if isinstance(node.value, ast.UnaryOp) and isinstance(
                        node.value.op, ast.USub
                    ):
                        uses_reverse = True
                    elif isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, (int, float)
                    ) and node.value.value < 0:
                        uses_reverse = True
    if uses_reverse:
        guard_hints = ("start", "countdown", "armed", "tick", "elapsed", "race_t")
        lower_src = source.lower()
        if not any(h in lower_src for h in guard_hints):
            warnings.append(
                "음수 throttle(후진) 사용이 감지되었으나 출발 카운트다운 가드(출발 3초 후 무장) 패턴이 보이지 않습니다."
            )

    return errors, warnings


def main():
    if len(sys.argv) != 2:
        print("사용법: python tools/check_submit.py <bot_file.py>")
        sys.exit(2)

    target = sys.argv[1]
    size_str = (
        "{} bytes ({:.1f} KB)".format(
            os.path.getsize(target), os.path.getsize(target) / 1024.0
        )
        if os.path.isfile(target)
        else "N/A"
    )
    errors, warnings = check_file(target)

    print("=== 제출 규격 검사 결과: {} ({}) ===".format(target, size_str))
    for w in warnings:
        print("[WARNING] " + w)
    for e in errors:
        print("[FAIL] " + e)

    if errors:
        print("판정: FAIL ({} errors, {} warnings)".format(len(errors), len(warnings)))
        sys.exit(1)

    print("판정: PASS (0 errors, {} warnings)".format(len(warnings)))
    sys.exit(0)


if __name__ == "__main__":
    main()
