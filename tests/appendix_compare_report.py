#!/usr/bin/env python3
"""运行附录算子一致性检查并生成 Markdown 报告。"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = ROOT / "build"
DEFAULT_REPORT_PATH = ROOT / "tests" / "appendix_operator_report.md"


@dataclass
class RunResult:
    name: str
    command: List[str]
    returncode: int
    duration_sec: float
    stdout: str
    stderr: str
    status: str = "unknown"
    failure_reason: Optional[str] = None
    metrics: Dict[str, object] = field(default_factory=dict)


@dataclass
class CheckResult:
    index: int
    module: str
    item: str
    metric: str
    threshold: str
    status: str
    note: str


@dataclass
class TimingResult:
    module: str
    elapsed_ms: float
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行附录算子一致性检查并生成 Markdown 报告。")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR, help="构建目录。")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="报告输出路径。")
    parser.add_argument("--timeout", type=int, default=1800, help="运行超时时间，单位秒。")
    parser.add_argument("--strict", action="store_true", help="如果检查失败，则脚本以非零状态退出。")
    return parser.parse_args()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def extract_failure_reason(stdout: str, stderr: str) -> Optional[str]:
    text = "\n".join(part for part in [stdout, stderr] if part).strip()
    if not text:
        return None

    patterns = [
        r"\[失败\]\s*([^\n]+)",
        r"CUDA Malloc Failed![^\n]*",
        r"what\(\):\s*([^\n]+)",
        r"error:[^\n]+",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            if match.groups():
                return match.group(1).strip()
            return match.group(0).strip()
    return text.splitlines()[-1].strip()


def parse_check_rows(output: str) -> List[CheckResult]:
    rows: List[CheckResult] = []
    for line in output.splitlines():
        line = line.strip()
        if not line.startswith("|") or "---" in line or "序号" in line:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 7:
            continue
        try:
            index = int(cells[0])
        except ValueError:
            continue
        rows.append(
            CheckResult(
                index=index,
                module=cells[1],
                item=cells[2],
                metric=cells[3],
                threshold=cells[4],
                status=cells[5],
                note=cells[6],
            )
        )
    return rows


def parse_timing_rows(output: str) -> List[TimingResult]:
    rows: List[TimingResult] = []
    in_timing_table = False
    for line in output.splitlines():
        line = line.strip()
        if line == "二、附录算子模块耗时统计":
            in_timing_table = True
            continue
        if not in_timing_table:
            continue
        if not line.startswith("|"):
            if rows:
                break
            continue
        if "---" in line or "模块" in line:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 3:
            continue
        try:
            elapsed_ms = float(cells[1])
        except ValueError:
            continue
        rows.append(TimingResult(module=cells[0], elapsed_ms=elapsed_ms, status=cells[2]))
    return rows


def parse_metrics(output: str) -> Dict[str, object]:
    rows = parse_check_rows(output)
    timing_rows = parse_timing_rows(output)
    passed_checks = sum(1 for row in rows if row.status == "通过")
    total_checks = len(rows)

    match = re.search(r"检查项通过情况:\s*(\d+)\s*/\s*(\d+)", output)
    if match:
        passed_checks = int(match.group(1))
        total_checks = int(match.group(2))

    module_names = sorted({row.module for row in rows})
    passed_module_names = sorted({
        row.module
        for row in rows
        if all(candidate.status == "通过" for candidate in rows if candidate.module == row.module)
    })

    return {
        "checks": rows,
        "timings": timing_rows,
        "passed_modules": len(passed_module_names),
        "total_modules": len(module_names),
        "passed_checks": passed_checks,
        "total_checks": total_checks,
    }


def run_binary(name: str, executable: Path, cwd: Path, timeout_sec: int) -> RunResult:
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            [str(executable)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        duration_sec = time.perf_counter() - start
        result = RunResult(
            name=name,
            command=[str(executable)],
            returncode=completed.returncode,
            duration_sec=duration_sec,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        duration_sec = time.perf_counter() - start
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        result = RunResult(
            name=name,
            command=[str(executable)],
            returncode=124,
            duration_sec=duration_sec,
            stdout=stdout,
            stderr=stderr,
            status="failed",
            failure_reason=f"运行超过 {timeout_sec} 秒",
        )
        result.metrics = parse_metrics(stdout)
        return result

    result.metrics = parse_metrics(result.stdout)
    if result.returncode == 0:
        result.status = "passed"
    else:
        result.status = "failed"
        result.failure_reason = extract_failure_reason(result.stdout, result.stderr) or f"程序退出码为 {result.returncode}"
    return result


def zh_status(status: str) -> str:
    return {"passed": "通过", "failed": "失败", "unknown": "未知"}.get(status, status)


def normalize_report_text(text: str) -> str:
    text = text.replace("PASS", "通过").replace("FAIL", "失败")

    def repl(match: re.Match[str]) -> str:
        token = match.group(0)
        if "e" in token.lower():
            return token
        return f"{float(token):.8e}"

    return re.sub(r"(?<![\w.])[-+]?\d+\.\d+(?![\w.])", repl, text)


def build_report(result: RunResult, report_path: Path) -> str:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    checks: List[CheckResult] = list(result.metrics.get("checks", []))
    timings: List[TimingResult] = list(result.metrics.get("timings", []))
    passed_modules = int(result.metrics.get("passed_modules", 0))
    total_modules = int(result.metrics.get("total_modules", len({row.module for row in checks})))
    passed_checks = int(result.metrics.get("passed_checks", 0))
    total_checks = int(result.metrics.get("total_checks", 0))

    lines: List[str] = []
    lines.append("# 附录算子一致性检查报告")
    lines.append("")
    lines.append(f"- 生成时间: `{now}`")
    lines.append("- 仓库根目录: `.`")
    lines.append(f"- 报告文件: `{display_path(report_path)}`")
    lines.append(f"- 运行命令: `{' '.join(display_path(Path(item)) if idx == 0 else item for idx, item in enumerate(result.command))}`")
    lines.append("")

    lines.append("## 1. 执行概览")
    lines.append("")
    lines.append("| 项目 | 结果 |")
    lines.append("| --- | --- |")
    lines.append(f"| 状态 | {zh_status(result.status)} |")
    lines.append(f"| 退出码 | {result.returncode} |")
    lines.append(f"| 进程总耗时(s) | {result.duration_sec:.3e} |")
    lines.append(f"| 模块通过情况 | {passed_modules}/{total_modules} |")
    lines.append(f"| 检查项通过情况 | {passed_checks}/{total_checks} |")
    lines.append(f"| 失败原因 | {result.failure_reason or '-'} |")
    lines.append("")

    lines.append("## 2. 检查项摘要")
    lines.append("")
    lines.append("| 序号 | 模块 | 算子/检查项 | 指标 | 判定标准 | 结果 | 备注 |")
    lines.append("| ---: | --- | --- | ---: | --- | --- | --- |")
    if checks:
        for row in checks:
            lines.append(
                f"| {row.index} | {row.module} | {row.item} | {row.metric} | "
                f"{row.threshold} | {row.status} | {row.note or '-'} |"
            )
    else:
        lines.append("| - | - | - | - | - | 未解析到检查项行 | - |")
    lines.append("")

    lines.append("## 3. 模块耗时统计")
    lines.append("")
    lines.append("| 模块 | 耗时(ms) | 结果 |")
    lines.append("| --- | ---: | --- |")
    if timings:
        for row in timings:
            lines.append(f"| {row.module} | {row.elapsed_ms:.8e} | {row.status} |")
    else:
        lines.append("| - | - | 未解析到模块耗时 |")
    lines.append("")

    lines.append("## 4. 结论")
    lines.append("")
    if result.status == "passed" and passed_modules == total_modules and total_modules > 0:
        lines.append("- 附录算子一致性检查通过，已验证的附录算子具备 CPU/GPU 一致性。")
        lines.append("- 异常输入保护检查通过，非法参数能够显式触发异常。")
    elif result.failure_reason:
        lines.append(f"- 附录算子一致性检查未完全通过，主要原因: `{result.failure_reason}`。")
        lines.append("- 建议优先查看“检查项摘要”中的未通过检查项和备注列。")
    else:
        lines.append("- 附录算子一致性检查未完全通过，建议查看原始程序输出定位原因。")
    lines.append("")

    lines.append("## 5. 原始程序输出")
    lines.append("")
    lines.append("```text")
    lines.append(normalize_report_text(result.stdout.strip()) or "(空)")
    if result.stderr:
        lines.append("[stderr]")
        lines.append(normalize_report_text(result.stderr.strip()))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    build_dir = args.build_dir.resolve()
    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    executable = build_dir / "appendix_operator_consistency"
    if not executable.exists():
        print(f"缺少可执行程序: {display_path(executable)}", file=sys.stderr)
        print("请先运行: cmake --build build --target appendix_operator_consistency -j2", file=sys.stderr)
        return 2

    result = run_binary("appendix_operator_consistency", executable, build_dir, args.timeout)
    report = build_report(result, report_path)
    report_path.write_text(report, encoding="utf-8")

    print(f"Report written to: {display_path(report_path)}")
    print(f"Appendix status: {zh_status(result.status)} (code={result.returncode})")
    if result.failure_reason:
        print(f"Failure reason: {result.failure_reason}")

    if args.strict and result.status != "passed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
