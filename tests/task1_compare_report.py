#!/usr/bin/env python3
"""Run task1 GPU/CPU apps, compare outputs, and generate a Markdown report."""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = ROOT / "build"
DEFAULT_DATA_DIR = ROOT / "datas" / "task1"
DEFAULT_REPORT_PATH = ROOT / "tests" / "task1_comparison_report.md"


@dataclass
class RunResult:
    name: str
    command: List[str]
    returncode: int
    duration_sec: float
    stdout: str
    stderr: str
    metrics: Dict[str, object] = field(default_factory=dict)
    status: str = "unknown"
    failure_reason: Optional[str] = None


@dataclass
class ArrayComparison:
    label: str
    gpu_exists: bool
    cpu_exists: bool
    shape_match: Optional[bool] = None
    dtype_gpu: Optional[str] = None
    dtype_cpu: Optional[str] = None
    rmse: Optional[float] = None
    relative_error: Optional[float] = None
    max_abs_diff: Optional[float] = None
    mean_abs_diff: Optional[float] = None
    note: Optional[str] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run task1 GPU/CPU apps and generate a comparison report."
    )
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--timeout", type=int, default=1800, help="Per-process timeout in seconds.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status if any run fails or if comparison detects mismatch.",
    )
    return parser.parse_args()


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
        result = RunResult(
            name=name,
            command=[str(executable)],
            returncode=124,
            duration_sec=duration_sec,
            stdout=stdout,
            stderr=stderr,
            status="failed",
            failure_reason=f"timeout after {timeout_sec}s",
        )
        result.metrics = parse_metrics(stdout)
        return result

    result.metrics = parse_metrics(result.stdout)
    if result.returncode == 0:
        result.status = "passed"
    else:
        result.status = "failed"
        failure_reason = extract_failure_reason(result.stdout, result.stderr)
        result.failure_reason = failure_reason or f"process exited with code {result.returncode}"
    return result


def extract_failure_reason(stdout: str, stderr: str) -> Optional[str]:
    text = "\n".join(part for part in [stdout, stderr] if part).strip()
    if not text:
        return None

    patterns = [
        r"what\(\):\s*(.+)",
        r"terminate called after throwing an instance of '.+?'\s+what\(\):\s*(.+)",
        r"CUDA Malloc Failed![^\n]*",
        r"error:[^\n]+",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            if match.groups():
                return " ".join(group.strip() for group in match.groups() if group).strip()
            return match.group(0).strip()
    return text.splitlines()[-1].strip()


def parse_metrics(output: str) -> Dict[str, object]:
    metrics: Dict[str, object] = {
        "rmse": {},
        "relative_error": {},
        "timing_ms": {},
        "targets": [],
    }

    rmse_patterns = {
        "pulse_compression": [
            r"脉冲压缩 RMSE:\s*([0-9.eE+-]+)",
            r"\[算子 1\][\s\S]*?精度对齐 \(RMSE\):\s*([0-9.eE+-]+)",
            r"\[算子 1\][\s\S]*?-\s*RMSE:\s*([0-9.eE+-]+)",
        ],
        "pulse_doppler": [
            r"多普勒处理 RMSE:\s*([0-9.eE+-]+)",
            r"\[算子 2\][\s\S]*?精度对齐 \(RMSE\):\s*([0-9.eE+-]+)",
            r"\[算子 2\][\s\S]*?-\s*RMSE:\s*([0-9.eE+-]+)",
        ],
        "ca_cfar": [
            r"CA-CFAR RMSE:\s*([0-9.eE+-]+)",
            r"\[算子 3\][\s\S]*?精度对齐 \(RMSE\):\s*([0-9.eE+-]+)",
            r"\[算子 3\][\s\S]*?-\s*RMSE:\s*([0-9.eE+-]+)",
        ],
    }
    for key, pattern in rmse_patterns.items():
        for candidate in pattern:
            match = re.search(candidate, output)
            if match:
                metrics["rmse"][key] = float(match.group(1))
                break

    relative_error_patterns = {
        "pulse_compression": [
            r"脉冲压缩 相对误差:\s*([0-9.eE+-]+)",
            r"\[算子 1\][\s\S]*?相对误差:\s*([0-9.eE+-]+)",
        ],
        "pulse_doppler": [
            r"多普勒处理 相对误差:\s*([0-9.eE+-]+)",
            r"\[算子 2\][\s\S]*?相对误差:\s*([0-9.eE+-]+)",
        ],
        "ca_cfar": [
            r"CA-CFAR 相对误差:\s*([0-9.eE+-]+)",
            r"\[算子 3\][\s\S]*?相对误差:\s*([0-9.eE+-]+)",
        ],
    }
    for key, pattern in relative_error_patterns.items():
        for candidate in pattern:
            match = re.search(candidate, output)
            if match:
                metrics["relative_error"][key] = float(match.group(1))
                break

    timing_match = re.search(
        r"(?:CPU|GPU)?\s*耗时统计\(ms\):\s*pulse_compression=([0-9.eE+-]+),\s*"
        r"pulse_doppler=([0-9.eE+-]+),\s*ca_cfar\+nms=([0-9.eE+-]+),\s*ambgfun=([0-9.eE+-]+)",
        output,
    )
    if timing_match:
        metrics["timing_ms"] = {
            "pulse_compression": float(timing_match.group(1)),
            "pulse_doppler": float(timing_match.group(2)),
            "ca_cfar_nms": float(timing_match.group(3)),
            "ambgfun": float(timing_match.group(4)),
        }
    else:
        timing_keys = {
            "pulse_compression": r"pulse_compression\s*=\s*([0-9.eE+-]+)",
            "pulse_doppler": r"pulse_doppler\s*=\s*([0-9.eE+-]+)",
            "ca_cfar_nms": r"ca_cfar\+nms\s*=\s*([0-9.eE+-]+)",
            "ambgfun": r"ambgfun\s*=\s*([0-9.eE+-]+)",
        }
        for key, pattern in timing_keys.items():
            match = re.search(pattern, output)
            if match:
                metrics["timing_ms"][key] = float(match.group(1))

    target_bin_patterns = [
        r"目标通道索引:\s*(\d+)",
        r"锁定目标通道:\s*行索引\s*\[(\d+)\]",
        r"当前最强目标通道=第\s*(\d+)\s*行",
    ]
    for pattern in target_bin_patterns:
        target_bin_match = re.search(pattern, output)
        if target_bin_match:
            metrics["target_bin"] = int(target_bin_match.group(1))
            break

    detection_count_patterns = [
        r"检测目标数量:\s*(\d+)",
        r"检测到目标数量:\s*(\d+)",
        r"凝聚后真实目标数量:\s*(\d+)",
        r"NMS 完成:\s*目标数量=(\d+)",
    ]
    for pattern in detection_count_patterns:
        detection_count_match = re.search(pattern, output)
        if detection_count_match:
            metrics["detection_count"] = int(detection_count_match.group(1))
            break

    target_pattern = re.compile(
        r"(?:距离索引|发现目标！距离索引|目标距离索引)[=:：]\s*(\d+)\s*\|\s*物理距离[=:：]\s*([0-9.eE+-]+)\s*米"
    )
    metrics["targets"] = [
        {"index": int(match.group(1)), "range_m": float(match.group(2))}
        for match in target_pattern.finditer(output)
    ]
    return metrics


def load_array(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    return np.load(path, allow_pickle=False)


def compare_arrays(label: str, gpu_path: Path, cpu_path: Path) -> ArrayComparison:
    gpu_arr = load_array(gpu_path)
    cpu_arr = load_array(cpu_path)
    comparison = ArrayComparison(
        label=label,
        gpu_exists=gpu_arr is not None,
        cpu_exists=cpu_arr is not None,
    )

    if gpu_arr is None or cpu_arr is None:
        comparison.note = "导出文件缺失"
        return comparison

    comparison.dtype_gpu = str(gpu_arr.dtype)
    comparison.dtype_cpu = str(cpu_arr.dtype)
    comparison.shape_match = gpu_arr.shape == cpu_arr.shape

    if not comparison.shape_match:
        comparison.note = f"形状不一致: GPU {gpu_arr.shape}, CPU {cpu_arr.shape}"
        return comparison

    gpu_data = np.asarray(gpu_arr)
    cpu_data = np.asarray(cpu_arr)

    if np.iscomplexobj(gpu_data) or np.iscomplexobj(cpu_data):
        diff = gpu_data.astype(np.complex128) - cpu_data.astype(np.complex128)
        abs_diff = np.abs(diff)
        mse = np.mean(abs_diff ** 2)
    else:
        diff = gpu_data.astype(np.float64) - cpu_data.astype(np.float64)
        abs_diff = np.abs(diff)
        mse = np.mean(diff ** 2)

    comparison.rmse = float(math.sqrt(mse))
    cpu_energy = float(np.sum(np.abs(cpu_data.astype(np.complex128)) ** 2))
    diff_energy = float(np.sum(abs_diff ** 2))
    comparison.relative_error = None if cpu_energy <= 1e-24 else math.sqrt(diff_energy / cpu_energy)
    comparison.max_abs_diff = float(np.max(abs_diff))
    comparison.mean_abs_diff = float(np.mean(abs_diff))
    return comparison


def derive_detection_from_exports(
    signal_db: np.ndarray,
    thresh_db: np.ndarray,
    cluster_tol: int,
    min_peak_ratio: float = 0.01,
) -> List[int]:
    mask = signal_db > thresh_db
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []

    cluster_peaks: List[Tuple[int, float]] = []
    current_cluster = [int(indices[0])]
    for value in indices[1:]:
        idx = int(value)
        if idx - current_cluster[-1] <= cluster_tol:
            current_cluster.append(idx)
            continue

        peak_idx = max(current_cluster, key=lambda item: signal_db[item])
        cluster_peaks.append((peak_idx, float(signal_db[peak_idx])))
        current_cluster = [idx]

    peak_idx = max(current_cluster, key=lambda item: signal_db[item])
    cluster_peaks.append((peak_idx, float(signal_db[peak_idx])))

    strongest_db = max(peak_db for _, peak_db in cluster_peaks)
    min_peak_db = strongest_db + 10.0 * math.log10(min_peak_ratio)
    targets = [peak_idx for peak_idx, peak_db in cluster_peaks if peak_db >= min_peak_db]
    return targets


def compare_detection_results(data_dir: Path) -> Dict[str, object]:
    result: Dict[str, object] = {"available": False}
    required_files = {
        "gpu_signal": data_dir / "gpu_cfar_signal_db.npy",
        "gpu_thresh": data_dir / "gpu_cfar_thresh_db.npy",
        "gpu_bin": data_dir / "gpu_target_doppler_bin.npy",
        "cpu_signal": data_dir / "cpu_cfar_signal_db.npy",
        "cpu_thresh": data_dir / "cpu_cfar_thresh_db.npy",
        "cpu_bin": data_dir / "cpu_target_doppler_bin.npy",
    }
    if not all(path.exists() for path in required_files.values()):
        result["note"] = "CFAR 必需导出文件缺失"
        return result

    gpu_signal = np.load(required_files["gpu_signal"], allow_pickle=False)
    gpu_thresh = np.load(required_files["gpu_thresh"], allow_pickle=False)
    cpu_signal = np.load(required_files["cpu_signal"], allow_pickle=False)
    cpu_thresh = np.load(required_files["cpu_thresh"], allow_pickle=False)
    gpu_bin = int(np.load(required_files["gpu_bin"], allow_pickle=False).reshape(-1)[0])
    cpu_bin = int(np.load(required_files["cpu_bin"], allow_pickle=False).reshape(-1)[0])

    cluster_tol = 250
    gpu_targets = derive_detection_from_exports(gpu_signal, gpu_thresh, cluster_tol)
    cpu_targets = derive_detection_from_exports(cpu_signal, cpu_thresh, cluster_tol)

    result["available"] = True
    result["gpu_target_bin"] = gpu_bin
    result["cpu_target_bin"] = cpu_bin
    result["same_target_bin"] = gpu_bin == cpu_bin
    result["gpu_targets"] = gpu_targets
    result["cpu_targets"] = cpu_targets
    result["same_detection_count"] = len(gpu_targets) == len(cpu_targets)
    result["same_detection_indices"] = gpu_targets == cpu_targets
    result["signal_rmse_db"] = float(np.sqrt(np.mean((gpu_signal - cpu_signal) ** 2)))
    result["threshold_rmse_db"] = float(np.sqrt(np.mean((gpu_thresh - cpu_thresh) ** 2)))
    signal_energy = float(np.sum(cpu_signal.astype(np.float64) ** 2))
    threshold_energy = float(np.sum(cpu_thresh.astype(np.float64) ** 2))
    result["signal_relative_error"] = (
        None if signal_energy <= 1e-24 else float(np.sqrt(np.sum((gpu_signal - cpu_signal) ** 2) / signal_energy))
    )
    result["threshold_relative_error"] = (
        None if threshold_energy <= 1e-24 else float(np.sqrt(np.sum((gpu_thresh - cpu_thresh) ** 2) / threshold_energy))
    )
    return result


def zh_status(status: str) -> str:
    return {"passed": "通过", "failed": "失败", "unknown": "未知"}.get(status, status)


def normalize_report_text(text: str) -> str:
    text = text.replace("图形处理器", "GPU").replace("中央处理器", "CPU")

    def repl(match: re.Match[str]) -> str:
        token = match.group(0)
        if "e" in token.lower():
            return token
        return f"{float(token):.8e}"

    return re.sub(r"(?<![\w.])[-+]?\d+\.\d+(?![\w.])", repl, text)


def build_report(
    gpu_result: RunResult,
    cpu_result: RunResult,
    array_comparisons: List[ArrayComparison],
    detection_comparison: Dict[str, object],
    report_path: Path,
) -> str:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    report_path_rel = report_path.relative_to(ROOT)
    lines: List[str] = []
    lines.append("# 任务一 GPU/CPU 对比报告")
    lines.append("")
    lines.append(f"- 生成时间: `{now}`")
    lines.append("- 仓库根目录: `.`")
    lines.append(f"- 报告文件: `{report_path_rel.as_posix()}`")
    lines.append("")

    lines.append("## 1. 执行概览")
    lines.append("")
    lines.append("| 版本 | 状态 | 退出码 | 进程总耗时(s) | 备注 |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for result in [gpu_result, cpu_result]:
        note = result.failure_reason or "-"
        lines.append(f"| {result.name} | {zh_status(result.status)} | {result.returncode} | {result.duration_sec:.3e} | {escape_cell(note)} |")
    lines.append("")

    lines.append("## 2. 应用程序输出指标")
    lines.append("")
    lines.append("| 指标 | GPU | CPU |")
    lines.append("| --- | ---: | ---: |")
    metric_rows = [
        ("进程总耗时(s)", ("duration_sec", None)),
        ("脉冲压缩 RMSE", ("rmse", "pulse_compression")),
        ("脉冲压缩 相对误差", ("relative_error", "pulse_compression")),
        ("多普勒处理 RMSE", ("rmse", "pulse_doppler")),
        ("多普勒处理 相对误差", ("relative_error", "pulse_doppler")),
        ("CA-CFAR RMSE", ("rmse", "ca_cfar")),
        ("CA-CFAR 相对误差", ("relative_error", "ca_cfar")),
        ("目标通道索引", ("target_bin", None)),
        ("检测目标数量", ("detection_count", None)),
        ("pulse_compression 耗时(ms)", ("timing_ms", "pulse_compression")),
        ("pulse_doppler 耗时(ms)", ("timing_ms", "pulse_doppler")),
        ("ca_cfar+nms 耗时(ms)", ("timing_ms", "ca_cfar_nms")),
        ("ambgfun 耗时(ms)", ("timing_ms", "ambgfun")),
    ]
    for label, (key1, key2) in metric_rows:
        gpu_value = get_metric_value(gpu_result, key1, key2)
        cpu_value = get_metric_value(cpu_result, key1, key2)
        lines.append(f"| {label} | {fmt_value(gpu_value)} | {fmt_value(cpu_value)} |")
    lines.append("")

    lines.append("## 3. 检测结果对比")
    lines.append("")
    if detection_comparison.get("available"):
        if gpu_result.status != "passed" or cpu_result.status != "passed":
            lines.append(
                "- 注意: 本节对比基于 `datas/task1` 中现有导出文件，当前至少有一个可执行程序在本次运行中未成功完成。"
            )
        lines.append(f"- GPU 目标通道: `{detection_comparison['gpu_target_bin']}`")
        lines.append(f"- CPU 目标通道: `{detection_comparison['cpu_target_bin']}`")
        lines.append(f"- 目标通道是否一致: `{detection_comparison['same_target_bin']}`")
        lines.append(f"- GPU 检测索引: `{detection_comparison['gpu_targets']}`")
        lines.append(f"- CPU 检测索引: `{detection_comparison['cpu_targets']}`")
        lines.append(f"- 检测数量是否一致: `{detection_comparison['same_detection_count']}`")
        lines.append(f"- 检测索引是否完全一致: `{detection_comparison['same_detection_indices']}`")
        lines.append(f"- CFAR 信号 dB RMSE: `{detection_comparison['signal_rmse_db']:.8e}`")
        lines.append(
            f"- CFAR 信号 dB 相对误差（以 CPU 为基准）: `{fmt_value(detection_comparison.get('signal_relative_error'))}`"
        )
        lines.append(f"- CFAR 阈值 dB RMSE: `{detection_comparison['threshold_rmse_db']:.8e}`")
        lines.append(
            f"- CFAR 阈值 dB 相对误差（以 CPU 为基准）: `{fmt_value(detection_comparison.get('threshold_relative_error'))}`"
        )
    else:
        lines.append(f"- 无法完成检测结果对比: `{detection_comparison.get('note', 'unknown reason')}`")
    lines.append("")

    lines.append("## 4. 导出数据文件对比（以 CPU 实现为基准）")
    lines.append("")
    lines.append("| 数据项 | GPU 文件 | CPU 文件 | 形状一致 | RMSE | 相对误差（以 CPU 为基准） | 最大绝对差 | 平均绝对差 | 备注 |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for item in array_comparisons:
        gpu_file = f"`gpu_{item.label}.npy`" if item.gpu_exists else "缺失"
        cpu_file = f"`cpu_{item.label}.npy`" if item.cpu_exists else "缺失"
        shape_match = "-" if item.shape_match is None else ("是" if item.shape_match else "否")
        lines.append(
            "| "
            f"{item.label} | {gpu_file} | {cpu_file} | {shape_match} | "
            f"{fmt_value(item.rmse)} | {fmt_value(item.relative_error)} | "
            f"{fmt_value(item.max_abs_diff)} | {fmt_value(item.mean_abs_diff)} | "
            f"{escape_cell(item.note or '-')} |"
        )
    lines.append("")

    lines.append("## 5. 结论")
    lines.append("")
    summary_lines = summarize_results(gpu_result, cpu_result, detection_comparison, array_comparisons)
    for line in summary_lines:
        lines.append(f"- {line}")
    lines.append("")

    lines.append("## 6. 原始程序输出")
    lines.append("")
    lines.append("### GPU")
    lines.append("")
    lines.append("```text")
    lines.append(normalize_report_text((gpu_result.stdout or "").rstrip()))
    if gpu_result.stderr:
        lines.append("[stderr]")
        lines.append(normalize_report_text(gpu_result.stderr.rstrip()))
    lines.append("```")
    lines.append("")
    lines.append("### CPU")
    lines.append("")
    lines.append("```text")
    lines.append(normalize_report_text((cpu_result.stdout or "").rstrip()))
    if cpu_result.stderr:
        lines.append("[stderr]")
        lines.append(normalize_report_text(cpu_result.stderr.rstrip()))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def summarize_results(
    gpu_result: RunResult,
    cpu_result: RunResult,
    detection_comparison: Dict[str, object],
    array_comparisons: List[ArrayComparison],
) -> List[str]:
    lines: List[str] = []
    if gpu_result.status != "passed":
        lines.append(f"GPU 版本运行失败，原因: {gpu_result.failure_reason or 'unknown'}。")
    else:
        lines.append("GPU 版本成功运行。")

    if cpu_result.status != "passed":
        lines.append(f"CPU 版本运行失败，原因: {cpu_result.failure_reason or 'unknown'}。")
    else:
        lines.append("CPU 版本成功运行。")

    if detection_comparison.get("available"):
        if detection_comparison.get("same_target_bin") and detection_comparison.get("same_detection_indices"):
            lines.append("GPU/CPU 检测目标通道和最终检测索引一致。")
        else:
            lines.append("GPU/CPU 检测结果存在差异，需要重点复核 CFAR 与 NMS 链路。")
    else:
        lines.append("检测结果未完成对比，报告仅包含执行状态和已有导出文件诊断。")

    valid_array_comparisons = [item for item in array_comparisons if item.rmse is not None]
    if valid_array_comparisons:
        worst = max(valid_array_comparisons, key=lambda item: item.max_abs_diff or -1.0)
        lines.append(
            f"已比较 {len(valid_array_comparisons)} 组导出数据，当前最大绝对差出现在 {worst.label}，值为 {worst.max_abs_diff:.8e}。"
        )
    else:
        lines.append("没有拿到可直接比较的 GPU/CPU 导出文件对。")

    gpu_timing = gpu_result.metrics.get("timing_ms", {})
    cpu_timing = cpu_result.metrics.get("timing_ms", {})
    if gpu_timing and cpu_timing:
        speedups = []
        for key in ["pulse_compression", "pulse_doppler", "ca_cfar_nms", "ambgfun"]:
            gpu_ms = gpu_timing.get(key)
            cpu_ms = cpu_timing.get(key)
            if isinstance(gpu_ms, (int, float)) and isinstance(cpu_ms, (int, float)) and gpu_ms > 0:
                speedups.append(f"{key}≈{cpu_ms / gpu_ms:.2e}x")
        if speedups:
            lines.append("按应用输出统计的 CPU/GPU 速度比: " + ", ".join(speedups) + "。")
    return lines


def get_metric_value(run_result: RunResult, key1: str, key2: Optional[str]) -> Optional[object]:
    if key1 == "duration_sec":
        return run_result.duration_sec

    metrics = run_result.metrics
    if key2 is None:
        return metrics.get(key1)
    bucket = metrics.get(key1)
    if isinstance(bucket, dict):
        return bucket.get(key2)
    return None


def fmt_value(value: Optional[object]) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.8e}"
    return str(value)


def escape_cell(text: str) -> str:
    return normalize_report_text(text).replace("\n", " ").replace("|", "\\|")


def main() -> int:
    args = parse_args()
    build_dir = args.build_dir.resolve()
    data_dir = args.data_dir.resolve()
    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    gpu_exe = build_dir / "task1_radar_gpu"
    cpu_exe = build_dir / "task1_radar_cpu"

    missing = [str(path) for path in [gpu_exe, cpu_exe] if not path.exists()]
    if missing:
        print("Missing executables:", *missing, sep="\n", file=sys.stderr)
        return 2

    gpu_result = run_binary("GPU", gpu_exe, build_dir, args.timeout)
    cpu_result = run_binary("CPU", cpu_exe, build_dir, args.timeout)

    array_labels = [
        "pc_profile_db",
        "doppler_power_matrix",
        "cfar_signal_db",
        "cfar_thresh_db",
        "target_doppler_bin",
        "ambg_matrix",
    ]
    array_comparisons = [
        compare_arrays(
            label,
            data_dir / f"gpu_{label}.npy",
            data_dir / f"cpu_{label}.npy",
        )
        for label in array_labels
    ]

    detection_comparison = compare_detection_results(data_dir)
    report = build_report(gpu_result, cpu_result, array_comparisons, detection_comparison, report_path)
    report_path.write_text(report, encoding="utf-8")

    print(f"Report written to: {report_path}")
    print(f"GPU status: {gpu_result.status} (code={gpu_result.returncode})")
    if gpu_result.failure_reason:
        print(f"GPU failure reason: {gpu_result.failure_reason}")
    print(f"CPU status: {cpu_result.status} (code={cpu_result.returncode})")
    if cpu_result.failure_reason:
        print(f"CPU failure reason: {cpu_result.failure_reason}")

    if args.strict:
        array_mismatch = any(
            item.shape_match is False or (item.rmse is None and item.note)
            for item in array_comparisons
        )
        detection_mismatch = detection_comparison.get("available") and (
            not detection_comparison.get("same_target_bin")
            or not detection_comparison.get("same_detection_indices")
        )
        if gpu_result.status != "passed" or cpu_result.status != "passed" or array_mismatch or detection_mismatch:
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
