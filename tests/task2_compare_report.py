#!/usr/bin/env python3
"""Run task2 GPU/CPU apps, compare outputs, and generate a Markdown report."""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = ROOT / "build"
DEFAULT_DATA_DIR = ROOT / "datas" / "task2"
DEFAULT_REPORT_PATH = ROOT / "tests" / "task2_comparison_report.md"


@dataclass
class RunResult:
    name: str
    command: List[str]
    returncode: int
    duration_sec: float
    start_time: float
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
    parser = argparse.ArgumentParser(description="Run task2 GPU/CPU apps and generate a comparison report.")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def run_binary(name: str, executable: Path, cwd: Path, timeout_sec: int) -> RunResult:
    wall_start = time.time()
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
            start_time=wall_start,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        duration_sec = time.perf_counter() - start
        result = RunResult(
            name=name,
            command=[str(executable)],
            returncode=124,
            duration_sec=duration_sec,
            start_time=wall_start,
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
            status="failed",
            failure_reason=f"timeout after {timeout_sec}s",
        )
        result.metrics = parse_metrics(result.stdout)
        return result

    result.metrics = parse_metrics(result.stdout)
    if result.returncode == 0:
        result.status = "passed"
    else:
        result.status = "failed"
        result.failure_reason = extract_failure_reason(result.stdout, result.stderr)
    return result


def extract_failure_reason(stdout: str, stderr: str) -> str:
    text = "\n".join([part for part in [stdout, stderr] if part]).strip()
    if not text:
        return "unknown failure"
    patterns = [
        r"what\(\):\s*(.+)",
        r"CUDA Malloc Failed![^\n]*",
        r"terminate called after throwing an instance of '.+?'\s+what\(\):\s*(.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            return " ".join(group.strip() for group in match.groups() if group).strip() or match.group(0).strip()
    return text.splitlines()[-1].strip()


def parse_metrics(output: str) -> Dict[str, object]:
    metrics: Dict[str, object] = {
        "timings_ms": {},
        "peak_count": None,
        "first_peak_index": None,
        "first_peak_time_s": None,
        "spectrogram_shape": None,
        "cwt_shape": None,
        "kalman_mean_hz": None,
        "spectrogram_peak": None,
        "cwt_peak": None,
    }

    patterns = {
        "peak_count": r"(?:显著峰值个数|显著峰数量)\s*[=:：]\s*(\d+)",
        "first_peak_index": r"首个显著特征点位置\s*[=:：]\s*(\d+)",
        "first_peak_time_s": r"首个显著特征点位置\s*[=:：]\s*\d+\s*\(t=([0-9.eE+-]+)\s*s\)",
        "kalman_mean_hz": r"(?:Kalman 跟踪均值|跟踪均值)\s*[=:：]\s*([0-9.eE+-]+)\s*Hz",
        "spectrogram_peak": r"(?:Spectrogram 最大能量|时频谱图最大能量)\s*[=:：]\s*([0-9.eE+-]+)",
        "cwt_peak": r"(?:CWT 最大响应幅值|连续小波变换最大响应幅值)\s*[=:：]\s*([0-9.eE+-]+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match:
            value = match.group(1)
            metrics[key] = int(value) if key in {"peak_count", "first_peak_index"} else float(value)

    for key, pattern in {
        "spectrogram_shape": r"频谱图尺寸\s*[=:：]\s*(\d+)\s*x\s*(\d+)",
        "cwt_shape": r"小波矩阵尺寸\s*[=:：]\s*(\d+)\s*x\s*(\d+)",
    }.items():
        match = re.search(pattern, output)
        if match:
            metrics[key] = (int(match.group(1)), int(match.group(2)))

    timing_patterns = {
        "waveform_generation": r"波形生成与回波模拟\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "filtering": r"滤波器设计与去噪\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "bspline": r"B\s*样条平滑\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "feature_extraction": r"多域特征提取(?:合计)?\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "feature_spectrogram": r"Spectrogram 时频分析\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "feature_hilbert": r"Hilbert 解析信号\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "feature_fm_demod": r"FM 解调\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "feature_correlate": r"互相关\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "feature_cwt": r"CWT 连续小波变换\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "feature_fusion": r"特征归一化与融合\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "peak_finding": r"峰值定位\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "kalman": r"Kalman 参数估计\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
        "total": r"总耗时\s*[=:：]\s*([0-9.eE+-]+)\s*ms",
    }
    for key, pattern in timing_patterns.items():
        match = re.search(pattern, output)
        if match:
            metrics["timings_ms"][key] = float(match.group(1))

    return metrics


def load_array(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    return np.load(path, allow_pickle=False)


def compare_arrays(label: str, gpu_path: Path, cpu_path: Path) -> ArrayComparison:
    gpu_arr = load_array(gpu_path)
    cpu_arr = load_array(cpu_path)
    comparison = ArrayComparison(label=label, gpu_exists=gpu_arr is not None, cpu_exists=cpu_arr is not None)

    if gpu_arr is None or cpu_arr is None:
        comparison.note = "导出文件缺失"
        return comparison
    comparison.dtype_gpu = str(gpu_arr.dtype)
    comparison.dtype_cpu = str(cpu_arr.dtype)
    if gpu_arr.shape != cpu_arr.shape:
        comparison.shape_match = False
        comparison.note = f"形状不一致: GPU {gpu_arr.shape}, CPU {cpu_arr.shape}"
        return comparison

    comparison.shape_match = True
    cpu_data = np.asarray(cpu_arr)
    if np.iscomplexobj(gpu_arr) or np.iscomplexobj(cpu_arr):
        diff = gpu_arr.astype(np.complex128) - cpu_arr.astype(np.complex128)
        abs_diff = np.abs(diff)
        mse = np.mean(abs_diff ** 2)
    else:
        diff = gpu_arr.astype(np.float64) - cpu_arr.astype(np.float64)
        abs_diff = np.abs(diff)
        mse = np.mean(diff ** 2)
    comparison.rmse = float(math.sqrt(mse))
    cpu_energy = float(np.sum(np.abs(cpu_data.astype(np.complex128)) ** 2))
    diff_energy = float(np.sum(abs_diff ** 2))
    comparison.relative_error = None if cpu_energy <= 1e-24 else float(math.sqrt(diff_energy / cpu_energy))
    comparison.max_abs_diff = float(np.max(abs_diff))
    comparison.mean_abs_diff = float(np.mean(abs_diff))
    return comparison


def format_float(value: Optional[float], precision: int = 6) -> str:
    if value is None:
        return "-"
    return f"{value:.{precision}e}"


def format_percent(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{value:.2e}%"


def zh_bool(value: bool) -> str:
    return "是" if value else "否"


def zh_status(status: str) -> str:
    return {
        "passed": "通过",
        "failed": "失败",
        "unknown": "未知",
    }.get(status, status)


def normalize_report_text(text: str) -> str:
    text = text.replace("图形处理器", "GPU").replace("中央处理器", "CPU")

    def repl(match: re.Match[str]) -> str:
        token = match.group(0)
        if "e" in token.lower():
            return token
        return f"{float(token):.8e}"

    return re.sub(r"(?<![\w.])[-+]?\d+\.\d+(?![\w.])", repl, text)


METRIC_LABELS = {
    "peak_count": "显著峰值个数",
    "first_peak_index": "首个显著特征点索引",
    "first_peak_time_s": "首个显著特征点时间(s)",
    "spectrogram_shape": "频谱图尺寸",
    "cwt_shape": "小波矩阵尺寸",
    "kalman_mean_hz": "Kalman 跟踪均值(Hz)",
    "spectrogram_peak": "Spectrogram 最大能量",
    "cwt_peak": "CWT 最大响应幅值",
}


ARRAY_LABELS = {
    "target_signal": "目标信号",
    "rx_signal": "接收信号",
    "filtered_signal": "滤波后信号",
    "smoothed_signal": "平滑后信号",
    "demod_signal": "解调信号",
    "corr_signal": "相关信号",
    "fused_feature": "多域融合特征",
    "estimated_freq": "Kalman 估计频率",
    "peak_indices": "峰值索引",
    "sxx_freqs": "频谱频率轴",
    "sxx_times": "频谱时间轴",
    "sxx_matrix": "频谱矩阵",
    "cwt_abs_matrix": "小波幅值矩阵",
}


def locate_output_file(data_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    for name in candidates:
        path = data_dir / name
        if path.exists():
            return path
    return None


def fresh_output_path(run_result: RunResult, data_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    if run_result.status != "passed":
        return None
    for name in candidates:
        path = data_dir / name
        if path.exists() and path.stat().st_mtime >= run_result.start_time - 1.0:
            return path
    return None


def compute_speedup(gpu_ms: Optional[float], cpu_ms: Optional[float]) -> Optional[float]:
    if gpu_ms is None or cpu_ms is None or gpu_ms <= 1e-12:
        return None
    return cpu_ms / gpu_ms


def build_report(
    gpu_result: RunResult,
    cpu_result: RunResult,
    comparisons: List[ArrayComparison],
) -> str:
    lines: List[str] = []
    lines.append("# 任务二 GPU/CPU 对比报告")
    lines.append("")
    lines.append("## 1. 执行概览")
    lines.append("")
    lines.append("| 项目 | GPU | CPU |")
    lines.append("| --- | --- | --- |")
    lines.append(f"| 状态 | {zh_status(gpu_result.status)} | {zh_status(cpu_result.status)} |")
    lines.append(f"| 退出码 | {gpu_result.returncode} | {cpu_result.returncode} |")
    lines.append(f"| 进程总耗时(s) | {gpu_result.duration_sec:.3e} | {cpu_result.duration_sec:.3e} |")
    lines.append(
        f"| 失败原因 | {gpu_result.failure_reason or '-'} | {cpu_result.failure_reason or '-'} |"
    )
    lines.append("")
    lines.append("## 2. 关键指标")
    lines.append("")
    lines.append("| 指标 | GPU | CPU |")
    lines.append("| --- | --- | --- |")

    def metric(name: str, fmt: str = "float") -> None:
        gpu_value = gpu_result.metrics.get(name)
        cpu_value = cpu_result.metrics.get(name)
        if fmt == "int":
            gpu_text = "-" if gpu_value is None else str(gpu_value)
            cpu_text = "-" if cpu_value is None else str(cpu_value)
        elif fmt == "shape":
            gpu_text = "-" if gpu_value is None else f"{gpu_value[0]} x {gpu_value[1]}"
            cpu_text = "-" if cpu_value is None else f"{cpu_value[0]} x {cpu_value[1]}"
        else:
            gpu_text = format_float(gpu_value)
            cpu_text = format_float(cpu_value)
        lines.append(f"| {METRIC_LABELS.get(name, name)} | {gpu_text} | {cpu_text} |")

    metric("peak_count", "int")
    metric("first_peak_index", "int")
    metric("first_peak_time_s")
    metric("spectrogram_shape", "shape")
    metric("cwt_shape", "shape")
    metric("kalman_mean_hz")
    metric("spectrogram_peak")
    metric("cwt_peak")
    lines.append("")

    lines.append("## 3. 标量指标差异（以 CPU 实现为基准）")
    lines.append("")
    lines.append("| 指标 | GPU | CPU | 绝对差 | 相对误差（以 CPU 为基准） |")
    lines.append("| --- | --- | --- | --- | --- |")
    scalar_keys = [
        ("peak_count", "int"),
        ("first_peak_index", "int"),
        ("first_peak_time_s", "float"),
        ("kalman_mean_hz", "float"),
        ("spectrogram_peak", "float"),
        ("cwt_peak", "float"),
    ]
    for key, kind in scalar_keys:
        gpu_value = gpu_result.metrics.get(key)
        cpu_value = cpu_result.metrics.get(key)
        if gpu_value is None or cpu_value is None:
            abs_diff = None
            rel_diff = None
        else:
            abs_diff = abs(float(gpu_value) - float(cpu_value))
            denom = abs(float(cpu_value))
            rel_diff = None if denom <= 1e-12 else abs_diff / denom * 100.0
        gpu_text = "-" if gpu_value is None else (str(gpu_value) if kind == "int" else format_float(float(gpu_value)))
        cpu_text = "-" if cpu_value is None else (str(cpu_value) if kind == "int" else format_float(float(cpu_value)))
        lines.append(
            f"| {METRIC_LABELS.get(key, key)} | {gpu_text} | {cpu_text} | {format_float(abs_diff)} | {format_percent(rel_diff)} |"
        )
    lines.append("")

    lines.append("## 4. 阶段耗时")
    lines.append("")
    lines.append("| 阶段 | GPU (ms) | CPU (ms) | CPU/GPU 加速比 |")
    lines.append("| --- | --- | --- | --- |")
    timing_keys = [
        ("waveform_generation", "波形生成与回波模拟"),
        ("filtering", "滤波器设计与去噪"),
        ("bspline", "B 样条平滑"),
        ("feature_extraction", "多域特征提取合计"),
        ("feature_spectrogram", "Spectrogram 时频分析"),
        ("feature_hilbert", "Hilbert 解析信号"),
        ("feature_fm_demod", "FM 解调"),
        ("feature_correlate", "互相关"),
        ("feature_cwt", "CWT 连续小波变换"),
        ("feature_fusion", "特征归一化与融合"),
        ("peak_finding", "峰值定位"),
        ("kalman", "Kalman 参数估计"),
        ("total", "总耗时"),
    ]
    for key, label in timing_keys:
        gpu_value = gpu_result.metrics.get("timings_ms", {}).get(key)
        cpu_value = cpu_result.metrics.get("timings_ms", {}).get(key)
        speedup = compute_speedup(gpu_value, cpu_value)
        speedup_text = "-" if speedup is None else f"{speedup:.3e}x"
        lines.append(
            f"| {label} | {format_float(gpu_value, 3)} | {format_float(cpu_value, 3)} | {speedup_text} |"
        )
    lines.append("")

    lines.append("## 5. 导出数据文件对比（以 CPU 实现为基准）")
    lines.append("")
    lines.append("| 数据项 | GPU 文件 | CPU 文件 | GPU 类型 | CPU 类型 | 形状一致 | RMSE | 相对误差（以 CPU 为基准） | 最大绝对差 | 平均绝对差 | 备注 |")
    lines.append("| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for item in comparisons:
        lines.append(
            f"| {ARRAY_LABELS.get(item.label, item.label)} | {zh_bool(item.gpu_exists)} | {zh_bool(item.cpu_exists)} | "
            f"{item.dtype_gpu or '-'} | {item.dtype_cpu or '-'} | "
            f"{'-' if item.shape_match is None else zh_bool(item.shape_match)} | "
            f"{format_float(item.rmse)} | {format_float(item.relative_error)} | "
            f"{format_float(item.max_abs_diff)} | {format_float(item.mean_abs_diff)} | "
            f"{item.note or '-'} |"
        )
    lines.append("")

    lines.append("## 6. 原始程序输出")
    lines.append("")
    lines.append("### GPU 标准输出")
    lines.append("")
    lines.append("```text")
    lines.append(normalize_report_text(gpu_result.stdout.strip()) or "(空)")
    if gpu_result.stderr:
        lines.append("[stderr]")
        lines.append(normalize_report_text(gpu_result.stderr.strip()))
    lines.append("```")
    lines.append("")
    lines.append("### CPU 标准输出")
    lines.append("")
    lines.append("```text")
    lines.append(normalize_report_text(cpu_result.stdout.strip()) or "(空)")
    if cpu_result.stderr:
        lines.append("[stderr]")
        lines.append(normalize_report_text(cpu_result.stderr.strip()))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    build_dir = args.build_dir.resolve()
    data_dir = args.data_dir.resolve()
    report_path = args.report.resolve()

    gpu_exe = build_dir / "task2_feature_gpu"
    cpu_exe = build_dir / "task2_feature_cpu"

    gpu_result = run_binary("gpu", gpu_exe, build_dir, args.timeout)
    cpu_result = run_binary("cpu", cpu_exe, build_dir, args.timeout)

    comparisons = []
    mapping: Dict[str, Tuple[Sequence[str], Sequence[str]]] = {
        "target_signal": (("gpu_target_signal.npy",), ("cpu_target_signal.npy",)),
        "rx_signal": (("gpu_rx_signal.npy",), ("cpu_rx_signal.npy",)),
        "filtered_signal": (("gpu_filtered_signal.npy",), ("cpu_filtered_signal.npy",)),
        "smoothed_signal": (("gpu_smoothed_signal.npy",), ("cpu_smoothed_signal.npy",)),
        "demod_signal": (("gpu_demod_signal.npy",), ("cpu_demod_signal.npy",)),
        "corr_signal": (("gpu_corr_signal.npy",), ("cpu_corr_signal.npy",)),
        "fused_feature": (("gpu_fused_feature.npy",), ("cpu_fused_feature.npy",)),
        "estimated_freq": (("gpu_estimated_freq.npy",), ("cpu_estimated_freq.npy",)),
        "peak_indices": (("gpu_peak_indices.npy",), ("cpu_peak_indices.npy",)),
        "sxx_freqs": (("gpu_sxx_freqs.npy",), ("cpu_sxx_freqs.npy",)),
        "sxx_times": (("gpu_sxx_times.npy",), ("cpu_sxx_times.npy",)),
        "sxx_matrix": (("gpu_sxx_matrix.npy",), ("cpu_sxx_matrix.npy",)),
        "cwt_abs_matrix": (("gpu_cwt_abs_matrix.npy",), ("cpu_cwt_abs_matrix.npy",)),
    }
    for label, (gpu_candidates, cpu_candidates) in mapping.items():
        gpu_path = fresh_output_path(gpu_result, data_dir, gpu_candidates)
        cpu_path = fresh_output_path(cpu_result, data_dir, cpu_candidates)
        comparisons.append(
            compare_arrays(
                label,
                gpu_path if gpu_path is not None else data_dir / gpu_candidates[0],
                cpu_path if cpu_path is not None else data_dir / cpu_candidates[0],
            )
        )

    report = build_report(gpu_result, cpu_result, comparisons)
    report_path.write_text(report, encoding="utf-8")

    has_failure = gpu_result.status != "passed" or cpu_result.status != "passed"
    has_mismatch = any(
        item.gpu_exists and item.cpu_exists and item.shape_match and item.rmse is not None and item.rmse > 1e-3
        for item in comparisons
        if item.label not in {"peak_indices"}
    )

    print(f"Report written to: {report_path}")
    print(f"GPU status: {gpu_result.status} (code={gpu_result.returncode})")
    print(f"CPU status: {cpu_result.status} (code={cpu_result.returncode})")

    if args.strict and (has_failure or has_mismatch):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
