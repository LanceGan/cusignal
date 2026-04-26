#!/usr/bin/env python3
"""绘制任务一/任务二的 GPU 或 CPU 结果图。

示例：
  python3 plot_cpp_result.py task1-gpu
  python3 plot_cpp_result.py task1-cpu
  python3 plot_cpp_result.py task2-gpu
  python3 plot_cpp_result.py task2-cpu
  python3 plot_cpp_result.py all
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path("datas")
DEFAULT_FIG_DIR = Path("figs")

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "cusignal_matplotlib"))

import matplotlib.pyplot as plt
from matplotlib import font_manager


TASK1_GPU = "task1-gpu"
TASK1_CPU = "task1-cpu"
TASK2_GPU = "task2-gpu"
TASK2_CPU = "task2-cpu"
ALL_MODES = [TASK1_GPU, TASK1_CPU, TASK2_GPU, TASK2_CPU]


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def configure_matplotlib() -> None:
    preferred_fonts = [
        "Noto Sans CJK SC",
        "Noto Sans CJK TC",
        "Noto Sans CJK JP",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Microsoft YaHei",
    ]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    selected_font = next((font for font in preferred_fonts if font in available_fonts), None)

    if selected_font is None:
        for font_path in font_manager.findSystemFonts():
            font_name = Path(font_path).name.lower()
            if any(token in font_name for token in ("noto", "sourcehan", "wqy", "simhei", "msyh")):
                font_manager.fontManager.addfont(font_path)
                selected_font = font_manager.FontProperties(fname=font_path).get_name()
                break

    fallback_fonts = ["DejaVu Sans"]
    if selected_font is not None:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [selected_font, *preferred_fonts, *fallback_fonts]
    else:
        plt.rcParams["font.sans-serif"] = [*preferred_fonts, *fallback_fonts]

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.linewidth"] = 1.5


configure_matplotlib()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="根据参数绘制任务一/任务二的 GPU 或 CPU 结果图。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=ALL_MODES + ["all"],
        default=TASK1_GPU,
        help="绘图模式：任务一 GPU、任务一 CPU、任务二 GPU、任务二 CPU，或全部生成。",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="结果数据根目录。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help="图片输出目录。",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="保存图片后同时弹出显示窗口。",
    )
    parser.add_argument(
        "--task1-fs",
        type=float,
        default=50e6,
        help="任务一采样率。",
    )
    parser.add_argument(
        "--task2-fs",
        type=float,
        default=1000.0,
        help="任务二采样率。",
    )
    return parser.parse_args()


def apply_strict_aesthetics(ax, enforce_y_zero: bool = False) -> None:
    ax.grid(False)
    for spine in ["top", "bottom", "left", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("black")
    if enforce_y_zero:
        ymin, ymax = ax.get_ylim()
        if ymax <= 0:
            ymax = 1.0
        ax.set_ylim(bottom=0, top=ymax * 1.1)


def load_required(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"缺少绘图数据文件：{display_path(path)}")
    return np.load(path, allow_pickle=False)


def load_first_existing(paths: Sequence[Path]) -> np.ndarray:
    for path in paths:
        if path.exists():
            return np.load(path, allow_pickle=False)
    candidates = ", ".join(display_path(path) for path in paths)
    raise FileNotFoundError(f"缺少绘图数据文件，候选路径：{candidates}")


def normalize_positive(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values - np.nanmin(values)


def cluster_targets(signal: np.ndarray, threshold: np.ndarray, max_gap: int = 250) -> List[int]:
    mask = np.asarray(signal) > np.asarray(threshold)
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []

    clusters: List[List[int]] = [[int(indices[0])]]
    for value in indices[1:]:
        idx = int(value)
        if idx - clusters[-1][-1] <= max_gap:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    peaks = [max(cluster, key=lambda item: signal[item]) for cluster in clusters]
    if not peaks:
        return []

    strongest = max(float(signal[idx]) for idx in peaks)
    # 保留接近主峰的候选，避免阈值附近的小毛刺被标为目标。
    min_peak = strongest - 20.0
    return [idx for idx in peaks if float(signal[idx]) >= min_peak]


def subplot_path(output_dir: Path, mode: str, index: int, slug: str) -> Path:
    return output_dir / f"{mode.replace('-', '_')}_{index:02d}_{slug}.png"


def save_single_subplot(path: Path, draw_fn, figsize: Tuple[float, float] = (8.0, 5.0)) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    draw_fn(fig, ax)
    plt.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def task1_prefix(mode: str) -> Tuple[str, str]:
    if mode == TASK1_GPU:
        return "gpu", "任务一 GPU 结果"
    if mode == TASK1_CPU:
        return "cpu", "任务一 CPU 结果"
    raise ValueError(f"非法任务一模式：{mode}")


def plot_task1(mode: str, data_root: Path, output_dir: Path, fs: float, show: bool) -> Path:
    prefix, _title_prefix = task1_prefix(mode)
    variant_label = "GPU" if mode == TASK1_GPU else "CPU"
    data_dir = data_root / "task1"

    pc_profile = load_required(data_dir / f"{prefix}_pc_profile_db.npy")
    doppler_matrix = load_required(data_dir / f"{prefix}_doppler_power_matrix.npy")
    cfar_signal = load_required(data_dir / f"{prefix}_cfar_signal_db.npy")
    cfar_threshold = load_required(data_dir / f"{prefix}_cfar_thresh_db.npy")
    target_bin = int(load_required(data_dir / f"{prefix}_target_doppler_bin.npy").reshape(-1)[0])
    ambg_matrix = load_required(data_dir / f"{prefix}_ambg_matrix.npy")
    waveform = load_required(data_dir / "data_waveform.npy")
    echo_matrix = load_required(data_dir / "data_echo_matrix.npy")

    c = 3e8
    samples_per_pulse = pc_profile.shape[0]
    ranges = np.arange(samples_per_pulse) * (c / (2.0 * fs))
    waveform_time_us = np.arange(waveform.shape[0]) / fs * 1e6
    echo_ranges = np.arange(echo_matrix.shape[1]) * (c / (2.0 * fs))
    echo_profile = np.abs(echo_matrix[0])

    pc_profile_plot = normalize_positive(pc_profile)
    cfar_shift = np.nanmin(cfar_signal)
    cfar_signal_plot = np.asarray(cfar_signal, dtype=np.float64) - cfar_shift
    cfar_threshold_plot = np.asarray(cfar_threshold, dtype=np.float64) - cfar_shift
    target_indices = cluster_targets(cfar_signal, cfar_threshold)

    rd_db = 10.0 * np.log10(np.asarray(doppler_matrix, dtype=np.float64) + 1e-10)
    delay_axis = np.arange(ambg_matrix.shape[0])
    doppler_axis = np.arange(ambg_matrix.shape[1])

    def draw_waveform(_fig, ax) -> None:
        ax.plot(waveform_time_us, np.real(waveform), color="#1f77b4", label="实部", linewidth=1.2)
        if np.max(np.abs(np.imag(waveform))) > 1e-7:
            ax.plot(waveform_time_us, np.imag(waveform), color="#d62728", label="虚部", linewidth=1.0, alpha=0.85)
        ax.set_title("1. 发射波形", fontsize=14, fontweight="bold")
        ax.set_xlabel("时间 / μs", fontsize=12)
        ax.set_ylabel("幅值", fontsize=12)
        ax.legend(frameon=False)
        apply_strict_aesthetics(ax)

    def draw_echo(_fig, ax) -> None:
        ax.plot(echo_ranges, echo_profile, color="#2ca02c", linewidth=1.0, label="第 1 个脉冲回波幅值")
        ax.set_title("2. 回波信号", fontsize=14, fontweight="bold")
        ax.set_xlabel("距离 / m", fontsize=12)
        ax.set_ylabel("幅值", fontsize=12)
        ax.legend(frameon=False)
        apply_strict_aesthetics(ax, enforce_y_zero=True)

    def draw_pc(_fig, ax) -> None:
        ax.plot(ranges, pc_profile_plot, color="#1f77b4", linewidth=1.5)
        ax.set_title(f"3. 脉冲压缩距离像({variant_label})", fontsize=14, fontweight="bold")
        ax.set_xlabel("距离 / m", fontsize=12)
        ax.set_ylabel("归一化幅值", fontsize=12)
        apply_strict_aesthetics(ax, enforce_y_zero=True)

    def draw_rd(fig_obj, ax) -> None:
        im = ax.imshow(
            rd_db,
            aspect="auto",
            cmap="jet",
            origin="lower",
            extent=[ranges[0], ranges[-1], 0, doppler_matrix.shape[0] - 1],
        )
        ax.axhline(target_bin, color="white", linestyle="--", linewidth=1.5, alpha=0.85)
        ax.set_title(f"4. Range-Doppler 功率热力图({variant_label})", fontsize=14, fontweight="bold")
        ax.set_xlabel("距离 / m", fontsize=12)
        ax.set_ylabel("多普勒通道", fontsize=12)
        apply_strict_aesthetics(ax)
        fig_obj.colorbar(im, ax=ax, label="功率 / dB")

    def draw_cfar(_fig, ax) -> None:
        ax.plot(ranges, cfar_signal_plot, color="#1f77b4", label=f"检测信号（通道 {target_bin}）", linewidth=1.5)
        ax.plot(ranges, cfar_threshold_plot, color="#d62728", linestyle="--", label="CA-CFAR 门限", linewidth=1.5)
        for idx in target_indices:
            if 0 <= idx < len(ranges):
                ax.plot(ranges[idx], cfar_signal_plot[idx], marker="X", color="gold", markersize=10, markeredgecolor="black")
                ax.annotate(
                    f"{ranges[idx]:.0f} m",
                    xy=(ranges[idx], cfar_signal_plot[idx]),
                    xytext=(10, 15),
                    textcoords="offset points",
                    fontsize=10,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.5),
                )
        ax.set_title(f"5. CA-CFAR 检测判决({variant_label})", fontsize=14, fontweight="bold")
        ax.set_xlabel("距离 / m", fontsize=12)
        ax.set_ylabel("归一化能量", fontsize=12)
        ax.legend(loc="upper right", frameon=False)
        apply_strict_aesthetics(ax, enforce_y_zero=True)

    def draw_ambg(fig_obj, ax) -> None:
        contour = ax.contourf(doppler_axis, delay_axis, ambg_matrix, levels=24, cmap="viridis")
        ax.set_title(f"6. 模糊函数({variant_label})", fontsize=14, fontweight="bold")
        ax.set_xlabel("多普勒频率索引", fontsize=12)
        ax.set_ylabel("时延索引", fontsize=12)
        apply_strict_aesthetics(ax)
        fig_obj.colorbar(contour, ax=ax)

    task1_draws = [
        ("waveform", draw_waveform),
        ("echo", draw_echo),
        ("pulse_compression", draw_pc),
        ("range_doppler", draw_rd),
        ("ca_cfar", draw_cfar),
        ("ambiguity_function", draw_ambg),
    ]

    fig = plt.figure(figsize=(18, 14))
    for index, (_slug, draw_fn) in enumerate(task1_draws, start=1):
        ax = plt.subplot(3, 2, index)
        draw_fn(fig, ax)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{mode.replace('-', '_')}_results.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    for index, (slug, draw_fn) in enumerate(task1_draws, start=1):
        save_single_subplot(subplot_path(output_dir, mode, index, slug), draw_fn)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return output_path


def task2_prefixes(mode: str) -> Tuple[List[str], str]:
    if mode == TASK2_GPU:
        return ["gpu"], "任务二 GPU 结果"
    if mode == TASK2_CPU:
        return ["cpu"], "任务二 CPU 结果"
    raise ValueError(f"非法任务二模式：{mode}")


def load_task2_array(data_dir: Path, prefixes: Sequence[str], name: str) -> np.ndarray:
    return load_first_existing([data_dir / f"{prefix}_{name}.npy" for prefix in prefixes])


def plot_task2(mode: str, data_root: Path, output_dir: Path, fs: float, show: bool) -> Path:
    prefixes, _title_prefix = task2_prefixes(mode)
    variant_label = "GPU" if mode == TASK2_GPU else "CPU"
    data_dir = data_root / "task2"

    target_signal = load_task2_array(data_dir, prefixes, "target_signal")
    rx_signal = load_task2_array(data_dir, prefixes, "rx_signal")
    filtered_signal = load_task2_array(data_dir, prefixes, "filtered_signal")
    smoothed_signal = load_task2_array(data_dir, prefixes, "smoothed_signal")
    demod_signal = load_task2_array(data_dir, prefixes, "demod_signal")
    corr_signal = load_task2_array(data_dir, prefixes, "corr_signal")
    fused_feature = load_task2_array(data_dir, prefixes, "fused_feature")
    estimated_freq = load_task2_array(data_dir, prefixes, "estimated_freq")
    peak_indices = load_task2_array(data_dir, prefixes, "peak_indices").astype(int).reshape(-1)
    sxx_freqs = load_task2_array(data_dir, prefixes, "sxx_freqs").reshape(-1)
    sxx_times = load_task2_array(data_dir, prefixes, "sxx_times").reshape(-1)
    sxx_matrix = load_task2_array(data_dir, prefixes, "sxx_matrix")
    cwt_abs_matrix = load_task2_array(data_dir, prefixes, "cwt_abs_matrix")

    n = len(target_signal)
    time_axis = np.arange(n) / fs
    corr_time = np.arange(len(corr_signal)) / fs
    fused_time = np.arange(len(fused_feature)) / fs
    demod_time = np.arange(len(demod_signal)) / fs

    sxx_extent = [sxx_times[0], sxx_times[-1], sxx_freqs[0], sxx_freqs[-1]] if sxx_times.size > 0 and sxx_freqs.size > 0 else None
    cwt_extent = [0.0, time_axis[-1] if len(time_axis) else 0.0, 1, cwt_abs_matrix.shape[0]]

    def draw_target(_fig, ax) -> None:
        ax.plot(time_axis, target_signal, color="#1f77b4", label="目标信号", linewidth=1.3)
        ax.set_title(f"1. 目标信号({variant_label})", fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("幅值")
        ax.legend(frameon=False)
        apply_strict_aesthetics(ax)

    def draw_rx(_fig, ax) -> None:
        ax.plot(time_axis, rx_signal, color="#d62728", label="接收信号", linewidth=1.0)
        ax.set_title(f"2. 接收信号({variant_label})", fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("幅值")
        ax.legend(frameon=False)
        apply_strict_aesthetics(ax)

    def draw_filtered(_fig, ax) -> None:
        ax.plot(time_axis, filtered_signal, color="#2ca02c", label="滤波后信号", linewidth=1.1)
        ax.set_title(f"3. FIR 滤波后信号({variant_label})", fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("幅值")
        ax.legend(frameon=False)
        apply_strict_aesthetics(ax)

    def draw_smoothed(_fig, ax) -> None:
        ax.plot(time_axis, smoothed_signal, color="#9467bd", label="B 样条平滑后信号", linewidth=1.1)
        ax.set_title(f"4. B 样条平滑后信号({variant_label})", fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("幅值")
        ax.legend(frameon=False)
        apply_strict_aesthetics(ax)

    def draw_fused(_fig, ax) -> None:
        ax.plot(fused_time, fused_feature, color="#1f77b4", linewidth=1.2, label="多域融合特征")
        ax.plot(corr_time, corr_signal / np.max(np.abs(corr_signal)) if np.max(np.abs(corr_signal)) > 0 else corr_signal,
                color="#7f7f7f", linewidth=0.9, alpha=0.55, label="归一化互相关参考")
        for idx in peak_indices[:8]:
            if 0 <= idx < len(fused_time):
                ax.axvline(fused_time[idx], color="#d62728", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_title(f"5. 多域融合特征峰值定位({variant_label})", fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("归一化响应")
        ax.legend(frameon=False)
        apply_strict_aesthetics(ax)

    def draw_spectrogram(fig_obj, ax) -> None:
        im = ax.imshow(sxx_matrix, aspect="auto", origin="lower", cmap="magma", extent=sxx_extent)
        ax.set_title(f"6. Spectrogram 时频谱({variant_label})", fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("频率 / Hz")
        apply_strict_aesthetics(ax)
        fig_obj.colorbar(im, ax=ax, label="功率谱密度")

    def draw_cwt(fig_obj, ax) -> None:
        im = ax.imshow(cwt_abs_matrix, aspect="auto", origin="lower", cmap="viridis", extent=cwt_extent)
        ax.set_title(f"7. CWT 小波幅值矩阵({variant_label})", fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("尺度索引")
        apply_strict_aesthetics(ax)
        fig_obj.colorbar(im, ax=ax, label="响应幅值")

    def draw_kalman(_fig, ax) -> None:
        ax.plot(demod_time, demod_signal, label="FM 解调频率", linewidth=1.1, alpha=0.8)
        if estimated_freq.size > 0:
            est_end = demod_time[-1] if demod_time.size > 0 else 0.0
            est_x = np.linspace(0.0, est_end, estimated_freq.size)
            marker = "o" if estimated_freq.size <= 64 else None
            ax.plot(est_x, estimated_freq, marker=marker, linewidth=1.4, label="Kalman 估计频率")
        ax.set_title(f"8. 解调与 Kalman 参数估计({variant_label})", fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("频率 / Hz")
        ax.legend(frameon=False)
        apply_strict_aesthetics(ax)

    task2_draws = [
        ("target_signal", draw_target),
        ("rx_signal", draw_rx),
        ("filtered_signal", draw_filtered),
        ("smoothed_signal", draw_smoothed),
        ("correlation", draw_fused),
        ("spectrogram", draw_spectrogram),
        ("cwt", draw_cwt),
        ("kalman", draw_kalman),
    ]

    fig = plt.figure(figsize=(18, 16))
    for index, (_slug, draw_fn) in enumerate(task2_draws, start=1):
        ax = plt.subplot(4, 2, index)
        draw_fn(fig, ax)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{mode.replace('-', '_')}_results.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    for index, (slug, draw_fn) in enumerate(task2_draws, start=1):
        save_single_subplot(subplot_path(output_dir, mode, index, slug), draw_fn)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return output_path


def expand_modes(mode: str) -> Iterable[str]:
    return ALL_MODES if mode == "all" else [mode]


def main() -> int:
    args = parse_args()
    data_root = args.data_root if args.data_root.is_absolute() else ROOT / args.data_root
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir

    outputs: List[Path] = []
    for mode in expand_modes(args.mode):
        if mode.startswith("task1"):
            outputs.append(plot_task1(mode, data_root, output_dir, args.task1_fs, args.show))
        elif mode.startswith("task2"):
            outputs.append(plot_task2(mode, data_root, output_dir, args.task2_fs, args.show))
        else:
            raise ValueError(f"未知绘图模式：{mode}")

    for path in outputs:
        print(f"✅ 已生成图像: {display_path(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
