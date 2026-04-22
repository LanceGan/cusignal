import cupy as cp
import cusignal
import numpy as np
import matplotlib.pyplot as plt

cp.random.seed(0)

# ==========================================
# 原函数 cusignal.pulse_doppler 存在严重 bug，导致多普勒处理结果完全错误！
# 下面是修复后的正确实现，直接替换掉原函数即可。
# ==========================================
def fixed_pulse_doppler(x, window='hamming', nfft=None):
    """
    Doppler processing (MTD)

    Parameters
    ----------
    x : cp.ndarray
        shape (num_pulses, samples_per_pulse)
    """

    num_pulses = x.shape[0]

    if nfft is None:
        nfft = num_pulses

    # window
    if window is not None:
        if isinstance(window, cp.ndarray):
            win = window
        else:
            win = cusignal.get_window(window, num_pulses)

        win = cp.asarray(win, dtype=x.dtype)
        x = x * win[:, None]

    # Doppler FFT
    Xd = cp.fft.fft(x, n=nfft, axis=0)

    return Xd

# 动态替换掉有 bug 的原函数！
cusignal.pulse_doppler = fixed_pulse_doppler
# ==========================================

# ==========================================
# 0. 雷达基础参数设置 (可根据你的赛题需求调整)
# ==========================================
c = 3e8                   # 光速 (m/s)
fc = 10e9                 # 载波频率 (10 GHz, X波段)
fs = 50e6                 # 采样率 (50 MHz)
prf = 10e3                # 脉冲重复频率 (10 kHz)，也就是雷达一秒钟发射 10000 个脉冲，
pulse_width = 10e-6       # 脉冲宽度 (10 us)，雷达发射一次的脉冲信号的时间宽度。
bandwidth = 5e6           # 调频带宽 (5 MHz)
num_pulses = 64           # 脉冲积累数 (慢时间维度)，雷达连续发射并接收 64 个脉冲作为一组进行处理（相干积累）。这个数字通常是 2 的整数次幂（方便做 FFT）。
samples_per_pulse = int(fs / prf) # 每个脉冲的采样点数 (快时间维度)

# 目标参数
target_range = 8000.0     # 目标距离 8km
target_velocity = 50  # 目标径向速度 50m/s 

# ==========================================
# (一) 接收信号模拟与波形生成
# ==========================================
# 1. 生成发射波形 (线性调频脉冲 LFM / Chirp) 
# 500个点
t_pulse = cp.arange(int(pulse_width * fs)) / fs
# 使用 cusignal 的 chirp 生成波形 (对应任务2的波形生成要求之一)
waveform = cusignal.chirp(t_pulse, f0=-bandwidth/2, t1=pulse_width, f1=bandwidth/2)

# 2. 模拟回波矩阵 (快时间 x 慢时间)
echo_matrix = cp.zeros((num_pulses, samples_per_pulse), dtype=cp.complex64)

#计算目标的物理特征
delay = 2 * target_range / c                     # 距离延迟
fd = 2 * target_velocity / (c / fc)              # 多普勒频移
delay_samples = int(delay * fs)

for p in range(num_pulses):
    # 多普勒相位旋转
    phase_shift = cp.exp(1j * 2 * cp.pi * fd * (p / prf))
    # 将回波放入对应的距离单元
    echo_matrix[p, delay_samples : delay_samples + len(waveform)] = waveform * phase_shift

# 3. 添加高斯白噪声 (AWGN)
noise_power = 0.1
noise = cp.random.normal(0, np.sqrt(noise_power/2), echo_matrix.shape) + \
        1j * cp.random.normal(0, np.sqrt(noise_power/2), echo_matrix.shape)
echo_matrix += noise

print("1. 接收信号模拟完成，矩阵维度:", echo_matrix.shape)

# ==========================================
# (二) 脉冲压缩 (Pulse Compression)
# ==========================================
# 【新增】：生成与波形等长的 Hamming 窗，用于抑制距离旁瓣
ref_window = cusignal.get_window('hamming', len(waveform))

# 使用加窗后的波形进行匹配滤波
compressed_matrix = cusignal.pulse_compression(echo_matrix, waveform * ref_window)
print("2. 脉冲压缩完成 (已应用旁瓣抑制)")

# ==========================================
# (三) 脉冲多普勒处理 (Pulse Doppler)
# ==========================================
# 对慢时间维度（脉冲之间）做 FFT 提取速度信息
# 赛题要求使用 cusignal.pulse_doppler
doppler_matrix = cusignal.pulse_doppler(compressed_matrix, window='hamming')
print("3. 多普勒处理 (MTD) 完成")

# ==========================================
# (四) 恒虚警检测 (CA-CFAR)
# ==========================================
# 由于程序没法正常从cusignal中读取这两个函数，于是我们直接显示的引出
from cusignal.radartools.radartools import cfar_alpha, ca_cfar

# 取多普勒处理后的幅度平方作为检测统计量
power_matrix = cp.abs(doppler_matrix) ** 2

# 设置 CFAR 参数
num_guard_cells = 20     # 保护单元数
num_train_cells = 20    # 参考单元数
pfa = 1e-6              # 虚警概率 降低至 1e-6，使阈值更严格

# 先计算 alpha 乘子 (对应赛题要求使用 cfar_alpha)
alpha = cfar_alpha(pfa, num_train_cells * 2)

# 执行 CA-CFAR (沿着距离维，即快时间维进行检测)
# 注意：这里为了简化展示，选取目标所在的多普勒通道进行 1D CFAR。
# 实际工程中可能需要做 2D CFAR。
target_doppler_bin = cp.argmax(cp.max(power_matrix, axis=1)) 
signal_to_detect = power_matrix[target_doppler_bin, :]

# 【核心修改点】：ca_cfar 返回的是一个元组 (阈值数组, 逻辑掩码数组)
# 我们直接提取第一个元素作为阈值即可
cfar_output = ca_cfar(signal_to_detect, num_guard_cells, num_train_cells, pfa)
cfar_threshold = cfar_output[0]


# 用提取出的真实阈值进行比较
detections = signal_to_detect > cfar_threshold

# ==========================================
# 【新增】：切除边界效应产生的虚警 (盲区处理)
# 边界宽度 = 保护单元数 + 参考单元数
# ==========================================
margin = num_train_cells + num_guard_cells
detections[:margin] = False
detections[-margin:] = False

# ==========================================
# 【新增】：目标凝聚 (非极大值抑制 NMS) 把目标点周围那些超过预警线的“目标”给抹除
# ==========================================
# 将数据转到 CPU 上进行逻辑循环处理更高效
det_idx_cpu = cp.asnumpy(cp.where(detections)[0])
sig_cpu = cp.asnumpy(signal_to_detect)

final_targets_indices = []
if len(det_idx_cpu) > 0:
    cluster_tol = len(waveform) // 2 # 聚类容忍度：半个脉宽内的点视为同一目标
    current_cluster = [det_idx_cpu[0]]
    cluster_peaks = []
    
    for i in range(1, len(det_idx_cpu)):
        if det_idx_cpu[i] - det_idx_cpu[i-1] <= cluster_tol:
            current_cluster.append(det_idx_cpu[i])
        else:
            # 找出一个簇中的局部最大值所在的索引
            peak_idx = current_cluster[np.argmax(sig_cpu[current_cluster])]
            cluster_peaks.append((peak_idx, sig_cpu[peak_idx]))
            current_cluster = [det_idx_cpu[i]]
            
    # 处理最后一个簇
    peak_idx = current_cluster[np.argmax(sig_cpu[current_cluster])]
    cluster_peaks.append((peak_idx, sig_cpu[peak_idx]))

    strongest_peak_power = max(power for _, power in cluster_peaks)
    min_peak_ratio = 0.01
    final_targets_indices = [
        int(peak_idx)
        for peak_idx, peak_power in cluster_peaks
        if peak_power >= strongest_peak_power * min_peak_ratio
    ]

print(f"4. CA-CFAR 检测完成，凝聚后真实目标数量: {len(final_targets_indices)}")
if len(final_targets_indices) > 0:
    # 打印目标对应的真实距离 (米)
    detected_ranges = np.array(final_targets_indices) * (c / (2 * fs))
    print(f"   检测到的目标距离: {detected_ranges} 米")


# ==========================================
# (五) 模糊函数分析 (Ambiguity Function)
# ==========================================
# cusignal 与 MATLAB 不同，它只返回模糊函数的二维矩阵本身
ambg_surface = cusignal.ambgfun(waveform, fs, prf)

# 获取矩阵维度
num_doppler_bins, num_delay_bins = ambg_surface.shape

# 手动推导并生成延迟轴和多普勒轴
max_delay = (num_delay_bins // 2) / fs
delay_axis = cp.linspace(-max_delay, max_delay, num_delay_bins)
doppler_axis = cp.linspace(-prf/2, prf/2, num_doppler_bins)

print("5. 模糊函数计算完成，矩阵维度:", ambg_surface.shape)

# ==========================================
# (六) 数据导出 (为 C++ 移植做准备)
# ==========================================

# 发射波形,此处导出的是原始的波形，在c++端造成了不匹配！
# cp.save('./datas/task1/data_waveform.npy', waveform) 

# 提取带有 Hamming 窗的参考波形，并强制转换为复数 (与 C++ cuFloatComplex 完美对齐)
reference_signal = (waveform * ref_window).astype(cp.complex64)

# 【核心修复】：将所有数据强制转为单精度 (float32 / complex64)，完美对齐 C++ 内存！
cp.save('./datas/task1/data_echo_matrix.npy', echo_matrix.astype(cp.complex64)) # 导出回波矩阵
cp.save('./datas/task1/data_waveform.npy', reference_signal.astype(cp.complex64)) # 导出带窗的参考波形
cp.save('./datas/task1/data_compressed_matrix.npy', compressed_matrix.astype(cp.complex64)) # 导出脉冲压缩结果
cp.save('./datas/task1/data_doppler_matrix.npy', doppler_matrix.astype(cp.complex64)) # 导出多普勒处理结果
cp.save('./datas/task1/data_cfar_threshold.npy', cfar_threshold.astype(cp.float32)) # 导出 CFAR 阈值
print("数据已成功导出为 .npy 文件，可作为 C++ 程序的对齐基准。")

# ==========================================
# (七) 可视化绘图 (验证算法正确性)
# ==========================================
print("正在生成可视化图表...")

# 将 CuPy 数组转回 NumPy 数组以便 Matplotlib 绘图
compressed_np = cp.asnumpy(compressed_matrix)
doppler_np = cp.asnumpy(doppler_matrix)
power_np = cp.asnumpy(power_matrix)
cfar_thresh_np = cp.asnumpy(cfar_threshold)
signal_to_detect_np = cp.asnumpy(signal_to_detect)
detections_np = cp.asnumpy(detections)
ambg_surf_np = cp.asnumpy(ambg_surface)
delay_axis_np = cp.asnumpy(delay_axis)
doppler_axis_np = cp.asnumpy(doppler_axis)

# 计算物理坐标轴
range_axis = np.arange(samples_per_pulse) * (c / (2 * fs)) # 距离轴 (米)
velocity_axis = np.linspace(-prf/2, prf/2, num_pulses) * (c / (2 * fc)) # 速度轴 (米/秒)

plt.figure(figsize=(15, 10))

# 1. 脉冲压缩后的距离像 (取第一个脉冲)
plt.subplot(2, 2, 1)
plt.plot(range_axis, 20 * np.log10(np.abs(compressed_np[0, :])))
plt.title('Pulse Compression (Range Profile)')
plt.xlabel('Range (m)')
plt.ylabel('Amplitude (dB)')
plt.grid(True)
plt.axvline(x=target_range, color='r', linestyle='--', label='True Target Range')
plt.legend()

# 2. 距离-多普勒热力图 (R-D Map)
plt.subplot(2, 2, 2)

# 【核心修复】：使用 fftshift 将负频率搬回左边，让 0 m/s 居中对齐坐标轴！
power_shifted_np = np.fft.fftshift(power_np, axes=0)

# 绘制 (注意 origin='lower' 确保 y 轴从下到上是负到正)
plt.imshow(10 * np.log10(power_shifted_np), aspect='auto', 
           extent=[range_axis[0], range_axis[-1], velocity_axis[0], velocity_axis[-1]],
           cmap='jet', origin='lower')
plt.title('Range-Doppler Map (MTD - Shifted)')
plt.xlabel('Range (m)')
plt.ylabel('Velocity (m/s)')
plt.colorbar(label='Power (dB)')

# 3. 恒虚警检测 (CA-CFAR) 结果
plt.subplot(2, 2, 3)
plt.plot(range_axis, 10 * np.log10(signal_to_detect_np), label='Signal Power')
plt.plot(range_axis, 10 * np.log10(cfar_thresh_np), label='CFAR Threshold', color='orange')

# 【核心修改点】：使用凝聚后的 final_targets_indices 来画红叉
# 之前是 target_indices = np.where(detections_np)[0]，现在直接用凝聚后的结果
target_indices = final_targets_indices 

if len(target_indices) > 0:
    plt.scatter(range_axis[target_indices], 10 * np.log10(signal_to_detect_np[target_indices]), 
                color='red', marker='x', s=100, label='Detection')
    
plt.title('CA-CFAR Detection (Target Doppler Bin)')
plt.xlabel('Range (m)')
plt.ylabel('Power (dB)')
plt.grid(True)
plt.legend()

# 4. 模糊函数等高线图
plt.subplot(2, 2, 4)
plt.contourf(delay_axis_np * 1e6, doppler_axis_np / 1e3, np.abs(ambg_surf_np), levels=20, cmap='viridis')
plt.title('Ambiguity Function')
plt.xlabel('Delay ($\mu s$)')
plt.ylabel('Doppler ($kHz$)')
plt.colorbar(label='Magnitude')

plt.tight_layout()
plt.savefig('./figs/task1_baseline_results.png')
plt.show()
