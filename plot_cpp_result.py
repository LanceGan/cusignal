import numpy as np
import matplotlib.pyplot as plt
import os

print("正在读取 C++ 底层算力生成的雷达数据...")

# ==========================================
# 0. 基础雷达参数 (必须与 C++代码保持物理一致)
# ==========================================
c = 3e8                   
fc = 10e9                 
fs = 50e6                 
prf = 10e3                
waveform_len = 500 # 对应 C++ 的 waveform_len
num_pulses = 64
samples_per_pulse = 5000 # 对应 C++ 的 samples_per_pulse

# ==========================================
# 1. 读取 build 目录下的 C++ 结果
# ==========================================
try:
    # 图 1
    pc_profile_db = np.load('./datas/task1/cpp_pc_profile_db.npy')
    # 图 2
    doppler_pwr_matrix = np.load('./datas/task1/cpp_doppler_power_matrix.npy')
    # 图 3
    sig_db = np.load('./datas/task1/cpp_cfar_signal_db.npy')
    thresh_db = np.load('./datas/task1/cpp_cfar_thresh_db.npy')
    target_doppler_bin = np.load('./datas/task1/cpp_target_doppler_bin.npy')[0] # 读取标量
    # 图 4
    ambg_matrix = np.load('./datas/task1/cpp_ambg_matrix.npy') 
except FileNotFoundError:
    print("错误: 找不到完整的 .npy 文件，请确保 C++ 程序已成功运行！")
    exit()

# ==========================================
# 2. 开始绘图 (完美复刻 2 x 2 布局)
# ==========================================
plt.figure(figsize=(15, 10))

# ------------------------------------------
# 图 1: C++ 脉冲压缩距离像 (Range Profile)
# ------------------------------------------
# 物理坐标轴计算：距离轴 (米)
range_axis = np.arange(samples_per_pulse) * (c / (2 * fs)) 

plt.subplot(2, 2, 1)
plt.plot(range_axis, pc_profile_db, 'b-')
plt.title('C++ Pulse Compression (Range Profile)')
plt.xlabel('Range (m)')
plt.ylabel('Amplitude (dB)')
plt.grid(True)
# 标注真实目标距离 (8000.0 米) 
plt.axvline(x=8000.0, color='r', linestyle='--', label='True Target Range')
plt.legend()

# ------------------------------------------
# 图 2: C++ 距离-多普勒热力图 (R-D Map)
# ------------------------------------------
plt.subplot(2, 2, 2)
# 物理坐标轴计算：速度轴 (米/秒)
# 完美对齐 Python 基线的公式：
# velocity_axis = np.linspace(-prf/2, prf/2, num_pulses) * (c / (2 * fc)) 

# 注意：C++ 的多普勒处理 Kernel 是做了 fftshift 的。
# 零速度在矩阵中间（索引32），正负速度在两端。
# 为了让 imshow 正确显示，我们需要生成一个正确映射的速度轴。
velocity_limit = (prf/2) * (c / (2 * fc)) 
velocity_axis = np.linspace(-velocity_limit, velocity_limit, num_pulses)

# 绘制热力图 (dB，使用 jet 色彩映射)
# extents 用于映射物理坐标轴: [Range_min, Range_max, Vel_max, Vel_min]
# 因为图像处理里 Y 轴通常向下，我们这里按通常雷达习惯翻转一下
plt.imshow(10 * np.log10(doppler_pwr_matrix + 1e-10), aspect='auto', 
           extent=[range_axis[0], range_axis[-1], velocity_axis[-1], velocity_axis[0]],
           cmap='jet')
plt.title('C++ Range-Doppler Map (MTD)')
plt.xlabel('Range (m)')
plt.ylabel('Velocity (m/s)')
plt.colorbar(label='Power (dB)')

# ------------------------------------------
# 图 3: C++ CA-CFAR 恒虚警检测
# ------------------------------------------
# 屏蔽边界极值
margin = 40
thresh_db[:margin] = np.nan
thresh_db[-margin:] = np.nan

plt.subplot(2, 2, 3)
plt.plot(range_axis, sig_db, label='Signal Power', color='blue')
plt.plot(range_axis, thresh_db, label='CFAR Threshold', color='orange')

# 目标凝聚 (NMS) 逻辑
detections = sig_db > thresh_db
detections[:margin] = False
detections[-margin:] = False
det_idx = np.where(detections)[0]
final_targets_indices = []

if len(det_idx) > 0:
    cluster_tol = 250  
    current_cluster = [det_idx[0]]
    for i in range(1, len(det_idx)):
        if det_idx[i] - det_idx[i-1] <= cluster_tol:
            current_cluster.append(det_idx[i])
        else:
            peak_idx = current_cluster[np.argmax(sig_db[current_cluster])]
            final_targets_indices.append(peak_idx)
            current_cluster = [det_idx[i]]
    peak_idx = current_cluster[np.argmax(sig_db[current_cluster])]
    final_targets_indices.append(peak_idx)

# 绘制凝聚后的真实目标
if len(final_targets_indices) > 0:
    plt.scatter(range_axis[final_targets_indices], sig_db[final_targets_indices], 
                color='red', marker='x', s=100, label='Detection', zorder=5)
    print(f">> C++ 端 CA-CFAR (通道 {target_doppler_bin}) 检测到目标距离: {np.array(final_targets_indices) * (c / (2 * fs))} 米")

plt.title(f'C++ CA-CFAR Detection (Doppler Bin {target_doppler_bin})')
plt.xlabel('Range (m)')
plt.ylabel('Power (dB)')
plt.grid(True)
plt.legend()

# ------------------------------------------
# 图 4: C++ 模糊函数 (Ambiguity Function) 
# ------------------------------------------
plt.subplot(2, 2, 4)
num_delays, _ = ambg_matrix.shape

# 物理坐标轴计算
# 1. 延迟轴 (Delay): -10us 到 10us
max_delay = (num_delays // 2) / fs
delay_axis = np.linspace(-max_delay, max_delay, num_delays) * 1e6 # us

# 2. 多普勒轴 (Doppler): 完美对齐 Python基线公式 [-prf/2, prf/2] 映射到 kHz
doppler_axis = np.linspace(-prf/2, prf/2, waveform_len) / 1e3 # kHz

# 绘制等高线图
plt.contourf(delay_axis, doppler_axis, ambg_matrix.T, levels=20, cmap='viridis')

plt.title('C++ Ambiguity Function')
plt.xlabel('Delay ($\mu s$)')
plt.ylabel('Doppler ($kHz$)')
plt.colorbar(label='Magnitude')

# ==========================================
# 3. 保存与展示
# ==========================================
plt.tight_layout()
os.makedirs('./figs', exist_ok=True)
plt.savefig('./figs/task1_cpp_results.png')
print(">> 🎉 绘图成功！图片已保存至 ./figs/task1_cpp_results.png")
plt.show()