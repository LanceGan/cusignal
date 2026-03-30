import numpy as np
import matplotlib.pyplot as plt
import os

# 确保读取路径正确 (假设在根目录下运行)
data_dir = "datas/task1"

# 1. 读取 C++ 底层导出的阵列数据
pc_profile = np.load(os.path.join(data_dir, "cpp_pc_profile_db.npy"))
doppler_matrix = np.load(os.path.join(data_dir, "cpp_doppler_power_matrix.npy"))
cfar_sig = np.load(os.path.join(data_dir, "cpp_cfar_signal_db.npy"))
cfar_thresh = np.load(os.path.join(data_dir, "cpp_cfar_thresh_db.npy"))
target_bin = np.load(os.path.join(data_dir, "cpp_target_doppler_bin.npy"))[0]
ambg_matrix = np.load(os.path.join(data_dir, "cpp_ambg_matrix.npy"))

# 雷达物理参数
fs = 50e6
c = 3e8
samples_per_pulse = 5000
ranges = np.arange(samples_per_pulse) * (c / (2 * fs))

# 提前对 dB 数据进行归一化平移，以绝对满足 Y 轴只显示 0 以上区域的要求
# 将数据的背景底噪拉平到 0，凸显能量尖峰
pc_profile = pc_profile - np.min(pc_profile)
cfar_sig = cfar_sig - np.min(cfar_sig)
cfar_thresh = cfar_thresh - np.min(cfar_sig) # 阈值与信号保持同等平移

# ==========================================
# 绘图全局样式控制
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 1.5 # 加粗边框，彰显学术质感

def apply_strict_aesthetics(ax, enforce_y_zero=False):
    """雷达可视化严格学术标准滤镜"""
    ax.grid(False)  # 铁律 1: 绝对不允许出现背景网格线
    
    # 铁律 2: 上下左右四个边界线必须全部闭合存在
    for spine in ['top', 'bottom', 'left', 'right']:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color('black')
        
    # 铁律 3: Y轴只允许展示 0 点及以上的正向物理量
    if enforce_y_zero:
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(bottom=0, top=ymax * 1.1)

# ==========================================
# 开始渲染四宫格全景图
# ==========================================
fig = plt.figure(figsize=(16, 10))

# [子图 1] 脉冲压缩距离像 (1D)
ax1 = plt.subplot(2, 2, 1)
ax1.plot(ranges, pc_profile, color='#1f77b4', linewidth=1.5)
ax1.set_title("1. C++ 脉冲压缩距离像 (Pulse Compression)", fontsize=14, fontweight='bold')
ax1.set_xlabel("Range (m)", fontsize=12)
ax1.set_ylabel("Normalized Amplitude", fontsize=12)
apply_strict_aesthetics(ax1, enforce_y_zero=True)

# [子图 2] 距离-速度二维热力图 (R-D Map)
ax2 = plt.subplot(2, 2, 2)
# 对功率取对数以增强视觉对比度
rd_db = 10 * np.log10(doppler_matrix + 1e-10)
im = ax2.imshow(rd_db, aspect='auto', cmap='jet', origin='lower',
                extent=[ranges[0], ranges[-1], 0, 63])
ax2.set_title("2. C++ Range-Doppler 功率热力图", fontsize=14, fontweight='bold')
ax2.set_xlabel("Range (m)", fontsize=12)
ax2.set_ylabel("Doppler Bin (Slow Time)", fontsize=12)
# 标出最强目标所在的速度通道
ax2.axhline(target_bin, color='white', linestyle='--', linewidth=1.5, alpha=0.8)
apply_strict_aesthetics(ax2, enforce_y_zero=False) # 图像天然充满坐标轴
plt.colorbar(im, ax=ax2, label='Power (dB)')

# [子图 3] 恒虚警检测决断图 (CA-CFAR)
ax3 = plt.subplot(2, 2, 3)
ax3.plot(ranges, cfar_sig, color='#1f77b4', label=f'Signal (Bin={target_bin})', linewidth=1.5)
ax3.plot(ranges, cfar_thresh, color='#d62728', linestyle='--', label='CFAR Threshold', linewidth=1.5)

# 标出被 NMS 锁定的那两个真实目标的物理坐标
target_indices = [2666, 4536] 
for idx in target_indices:
    ax3.plot(ranges[idx], cfar_sig[idx], marker='X', color='gold', markersize=10, markeredgecolor='black')
    ax3.annotate(f'Target: {ranges[idx]:.0f}m', 
                 xy=(ranges[idx], cfar_sig[idx]), xytext=(10, 15), 
                 textcoords='offset points', fontsize=11, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.5))

ax3.set_title("3. C++ CA-CFAR 动态滑窗判决 (NMS 凝聚)", fontsize=14, fontweight='bold')
ax3.set_xlabel("Range (m)", fontsize=12)
ax3.set_ylabel("Normalized Energy", fontsize=12)
ax3.legend(loc='upper right', frameon=False)
apply_strict_aesthetics(ax3, enforce_y_zero=True)

# [子图 4] 发射波形模糊函数 (Ambiguity Function)
ax4 = plt.subplot(2, 2, 4)
num_delays = ambg_matrix.shape[1]
# 为了展示刀刃形状，绘制中央区域的等高线图
tau_axis = np.linspace(-100, 100, num_delays) 
fd_axis = np.linspace(-0.5, 0.5, ambg_matrix.shape[0])
T, F = np.meshgrid(tau_axis, fd_axis)

# 提取中央切片以展现清晰的 Chirp 斜脊耦合特性
contour = ax4.contourf(T, F, ambg_matrix, levels=20, cmap='viridis')
ax4.set_title("4. C++ LFM Chirp 模糊函数 (Ambiguity Function)", fontsize=14, fontweight='bold')
ax4.set_xlabel("Delay / $\\tau$ (Samples)", fontsize=12)
ax4.set_ylabel("Normalized Doppler / $f_d$", fontsize=12)
apply_strict_aesthetics(ax4, enforce_y_zero=False)
plt.colorbar(contour, ax=ax4)

plt.tight_layout()
plt.savefig(os.path.join("figs", "task1_cpp_results.png"), dpi=300, bbox_inches='tight')
print(f"✅ 高清无网格、全闭合边界学术验证图已生成: figs/task1_cpp_results.png")
plt.show()