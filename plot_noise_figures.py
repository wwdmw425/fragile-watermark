import matplotlib.pyplot as plt

# 设置学术风格字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12

# ==========================================
# 图 6：椒盐噪声 (Salt-and-Pepper Noise) - 青椒图数据
# ==========================================
sp_densities = [0.5, 1.0, 3.0, 5.0, 7.0, 10.0]
sp_psnr_no_gf = [28.82, 25.85, 21.23, 18.99, 17.53, 15.99]
sp_psnr_with_gf = [29.02, 26.06, 21.51, 19.28, 17.85, 16.31]

plt.figure(figsize=(8, 5), dpi=300)
plt.plot(sp_densities, sp_psnr_no_gf, marker='s', linestyle='--', color='#d62728', linewidth=2, markersize=8, label='Without Guided Filtering')
plt.plot(sp_densities, sp_psnr_with_gf, marker='o', linestyle='-', color='#1f77b4', linewidth=2, markersize=8, label='With Guided Filtering')

plt.xlabel('Salt-and-Pepper Noise Density (%)', fontsize=14)
plt.ylabel('PSNR (dB)', fontsize=14)
plt.title('PSNR Variation with Salt-and-Pepper Noise Density', fontsize=14, fontweight='bold')
plt.xticks(sp_densities)
plt.legend(loc='upper right', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('figure6_peppers.png')
plt.close()
print("✅ 图 6 (Peppers - Salt-and-Pepper) 已生成并保存为 figure6_peppers.png")

# ==========================================
# 图 8：高斯噪声 (Gaussian Noise) - 青椒图数据
# ==========================================
gaussian_sigmas = [1, 5, 10, 20, 30]
g_psnr_no_gf = [45.49, 33.49, 28.00, 22.32, 18.96]
g_psnr_with_gf = [46.25, 33.78, 28.11, 22.34, 18.98]

plt.figure(figsize=(8, 5), dpi=300)
plt.plot(gaussian_sigmas, g_psnr_no_gf, marker='s', linestyle='--', color='#d62728', linewidth=2, markersize=8, label='Without Guided Filtering')
plt.plot(gaussian_sigmas, g_psnr_with_gf, marker='o', linestyle='-', color='#1f77b4', linewidth=2, markersize=8, label='With Guided Filtering')

plt.xlabel('Gaussian Noise Standard Deviation (\(\sigma\))', fontsize=14)
plt.ylabel('PSNR (dB)', fontsize=14)
plt.title('PSNR Variation with Gaussian Noise Standard Deviation', fontsize=14, fontweight='bold')
plt.xticks(gaussian_sigmas)
plt.legend(loc='upper right', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('figure8_peppers.png')
plt.close()
print("✅ 图 8 (Peppers - Gaussian) 已生成并保存为 figure8_peppers.png")