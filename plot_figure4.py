import matplotlib.pyplot as plt

# 你的最新真实盲恢复数据
sizes = [8, 16, 32, 64, 128, 256]
psnr_whole = [53.07, 50.00, 45.46, 41.98, 37.09, 32.41]
psnr_region = [16.95, 19.90, 21.38, 23.91, 25.60, 26.39]

# 设置学术风格字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12

plt.figure(figsize=(8, 5), dpi=300)  # 高清输出

# 画两条线
plt.plot(sizes, psnr_whole, marker='o', linestyle='-', color='#1f77b4', linewidth=2, markersize=8,
         label='Whole-image PSNR')
plt.plot(sizes, psnr_region, marker='s', linestyle='--', color='#d62728', linewidth=2, markersize=8,
         label='Region PSNR (Tampered Area)')

# 在数据点上标注具体数值
for x, y in zip(sizes, psnr_whole):
    plt.text(x, y + 1, f'{y:.2f}', ha='center', va='bottom', fontsize=10, color='#1f77b4')

for x, y in zip(sizes, psnr_region):
    plt.text(x, y - 2, f'{y:.2f}', ha='center', va='top', fontsize=10, color='#d62728')

# 设置坐标轴标签和图例
plt.xlabel('Side length of the tampered region (pixels)', fontsize=14)
plt.ylabel('PSNR (dB)', fontsize=14)
plt.title('PSNR Curves versus Tampered Region Size', fontsize=14, fontweight='bold')
plt.xticks(sizes)  # 确保横坐标只显示设定的尺寸
plt.legend(loc='upper right', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('figure4.png')
plt.show()
print("✅ 高清图 figure4.png 已生成！")