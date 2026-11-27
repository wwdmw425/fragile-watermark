
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(1, 1, figsize=(16, 14))
ax.set_xlim(0, 16)
ax.set_ylim(0, 14)
ax.axis('off')

# 定义颜色
color_light_blue = '#C5D9E8'
color_yellow = '#FFE599'
color_dark_yellow = '#F1C232'
color_light_gray = '#F3F3F3'

# 辅助函数：绘制带阴影的框
def draw_box(ax, x, y, width, height, text, facecolor, edgecolor='black', fontsize=10, 
             text_color='black', linewidth=1.5, style='round,pad=0.02'):
    box = FancyBboxPatch((x, y), width, height, boxstyle=style,
                         facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth)
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, text, ha='center', va='center', 
            fontsize=fontsize, color=text_color, fontweight='bold', wrap=True,
            linespacing=1.3)
    return box

# 辅助函数：绘制箭头
def draw_arrow(ax, start, end, color='steelblue', lw=2, arrowstyle='->', mutation_scale=15):
    arrow = FancyArrowPatch(start, end, arrowstyle=arrowstyle, 
                           mutation_scale=mutation_scale, linewidth=lw, 
                           color=color, zorder=5)
    ax.add_patch(arrow)

# 辅助函数：绘制虚线框（阶段框）
def draw_dashed_box(ax, x, y, width, height, title, fontsize=12):
    rect = plt.Rectangle((x, y), width, height, fill=False, edgecolor='black', 
                         linewidth=1.5, linestyle='--', zorder=0)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height + 0.15, title, ha='center', va='bottom',
            fontsize=fontsize, fontweight='bold', color='black')

# ==================== 水印嵌入阶段 (Top Right) ====================
draw_dashed_box(ax, 7.5, 7.8, 8.2, 5.5, 'Watermark Embedding Phase', fontsize=13)

# 黄色框 - Gram-Schmidt
draw_box(ax, 7.8, 10.8, 3.5, 1.5, 'Gram-Schmidt\nOrthogonalization\nGenerate 4-bit\nAuthentication Bits', 
         color_yellow, fontsize=9)

# 黄色框 - 2x2子块
draw_box(ax, 7.8, 8.3, 3.5, 1.8, '2×2 Sub-block Mean\nQuantization Coding\nGenerate 12-bit\nRecovery Bits', 
         color_yellow, fontsize=9)

# 蓝色框 - 写入LSB
draw_box(ax, 11.8, 11.5, 3.6, 1.2, 'Write Authentication\nand Recovery Bits\ninto Block LSB', 
         color_light_blue, fontsize=9)

# 蓝色框 - 交叉映射
draw_box(ax, 11.8, 8.5, 3.6, 1.5, 'Cross-mapping Storage\nWrite Recovery Info\ninto Corresponding\nMapped Block', 
         color_light_blue, fontsize=9)

# 内部箭头
# Gram-Schmidt -> 2x2
draw_arrow(ax, (9.55, 10.8), (9.55, 10.1), lw=1.5)
# Gram-Schmidt -> 写入LSB
draw_arrow(ax, (11.3, 11.55), (11.8, 12.1), lw=1.5)
# 2x2 -> 写入LSB (indirect)
draw_arrow(ax, (11.3, 9.2), (11.8, 11.5), lw=1.5)
# 写入LSB -> 交叉映射
draw_arrow(ax, (13.6, 11.5), (13.6, 10.0), lw=1.5)

# ==================== 原始图像和分块 (Top Left) ====================

# 原始图像框
draw_box(ax, 0.5, 10.5, 2.2, 2.2, 'Original\nImage $I$', color_light_gray, fontsize=10)

# 图像图标（简化表示）
img_x, img_y = 0.6, 10.6
for i in range(3):
    for j in range(3):
        c = plt.Rectangle((img_x + j*0.6, img_y + i*0.6), 0.55, 0.55, 
                         facecolor=plt.cm.viridis((i*3+j)/9), edgecolor='black', linewidth=0.5)
        ax.add_patch(c)

# 分块图示
# 第一个分块网格
for idx, (bx, by) in enumerate([(3.2, 12.0), (3.2, 10.2), (3.2, 8.4)]):
    for i in range(4):
        for j in range(4):
            if idx < 2:
                c = plt.Rectangle((bx + j*0.35, by + i*0.35), 0.32, 0.32, 
                                 facecolor='#4A90D9', edgecolor='black', linewidth=0.3, alpha=0.7)
            else:
                colors = ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12']
                c = plt.Rectangle((bx + j*0.35, by + i*0.35), 0.32, 0.32, 
                                 facecolor=colors[(i+j)%4], edgecolor='black', linewidth=0.3, alpha=0.7)
            ax.add_patch(c)

# 省略号
ax.text(4.0, 9.8, '...', ha='center', va='center', fontsize=14, fontweight='bold')

# RGB通道标签
ax.text(4.0, 8.0, 'RGB Channels', ha='center', va='center', fontsize=10, fontweight='bold')

# 箭头：原始图像 -> 分块
draw_arrow(ax, (2.7, 11.6), (3.1, 12.4), lw=2)
draw_arrow(ax, (2.7, 11.6), (3.1, 10.6), lw=2)
draw_arrow(ax, (2.7, 11.6), (3.1, 9.0), lw=2)

# 箭头：分块 -> 嵌入阶段
draw_arrow(ax, (4.6, 12.4), (7.5, 12.0), lw=2)
ax.text(6.0, 12.6, 'Zero-padding and\n4×4 Blocking', ha='center', va='center', 
        fontsize=9, fontweight='bold', color='black')

# ==================== 篡改检测与掩码生成阶段 (Bottom Left) ====================
draw_dashed_box(ax, 0.3, 0.5, 7.0, 6.8, 'Tamper Detection & Mask Generation Phase', fontsize=13)

# 提取认证比特
draw_box(ax, 0.8, 4.8, 2.8, 1.2, 'Extract\nAuthentication Bits', color_light_blue, fontsize=10)

# 重新生成认证比特
draw_box(ax, 0.8, 3.0, 2.8, 1.3, 'Regenerate\nAuthentication Bits', color_light_blue, fontsize=10)

# 比较一致性
draw_box(ax, 0.8, 1.0, 2.8, 1.3, 'Compare\nConsistency', color_light_blue, fontsize=10)

# 箭头
for y1, y2 in [(4.8, 4.3), (3.0, 2.3), (1.0, 0.5)]:
    draw_arrow(ax, (2.2, y1), (2.2, y2), lw=1.5)

# 篡改掩码图像（模拟）
mask_x, mask_y = 4.2, 2.5
# 绘制黑色背景
mask_bg = plt.Rectangle((mask_x, mask_y), 2.5, 2.5, facecolor='black', edgecolor='black', linewidth=1)
ax.add_patch(mask_bg)

# 白色篡改区域（模拟斑点）
np.random.seed(42)
for _ in range(15):
    cx = mask_x + np.random.uniform(0.3, 2.2)
    cy = mask_y + np.random.uniform(0.3, 2.2)
    r = np.random.uniform(0.05, 0.25)
    circle = plt.Circle((cx, cy), r, facecolor='white', edgecolor='white')
    ax.add_patch(circle)

# 掩码标签
ax.text(5.45, 2.2, 'Obtain Tampered Block\nLocalization Result,\nGenerate Binary\nTamper Mask $M$', 
        ha='center', va='top', fontsize=9, fontweight='bold')

# 箭头：比较 -> 掩码
draw_arrow(ax, (3.6, 1.65), (4.2, 3.0), lw=1.5)
# 箭头：掩码 -> 恢复阶段
draw_arrow(ax, (6.7, 3.75), (7.5, 3.75), lw=2)

# ==================== 恢复与后处理阶段 (Bottom Right) ====================
draw_dashed_box(ax, 7.5, 0.5, 8.2, 6.8, 'Recovery & Post-processing Phase', fontsize=13)

# 根据掩码定位
draw_box(ax, 8.0, 5.0, 3.0, 1.2, 'Locate Tampered\nRegions via Mask', color_yellow, fontsize=10)

# 提取恢复比特
draw_box(ax, 8.0, 3.3, 3.0, 1.2, 'Extract Recovery\nBits from Mapped\nBlock', color_yellow, fontsize=10)

# 反量化
draw_box(ax, 8.0, 1.7, 3.0, 1.2, 'De-quantization to\nObtain Sub-block\nMean Values', color_yellow, fontsize=10)

# 双线性插值
draw_box(ax, 8.0, 0.7, 3.0, 0.7, 'Bilinear Interpolation\nReconstruct 4×4 Block', color_yellow, fontsize=9)

# 箭头
for y1, y2 in [(5.0, 4.5), (3.3, 2.9), (1.7, 1.4)]:
    draw_arrow(ax, (9.5, y1), (9.5, y2), lw=1.5)

# 引导滤波
draw_box(ax, 11.5, 2.5, 3.8, 1.8, 'Guided Filtering\nOptimize Tampered\nRegions, Eliminate\nBlock Artifacts and\nPreserve Edges', 
         color_light_blue, fontsize=9)

# 箭头：双线性插值 -> 引导滤波
draw_arrow(ax, (11.0, 1.05), (11.5, 2.5), lw=1.5)
# 箭头：引导滤波 -> 输出（循环回去）
draw_arrow(ax, (13.4, 2.5), (13.4, 7.0), lw=2, arrowstyle='->')
ax.text(13.8, 4.8, 'Reconstructed\nImage', ha='left', va='center', fontsize=9, fontweight='bold')

# 大箭头：嵌入阶段 -> 检测阶段
draw_arrow(ax, (7.5, 9.5), (2.2, 7.3), lw=2.5)

plt.tight_layout()
plt.savefig('/mnt/agents/output/watermark_flowchart_english.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
print("Saved!")
