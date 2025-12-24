import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

# 设置全局样式
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333F4B'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['font.weight'] = 'medium'
plt.rcParams['axes.titlepad'] = 16
plt.rcParams['axes.labelpad'] = 12

# 数据准备
# 图1a: 模型层数 vs ROC-AUC
layers = [1, 2, 3, 4, 5]
layer_auc = [0.9622, 0.961, 0.9704, 0.9632, 0.963]

# 图1b: 隐藏层大小 vs ROC-AUC
hidden_sizes = [16, 32, 64, 128, 256]
hidden_auc = [0.952, 0.9544, 0.9704, 0.9652, 0.9608]

# 图1c: dropout率 vs ROC-AUC
dropout_rates = [0.05, 0.1, 0.15, 0.2, 0.25]
dropout_auc = [0.9674, 0.9628, 0.9672, 0.9704, 0.9662]

# 创建更大的图形
fig = plt.figure(figsize=(20, 7), dpi=100)
gs = GridSpec(1, 3, figure=fig, wspace=0.3)

# 定义专业配色方案
colors = ['#1f77b4', '#2ca02c', '#ff7f0e']  # 更专业的蓝色、绿色、橙色
best_point_color = '#ffd700'  # 金色
baseline_color = '#d62728'  # 红色
text_color = '#2c3e50'  # 深蓝灰色
grid_color = '#ecf0f1'  # 浅灰色

# 创建三个子图
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[0, 2])

# 自定义每个子图的纵坐标范围
y_limits = {
    'ax1': (0.96, 0.972),
    'ax2': (0.95, 0.972),
    'ax3': (0.962, 0.972)
}

# =============== 图1a: 模型层数 vs ROC-AUC ===============
line1 = ax1.plot(layers, layer_auc,
                 marker='o', markersize=10,
                 linewidth=3.0, color=colors[0],
                 markerfacecolor='white',
                 markeredgewidth=2.5,
                 zorder=5)[0]

# 设置坐标轴范围
ax1.set_xlim(0.7, 5.3)
ax1.set_ylim(*y_limits['ax1'])

# 添加标题
ax1.set_title('(a) Model Depth', color=text_color, fontsize=14)

# 突出显示最佳点
best_idx = np.argmax(layer_auc)
ax1.plot(layers[best_idx], layer_auc[best_idx], 'o',
         markersize=15, color=colors[0],
         markeredgecolor=best_point_color, markeredgewidth=3.0,
         zorder=10)

# =============== 图1b: 隐藏层大小 vs ROC-AUC ===============
line2 = ax2.plot(hidden_sizes, hidden_auc,
                 marker='s', markersize=10,
                 linewidth=3.0, color=colors[1],
                 markerfacecolor='white',
                 markeredgewidth=2.5,
                 zorder=5)[0]

# 设置坐标轴范围
ax2.set_xlim(14, 270)
ax2.set_ylim(*y_limits['ax2'])

# 添加标题
ax2.set_title('(b) Hidden Layer Size', color=text_color, fontsize=14)

# 突出显示最佳点
best_idx = np.argmax(hidden_auc)
ax2.plot(hidden_sizes[best_idx], hidden_auc[best_idx], 's',
         markersize=15, color=colors[1],
         markeredgecolor=best_point_color, markeredgewidth=3.0,
         zorder=10)

# =============== 图1c: dropout率 vs ROC-AUC ===============
line3 = ax3.plot(dropout_rates, dropout_auc,
                 marker='D', markersize=10,
                 linewidth=3.0, color=colors[2],
                 markerfacecolor='white',
                 markeredgewidth=2.5,
                 zorder=5)[0]

# 设置坐标轴范围
ax3.set_xlim(0.04, 0.26)
ax3.set_ylim(*y_limits['ax3'])

# 添加标题
ax3.set_title('(c) Dropout Rate', color=text_color, fontsize=14)

# 突出显示最佳点
best_idx = np.argmax(dropout_auc)
ax3.plot(dropout_rates[best_idx], dropout_auc[best_idx], 'D',
         markersize=15, color=colors[2],
         markeredgecolor=best_point_color, markeredgewidth=3.0,
         zorder=10)

# =============== 设置公共元素 ===============
for i, ax in enumerate([ax1, ax2, ax3]):
    # 设置坐标轴标签
    ax.set_xlabel(ax.get_title().split(') ')[1], fontsize=13, color=text_color, fontweight='bold')
    ax.set_ylabel('ROC-AUC Score', fontsize=13, color=text_color, fontweight='bold')

    # 设置刻度标签
    ax.tick_params(axis='both', which='major', labelsize=11, width=1.5, labelcolor=text_color)

    # 设置网格 - 更精细的网格
    ax.grid(True, linestyle='--', alpha=0.8, color=grid_color)

    # 设置背景和边框
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_color(text_color)
        spine.set_linewidth(1.5)

    # 设置x轴为对数尺度（仅隐藏层大小）
    if i == 1:  # 只有第二个子图（隐藏层大小）使用对数尺度
        ax.set_xscale('log')
        ax.set_xticks([16, 32, 64, 128, 256])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xticklabels(['16', '32', '64', '128', '256'])

    # 设置dropout率的x轴刻度格式
    if i == 2:  # 第三个子图（dropout率）
        ax.set_xticks(dropout_rates)
        ax.set_xticklabels(['0.05', '0.10', '0.15', '0.20', '0.25'])

    # 添加0.95基准线
    ax.axhline(y=0.95, color=baseline_color, linestyle='--', alpha=0.9, lw=2.0, zorder=4)

    # 添加子图标签
    ax.text(0.03, 0.97, f'({chr(97 + i)})',
            transform=ax.transAxes,
            fontsize=16, fontweight='bold', va='top', color=text_color,
            bbox=dict(facecolor='white', alpha=0.9, edgecolor=text_color, boxstyle='round,pad=0.3'))

# 添加整体标题
fig.suptitle('Model Performance Analysis with Different Hyperparameters',
             fontsize=18, fontweight='bold', y=0.97, color=text_color)

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.92])  # 为整体标题留出空间

# 保存高质量图片
plt.savefig('hyperparameter_performance.png', dpi=350, bbox_inches='tight')
# plt.savefig('hyperparameter_performance.pdf', bbox_inches='tight')

print("图片已保存为: hyperparameter_performance.png 和 hyperparameter_performance.pdf")

# 显示图表
plt.show()