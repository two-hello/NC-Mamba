import matplotlib.pyplot as plt
import numpy as np
import matplotlib.font_manager as fm

# 直接使用SimHei字体
try:
    # 指定SimHei字体路径
    simhei_path = '/root/autodl-tmp/ht/Graph-Mamba-main/fonts/simhei.ttf'

    # 注册字体
    fm.fontManager.addfont(simhei_path)
    font_prop = fm.FontProperties(fname=simhei_path)
    font_name = font_prop.get_name()

    # 设置matplotlib使用SimHei字体
    plt.rcParams['font.family'] = font_name
    plt.rcParams['axes.unicode_minus'] = False
    print(f"成功设置SimHei字体: {font_name}")

except Exception as e:
    print(f"设置SimHei字体失败: {e}，使用默认英文字体")
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

# 数据准备
class_datasets = ['BBBP', 'BACE', 'HIV', 'MUV', 'TOX21', 'TOXCAST', 'SIDER']
regression_datasets = ['LIPO', 'FREESOLV', 'ESOL']

# 将分类任务的ROC-AUC值乘以100转换为百分比
atomic_number = [0.9622 * 100, 0.953 * 100, 0.8516 * 100, 0.8626 * 100, 0.8722 * 100, 0.7724 * 100, 0.6904 * 100]
atom_degree = [0.9464 * 100, 0.9546 * 100, 0.8484 * 100, 0.8168 * 100, 0.8572 * 100, 0.7682 * 100, 0.6522 * 100]
random_order = [0.9434 * 100, 0.9454 * 100, 0.8328 * 100, 0.8034 * 100, 0.858 * 100, 0.7684 * 100, 0.6422 * 100]

reg_atomic_number = [0.6582, 0.8202, 0.8824]
reg_atom_degree = [0.6944, 0.9984, 0.9666]
reg_random_order = [0.7152, 1.2406, 1.0738]

# 蓝色向浅绿色过渡的颜色方案
colors = [
    '#1E6EC7',  # 深蓝色
    '#3AAEA9',  # 蓝绿色过渡
    '#A4D8C1'  # 浅绿色
]

# 设置柱状图位置和宽度
x = np.arange(len(class_datasets))
x_reg = np.arange(len(regression_datasets))
width = 0.25

# 创建分类数据集图表 - 使用与参考图片相同的大小 (16, 8)
fig1, ax1 = plt.subplots(figsize=(16, 8))

# 绘制分类数据集柱状图 - 使用中文图例
bars1 = ax1.bar(x - width, atomic_number, width, label='核电荷数',
                color=colors[0], edgecolor='black', linewidth=2.0, zorder=3)
bars2 = ax1.bar(x, atom_degree, width, label='度',
                color=colors[1], edgecolor='black', linewidth=0.5, zorder=2)
bars3 = ax1.bar(x + width, random_order, width, label='随机',
                color=colors[2], edgecolor='black', linewidth=0.5, zorder=2)

ax1.set_xlabel('数据集', fontsize=16, fontweight='bold')
ax1.set_ylabel('ROC-AUC', fontsize=16, fontweight='bold')  # 修改y轴标签
ax1.set_xticks(x)
ax1.set_xticklabels(class_datasets, fontsize=14)
ax1.tick_params(axis='y', labelsize=14)

# 设置y轴范围为0到100
ax1.set_ylim(0, 100)

# 添加图例 - 使用中文标签
ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3,
           fontsize=16, frameon=True, framealpha=0.9, edgecolor='black')

# 美化背景
ax1.set_facecolor('#F8F9FA')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_color('#DDDDDD')
ax1.spines['bottom'].set_color('#DDDDDD')

# 添加轻微的网格线以提高可读性
ax1.grid(axis='y', linestyle='--', alpha=0.3, linewidth=0.5)

# 调整布局
plt.tight_layout()

# 保存分类图表 - 使用高DPI确保清晰度
plt.savefig('classification_sorting_methods.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('classification_sorting_methods.pdf', bbox_inches='tight', facecolor='white')

# 显示分类图表
plt.show()

# 创建回归数据集图表 - 使用与参考图片相同的大小 (14, 8)
fig2, ax2 = plt.subplots(figsize=(14, 8))

# 绘制回归数据集柱状图 - 使用中文图例
bars4 = ax2.bar(x_reg - width, reg_atomic_number, width, label='核电荷数',
                color=colors[0], edgecolor='black', linewidth=2.0, zorder=3)
bars5 = ax2.bar(x_reg, reg_atom_degree, width, label='度',
                color=colors[1], edgecolor='black', linewidth=0.5, zorder=2)
bars6 = ax2.bar(x_reg + width, reg_random_order, width, label='随机',
                color=colors[2], edgecolor='black', linewidth=0.5, zorder=2)

ax2.set_xlabel('数据集', fontsize=16, fontweight='bold')
ax2.set_ylabel('RMSE', fontsize=16, fontweight='bold')
ax2.set_xticks(x_reg)
ax2.set_xticklabels(regression_datasets, fontsize=14)
ax2.tick_params(axis='y', labelsize=14)

# 设置y轴范围
ax2.set_ylim(0.6, 1.3)

# 添加图例 - 使用中文标签
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3,
           fontsize=16, frameon=True, framealpha=0.9, edgecolor='black')

# 美化背景
ax2.set_facecolor('#F8F9FA')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_color('#DDDDDD')
ax2.spines['bottom'].set_color('#DDDDDD')

# 添加轻微的网格线以提高可读性
ax2.grid(axis='y', linestyle='--', alpha=0.3, linewidth=0.5)

# 调整布局
plt.tight_layout()

# 保存回归图表 - 使用高DPI确保清晰度
plt.savefig('regression_sorting_methods.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('regression_sorting_methods.pdf', bbox_inches='tight', facecolor='white')

# 显示回归图表
plt.show()

print("分类图片已保存为 'classification_sorting_methods.png' 和 'classification_sorting_methods.pdf'")
print("回归图片已保存为 'regression_sorting_methods.png' 和 'regression_sorting_methods.pdf'")