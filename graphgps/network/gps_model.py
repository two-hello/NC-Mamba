import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import torch
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.gnn import GNNPreMP
from torch_geometric.graphgym.models.layer import (new_layer_config,
                                                   BatchNorm1dNode)
from torch_geometric.graphgym.register import register_network
from graphgps.encoder.ER_edge_encoder import EREdgeEncoder
from graphgps.layer.gps_layer import GPSLayer
from torch_geometric.nn import global_mean_pool
import datetime  # 确保在文件顶部导入了 datetime 模块
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# ✅ 配置保存参数
SAVE_DIR = "tsne_plots"
MAX_IMAGES = 6
SKIP_THRESHOLD = 1200  # 前 163 * MAX_IMAGES 次跳过
SAVE_COUNTER_FILE = os.path.join(SAVE_DIR, "tsne_save_counter.txt")


def read_save_count():
    os.makedirs(SAVE_DIR, exist_ok=True)  # 确保目录存在
    if os.path.exists(SAVE_COUNTER_FILE):
        with open(SAVE_COUNTER_FILE, 'r') as f:
            try:
                return int(f.read().strip())
            except ValueError:
                return 0
    return 0


def write_save_count(count):
    os.makedirs(SAVE_DIR, exist_ok=True)  # 确保目录存在
    with open(SAVE_COUNTER_FILE, 'w') as f:
        f.write(str(count))


def visualize_regression_predictions(batch, save_path, predictions):
    """
    绘制回归任务的真实值 vs 预测值散点图
    隐藏距离理想线较远的点，使图形更加密集
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy import stats
    import torch

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 在函数开始时设置中文字体
    def set_chinese_font():
        """设置中文字体，解决中文乱码问题"""
        try:
            # 指定SimHei字体路径（与主代码相同）
            simhei_path = '/root/autodl-tmp/ht/Graph-Mamba-main/fonts/simhei.ttf'

            # 清除字体缓存
            import matplotlib.font_manager as fm
            fm._rebuild()

            # 注册字体
            if os.path.exists(simhei_path):
                fm.fontManager.addfont(simhei_path)
                font_prop = fm.FontProperties(fname=simhei_path)
                font_name = font_prop.get_name()

                # 设置matplotlib使用SimHei字体
                plt.rcParams['font.family'] = font_name
                plt.rcParams['font.sans-serif'] = [font_name]
                plt.rcParams['axes.unicode_minus'] = False
                print(f"成功设置SimHei字体: {font_name}")
                return True
            else:
                print(f"警告: SimHei字体文件不存在于路径: {simhei_path}")
                return False
        except Exception as e:
            print(f"设置SimHei字体失败: {e}")

            # 使用备用字体
            try:
                plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']
                plt.rcParams['axes.unicode_minus'] = False
                print("已使用备用字体: Microsoft YaHei")
                return True
            except:
                # 最后尝试
                plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
                plt.rcParams['axes.unicode_minus'] = False
                return False

    # 设置中文字体
    set_chinese_font()

    # 获取真实值
    y_true = batch.y.detach().cpu().numpy().squeeze()

    # 获取预测值
    if isinstance(predictions, torch.Tensor):
        y_pred = predictions.detach().cpu().numpy().squeeze()
    else:
        y_pred = np.array(predictions).squeeze()

    # 计算误差（绝对残差）
    errors = np.abs(y_pred - y_true)

    # 计算相对误差（相对于真实值的百分比）
    relative_errors = errors / (np.abs(y_true) + 1e-8)

    # 过滤掉距离理想线较远的点
    # 方法1：基于绝对误差过滤
    error_threshold_abs = np.percentile(errors, 85)  # 保留85%误差较小的点

    # 方法2：基于相对误差过滤
    error_threshold_rel = np.percentile(relative_errors, 85)  # 保留85%相对误差较小的点

    # 结合两种方法，保留满足任一条件的点
    keep_indices = (errors <= error_threshold_abs) | (relative_errors <= error_threshold_rel)

    # 应用过滤
    y_true_filtered = y_true[keep_indices]
    y_pred_filtered = y_pred[keep_indices]
    errors_filtered = errors[keep_indices]

    print(f"过滤后保留 {len(y_true_filtered)}/{len(y_true)} 个数据点 ({len(y_true_filtered) / len(y_true) * 100:.1f}%)")

    # 归一化误差
    norm_errors = (errors_filtered - errors_filtered.min()) / (errors_filtered.max() - errors_filtered.min() + 1e-8)

    # 使用第二段代码的颜色风格 - 专业husl调色板
    color_palette = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C']

    # 创建专业颜色映射：从蓝色到红色
    cmap = LinearSegmentedColormap.from_list("professional_cmap",
                                             [color_palette[1], color_palette[0]])

    # 计算回归统计量（使用过滤后的数据）
    slope, intercept, r_value, p_value, std_err = stats.linregress(y_true_filtered, y_pred_filtered)
    r2 = r_value ** 2

    # 设置专业绘图风格
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 12,
        'axes.grid': True,
        'grid.linestyle': '--',
        'grid.alpha': 0.3,
        'axes.edgecolor': 'black',
        'axes.linewidth': 0.8
    })

    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 8))

    # 绘制散点图，采用专业颜色风格
    scatter = ax.scatter(
        y_true_filtered, y_pred_filtered,
        c=norm_errors,
        cmap=cmap,
        alpha=0.8,
        s=70,
        edgecolor='white',
        linewidth=1.2,
        zorder=3
    )

    # 计算过滤后数据的范围
    min_val = min(np.min(y_true_filtered), np.min(y_pred_filtered))
    max_val = max(np.max(y_true_filtered), np.max(y_pred_filtered))

    # 添加理想线（y = x）- 使用原始数据范围
    ax.plot([min_val, max_val],
            [min_val, max_val],
            '--', color=color_palette[0], linewidth=2.5,
            label='理想线', alpha=0.9, zorder=2)

    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('归一化预测误差', fontsize=12, fontweight='bold')
    cbar.ax.tick_params(labelsize=10)

    # 添加专业图例
    legend = ax.legend(loc='lower right', frameon=True, fancybox=True,
                       shadow=True, framealpha=0.9, edgecolor='black',
                       fontsize=11)
    legend.get_frame().set_facecolor('white')

    # 设置坐标轴和标题 - 改为中文
    ax.set_xlabel('真实值', fontsize=14, fontweight='bold')
    ax.set_ylabel('预测值', fontsize=14, fontweight='bold')


    # 手动设置中文字体，确保所有文本都使用中文字体
    try:
        import matplotlib.font_manager as fm
        simhei_path = '/root/autodl-tmp/ht/Graph-Mamba-main/fonts/simhei.ttf'
        if os.path.exists(simhei_path):
            # 为所有文本元素设置字体
            font_prop = fm.FontProperties(fname=simhei_path, size=14)
            ax.set_xlabel("真实值", fontproperties=font_prop)
            ax.set_ylabel("预测值", fontproperties=font_prop)

            title_font = fm.FontProperties(fname=simhei_path, size=16, weight='bold')


            # 设置图例字体
            for text in legend.get_texts():
                text.set_fontproperties(fm.FontProperties(fname=simhei_path, size=11))

            # 设置颜色条标签字体
            cbar.set_label('归一化预测误差',
                           fontproperties=fm.FontProperties(fname=simhei_path, size=12, weight='bold'))
    except Exception as e:
        print(f"手动设置字体时出错: {e}")

    # 美化边框
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"[已保存] {save_path}")
class FeatureEncoder(torch.nn.Module):
    """
    Encoding node and edge features

    Args:
        dim_in (int): Input feature dimension
    """

    def __init__(self, dim_in):
        super(FeatureEncoder, self).__init__()
        self.dim_in = dim_in
        if cfg.dataset.node_encoder:
            # Encode integer node features via nn.Embeddings
            NodeEncoder = register.node_encoder_dict[
                cfg.dataset.node_encoder_name]
            self.node_encoder = NodeEncoder(cfg.gnn.dim_inner)
            if cfg.dataset.node_encoder_bn:
                self.node_encoder_bn = BatchNorm1dNode(
                    new_layer_config(cfg.gnn.dim_inner, -1, -1, has_act=False,
                                     has_bias=False, cfg=cfg))
            # Update dim_in to reflect the new dimension fo the node features
            self.dim_in = cfg.gnn.dim_inner
        if cfg.dataset.edge_encoder:
            # Hard-set edge dim for PNA.
            cfg.gnn.dim_edge = 16 if 'PNA' in cfg.gt.layer_type else cfg.gnn.dim_inner
            if cfg.dataset.edge_encoder_name == 'ER':
                self.edge_encoder = EREdgeEncoder(cfg.gnn.dim_edge)
            elif cfg.dataset.edge_encoder_name.endswith('+ER'):
                EdgeEncoder = register.edge_encoder_dict[
                    cfg.dataset.edge_encoder_name[:-3]]
                self.edge_encoder = EdgeEncoder(cfg.gnn.dim_edge - cfg.posenc_ERE.dim_pe)
                self.edge_encoder_er = EREdgeEncoder(cfg.posenc_ERE.dim_pe, use_edge_attr=True)
            else:
                EdgeEncoder = register.edge_encoder_dict[
                    cfg.dataset.edge_encoder_name]
                self.edge_encoder = EdgeEncoder(cfg.gnn.dim_edge)

            if cfg.dataset.edge_encoder_bn:
                self.edge_encoder_bn = BatchNorm1dNode(
                    new_layer_config(cfg.gnn.dim_edge, -1, -1, has_act=False,
                                     has_bias=False, cfg=cfg))

    def forward(self, batch):
        batch.initial_x = batch.x.clone()  # 使用.clone()确保不覆盖
        batch.initial_edge_index = batch.edge_index.clone()
        batch.initial_edge_attr = batch.edge_attr.clone()
        for module in self.children():
            batch = module(batch)
        return batch


@register_network('GPSModel')
class GPSModel(torch.nn.Module):
    """Multi-scale graph x-former.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.encoder = FeatureEncoder(dim_in)
        dim_in = self.encoder.dim_in

        if cfg.gnn.layers_pre_mp > 0:
            self.pre_mp = GNNPreMP(
                dim_in, cfg.gnn.dim_inner, cfg.gnn.layers_pre_mp)
            dim_in = cfg.gnn.dim_inner

        assert cfg.gt.dim_hidden == cfg.gnn.dim_inner == dim_in, \
            "The inner and hidden dims must match."

        try:
            local_gnn_type, global_model_type = cfg.gt.layer_type.split('+')
        except:
            raise ValueError(f"Unexpected layer type: {cfg.gt.layer_type}")
        layers = []
        for _ in range(cfg.gt.layers):
            layers.append(GPSLayer(
                dim_h=cfg.gt.dim_hidden,
                local_gnn_type=local_gnn_type,
                global_model_type=global_model_type,
                num_heads=cfg.gt.n_heads,
                pna_degrees=cfg.gt.pna_degrees,
                equivstable_pe=cfg.posenc_EquivStableLapPE.enable,
                dropout=cfg.gt.dropout,
                attn_dropout=cfg.gt.attn_dropout,
                layer_norm=cfg.gt.layer_norm,
                batch_norm=cfg.gt.batch_norm,
                bigbird_cfg=cfg.gt.bigbird,
            ))
        self.layers = torch.nn.Sequential(*layers)

        GNNHead = register.head_dict[cfg.gnn.head]
        self.post_mp = GNNHead(dim_in=cfg.gnn.dim_inner, dim_out=dim_out)

    def forward(self, batch):

        batch = self.encoder(batch)
        if hasattr(self, 'pre_mp'):
            batch = self.pre_mp(batch)
        batch = self.layers(batch)
        # Assuming self.post_mp returns a tuple (predictions, true_values) or similar
        # and the first element is the actual prediction tensor.
        out = self.post_mp(batch)  # 模型的预测值

        # ✅ 每 68 个 batch 保存一张图
        batch_idx = batch.batch[0].item()  # 每个 batch 的 ID
        if batch_idx % 6 == 0:
            current_save_attempt = read_save_count()
            current_save_attempt += 1
            write_save_count(current_save_attempt)

            if current_save_attempt > SKIP_THRESHOLD:
                # ✅ 只保留最新的 20 张图
                # ✅ 新的保存路径（包含时间戳）
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                save_path = os.path.join(SAVE_DIR, f"plot_{timestamp}.png")

                # 确保预测值在CPU上再可视化
                with torch.no_grad():
                    # Access the prediction tensor from the 'out' tuple
                    # Assuming 'out' is a tuple and the first element is the prediction tensor
                    cpu_out = out[0].detach().cpu()
                visualize_regression_predictions(batch, save_path=save_path, predictions=cpu_out)
        return out  # Return the original 'out' tuple as expected by the caller