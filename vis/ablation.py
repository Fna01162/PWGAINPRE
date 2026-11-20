import matplotlib.pyplot as plt
import numpy as np
import os

def plot_ablation_bar_chart():
    """
    绘制第 5.4 节消融实验 (Ablation Studies) 的柱状图。
    证明 Joint Training, Circular Padding 和 Wavelet+KGPM 的不可或缺性。
    """
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.size'] = 14

    # 1. 实验名称与数据 (替换为您消融实验的真实结果，这里以 20% 缺失率为例)
    # 顺序：完整模型 -> 去除小波/KGPM -> 去除极坐标循环补零 -> 去除联合训练
    variants = [
        'PWGAINPRE\n(Full Model)', 
        'w/o KGPM\n& Wavelet', 
        'w/o Circular\nPadding', 
        'w/o Joint\nTraining'
    ]
    
    # 模拟真实跑出的误差数据
    mae_values = [1.22, 1.45, 1.38, 1.62]
    rmse_values = [1.78, 2.15, 2.02, 2.45]
    
    x = np.arange(len(variants))
    width = 0.35  # 柱子宽度

    # 2. 创建画布
    fig, ax = plt.subplots(figsize=(10, 6))

    # 使用不同颜色和填充模式 (Hatch) 提升学术感（尤其在黑白打印时）
    rects1 = ax.bar(x - width/2, mae_values, width, label='MAE (m/s)', 
                    color='#4C72B0', edgecolor='black', linewidth=1.2, hatch='//')
    rects2 = ax.bar(x + width/2, rmse_values, width, label='RMSE (m/s)', 
                    color='#C44E52', edgecolor='black', linewidth=1.2, hatch='\\\\')

    # 3. 添加文字标签 (在柱子上方显示具体数值)
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 垂直偏移
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=12, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    # 4. 图表细节装饰
    ax.set_ylabel('Error Metric (m/s)', fontsize=16, fontweight='bold')
    ax.set_title('Ablation Study on Model Components (Missing Rate = 20%)', 
                 fontsize=18, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=14)
    ax.legend(loc='upper left', fontsize=14, framealpha=0.9, edgecolor='#333')

    # 添加 Y 轴虚线网格
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True) # 让网格线在柱子下方
    
    # 扩展 Y 轴上限以容纳标签
    ax.set_ylim(0, max(rmse_values) * 1.2)

    # 5. 导出
    output_dir = "vis_outputs"
    os.makedirs(output_dir, exist_ok=True)
    pdf_path = os.path.join(output_dir, 'ablation_study_bar.pdf')
    svg_path = os.path.join(output_dir, 'ablation_study_bar.svg')
    
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight')
    plt.savefig(svg_path, dpi=300, bbox_inches='tight')
    print(f"消融实验柱状图已保存至: {pdf_path}")
    plt.show()

if __name__ == "__main__":
    plot_ablation_bar_chart()