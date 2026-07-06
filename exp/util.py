import matplotlib.pyplot as plt

def draw(true_values, predictions, title, color="#0072B2"):
    plt.figure(figsize=(4.5, 6))  # 长方形比例 (宽=6，高=4.5)

# 绘制散点图
    plt.scatter(true_values, predictions, color=color, s=15)

    # 对角线
    plt.plot([0, 7], [0, 7], color='black', linewidth=1)

    # 坐标轴范围
    plt.xlim(0, 7)
    plt.ylim(0, 7)

    # 图内标题（左上角）
    plt.text(0.5, 6.5, title, fontsize=12, fontweight='bold')

    # 坐标轴标签
    plt.xlabel('Predicted values (W/mK)', fontsize=12)
    plt.ylabel('Experimental values (W/mK)', fontsize=12)

    # 显示四个边框（封闭图）
    for spine in ['top', 'right', 'bottom', 'left']:
        plt.gca().spines[spine].set_visible(True)

    # 刻度线向内
    plt.tick_params(direction='in')

    # 紧凑布局
    plt.tight_layout()

    plt.show()



