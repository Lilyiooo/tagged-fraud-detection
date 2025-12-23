"""
中文字体测试脚本
用于验证matplotlib中文显示是否正常
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.plot_config import setup_chinese_font, get_available_chinese_fonts


def test_chinese_font():
    """测试中文字体显示"""
    print("=" * 60)
    print("Chinese Font Configuration Test")
    print("=" * 60)
    print()

    # 配置中文字体
    setup_chinese_font()
    print()

    # 显示可用的中文字体
    print("Available Chinese fonts:")
    print("-" * 60)
    fonts = get_available_chinese_fonts()
    if fonts:
        for i, font in enumerate(fonts, 1):
            print(f"  {i}. {font}")
    else:
        print("  No Chinese fonts detected")
    print()

    # 创建测试图表
    print("Generating test charts...")
    output_dir = Path(__file__).parent.parent / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 测试1: 简单折线图
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 子图1: 折线图
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    axes[0, 0].plot(x, y, label='正弦曲线')
    axes[0, 0].set_title('测试图1: 正弦曲线')
    axes[0, 0].set_xlabel('横轴 (x)')
    axes[0, 0].set_ylabel('纵轴 (y)')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # 子图2: 柱状图
    categories = ['正常用户', '僵尸用户', '未知用户']
    values = [85.2, 12.5, 2.3]
    colors = ['#3498db', '#e74c3c', '#95a5a6']
    axes[0, 1].bar(categories, values, color=colors)
    axes[0, 1].set_title('测试图2: 用户分布')
    axes[0, 1].set_ylabel('百分比 (%)')
    axes[0, 1].grid(alpha=0.3, axis='y')

    # 子图3: 饼图
    labels = ['度中心性', 'PageRank', '聚类系数', '行为熵']
    sizes = [30, 25, 25, 20]
    axes[1, 0].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
    axes[1, 0].set_title('测试图3: 特征重要性分布')

    # 子图4: 散点图
    x = np.random.randn(100)
    y = np.random.randn(100)
    axes[1, 1].scatter(x, y, alpha=0.6, c='#3498db')
    axes[1, 1].set_title('测试图4: 特征分布')
    axes[1, 1].set_xlabel('特征1')
    axes[1, 1].set_ylabel('特征2')
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()

    output_path = output_dir / "chinese_font_test.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[OK] Test chart saved: {output_path}")
    print()

    # 测试2: 包含更多中文的图表
    fig, ax = plt.subplots(figsize=(10, 6))

    data = {
        '入度': [5.2, 8.7, 3.1, 12.4],
        '出度': [15.6, 3.2, 2.8, 18.9],
        '聚类系数': [0.35, 0.68, 0.72, 0.21]
    }

    x = np.arange(len(data['入度']))
    width = 0.25

    ax.bar(x - width, data['入度'], width, label='入度', color='#3498db')
    ax.bar(x, data['出度'], width, label='出度', color='#e74c3c')
    ax.bar(x + width, [v * 100 for v in data['聚类系数']], width,
           label='聚类系数 (×100)', color='#2ecc71')

    ax.set_xlabel('用户组别')
    ax.set_ylabel('特征值')
    ax.set_title('社交网络特征对比分析 - 中文字体测试')
    ax.set_xticks(x)
    ax.set_xticklabels(['正常用户A', '正常用户B', '僵尸用户C', '僵尸用户D'])
    ax.legend()
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()

    output_path2 = output_dir / "chinese_font_test_detailed.png"
    plt.savefig(output_path2, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[OK] Detailed test chart saved: {output_path2}")
    print()

    print("=" * 60)
    print("Test completed!")
    print("=" * 60)
    print()
    print("Please check the following images to verify Chinese display:")
    print(f"  1. {output_path}")
    print(f"  2. {output_path2}")
    print()
    print("If Chinese characters appear as boxes, try:")
    print("  1. Windows: Install 'Microsoft YaHei' font")
    print("  2. macOS: Use built-in 'PingFang' or 'Heiti' fonts")
    print("  3. Linux: Install fonts-wqy-microhei or fonts-noto-cjk")
    print()


if __name__ == "__main__":
    test_chinese_font()
