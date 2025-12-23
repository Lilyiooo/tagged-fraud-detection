"""
绘图配置工具
解决matplotlib中文显示问题
"""

import matplotlib.pyplot as plt
import platform
import warnings

warnings.filterwarnings('ignore')


def setup_chinese_font():
    """
    配置matplotlib中文字体
    自动检测操作系统并设置合适的中文字体
    """
    system = platform.system()

    if system == 'Windows':
        # Windows系统使用微软雅黑
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS']
    elif system == 'Darwin':  # macOS
        # macOS使用苹方或黑体
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'Heiti SC', 'STHeiti']
    else:  # Linux
        # Linux使用文泉驿或Noto Sans CJK
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'Droid Sans Fallback']

    # 解决负号显示问题
    plt.rcParams['axes.unicode_minus'] = False

    # 设置默认字体大小
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 9

    try:
        print("[OK] Chinese font configured")
    except:
        pass  # 忽略打印错误


def get_available_chinese_fonts():
    """
    获取系统中可用的中文字体列表

    Returns:
        可用的中文字体列表
    """
    from matplotlib.font_manager import FontManager

    fm = FontManager()
    chinese_fonts = []

    # 常见中文字体名称关键词
    chinese_keywords = [
        'SimHei', 'SimSun', 'Microsoft YaHei', 'KaiTi', 'FangSong',
        'PingFang', 'Heiti', 'STHeiti', 'STKaiti', 'STSong',
        'WenQuanYi', 'Noto Sans CJK', 'Source Han Sans', 'Droid Sans Fallback'
    ]

    for font in fm.ttflist:
        font_name = font.name
        for keyword in chinese_keywords:
            if keyword.lower() in font_name.lower():
                chinese_fonts.append(font_name)
                break

    return list(set(chinese_fonts))


if __name__ == "__main__":
    # 测试中文字体配置
    setup_chinese_font()

    print("\n可用的中文字体:")
    fonts = get_available_chinese_fonts()
    for font in fonts:
        print(f"  - {font}")

    # 测试绘图
    import numpy as np

    plt.figure(figsize=(8, 6))
    x = np.linspace(0, 10, 100)
    y = np.sin(x)

    plt.plot(x, y)
    plt.title('中文字体测试 - 正弦曲线')
    plt.xlabel('横轴 (x)')
    plt.ylabel('纵轴 (y)')
    plt.grid(alpha=0.3)

    plt.savefig('font_test.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✓ 测试图片已保存为 font_test.png")
