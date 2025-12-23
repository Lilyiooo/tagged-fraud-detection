"""
数据采样脚本
执行数据采样,将13GB的relations.csv采样为1.3GB
"""

import sys
import os
from pathlib import Path
import json
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.sampler import DataSampler


def main():
    """主函数:执行数据采样流程"""
    print("=" * 60)
    print("社交网络欺诈检测 - 数据采样")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 配置路径
    base_dir = Path(__file__).parent.parent
    raw_data_dir = base_dir.parent  # 原始数据在上层目录

    relations_input = raw_data_dir / "relations.csv"
    users_input = raw_data_dir / "usersdata.csv"

    relations_output = base_dir / "data" / "processed" / "relations_sampled.parquet"
    users_output = base_dir / "data" / "processed" / "users.parquet"
    stats_output = base_dir / "outputs" / "reports" / "sampling_stats.json"

    # 检查输入文件
    if not relations_input.exists():
        print(f"错误: 找不到relations.csv文件: {relations_input}")
        print("请确保relations.csv在正确的位置")
        return

    if not users_input.exists():
        print(f"错误: 找不到usersdata.csv文件: {users_input}")
        print("请确保usersdata.csv在正确的位置")
        return

    print(f"✓ 找到数据文件:")
    print(f"  - relations.csv: {relations_input}")
    print(f"  - usersdata.csv: {users_input}")
    print()

    # 创建输出目录
    relations_output.parent.mkdir(parents=True, exist_ok=True)
    stats_output.parent.mkdir(parents=True, exist_ok=True)

    # 初始化采样器
    sampler = DataSampler(sample_ratio=0.1, random_state=42)

    # 步骤1: 加载用户数据
    print("步骤 1/3: 加载用户数据")
    print("-" * 60)
    users_df = sampler.load_users(users_input)
    users_df.to_parquet(users_output, compression='snappy', index=False)
    print(f"✓ 用户数据已保存到: {users_output}")
    print()

    # 步骤2: 采样relations数据
    print("步骤 2/3: 采样relations数据 (这可能需要20-30分钟)")
    print("-" * 60)
    print("提示: 此过程会分块读取13GB数据,请耐心等待...")
    print()

    try:
        stats = sampler.sample_relations(
            input_path=relations_input,
            output_path=relations_output,
            stratify_by=None  # 可选: 'relation_type' 或 'behavior_type'
        )
    except Exception as e:
        print(f"\n错误: 采样过程失败 - {e}")
        import traceback
        traceback.print_exc()
        return

    print()
    print("✓ Relations数据采样完成!")
    print()

    # 步骤3: 保存统计信息
    print("步骤 3/3: 保存统计报告")
    print("-" * 60)

    # 添加时间戳
    stats['timestamp'] = datetime.now().isoformat()
    stats['input_file'] = str(relations_input)
    stats['output_file'] = str(relations_output)

    # 转换numpy类型为Python原生类型
    for key in ['relation_type_dist', 'behavior_type_dist']:
        if key in stats:
            stats[key] = {int(k): int(v) for k, v in stats[key].items()}

    with open(stats_output, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"✓ 统计报告已保存到: {stats_output}")
    print()

    # 打印总结
    print("=" * 60)
    print("采样完成总结")
    print("=" * 60)
    print(f"原始数据: {stats['total_rows']:,} 行")
    print(f"采样数据: {stats['sampled_rows']:,} 行")
    print(f"采样率: {stats['sample_ratio_actual']:.2%}")
    print(f"数据大小: 约 {stats['sampled_rows'] * 20 / 1e9:.2f} GB → {stats['sampled_rows'] * 20 / 10 / 1e9:.2f} GB (Parquet压缩)")
    print()
    print(f"覆盖用户A: {stats['unique_users_a']:,} 个")
    print(f"覆盖用户B: {stats['unique_users_b']:,} 个")
    print(f"覆盖内容: {stats['unique_contents']:,} 个")
    print()
    print("输出文件:")
    print(f"  - {relations_output}")
    print(f"  - {users_output}")
    print(f"  - {stats_output}")
    print()
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
