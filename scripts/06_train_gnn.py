"""
GraphSAGE训练脚本
在GPU上训练图神经网络进行欺诈检测
"""

import sys
import os
from pathlib import Path
import argparse
from datetime import datetime
import json
import pickle
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.graph_neural_net import (
    GraphSAGE, GraphAttentionSAGE, GraphSAGETrainer, create_pyg_data
)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练GraphSAGE模型')

    # 模型参数
    parser.add_argument(
        '--model-type',
        type=str,
        default='graphsage',
        choices=['graphsage', 'gat'],
        help='模型类型 (默认: graphsage)'
    )

    parser.add_argument(
        '--hidden-dim',
        type=int,
        default=128,
        help='隐藏层维度 (默认: 128)'
    )

    parser.add_argument(
        '--num-layers',
        type=int,
        default=3,
        help='GNN层数 (默认: 3)'
    )

    parser.add_argument(
        '--dropout',
        type=float,
        default=0.5,
        help='Dropout比例 (默认: 0.5)'
    )

    # 训练参数
    parser.add_argument(
        '--epochs',
        type=int,
        default=500,
        help='训练轮数 (默认: 200)'
    )

    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help='学习率 (默认: 0.001)'
    )

    parser.add_argument(
        '--weight-decay',
        type=float,
        default=5e-4,
        help='L2正则化系数 (默认: 5e-4)'
    )

    parser.add_argument(
        '--early-stopping',
        type=int,
        default=1000,
        help='Early stopping patience (默认: 20)'
    )

    # 设备参数
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='设备 (默认: cuda)'
    )

    parser.add_argument(
        '--gpu-id',
        type=int,
        default=0,
        help='GPU ID (默认: 0)'
    )

    # 数据参数
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.6,
        help='训练集比例 (默认: 0.6)'
    )

    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.2,
        help='验证集比例 (默认: 0.2)'
    )

    return parser.parse_args()


def load_data(base_dir):
    """加载特征和图数据"""
    print("=" * 60)
    print("加载数据...")
    print("-" * 60)

    # 加载特征数据
    features_path = base_dir / "data" / "processed" / "graph_features.parquet"
    features_df = pd.read_parquet(features_path)

    # 加载图对象
    graph_path = base_dir / "data" / "interim" / "graph.pkl"
    with open(graph_path, 'rb') as f:
        G = pickle.load(f)

    print(f"✓ 特征数据: {features_df.shape}")
    print(f"✓ 图对象: {G.number_of_nodes():,} 节点, {G.number_of_edges():,} 边")
    print()

    return features_df, G


def prepare_pyg_data(features_df, G, train_ratio, val_ratio):
    """准备PyTorch Geometric数据"""
    print("=" * 60)
    print("准备PyG数据...")
    print("-" * 60)

    # 提取特征矩阵
    feature_cols = [col for col in features_df.columns if col not in ['user_id', 'label']]
    X = features_df[feature_cols].values
    y = features_df['label'].values

    print(f"特征矩阵: {X.shape}")
    print(f"标签分布: 正常={np.sum(y == 0):,}, 僵尸={np.sum(y == 1):,}")

    # 标准化特征
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    print("✓ 特征已标准化")

    # 构建边索引
    print("构建边索引...")
    user_to_idx = {user: idx for idx, user in enumerate(features_df['user_id'])}

    edge_list = []
    for edge in tqdm(G.edges(), desc="处理边"):
        src, dst = edge
        if src in user_to_idx and dst in user_to_idx:
            edge_list.append([user_to_idx[src], user_to_idx[dst]])

    edge_index = np.array(edge_list).T
    print(f"✓ 边索引: {edge_index.shape} (2 x {edge_index.shape[1]:,} 边)")

    # 划分数据集
    num_nodes = len(features_df)
    indices = np.random.permutation(num_nodes)

    train_size = int(num_nodes * train_ratio)
    val_size = int(num_nodes * val_ratio)

    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]

    # 创建mask
    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    print(f"✓ 数据划分: 训练={train_size:,}, 验证={val_size:,}, 测试={len(test_idx):,}")
    print()

    # 创建PyG Data对象
    data = create_pyg_data(X, edge_index, y, train_mask, val_mask, test_mask)

    return data, scaler


def calculate_class_weights(y, train_mask):
    """计算类别权重"""
    y_train = y[train_mask]
    n_samples = len(y_train)
    n_classes = 2

    # 计算每个类别的权重
    class_counts = np.bincount(y_train)
    class_weights = n_samples / (n_classes * class_counts)

    print(f"类别权重: 正常={class_weights[0]:.4f}, 僵尸={class_weights[1]:.4f}")

    return torch.FloatTensor(class_weights)


def train(args):
    """主训练函数"""
    print("=" * 60)
    print("GraphSAGE训练 - 社交网络欺诈检测")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 设置设备
    if args.device == 'cuda' and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = f'cuda:{args.gpu_id}'
        print(f"✓ 使用GPU: {torch.cuda.get_device_name(args.gpu_id)}")
        print(f"  CUDA版本: {torch.version.cuda}")
        print(f"  显存: {torch.cuda.get_device_properties(args.gpu_id).total_memory / 1e9:.2f} GB")
    else:
        device = 'cpu'
        print("✓ 使用CPU")
    print()

    # 加载数据
    base_dir = Path(__file__).parent.parent
    features_df, G = load_data(base_dir)

    # 准备PyG数据
    data, scaler = prepare_pyg_data(features_df, G, args.train_ratio, args.val_ratio)

    # 计算类别权重
    class_weights = calculate_class_weights(data.y.numpy(), data.train_mask.numpy())

    # 创建模型
    print("=" * 60)
    print("创建模型...")
    print("-" * 60)

    num_features = data.x.shape[1]

    if args.model_type == 'graphsage':
        model = GraphSAGE(
            in_channels=num_features,
            hidden_channels=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model_type == 'gat':
        model = GraphAttentionSAGE(
            in_channels=num_features,
            hidden_channels=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            num_heads=4
        )

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # 创建训练器
    trainer = GraphSAGETrainer(
        model=model,
        device=device,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        class_weights=class_weights
    )

    # 训练循环
    print("=" * 60)
    print("开始训练...")
    print("-" * 60)

    best_val_f1 = 0
    patience_counter = 0
    history = {
        'train_loss': [],
        'val_metrics': [],
        'test_metrics': []
    }

    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss = trainer.train_epoch(data, data.train_mask)

        # 验证
        val_metrics = trainer.evaluate(data, data.val_mask)

        # 记录
        history['train_loss'].append(train_loss)
        history['val_metrics'].append(val_metrics)

        # 打印进度
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{args.epochs} | "
                  f"Loss: {train_loss:.4f} | "
                  f"Val F1: {val_metrics['f1_score']:.4f} | "
                  f"Val AUC: {val_metrics['auc_roc']:.4f}")

        # Early stopping
        if val_metrics['f1_score'] > best_val_f1:
            best_val_f1 = val_metrics['f1_score']
            patience_counter = 0

            # 保存最佳模型
            models_dir = base_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            best_model_path = models_dir / f"{args.model_type}_best.pth"

            trainer.save_model(best_model_path, epoch, val_metrics)

        else:
            patience_counter += 1

        if patience_counter >= args.early_stopping:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print()
    print("=" * 60)
    print("训练完成!")
    print("-" * 60)

    # 加载最佳模型并在测试集上评估
    trainer.load_model(best_model_path)
    test_metrics = trainer.evaluate(data, data.test_mask)

    print("测试集性能:")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1-Score:  {test_metrics['f1_score']:.4f}")
    print(f"  AUC-ROC:   {test_metrics['auc_roc']:.4f}")
    print(f"  AP-Score:  {test_metrics['ap_score']:.4f}")
    print()

    # 保存训练历史
    reports_dir = base_dir / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    history_path = reports_dir / f"{args.model_type}_training_history.json"
    with open(history_path, 'w') as f:
        json.dump({
            'args': vars(args),
            'train_loss': history['train_loss'],
            'val_metrics': history['val_metrics'],
            'test_metrics': test_metrics
        }, f, indent=2)

    print(f"✓ 训练历史已保存到: {history_path}")

    # 保存最终报告
    report_path = reports_dir / f"{args.model_type}_evaluation_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"{args.model_type.upper()} 模型评估报告\n")
        f.write("=" * 80 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("模型配置\n")
        f.write("-" * 80 + "\n")
        f.write(f"模型类型: {args.model_type}\n")
        f.write(f"隐藏层维度: {args.hidden_dim}\n")
        f.write(f"层数: {args.num_layers}\n")
        f.write(f"Dropout: {args.dropout}\n")
        f.write(f"学习率: {args.lr}\n")
        f.write(f"训练轮数: {epoch}\n\n")

        f.write("数据统计\n")
        f.write("-" * 80 + "\n")
        f.write(f"总节点数: {data.x.shape[0]:,}\n")
        f.write(f"特征维度: {data.x.shape[1]}\n")
        f.write(f"边数: {data.edge_index.shape[1]:,}\n")
        f.write(f"训练集: {data.train_mask.sum():,}\n")
        f.write(f"验证集: {data.val_mask.sum():,}\n")
        f.write(f"测试集: {data.test_mask.sum():,}\n\n")

        f.write("测试集性能\n")
        f.write("-" * 80 + "\n")
        for metric, value in test_metrics.items():
            f.write(f"{metric:15s}: {value:.4f}\n")

    print(f"✓ 评估报告已保存到: {report_path}")
    print()
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    args = parse_args()
    train(args)
