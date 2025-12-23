"""
图神经网络模型 - GraphSAGE
用于社交网络欺诈检测

基于论文: Inductive Representation Learning on Large Graphs (Hamilton et al., NIPS 2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data, DataLoader
import numpy as np
from pathlib import Path
import logging
from typing import Optional, Tuple, Dict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class GraphSAGE(nn.Module):
    """
    GraphSAGE模型

    架构:
        Input Layer (特征维度)
            ↓
        SAGEConv Layer 1 (hidden_dim)
            ↓ ReLU + Dropout
        SAGEConv Layer 2 (hidden_dim)
            ↓ ReLU + Dropout
        SAGEConv Layer 3 (hidden_dim)
            ↓ ReLU + Dropout
        Linear Layer (2类: 正常/僵尸)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 3,
        dropout: float = 0.5,
        aggregator_type: str = 'mean'
    ):
        """
        初始化GraphSAGE模型

        Args:
            in_channels: 输入特征维度
            hidden_channels: 隐藏层维度
            num_layers: GraphSAGE层数
            dropout: Dropout比例
            aggregator_type: 聚合方式 ('mean', 'max', 'lstm')
        """
        super(GraphSAGE, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        # GraphSAGE卷积层
        self.convs = nn.ModuleList()

        # 第一层
        self.convs.append(
            SAGEConv(in_channels, hidden_channels, aggr=aggregator_type)
        )

        # 中间层
        for _ in range(num_layers - 2):
            self.convs.append(
                SAGEConv(hidden_channels, hidden_channels, aggr=aggregator_type)
            )

        # 最后一层
        self.convs.append(
            SAGEConv(hidden_channels, hidden_channels, aggr=aggregator_type)
        )

        # 分类层
        self.classifier = nn.Linear(hidden_channels, 2)

        logger.info(f"GraphSAGE initialized: {num_layers} layers, {hidden_channels} hidden dims")

    def forward(self, x, edge_index):
        """
        前向传播

        Args:
            x: 节点特征 [num_nodes, in_channels]
            edge_index: 边索引 [2, num_edges]

        Returns:
            logits: 分类logits [num_nodes, 2]
        """
        # GraphSAGE层
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:  # 最后一层不加激活和dropout
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        # 分类
        x = self.classifier(x)

        return x

    def get_embeddings(self, x, edge_index):
        """
        获取节点嵌入(不经过分类层)

        Args:
            x: 节点特征
            edge_index: 边索引

        Returns:
            embeddings: 节点嵌入向量
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)

        return x


class GraphSAGETrainer:
    """GraphSAGE训练器"""

    def __init__(
        self,
        model: GraphSAGE,
        device: str = 'cuda',
        learning_rate: float = 0.001,
        weight_decay: float = 5e-4,
        class_weights: Optional[torch.Tensor] = None
    ):
        """
        初始化训练器

        Args:
            model: GraphSAGE模型
            device: 设备 ('cuda' or 'cpu')
            learning_rate: 学习率
            weight_decay: L2正则化系数
            class_weights: 类别权重(处理不平衡)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)

        # 优化器
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # 损失函数
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        logger.info(f"Trainer initialized on device: {self.device}")
        if class_weights is not None:
            logger.info(f"Class weights: {class_weights.cpu().numpy()}")

    def train_epoch(
        self,
        data: Data,
        train_mask: torch.Tensor
    ) -> float:
        """
        训练一个epoch

        Args:
            data: PyG Data对象
            train_mask: 训练集mask

        Returns:
            平均损失
        """
        self.model.train()

        # 数据移到设备
        data = data.to(self.device)

        # 前向传播
        self.optimizer.zero_grad()
        out = self.model(data.x, data.edge_index)

        # 计算损失(只在训练集上)
        loss = self.criterion(out[train_mask], data.y[train_mask])

        # 反向传播
        loss.backward()
        self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def evaluate(
        self,
        data: Data,
        mask: torch.Tensor
    ) -> Dict[str, float]:
        """
        评估模型

        Args:
            data: PyG Data对象
            mask: 评估集mask

        Returns:
            指标字典
        """
        self.model.eval()

        data = data.to(self.device)

        # 前向传播
        out = self.model(data.x, data.edge_index)
        pred = out.argmax(dim=1)

        # 计算指标
        y_true = data.y[mask].cpu().numpy()
        y_pred = pred[mask].cpu().numpy()
        y_prob = F.softmax(out[mask], dim=1)[:, 1].cpu().numpy()

        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score, average_precision_score
        )

        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'auc_roc': roc_auc_score(y_true, y_prob),
            'ap_score': average_precision_score(y_true, y_prob)
        }

        return metrics

    def save_model(self, path: Path, epoch: int, metrics: Dict):
        """保存模型"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics
        }
        torch.save(checkpoint, path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: Path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info(f"Model loaded from {path}")
        return checkpoint


class GraphAttentionSAGE(nn.Module):
    """
    带注意力机制的GraphSAGE (可选的高级版本)

    增加了注意力机制,可以学习邻居的重要性权重
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 3,
        dropout: float = 0.5,
        num_heads: int = 4
    ):
        super(GraphAttentionSAGE, self).__init__()

        from torch_geometric.nn import GATConv

        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()

        # 第一层: in_channels -> hidden_channels
        self.convs.append(
            GATConv(in_channels, hidden_channels // num_heads, heads=num_heads)
        )

        # 中间层
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_channels, hidden_channels // num_heads, heads=num_heads)
            )

        # 最后一层: 单头输出
        self.convs.append(
            GATConv(hidden_channels, hidden_channels, heads=1)
        )

        # 分类层
        self.classifier = nn.Linear(hidden_channels, 2)

        logger.info(f"GraphAttentionSAGE initialized: {num_layers} layers, {num_heads} heads")

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.classifier(x)
        return x


def create_pyg_data(
    features: np.ndarray,
    edge_index: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray
) -> Data:
    """
    创建PyTorch Geometric Data对象

    Args:
        features: 节点特征 [num_nodes, num_features]
        edge_index: 边索引 [2, num_edges]
        labels: 节点标签 [num_nodes]
        train_mask: 训练集mask
        val_mask: 验证集mask
        test_mask: 测试集mask

    Returns:
        PyG Data对象
    """
    data = Data(
        x=torch.FloatTensor(features),
        edge_index=torch.LongTensor(edge_index),
        y=torch.LongTensor(labels),
        train_mask=torch.BoolTensor(train_mask),
        val_mask=torch.BoolTensor(val_mask),
        test_mask=torch.BoolTensor(test_mask)
    )

    logger.info(f"PyG Data created: {data}")

    return data


if __name__ == "__main__":
    # 测试代码
    print("Testing GraphSAGE model...")

    # 创建模拟数据
    num_nodes = 1000
    num_features = 40
    num_edges = 5000

    x = torch.randn(num_nodes, num_features)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))

    # 创建模型
    model = GraphSAGE(
        in_channels=num_features,
        hidden_channels=128,
        num_layers=3,
        dropout=0.5
    )

    # 前向传播
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index)
        print(f"Output shape: {out.shape}")
        print(f"Output range: [{out.min():.3f}, {out.max():.3f}]")

    # 获取嵌入
    embeddings = model.get_embeddings(x, edge_index)
    print(f"Embeddings shape: {embeddings.shape}")

    print("GraphSAGE test passed!")
