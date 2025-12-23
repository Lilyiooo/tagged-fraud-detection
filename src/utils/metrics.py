"""
度量和评估工具模块
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple
import sys

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.plot_config import setup_chinese_font

# 配置中文字体
setup_chinese_font()


def calculate_all_metrics(y_true, y_pred, y_prob=None):
    """
    计算所有评估指标

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率 (可选)

    Returns:
        指标字典
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }

    if y_prob is not None:
        metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
        metrics['ap_score'] = average_precision_score(y_true, y_prob)

    return metrics


def print_classification_report(y_true, y_pred, target_names=None):
    """
    打印分类报告

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        target_names: 类别名称
    """
    if target_names is None:
        target_names = ['正常用户', '僵尸用户']

    report = classification_report(y_true, y_pred, target_names=target_names)
    print(report)


def plot_confusion_matrix(
    y_true,
    y_pred,
    output_path: Optional[Path] = None,
    title: str = "混淆矩阵",
    class_names=None
):
    """
    绘制混淆矩阵

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        output_path: 输出路径
        title: 标题
        class_names: 类别名称
    """
    if class_names is None:
        class_names = ['正常用户', '僵尸用户']

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制热图
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    # 设置标签
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel='真实标签',
        xlabel='预测标签'
    )

    # 旋转x轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # 添加文本标注
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black",
                   fontsize=16)

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    plt.close()


def plot_roc_curve(
    y_true,
    y_prob,
    output_path: Optional[Path] = None,
    title: str = "ROC曲线"
):
    """
    绘制ROC曲线

    Args:
        y_true: 真实标签
        y_prob: 预测概率
        output_path: 输出路径
        title: 标题
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机猜测')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳性率 (FPR)', fontsize=12)
    plt.ylabel('真阳性率 (TPR)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    plt.close()


def plot_precision_recall_curve(
    y_true,
    y_prob,
    output_path: Optional[Path] = None,
    title: str = "Precision-Recall曲线"
):
    """
    绘制Precision-Recall曲线

    Args:
        y_true: 真实标签
        y_prob: 预测概率
        output_path: 输出路径
        title: 标题
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkorange', lw=2, label=f'PR curve (AP = {ap:.3f})')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('召回率 (Recall)', fontsize=12)
    plt.ylabel('精确率 (Precision)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(alpha=0.3)

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    plt.close()


def plot_all_metrics(
    y_true,
    y_pred,
    y_prob,
    output_dir: Path,
    model_name: str = "model"
):
    """
    绘制所有评估图表

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率
        output_dir: 输出目录
        model_name: 模型名称
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 混淆矩阵
    plot_confusion_matrix(
        y_true, y_pred,
        output_path=output_dir / f"{model_name}_confusion_matrix.png",
        title=f"{model_name} 混淆矩阵"
    )

    # ROC曲线
    plot_roc_curve(
        y_true, y_prob,
        output_path=output_dir / f"{model_name}_roc_curve.png",
        title=f"{model_name} ROC曲线"
    )

    # PR曲线
    plot_precision_recall_curve(
        y_true, y_prob,
        output_path=output_dir / f"{model_name}_pr_curve.png",
        title=f"{model_name} Precision-Recall曲线"
    )


if __name__ == "__main__":
    # 测试代码
    pass
