"""
模型训练脚本
训练传统机器学习模型: XGBoost, LightGBM, Random Forest
"""

import sys
import os
from pathlib import Path

# 限制BLAS/OMP线程数，避免在超大数据+SMOTE阶段触发OpenBLAS崩溃
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import pandas as pd
import argparse
from datetime import datetime
import json

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.traditional_ml import TraditionalMLModels


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练机器学习模型')

    parser.add_argument(
        '--model',
        type=str,
        default='all',
        choices=['all', 'xgboost', 'lightgbm', 'random_forest'],
        help='选择训练的模型 (默认: all)'
    )

    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='测试集比例 (默认: 0.2)'
    )

    parser.add_argument(
        '--val-size',
        type=float,
        default=0.1,
        help='验证集比例 (默认: 0.1)'
    )

    parser.add_argument(
        '--use-smote',
        action='store_true',
        default=True,
        help='是否使用SMOTE过采样 (默认: True)'
    )

    parser.add_argument(
        '--no-smote',
        action='store_false',
        dest='use_smote',
        help='禁用SMOTE过采样'
    )

    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='随机种子 (默认: 42)'
    )

    parser.add_argument(
        '--xgb-search',
        action='store_true',
        default=False,
        help='是否对XGBoost进行小范围超参搜索 (默认: False)'
    )

    parser.add_argument(
        '--xgb-search-sample-size',
        type=int,
        default=200000,
        help='XGBoost超参搜索使用的训练子样本数 (默认: 200000)'
    )

    parser.add_argument(
        '--xgb-search-iter',
        type=int,
        default=20,
        help='XGBoost超参搜索迭代次数 (默认: 20)'
    )

    parser.add_argument(
        '--xgb-search-cv',
        type=int,
        default=3,
        help='XGBoost超参搜索交叉验证折数 (默认: 3)'
    )

    return parser.parse_args()


def main():
    """主函数:执行模型训练流程"""
    args = parse_args()

    print("=" * 60)
    print("社交网络欺诈检测 - 模型训练")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 配置路径
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    reports_dir = base_dir / "outputs" / "reports"

    features_input = data_dir / "processed" / "graph_features.parquet"

    # 检查输入文件
    if not features_input.exists():
        print(f"错误: 找不到特征数据文件: {features_input}")
        print("请先运行: python scripts/02_feature_engineering.py")
        return

    print(f"✓ 找到特征数据: {features_input}")
    print()

    # ====================
    # 步骤1: 加载特征数据
    # ====================
    print("步骤 1/5: 加载特征数据")
    print("-" * 60)

    features_df = pd.read_parquet(features_input)

    print(f"✓ 特征数据已加载: {features_df.shape}")
    print(f"  用户数: {len(features_df):,}")
    print(f"  特征维度: {features_df.shape[1] - 2} 维 (不含user_id和label)")
    print(f"  正常用户: {(features_df['label'] == 0).sum():,} ({(features_df['label'] == 0).mean():.2%})")
    print(f"  僵尸用户: {(features_df['label'] == 1).sum():,} ({(features_df['label'] == 1).mean():.2%})")
    print()

    # ====================
    # 步骤2: 初始化训练器
    # ====================
    print("步骤 2/5: 初始化模型训练器")
    print("-" * 60)

    trainer = TraditionalMLModels(random_state=args.random_state)

    print(f"✓ 训练器已初始化")
    print(f"  随机种子: {args.random_state}")
    print(f"  测试集比例: {args.test_size}")
    print(f"  验证集比例: {args.val_size}")
    print(f"  SMOTE过采样: {args.use_smote}")
    print(f"  XGBoost超参搜索: {args.xgb_search}")
    print()

    # ====================
    # 步骤3: 准备数据
    # ====================
    print("步骤 3/5: 准备训练数据")
    print("-" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(
        features_df,
        test_size=args.test_size,
        val_size=args.val_size,
        use_smote=args.use_smote
    )

    print()

    # ====================
    # 步骤4: 训练模型
    # ====================
    print("步骤 4/5: 训练模型")
    print("-" * 60)

    models_to_train = []
    if args.model == 'all':
        models_to_train = ['xgboost', 'lightgbm', 'random_forest']
    else:
        models_to_train = [args.model]

    print(f"将训练以下模型: {', '.join(models_to_train)}")
    print()

    results = {}

    # 训练每个模型
    for model_name in models_to_train:
        print(f"\n{'='*60}")
        print(f"训练模型: {model_name.upper()}")
        print('='*60)

        if model_name == 'xgboost':
            xgb_search_info = None
            xgb_params = None
            if args.xgb_search:
                print("开始XGBoost小范围超参搜索...")
                xgb_search_info = trainer.tune_xgboost(
                    X_train,
                    y_train,
                    sample_size=args.xgb_search_sample_size,
                    n_iter=args.xgb_search_iter,
                    cv=args.xgb_search_cv
                )
                xgb_params = xgb_search_info.get('best_params')
                print(f"✓ 搜索完成 best_score(F1 CV): {xgb_search_info.get('best_score'):.4f}")
                print(f"✓ best_params: {xgb_params}")

            model = trainer.train_xgboost(X_train, y_train, X_val, y_val, xgb_params=xgb_params)
        elif model_name == 'lightgbm':
            model = trainer.train_lightgbm(X_train, y_train, X_val, y_val)
        elif model_name == 'random_forest':
            model = trainer.train_random_forest(X_train, y_train)

        print()

        # 评估模型
        print(f"在验证集上评估 {model_name}...")
        val_metrics = trainer.evaluate_model(
            model,
            X_val,
            y_val,
            f"{model_name} (Validation)",
            tune_threshold=True
        )
        print()

        print(f"在测试集上评估 {model_name}...")
        threshold = val_metrics.get('best_threshold')
        test_metrics = trainer.evaluate_model(
            model,
            X_test,
            y_test,
            f"{model_name} (Test)",
            threshold=threshold
        )
        print()

        # 特征重要性
        feature_importance = trainer.get_feature_importance(model, model_name, top_k=20)
        print()

        # 保存结果
        results[model_name] = {
            'validation_metrics': val_metrics,
            'test_metrics': test_metrics,
            'feature_importance': feature_importance.to_dict('records') if feature_importance is not None else None,
            'search_info': xgb_search_info if model_name == 'xgboost' else None
        }

        # 保存模型
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / f"{model_name}_model.pkl"
        trainer.save_model(model, model_path, model_name)

        # 保存特征重要性
        if feature_importance is not None:
            importance_path = reports_dir / f"{model_name}_feature_importance.csv"
            importance_path.parent.mkdir(parents=True, exist_ok=True)
            feature_importance.to_csv(importance_path, index=False)
            print(f"✓ 特征重要性已保存到: {importance_path}")

        print()

    # ====================
    # 步骤5: 生成报告
    # ====================
    print("步骤 5/5: 生成评估报告")
    print("-" * 60)

    # 找出最佳模型
    best_model_name = None
    best_f1 = 0

    for model_name, result in results.items():
        f1 = result['test_metrics']['f1_score']
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = model_name

    # 保存评估报告到JSON
    report = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'random_state': args.random_state,
            'test_size': args.test_size,
            'val_size': args.val_size,
            'use_smote': args.use_smote,
            'xgb_search': args.xgb_search,
            'xgb_search_sample_size': args.xgb_search_sample_size,
            'xgb_search_iter': args.xgb_search_iter,
            'xgb_search_cv': args.xgb_search_cv
        },
        'training_info': getattr(trainer, 'data_prep_info', {}),
        'data_info': {
            'total_samples': len(features_df),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'n_features': X_train.shape[1],
            'positive_ratio': float(y_train.mean())
        },
        'models': results,
        'best_model': best_model_name
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "model_evaluation_report.json"

    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"✓ 评估报告已保存到: {report_path}")
    print()

    # 生成文本报告
    text_report_path = reports_dir / "model_evaluation_report.txt"

    with open(text_report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("社交网络欺诈检测 - 模型评估报告\n")
        f.write("=" * 80 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("数据信息\n")
        f.write("-" * 80 + "\n")
        f.write(f"总样本数: {len(features_df):,}\n")
        f.write(f"训练集: {len(X_train):,} 样本\n")
        f.write(f"验证集: {len(X_val):,} 样本\n")
        f.write(f"测试集: {len(X_test):,} 样本\n")
        f.write(f"特征维度: {X_train.shape[1]} 维\n")
        f.write(f"正样本比例: {(features_df['label'] == 1).mean():.2%}\n\n")

        f.write("模型性能对比 (测试集)\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'模型':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'AUC-ROC':<12}\n")
        f.write("-" * 80 + "\n")

        for model_name, result in results.items():
            metrics = result['test_metrics']
            f.write(f"{model_name:<20} "
                   f"{metrics['accuracy']:<12.4f} "
                   f"{metrics['precision']:<12.4f} "
                   f"{metrics['recall']:<12.4f} "
                   f"{metrics['f1_score']:<12.4f} "
                   f"{metrics['auc_roc']:<12.4f}\n")

        f.write("\n")
        f.write(f"最佳模型: {best_model_name.upper()} (F1-Score: {best_f1:.4f})\n")
        f.write("\n")

        # 详细指标
        for model_name, result in results.items():
            f.write("=" * 80 + "\n")
            f.write(f"{model_name.upper()} 详细评估\n")
            f.write("=" * 80 + "\n\n")

            f.write("验证集性能:\n")
            val_metrics = result['validation_metrics']
            for metric, value in val_metrics.items():
                f.write(f"  {metric}: {value:.4f}\n")
            f.write("\n")

            f.write("测试集性能:\n")
            test_metrics = result['test_metrics']
            for metric, value in test_metrics.items():
                f.write(f"  {metric}: {value:.4f}\n")
            f.write("\n")

            # Top 10 特征
            if result['feature_importance'] is not None:
                f.write("Top 10 重要特征:\n")
                for i, item in enumerate(result['feature_importance'][:10], 1):
                    f.write(f"  {i}. {item['feature']}: {item['importance']:.4f}\n")
                f.write("\n")

    print(f"✓ 文本报告已保存到: {text_report_path}")
    print()

    # 打印总结
    print("=" * 60)
    print("模型训练完成总结")
    print("=" * 60)
    print(f"训练模型数: {len(results)}")
    print(f"最佳模型: {best_model_name.upper()}")
    print(f"最佳F1-Score: {best_f1:.4f}")
    print()

    print("模型性能对比 (测试集):")
    print(f"{'模型':<15} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUC-ROC':<10}")
    print("-" * 65)
    for model_name, result in results.items():
        metrics = result['test_metrics']
        print(f"{model_name:<15} "
              f"{metrics['accuracy']:<10.4f} "
              f"{metrics['precision']:<10.4f} "
              f"{metrics['recall']:<10.4f} "
              f"{metrics['f1_score']:<10.4f} "
              f"{metrics['auc_roc']:<10.4f}")
    print()

    print("输出文件:")
    print(f"  - 模型文件: {models_dir}/")
    print(f"  - JSON报告: {report_path}")
    print(f"  - 文本报告: {text_report_path}")
    print()
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print()
    print("下一步: 运行可视化和对比分析")
    print("  python scripts/03_network_visualization.py")
    print("  python scripts/05_analysis_comparison.py")


if __name__ == "__main__":
    main()
