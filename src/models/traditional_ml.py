"""
传统机器学习模型模块
实现XGBoost, LightGBM, Random Forest等模型
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, precision_recall_curve
)
from sklearn.metrics import make_scorer
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import pickle
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TraditionalMLModels:
    """传统机器学习模型训练器"""

    def __init__(self, random_state=42):
        """
        初始化

        Args:
            random_state: 随机种子
        """
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.feature_names = None
        self.data_prep_info = {}

    def prepare_data(self, features_df, test_size=0.2, val_size=0.1, use_smote=True):
        """
        准备训练数据

        Args:
            features_df: 特征DataFrame
            test_size: 测试集比例
            val_size: 验证集比例
            use_smote: 是否使用SMOTE过采样

        Returns:
            (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("准备训练数据...")

        # 分离特征和标签
        X = features_df.drop(['user_id', 'label'], axis=1)
        y = features_df['label']

        self.feature_names = list(X.columns)

        logger.info(f"特征维度: {X.shape[1]}")
        logger.info(f"样本数: {len(X)}")
        logger.info(f"正样本: {y.sum()} ({y.mean():.2%})")
        logger.info(f"负样本: {(y==0).sum()} ({(y==0).mean():.2%})")

        # 先分出测试集
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=self.random_state
        )

        # 再分出验证集
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            stratify=y_temp,
            random_state=self.random_state
        )

        logger.info(f"训练集: {len(X_train)} 样本")
        logger.info(f"验证集: {len(X_val)} 样本")
        logger.info(f"测试集: {len(X_test)} 样本")

        train_pos = int(y_train.sum())
        train_neg = int((y_train == 0).sum())
        base_scale_pos_weight = float(train_neg / train_pos) if train_pos > 0 else 1.0
        self.data_prep_info = {
            'use_smote': bool(use_smote),
            'train_pos_before_smote': train_pos,
            'train_neg_before_smote': train_neg,
            'scale_pos_weight': 1.0 if use_smote else base_scale_pos_weight
        }

        # SMOTE过采样 (只对训练集)
        if use_smote:
            logger.info("应用SMOTE过采样...")
            original_len = len(X_train)

            smote = SMOTE(random_state=self.random_state, k_neighbors=5)
            X_train, y_train = smote.fit_resample(X_train, y_train)

            logger.info(f"SMOTE后训练集: {len(X_train)} 样本 (增加 {len(X_train) - original_len})")
            logger.info(f"过采样后正样本: {y_train.sum()} ({y_train.mean():.2%})")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def tune_xgboost(self, X_train, y_train, sample_size=200000, n_iter=20, cv=3):
        X_sub, y_sub = X_train, y_train

        n_total = len(X_train)
        if sample_size is not None and sample_size > 0 and n_total > sample_size:
            frac = float(sample_size) / float(n_total)
            X_sub, _, y_sub, _ = train_test_split(
                X_train,
                y_train,
                train_size=frac,
                stratify=y_train,
                random_state=self.random_state
            )

        pos = int((y_sub == 1).sum())
        neg = int((y_sub == 0).sum())
        scale_pos_weight = float(neg / pos) if pos > 0 else 1.0

        base_params = {
            'objective': 'binary:logistic',
            'random_state': self.random_state,
            'n_jobs': -1,
            'eval_metric': 'aucpr',
            'n_estimators': 500,
            'scale_pos_weight': scale_pos_weight
        }

        model = xgb.XGBClassifier(**base_params)

        param_distributions = {
            'max_depth': [4, 5, 6],
            'min_child_weight': [5, 10, 20],
            'subsample': [0.7, 0.85, 0.95],
            'colsample_bytree': [0.7, 0.85, 0.95],
            'gamma': [0.0, 0.1, 0.3],
            'reg_alpha': [0.0, 0.1, 1.0],
            'reg_lambda': [1.0, 5.0, 10.0],
            'learning_rate': [0.03, 0.05, 0.1]
        }

        scorer = make_scorer(f1_score, zero_division=0)
        splitter = StratifiedKFold(n_splits=int(cv), shuffle=True, random_state=self.random_state)

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_distributions,
            n_iter=int(n_iter),
            scoring=scorer,
            cv=splitter,
            verbose=1,
            n_jobs=-1,
            random_state=self.random_state
        )

        search.fit(X_sub, y_sub)
        return {
            'best_params': search.best_params_,
            'best_score': float(search.best_score_),
            'sample_size': int(len(X_sub)),
            'scale_pos_weight': float(scale_pos_weight)
        }

    def train_xgboost(self, X_train, y_train, X_val=None, y_val=None, xgb_params=None):
        """
        训练XGBoost模型

        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征 (可选)
            y_val: 验证标签 (可选)

        Returns:
            训练好的模型
        """
        logger.info("训练XGBoost模型...")

        scale_pos_weight = None
        if isinstance(self.data_prep_info, dict) and 'scale_pos_weight' in self.data_prep_info:
            scale_pos_weight = float(self.data_prep_info['scale_pos_weight'])
        else:
            pos = int((y_train == 1).sum())
            neg = int((y_train == 0).sum())
            scale_pos_weight = float(neg / pos) if pos > 0 else 1.0

        logger.info(f"XGBoost scale_pos_weight: {scale_pos_weight:.6f}")

        params = {
            'max_depth': 8,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'objective': 'binary:logistic',
            'scale_pos_weight': scale_pos_weight,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': self.random_state,
            'n_jobs': -1,
            'eval_metric': 'aucpr'
        }

        if isinstance(xgb_params, dict) and len(xgb_params) > 0:
            params.update(xgb_params)

        if X_val is not None and y_val is not None:
            model = xgb.XGBClassifier(**params)
            try:
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            except TypeError:
                model.fit(X_train, y_train)
        else:
            model = xgb.XGBClassifier(**params)
            model.fit(X_train, y_train)

        self.models['xgboost'] = model
        logger.info("✓ XGBoost训练完成")

        return model

    def train_lightgbm(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练LightGBM模型

        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签

        Returns:
            训练好的模型
        """
        logger.info("训练LightGBM模型...")

        params = {
            'num_leaves': 63,
            'learning_rate': 0.05,
            'n_estimators': 500,
            'max_depth': 10,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_samples': 20,
            'class_weight': 'balanced',
            'random_state': self.random_state,
            'n_jobs': -1
        }

        if X_val is not None and y_val is not None:
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
            )
        else:
            model = lgb.LGBMClassifier(**params)
            model.fit(X_train, y_train)

        self.models['lightgbm'] = model
        logger.info("✓ LightGBM训练完成")

        return model

    def train_random_forest(self, X_train, y_train):
        """
        训练Random Forest模型

        Args:
            X_train: 训练特征
            y_train: 训练标签

        Returns:
            训练好的模型
        """
        logger.info("训练Random Forest模型...")

        params = {
            'n_estimators': 300,
            'max_depth': 20,
            'min_samples_split': 10,
            'min_samples_leaf': 5,
            'max_features': 'sqrt',
            'class_weight': 'balanced',
            'random_state': self.random_state,
            'n_jobs': -1
        }

        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        self.models['random_forest'] = model
        logger.info("✓ Random Forest训练完成")

        return model

    def evaluate_model(self, model, X, y, model_name="Model", threshold=None, tune_threshold=False):
        """
        评估模型

        Args:
            model: 模型
            X: 特征
            y: 标签
            model_name: 模型名称

        Returns:
            评估指标字典
        """
        logger.info(f"评估 {model_name}...")

        y_prob = model.predict_proba(X)[:, 1]

        best_threshold = None
        if tune_threshold:
            precision, recall, thresholds = precision_recall_curve(y, y_prob)
            denom = precision + recall
            f1_scores = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
            if thresholds is not None and len(thresholds) > 0:
                best_idx = int(np.argmax(f1_scores[1:]))
                best_threshold = float(thresholds[best_idx])
                threshold = best_threshold

        if threshold is None:
            y_pred = model.predict(X)
        else:
            y_pred = (y_prob >= float(threshold)).astype(int)

        # 计算指标
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1_score': f1_score(y, y_pred, zero_division=0),
            'auc_roc': roc_auc_score(y, y_prob),
            'ap_score': average_precision_score(y, y_prob)
        }

        if threshold is not None:
            metrics['threshold'] = float(threshold)
        if best_threshold is not None:
            metrics['best_threshold'] = float(best_threshold)

        # 打印结果
        logger.info(f"=== {model_name} 评估结果 ===")
        logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall:    {metrics['recall']:.4f}")
        logger.info(f"F1-Score:  {metrics['f1_score']:.4f}")
        logger.info(f"AUC-ROC:   {metrics['auc_roc']:.4f}")
        logger.info(f"AP-Score:  {metrics['ap_score']:.4f}")

        return metrics

    def get_feature_importance(self, model, model_name="Model", top_k=20):
        """
        获取特征重要性

        Args:
            model: 模型
            model_name: 模型名称
            top_k: 返回前k个重要特征

        Returns:
            特征重要性DataFrame
        """
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)

            logger.info(f"\n{model_name} Top {top_k} 重要特征:")
            for idx, row in feature_importance.head(top_k).iterrows():
                logger.info(f"  {row['feature']}: {row['importance']:.4f}")

            return feature_importance

        return None

    def save_model(self, model, output_path, model_name="model"):
        """
        保存模型

        Args:
            model: 模型
            output_path: 输出路径
            model_name: 模型名称
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(model, f)

        logger.info(f"✓ {model_name} 已保存到: {output_path}")

    def load_model(self, input_path):
        """
        加载模型

        Args:
            input_path: 输入路径

        Returns:
            加载的模型
        """
        with open(input_path, 'rb') as f:
            model = pickle.load(f)

        logger.info(f"✓ 模型已加载: {input_path}")
        return model


if __name__ == "__main__":
    # 测试代码
    trainer = TraditionalMLModels()
