# Copyright 2017 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""实现随机森林模型，遵循scikit-learn API。"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
from sklearn.ensemble import RandomForestClassifier


class RandomForest(object):
  """随机森林分类器，包装scikit-learn的RandomForestClassifier。

  实现了fit, predict, score和decision_function方法，
  以支持主动学习框架中的margin sampler。
  """

  def __init__(self,
               n_estimators=100,
               max_depth=None,
               min_samples_split=2,
               min_samples_leaf=1,
               random_state=1,
               n_jobs=-1):
    """初始化随机森林模型。

    Args:
      n_estimators: 树的数量
      max_depth: 树的最大深度，None表示不限制
      min_samples_split: 分裂内部节点所需的最小样本数
      min_samples_leaf: 叶节点所需的最小样本数
      random_state: 随机种子
      n_jobs: 并行作业数，-1表示使用所有可用核心
    """
    self.n_estimators = n_estimators
    self.max_depth = max_depth
    self.min_samples_split = min_samples_split
    self.min_samples_leaf = min_samples_leaf
    self.random_state = random_state
    self.n_jobs = n_jobs
    self.model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs)

  def fit(self, X, y, sample_weight=None):
    """训练随机森林模型。

    Args:
      X: 训练特征
      y: 训练标签
      sample_weight: 样本权重（可选）
    """
    self.model.fit(X, y, sample_weight=sample_weight)
    return self

  def predict(self, X):
    """预测类别。

    Args:
      X: 特征

    Returns:
      预测的类别
    """
    return self.model.predict(X)

  def predict_proba(self, X):
    """预测类别概率。

    Args:
      X: 特征

    Returns:
      类别概率
    """
    return self.model.predict_proba(X)

  def score(self, X, y):
    """计算模型准确率。

    Args:
      X: 特征
      y: 真实标签

    Returns:
      准确率
    """
    return self.model.score(X, y)

  def decision_function(self, X):
    """返回决策函数值，用于margin sampler计算不确定性。

    对于随机森林，返回预测概率矩阵，使得margin sampler可以计算
    最大两个概率之间的margin（差值），从而选择最不确定的样本。

    Args:
      X: 特征

    Returns:
      概率矩阵，每行对应一个样本，每列对应一个类别
    """
    return self.predict_proba(X)

  def get_params(self, deep=False):
    """获取模型参数。

    Args:
      deep: 是否深度复制

    Returns:
      参数字典
    """
    return {
        'n_estimators': self.n_estimators,
        'max_depth': self.max_depth,
        'min_samples_split': self.min_samples_split,
        'min_samples_leaf': self.min_samples_leaf,
        'random_state': self.random_state,
        'n_jobs': self.n_jobs
    }

  def set_params(self, **parameters):
    """设置模型参数。

    Args:
      **parameters: 参数字典

    Returns:
      self
    """
    for parameter, value in parameters.items():
      setattr(self, parameter, value)
    # 重新创建模型以应用新参数
    self.model = RandomForestClassifier(
        n_estimators=self.n_estimators,
        max_depth=self.max_depth,
        min_samples_split=self.min_samples_split,
        min_samples_leaf=self.min_samples_leaf,
        random_state=self.random_state,
        n_jobs=self.n_jobs)
    return self
