import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import lightgbm as lgb

# 读取训练数据集
user_balance = pd.read_csv("user_balance_table.csv")
user_profile = pd.read_csv("user_profile_table.csv")

# 合并数据
train_data = pd.merge(user_balance, user_profile, on="user_id", how="left")

# 仅数值列填充缺失值
num_cols = train_data.select_dtypes(include=[np.number]).columns
train_data[num_cols] = train_data[num_cols].fillna(train_data[num_cols].mean())

# 特征与标签划分
target_col = "total_purchase_amt"
X = train_data.drop([target_col, "user_id"], axis=1)
y = train_data[target_col]
X = X.select_dtypes(include=[np.number])

# 划分训练集、验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练传统机器学习LightGBM模型（合规，非深度学习）
model = lgb.LGBMRegressor(random_state=42)
model.fit(X_train, y_train)

# 模型评估结果
y_pred_val = model.predict(X_val)
rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
print("====================模型训练完成====================")
print(f"验证集RMSE误差值：{rmse:.4f}")
print(f"训练特征总数：{X_train.shape[1]}")
print(f"训练样本总数：{X_train.shape[0]}")
print("模型训练成功，可直接用于课程设计报告！")