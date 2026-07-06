import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import util

# 设置随机种子
torch.manual_seed(1)
np.random.seed(1)

# 1. 读取数据
df = pd.read_excel('encoded_data.xlsx')

# 2. 特征和目标
X = df.iloc[:, 0:-1]
y = df['导热率']

# 定义 MLP 模型
class MLPRegressor(nn.Module):
    def __init__(self, input_dim):
        super(MLPRegressor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.model(x)

# === 模型训练 ===
num_epochs = 300

# 存储所有详细结果（每个种子的每一折）
all_detailed_results = []

# 遍历随机数种子 1-50
for random_seed in range(1, 51):
    print(f"\n{'='*60}")
    print(f"正在运行随机数种子: {random_seed}/50")
    print(f"{'='*60}")

    kfold = KFold(n_splits=5, shuffle=True, random_state=random_seed)
    k = kfold.get_n_splits()

    oof_pred = np.full(shape=(len(y),), fill_value=np.nan, dtype=float)
    r2_list = []
    mse_list = []
    rmse_list = []
    mae_list = []

    train_loss_sum = np.zeros(num_epochs, dtype=float)
    val_loss_sum = np.zeros(num_epochs, dtype=float)

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X), start=1):
        torch.manual_seed(1 + fold)
        np.random.seed(1 + fold)

        X_train_df = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.values[train_idx]
        X_val_df = X.iloc[val_idx].reset_index(drop=True)
        y_val = y.values[val_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_df)
        X_val = scaler.transform(X_val_df)

        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        input_dim = X_train.shape[1]
        model = MLPRegressor(input_dim)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        fold_train_losses = []
        fold_val_losses = []

        for epoch in range(num_epochs):
            model.train()
            running_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            avg_train = running_loss/len(train_loader)
            fold_train_losses.append(avg_train)

            model.eval()
            test_running_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    outputs = model(X_batch)
                    loss = criterion(outputs, y_batch)
                    test_running_loss += loss.item()
            avg_val = test_running_loss / len(val_loader)
            fold_val_losses.append(avg_val)

        train_loss_sum += np.array(fold_train_losses, dtype=float)
        val_loss_sum += np.array(fold_val_losses, dtype=float)

        model.eval()
        with torch.no_grad():
            pred_val = model(X_val_tensor).numpy().flatten()
        oof_pred[val_idx] = pred_val

        r2 = r2_score(y_val, pred_val)
        mse = mean_squared_error(y_val, pred_val)
        rmse = float(np.sqrt(mse))
        mae = mean_absolute_error(y_val, pred_val)

        r2_list.append(float(r2))
        mse_list.append(float(mse))
        rmse_list.append(float(rmse))
        mae_list.append(float(mae))

        # 记录当前折的详细结果
        all_detailed_results.append({
            'random_seed': random_seed,
            'fold': fold,
            'R2': float(r2),
            'MAE': float(mae),
            'RMSE': float(rmse),
            'MSE': float(mse)
        })

        print(f"  折 {fold}/5 - R2: {r2:.6f}, MAE: {mae:.6f}, RMSE: {rmse:.6f}, MSE: {mse:.6f}")

    # 计算当前随机数种子的平均结果
    mean_r2 = np.mean(r2_list)
    std_r2 = np.std(r2_list, ddof=1)
    mean_mae = np.mean(mae_list)
    std_mae = np.std(mae_list, ddof=1)
    mean_rmse = np.mean(rmse_list)
    std_rmse = np.std(rmse_list, ddof=1)
    mean_mse = np.mean(mse_list)
    std_mse = np.std(mse_list, ddof=1)

    # 打印当前随机数种子的结果
    print(f"\n随机数种子 {random_seed} 平均结果:")
    print(f"R2: {mean_r2:.6f} ± {std_r2:.6f}")
    print(f"MAE: {mean_mae:.6f} ± {std_mae:.6f}")
    print(f"RMSE: {mean_rmse:.6f} ± {std_rmse:.6f}")
    print(f"MSE: {mean_mse:.6f} ± {std_mse:.6f}")

# === 汇总所有详细结果 ===
print(f"\n{'='*60}")
print(f"所有随机数种子每一折的详细结果")
print(f"{'='*60}")

detailed_results_df = pd.DataFrame(all_detailed_results)
print(detailed_results_df.to_string(index=False))

# 保存详细结果到 Excel
detailed_results_df.to_excel('model_deep_detailed_results.xlsx', index=False)
print(f"\n详细结果已保存到 model_deep_detailed_results.xlsx")

# 计算每个随机数种子的平均结果并汇总
summary_results = detailed_results_df.groupby('random_seed').agg({
    'R2': ['mean', 'std'],
    'MAE': ['mean', 'std'],
    'RMSE': ['mean', 'std'],
    'MSE': ['mean', 'std']
}).reset_index()

# 展平列名
summary_results.columns = ['random_seed', 
                           'R2_mean', 'R2_std', 
                           'MAE_mean', 'MAE_std', 
                           'RMSE_mean', 'RMSE_std', 
                           'MSE_mean', 'MSE_std']

print(f"\n{'='*60}")
print(f"每个随机数种子的平均结果")
print(f"{'='*60}")
print(summary_results.to_string(index=False))

# 保存汇总结果到 Excel
summary_results.to_excel('model_deep_summary_results.xlsx', index=False)
print(f"\n汇总结果已保存到 model_deep_summary_results.xlsx")

# 找出最佳结果（R2最高的）
best_idx = summary_results['R2_mean'].idxmax()
best_result = summary_results.iloc[best_idx]
print(f"\n{'='*60}")
print(f"最佳结果 (随机数种子 {best_result['random_seed']}):")
print(f"R2: {best_result['R2_mean']:.6f} ± {best_result['R2_std']:.6f}")
print(f"MAE: {best_result['MAE_mean']:.6f} ± {best_result['MAE_std']:.6f}")
print(f"RMSE: {best_result['RMSE_mean']:.6f} ± {best_result['RMSE_std']:.6f}")
print(f"MSE: {best_result['MSE_mean']:.6f} ± {best_result['MSE_std']:.6f}")
print(f"{'='*60}")

# 绘制 R2 随随机数种子的变化
plt.figure(figsize=(10, 6))
plt.plot(summary_results['random_seed'], summary_results['R2_mean'], marker='o', color='#0072B2', linewidth=2, markersize=4)
plt.fill_between(summary_results['random_seed'], 
                 summary_results['R2_mean'] - summary_results['R2_std'], 
                 summary_results['R2_mean'] + summary_results['R2_std'], 
                 alpha=0.3, color='#0072B2')
plt.xlabel('Random Seed')
plt.ylabel('R2 Score')
plt.title('R2 Score vs Random Seed (MLP)')
plt.grid(True, alpha=0.3)
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig('model_deep_R2_vs_seed.png', dpi=300)
plt.close()

print(f"\nR2 变化图已保存到 model_deep_R2_vs_seed.png")
