import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path
from itertools import product

mpl.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
mpl.rcParams["axes.unicode_minus"] = False

# 读取数据
# 固定种子
torch.manual_seed(53)
df = pd.read_excel("encoded_data.xlsx")
X_df = df.iloc[:, 0:-1].copy()
y_series = pd.to_numeric(df["导热率"], errors="coerce")
keep = y_series.notna()
X_df = X_df.loc[keep].reset_index(drop=True)
y = y_series.loc[keep].to_numpy()

def _clean_features(dataframe):
    out = dataframe.copy()
    out = out.replace(r"^\s*$", np.nan, regex=True)
    out = out.replace([np.inf, -np.inf], np.nan)
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype(str).str.strip().replace({"": np.nan})
        out[c] = pd.to_numeric(out[c], errors="coerce")
    all_nan_cols = out.columns[out.isna().all(axis=0)]
    if len(all_nan_cols) > 0:
        out = out.drop(columns=all_nan_cols)
    fill_values = out.median(numeric_only=True).fillna(0.0)
    out = out.fillna(fill_values)
    return out

X_df = _clean_features(X_df)
feature_names = [str(c) for c in X_df.columns.tolist()]

# === 定义两个模型 ===
# Transformer 分支 - 固定不变
class TransformerBranch(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    
    def forward(self, x):
        x = self.input_fc(x)
        x = self.transformer(x)
        return x.mean(dim=1)

# MLP 分支 - 超参数可变
class MLPBranch(nn.Module):
    def __init__(self, input_dim, hidden_layers):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h
        self.mlp = nn.Sequential(*layers)
        self.output_dim = prev_dim

    def forward(self, x):
        return self.mlp(x)

# 总融合模型
class FusionModel(nn.Module):
    def __init__(self, input_dim, mlp_hidden_layers, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.mlp_branch = MLPBranch(input_dim, mlp_hidden_layers)
        self.transformer_branch = TransformerBranch(input_dim, d_model, nhead, num_layers)
        self.output_layer = nn.Linear(self.mlp_branch.output_dim + d_model, 1)

    def forward(self, x):
        mlp_feat = self.mlp_branch(x)
        trans_feat = self.transformer_branch(x.unsqueeze(1))
        combined = torch.cat([mlp_feat, trans_feat], dim=1)
        return self.output_layer(combined)

# === 训练函数 ===
def train_single_config(input_dim, mlp_hidden_layers, device):
    num_epochs = 100
    kfold = KFold(n_splits=5, shuffle=True, random_state=33)
    k = kfold.get_n_splits()

    oof_pred = np.full(shape=(len(y),), fill_value=np.nan, dtype=float)
    r2_list = []
    mse_list = []
    rmse_list = []
    mae_list = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X_df), start=1):
        torch.manual_seed(53 + fold)
        np.random.seed(53 + fold)

        X_train_df = X_df.iloc[train_idx].reset_index(drop=True)
        y_train = y[train_idx]
        X_val_df = X_df.iloc[val_idx].reset_index(drop=True)
        y_val = y[val_idx]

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

        model = FusionModel(input_dim, mlp_hidden_layers).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(num_epochs):
            model.train()
            total_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            model.eval()

        model.eval()
        with torch.no_grad():
            pred_val = model(X_val_tensor.to(device)).detach().cpu().numpy().flatten()
        oof_pred[val_idx] = pred_val

        r2 = r2_score(y_val, pred_val)
        mse = mean_squared_error(y_val, pred_val)
        rmse = float(np.sqrt(mse))
        mae = mean_absolute_error(y_val, pred_val)

        r2_list.append(float(r2))
        mse_list.append(float(mse))
        rmse_list.append(float(rmse))
        mae_list.append(float(mae))

    # 计算平均结果
    mean_r2 = np.mean(r2_list)
    std_r2 = np.std(r2_list, ddof=1)
    mean_mae = np.mean(mae_list)
    std_mae = np.std(mae_list, ddof=1)
    mean_rmse = np.mean(rmse_list)
    std_rmse = np.std(rmse_list, ddof=1)
    mean_mse = np.mean(mse_list)
    std_mse = np.std(mse_list, ddof=1)

    return {
        'hidden_layers': str(mlp_hidden_layers),
        'layer1': mlp_hidden_layers[0] if len(mlp_hidden_layers) > 0 else 0,
        'layer2': mlp_hidden_layers[1] if len(mlp_hidden_layers) > 1 else 0,
        'layer3': mlp_hidden_layers[2] if len(mlp_hidden_layers) > 2 else 0,
        'layer4': mlp_hidden_layers[3] if len(mlp_hidden_layers) > 3 else 0,
        'num_layers': len(mlp_hidden_layers),
        'R2_mean': mean_r2,
        'R2_std': std_r2,
        'MAE_mean': mean_mae,
        'MAE_std': std_mae,
        'RMSE_mean': mean_rmse,
        'RMSE_std': std_rmse,
        'MSE_mean': mean_mse,
        'MSE_std': std_mse
    }

# === 主程序 ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_dim = X_df.shape[1]

# 固定 Transformer 分支参数
fixed_d_model = 64
fixed_nhead = 4
fixed_num_layers = 2

# MLP 分支超参数搜索空间
mlp_hidden_configs = [
    [128],
    [256],
    [512],
    [128, 64],
    [256, 128],
    [512, 256],
    [128, 64, 32],
    [256, 128, 64],
    [512, 256, 128],
    [128, 64, 32, 16],
    [256, 128, 64, 32],
    [512, 256, 128, 64],
]

all_results = []
total_configs = len(mlp_hidden_configs)
current_config = 0

print(f"开始 MLP 分支超参数搜索，共 {total_configs} 种配置...")
print("=" * 80)

# 遍历所有超参数组合
for mlp_layers in mlp_hidden_configs:
    current_config += 1
    print(f"\n[{current_config}/{total_configs}] 训练配置: MLP hidden layers = {mlp_layers}")
    
    try:
        result = train_single_config(input_dim, mlp_layers, device)
        all_results.append(result)
        print(f"  结果: R2={result['R2_mean']:.6f} ± {result['R2_std']:.6f}, MAE={result['MAE_mean']:.6f} ± {result['MAE_std']:.6f}")
    except Exception as e:
        print(f"  错误: {e}")
        continue

# 保存结果
results_df = pd.DataFrame(all_results)
results_df = results_df.sort_values('R2_mean', ascending=False).reset_index(drop=True)
results_df.to_excel('mlp_branch_hyperparam_results.xlsx', index=False)

# 打印结果汇总
print("\n" + "=" * 80)
print("MLP 分支超参数搜索完成！结果汇总（按 R2 降序排列）：")
print("=" * 80)
print(results_df[['hidden_layers', 'num_layers', 'R2_mean', 'R2_std', 'MAE_mean', 'MAE_std', 'RMSE_mean', 'MSE_mean']].to_string(index=False))

# 找出最优配置
best_idx = results_df['R2_mean'].idxmax()
best_config = results_df.iloc[best_idx]

print("\n" + "=" * 80)
print(f"最优配置（排名 {best_idx + 1}/{len(results_df)}）：")
print("=" * 80)
print(f"MLP hidden layers: {best_config['hidden_layers']}")
print(f"Number of hidden layers: {best_config['num_layers']}")
print(f"R2: {best_config['R2_mean']:.6f} ± {best_config['R2_std']:.6f}")
print(f"MAE: {best_config['MAE_mean']:.6f} ± {best_config['MAE_std']:.6f}")
print(f"RMSE: {best_config['RMSE_mean']:.6f} ± {best_config['RMSE_std']:.6f}")
print(f"MSE: {best_config['MSE_mean']:.6f} ± {best_config['MSE_std']:.6f}")

# 可视化结果
plt.figure(figsize=(14, 10))

# R2 vs Layer1 size
plt.subplot(2, 2, 1)
layer1_sizes = sorted(results_df['layer1'].unique())
for nl in sorted(results_df['num_layers'].unique()):
    subset = results_df[results_df['num_layers'] == nl]
    if len(subset) > 0:
        # 找到每个 layer1 大小的最佳结果
        grouped = subset.groupby('layer1')['R2_mean'].max().reset_index()
        plt.plot(grouped['layer1'], grouped['R2_mean'], marker='o', label=f'{nl} hidden layers')
plt.xlabel('Layer 1 size')
plt.ylabel('Best R2 Score')
plt.title('Best R2 vs Layer 1 size (by number of hidden layers)')
plt.legend()
plt.grid(True, alpha=0.3)

# R2 vs Number of layers
plt.subplot(2, 2, 2)
for nl in sorted(results_df['num_layers'].unique()):
    subset = results_df[results_df['num_layers'] == nl]
    if len(subset) > 0:
        plt.scatter([nl]*len(subset), subset['R2_mean'], alpha=0.6, label=f'{nl} layers')
        # 画箱线图或平均值线
        mean_r2 = subset['R2_mean'].mean()
        plt.axhline(y=mean_r2, xmin=(nl-1)/len(results_df['num_layers'].unique()), xmax=nl/len(results_df['num_layers'].unique()), 
                   color='red', linestyle='--', alpha=0.5)
plt.xlabel('Number of hidden layers')
plt.ylabel('R2 Score')
plt.title('R2 vs Number of hidden layers')
plt.legend()
plt.grid(True, alpha=0.3)

# MAE vs Layer1 size
plt.subplot(2, 2, 3)
for nl in sorted(results_df['num_layers'].unique()):
    subset = results_df[results_df['num_layers'] == nl]
    if len(subset) > 0:
        grouped = subset.groupby('layer1')['MAE_mean'].min().reset_index()
        plt.plot(grouped['layer1'], grouped['MAE_mean'], marker='o', label=f'{nl} hidden layers')
plt.xlabel('Layer 1 size')
plt.ylabel('Best MAE')
plt.title('Best MAE vs Layer 1 size')
plt.legend()
plt.grid(True, alpha=0.3)

# 所有配置的性能对比
plt.subplot(2, 2, 4)
y_pos = np.arange(len(results_df))
colors = plt.cm.viridis(np.linspace(0, 1, len(results_df)))
bars = plt.barh(y_pos, results_df['R2_mean'], xerr=results_df['R2_std'], alpha=0.6, color=colors)
plt.yticks(y_pos, results_df['hidden_layers'])
plt.xlabel('R2 Score')
plt.ylabel('MLP Hidden Layer Configurations')
plt.title('All MLP Configurations (sorted by R2)')
plt.xlim(0, 1)
plt.grid(True, alpha=0.3, axis='x')
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig('mlp_branch_hyperparam_search.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"\n结果已保存到 mlp_branch_hyperparam_results.xlsx")
print(f"可视化已保存到 mlp_branch_hyperparam_search.png")
