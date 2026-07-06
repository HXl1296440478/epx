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
df = pd.read_excel('encoded_data.xlsx')  # 请确保文件存在

# 2. 特征和目标
X_df = df.iloc[:, 0:-1].copy()
y_series = pd.to_numeric(df['导热率'], errors="coerce")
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

# 7. 定义 LSTM 模型
class LSTMRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1):
        super(LSTMRegressor, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)  # 输出维度: [batch_size, seq_len, hidden_dim]
        last_time_step = lstm_out[:, -1, :]  # 取最后一个时间步
        return self.fc(last_time_step)

# 模型初始化
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_epochs = 300

kfold = KFold(n_splits=5, shuffle=True, random_state=22)
k = kfold.get_n_splits()

oof_pred = np.full(shape=(len(y),), fill_value=np.nan, dtype=float)
r2_list = []
mse_list = []
rmse_list = []
mae_list = []

train_loss_sum = np.zeros(num_epochs, dtype=float)
val_loss_sum = np.zeros(num_epochs, dtype=float)

for fold, (train_idx, val_idx) in enumerate(kfold.split(X_df), start=1):
    torch.manual_seed(1 + fold)
    np.random.seed(1 + fold)

    X_train_df = X_df.iloc[train_idx].reset_index(drop=True)
    y_train = y[train_idx]
    X_val_df = X_df.iloc[val_idx].reset_index(drop=True)
    y_val = y[val_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_val_scaled = scaler.transform(X_val_df)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(1)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).unsqueeze(1)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    input_dim = X_train_scaled.shape[1]
    model = LSTMRegressor(input_dim=input_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    fold_train_losses = []
    fold_val_losses = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_train = running_loss / len(train_loader)
        fold_train_losses.append(avg_train)

        model.eval()
        with torch.no_grad():
            val_total = 0.0
            for Xb, yb in val_loader:
                Xb = Xb.to(device)
                yb = yb.to(device)
                pb = model(Xb)
                lb = criterion(pb, yb)
                val_total += lb.item()
            avg_val = val_total / len(val_loader)
            fold_val_losses.append(avg_val)

        if (epoch + 1) % 10 == 0:
            print(f"Fold {fold} | Epoch [{epoch + 1}/{num_epochs}], Train Loss: {avg_train:.5f} | Val Loss: {avg_val:.5f}")

    train_loss_sum += np.array(fold_train_losses, dtype=float)
    val_loss_sum += np.array(fold_val_losses, dtype=float)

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

train_losses = train_loss_sum / float(k)
val_losses = val_loss_sum / float(k)

epochs = range(1, len(train_losses) + 1)
plt.figure(figsize=(6.2, 4.0))
plt.plot(epochs, train_losses, label="Train", color="#0072B2", linewidth=1.6)
plt.plot(epochs, val_losses, label="Val", color="#D55E00", linewidth=1.6)
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.grid(True, alpha=0.25)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("loss_curve_lstm.png", dpi=600, bbox_inches="tight")
plt.close()

mask = ~np.isnan(oof_pred)
y_true = y[mask]
y_pred = oof_pred[mask]

r2_all = r2_score(y_true, y_pred)
mse_all = mean_squared_error(y_true, y_pred)
rmse_all = float(np.sqrt(mse_all))
mae_all = mean_absolute_error(y_true, y_pred)

df_cv = pd.DataFrame(
    {
        "fold": np.arange(1, k + 1, dtype=int),
        "R2": np.array(r2_list, dtype=float),
        "MAE": np.array(mae_list, dtype=float),
        "RMSE": np.array(rmse_list, dtype=float),
        "MSE": np.array(mse_list, dtype=float),
    }
)
print("cv------------------------------------")
print(df_cv.to_string(index=False))
print("--------------------------------------")
print(f"R2_mean={df_cv['R2'].mean():.6f}   R2_std={df_cv['R2'].std(ddof=1):.6f}")
print(f"MAE_mean={df_cv['MAE'].mean():.6f}  MAE_std={df_cv['MAE'].std(ddof=1):.6f}")
print(f"RMSE_mean={df_cv['RMSE'].mean():.6f} RMSE_std={df_cv['RMSE'].std(ddof=1):.6f}")
print(f"MSE_mean={df_cv['MSE'].mean():.6f}  MSE_std={df_cv['MSE'].std(ddof=1):.6f}")

util.draw(y_true, y_pred, "LSTM_CV_OOF")
