import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import util

# 设置随机种子
torch.manual_seed(5)
np.random.seed(5)

#  读取并预处理数据
df = pd.read_excel("encoded_data.xlsx")
X = df.iloc[:, 1:-1]  # 去除ID和导热率
y = df['导热率']

#  定义 Transformer 模型
class TransformerRegressor(nn.Module):
    def __init__(self,input_dim, d_model=32, nhead=4, num_layers=2): 
        super().__init__()
        self.input_fc = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_fc = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_fc(x)               
        x = self.transformer(x)            
        x = x.mean(dim=1)                  
        out = self.output_fc(x)           
        return out

# === 模型训练 ===
if torch.cuda.is_available() :
    device = torch.device("cuda")
else:
    device=torch.device('cpu')

num_epochs = 300
kfold = KFold(n_splits=5, shuffle=True, random_state=33)
k = kfold.get_n_splits()

oof_pred = np.full(shape=(len(y),), fill_value=np.nan, dtype=float)
r2_list = []
mse_list = []
rmse_list = []
mae_list = []

train_loss_sum = np.zeros(num_epochs, dtype=float)
val_loss_sum = np.zeros(num_epochs, dtype=float)

for fold, (train_idx, val_idx) in enumerate(kfold.split(X), start=1):
    torch.manual_seed(5 + fold)
    np.random.seed(5 + fold)

    X_train_df = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.values[train_idx]
    X_val_df = X.iloc[val_idx].reset_index(drop=True)
    y_val = y.values[val_idx]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df)
    X_val = scaler.transform(X_val_df)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    input_dim = X_train.shape[1]
    model = TransformerRegressor(input_dim=input_dim)
    model = model.to(device)
    criterion = nn.MSELoss()
    criterion = criterion.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    fold_train_losses = []
    fold_val_losses = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train = total_loss / len(train_loader)
        fold_train_losses.append(avg_train)

        model.eval()
        test_total_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                test_total_loss += loss.item()
        avg_val = test_total_loss / len(val_loader)
        fold_val_losses.append(avg_val)

        if (epoch + 1) % 20 == 0:
            print(f"Fold {fold} | Epoch {epoch+1}, Train Loss: {avg_train:.6f}, Val Loss: {avg_val:.6f}")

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
plt.savefig("loss_curve_transformer.png", dpi=600, bbox_inches="tight")
plt.close()

mask = ~np.isnan(oof_pred)
y_true = y[mask]
y_pred = oof_pred[mask]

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

plt.figure(figsize=(6.2, 4.0))
plt.scatter(y_true, y_pred, color="#0072B2", s=15)
plt.plot([0, 7], [0, 7], color="black", linewidth=1)
plt.xlim(0, 7)
plt.ylim(0, 7)
plt.text(0.5, 6.5, "Transformer_CV", fontsize=12, fontweight="bold")
plt.xlabel("Predicted values (W/mK)", fontsize=12)
plt.ylabel("Experimental values (W/mK)", fontsize=12)
for spine in ["top", "right", "bottom", "left"]:
    plt.gca().spines[spine].set_visible(True)
plt.tick_params(direction="in")
plt.tight_layout(pad=0.2)
plt.savefig("Transformer_test_fit.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
plt.close()
