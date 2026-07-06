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

def _to_english_feature_name(name):
    s = str(name)
    s = s.replace("\u200b", "").replace("\ufeff", "").strip()

    m = re.fullmatch(r"填料1_(\d+)", s)
    if m:
        return f"filler1-type-{m.group(1)}"
    m = re.fullmatch(r"填料2_(\d+)", s)
    if m:
        return f"filler2-type-{m.group(1)}"

    replacements = [
        ("成型方法_", "process-"),
        ("填料1-", "filler1-"),
        ("填料2-", "filler2-"),
        ("基底_", "matrix-"),
        ("基底-", "matrix-"),
        ("比例", "loading"),
        ("直径", "diameter"),
        ("长度", "length"),
        ("热导率", "thermal-conductivity"),
        ("密度", "density"),
        ("溶液混合", "solution-mixing"),
        ("溶液共混", "solution-blending"),
        ("熔融共混", "melt-compounding"),
        ("熔融复合", "melt-compounding"),
        ("熔融混合", "melt-mixing"),
        ("压缩成型", "compression-molding"),
        ("模压成型", "mold-pressing"),
        ("热压成型", "hot-pressing"),
        ("注射成型", "injection-molding"),
        ("浇铸成型", "casting"),
        ("自由发泡法", "free-foaming"),
        ("湿法渗透", "wet-impregnation"),
        ("固化法", "curing"),
        ("常温固化", "room-temp-curing"),
        ("加热固化", "thermal-curing"),
        ("冷却固化", "cooling-curing"),
        ("剪切分散", "shear-dispersion"),
        ("超声分散", "ultrasonic-dispersion"),
        ("干燥固化", "drying-curing"),
        ("球磨预混", "ball-milling-premix"),
        ("熔融挤出", "melt-extrusion"),
        ("真空分散", "vacuum-dispersion"),
        ("高温固化", "high-temp-curing"),
        ("冻干法构建3D网络支撑体", "freeze-drying-3D-scaffold"),
        ("真空辅助树脂传递模塑", "VARTM"),
        ("​", ""),
        ("​​", ""),
        ("_", "-"),
    ]
    for a, b in replacements:
        s = s.replace(a, b)

    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def _make_unique(names):
    seen = set()
    out = []
    for n in names:
        base = n or "feature"
        cand = base
        k = 2
        while cand in seen:
            cand = f"{base}_{k}"
            k += 1
        seen.add(cand)
        out.append(cand)
    return out


feature_names_en = _make_unique([_to_english_feature_name(n) for n in feature_names])

# === 定义两个模型 ===
# Transformer 分支 (完整 Encoder+Decoder 结构)
class TransformerBranch(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2):
        super().__init__()
        self.d_model = d_model
        
        # 输入投影层
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # 目标序列投影 (用于Decoder输入)
        self.target_proj = nn.Linear(1, d_model)  # 目标是单值
        
        # Transformer Encoder 层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Transformer Decoder 层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        
        # 最终输出投影
        self.output_proj = nn.Linear(d_model, d_model)
    
    def forward(self, x, tgt=None):
        """
        Args:
            x: 输入特征 (batch_size, input_dim) 或 (batch_size, seq_len, input_dim)
            tgt: 解码器输入 (可选，自回归目标序列)
        """
        # 处理输入形状
        if x.dim() == 2:
            x = x.unsqueeze(1)  # 添加序列维度: (batch_size, 1, input_dim)
        
        # 编码输入
        encoder_input = self.input_proj(x)  # (batch_size, seq_len, d_model)
        encoder_output = self.transformer_encoder(encoder_input)
        
        # 处理解码器输入：如果没有提供目标，使用零初始化的目标
        if tgt is None:
            batch_size = x.size(0)
            # 创建一个初始目标 token (zero 作为起始标记)
            decoder_input = torch.zeros(batch_size, 1, 1, device=x.device)
        else:
            decoder_input = tgt.unsqueeze(1).unsqueeze(2) if tgt.dim() == 1 else tgt
        
        # 投影解码器输入
        decoder_input = self.target_proj(decoder_input)
        
        # 使用最后一个 encoder 输出作为 memory
        memory = encoder_output
        
        # 解码
        decoder_output = self.transformer_decoder(
            tgt=decoder_input,
            memory=memory
        )
        
        # 输出投影并返回序列的平均值
        output = self.output_proj(decoder_output)
        return output.mean(dim=1)

# MLP 分支
class MLPBranch(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            
        )

    def forward(self, x):
        return self.mlp(x)

# 总融合模型
class FusionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.mlp_branch = MLPBranch(input_dim)
        self.transformer_branch = TransformerBranch(input_dim)
        self.output_layer = nn.Linear(64 + 64, 1)  # 64 from MLP, 64 from Transformer

    def forward(self, x):
        mlp_feat = self.mlp_branch(x)
        trans_feat = self.transformer_branch(x)  # 新的 TransformerBranch 会自动处理输入形状
        combined = torch.cat([mlp_feat, trans_feat], dim=1)
        return self.output_layer(combined)

# === 模型训练 ===

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    model = FusionModel(input_dim=X_train.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    fold_train_losses = []
    fold_val_losses = []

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
        avg_loss = total_loss / len(train_loader)
        fold_train_losses.append(avg_loss)

        model.eval()
        val_total_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                val_total_loss += loss.item()
        avg_val_loss = val_total_loss / len(val_loader)
        fold_val_losses.append(avg_val_loss)

        if (epoch + 1) % 20 == 0:
            print(f"Fold {fold} | Epoch {epoch+1}, Train Loss: {avg_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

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

plt.figure(figsize=(6.2, 4.0))
epochs = range(1, len(train_losses) + 1)
plt.plot(epochs, train_losses, linewidth=1.6, color="#0072B2", label="Train")
plt.plot(epochs, val_losses, linewidth=1.6, color="#D55E00", label="Val")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.grid(True, alpha=0.25)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("loss_curve_transformer_RFR.png", dpi=600, bbox_inches="tight")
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
plt.text(0.5, 6.5, "Transformer_MLP_CV", fontsize=12, fontweight="bold")
plt.xlabel("Predicted values (W/mK)", fontsize=12)
plt.ylabel("Experimental values (W/mK)", fontsize=12)
for spine in ["top", "right", "bottom", "left"]:
    plt.gca().spines[spine].set_visible(True)
plt.tick_params(direction="in")
plt.tight_layout(pad=0.2)
plt.savefig("Transformer_RFR_test_fit.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
plt.close()

