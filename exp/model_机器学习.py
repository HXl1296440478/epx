import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score,KFold
from sklearn.kernel_ridge import KernelRidge
import pandas as pd
import matplotlib.pyplot as plt
import util


df_sum = pd.read_excel('encoded_data.xlsx')
df1 = df_sum.iloc[:,0:-1].to_numpy()
df2 = df_sum['导热率'].to_numpy()
print(df1)
# 特征标准化
scaler = StandardScaler()
df1 = scaler.fit_transform(df1)

# print(len(df2),len(df1))

x_train,x_test,y_train,y_test = train_test_split(df1,df2,test_size=0.3,random_state=22)


# model = RandomForestRegressor(n_estimators=400,max_depth=20,random_state=35,min_samples_leaf=1,min_samples_split=2)#目前最优参数：n_estimators=400,max_depth=20,random_state=35,min_samples_leaf=1,min_samples_split=2
model = GradientBoostingRegressor(n_estimators=300,learning_rate=0.01,max_depth=40)#目前最优：n_estimators=300,learning_rate=0.01,max_depth=40

# model = KernelRidge(
#     alpha=1.0,               # 正则化强度（越大表示更强的L2正则化）
#     kernel='rbf',            # 核函数类型：'rbf'（高斯核），'linear'，'poly'，'sigmoid'等
#     gamma=None,              # 核系数（默认1/n_features，当kernel='rbf'时）
#     degree=3,                # 多项式核的阶数（仅当kernel='poly'时生效）
#     coef0=1.0,               # 核函数中的独立项（对'poly'和'sigmoid'核有效）
#     kernel_params=None       # 自定义核函数的额外参数字典（高级用法）
# )    #参数最优： {'alpha': 1.0, 'degree': 2}

# model =  DecisionTreeRegressor(
#     criterion='squared_error',  # 分裂标准：MSE（均方误差）
#     splitter='best',           # 分裂策略：'best'（最优分裂）或 'random'（随机分裂）
#     max_depth=5,               # 树的最大深度（控制过拟合）
#     min_samples_split=2,       # 内部节点分裂所需最小样本数
#     min_samples_leaf=1,        # 叶节点所需最小样本数
#     max_features=None,         # 寻找最优分裂时考虑的特征数（None=全部）
#     random_state=42            # 随机种子   最佳 'max_depth': 6, 'min_samples_leaf': 2, 'min_samples_split': 2, 'random_state': 42}
# )

# model = hgbr = HistGradientBoostingRegressor(
#     loss='squared_error',       # 损失函数：MSE
#     learning_rate=0.1,         # 学习率（步长）
#     max_iter=200,              # 树的数量（替代n_estimators）
#     max_leaf_nodes=31,         # 每棵树的最大叶子数
#     max_depth=None,            # 树的最大深度（默认不限制）
#     min_samples_leaf=20,       # 叶节点最小样本数
#     l2_regularization=0.0,     # L2正则化强度
#     max_bins=255,              # 直方图分箱数（影响精度和速度）
#     categorical_features=None, # 指定类别特征的列索引
#     random_state=42
# )


# 模型训练
model.fit(x_train,y_train)

train_losses = []
test_losses = []
if hasattr(model, "staged_predict"):
    for pred_train, pred_test in zip(model.staged_predict(x_train), model.staged_predict(x_test)):
        train_losses.append(mean_squared_error(y_train, pred_train))
        test_losses.append(mean_squared_error(y_test, pred_test))
elif hasattr(model, "loss_curve_"):
    train_losses = list(getattr(model, "loss_curve_"))

if train_losses:
    name = model.__class__.__name__
    x = range(1, len(train_losses) + 1)
    plt.figure(figsize=(6.6, 4.2))
    plt.plot(x, train_losses, label="Train", color="#0072B2", linewidth=1.0, drawstyle="steps-post")
    plt.scatter(x, train_losses, color="#0072B2", s=9, alpha=0.85)
    if len(test_losses) == len(train_losses):
        plt.plot(x, test_losses, label="Test", color="#D55E00", linewidth=1.0, drawstyle="steps-post")
        plt.scatter(x, test_losses, color="#D55E00", s=9, alpha=0.85)
    plt.xlabel("Iteration")
    plt.ylabel("Loss (MSE)")
    plt.grid(True, alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"loss_curve_{name}.png", dpi=600, bbox_inches="tight")
    plt.close()

# 模型评估_test
print('test------------------------------')
y_pred = model.predict(x_test)
# 计算指标
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R2_test: {r2:.6f}")
print(f"MSE_test: {mse:.6f}")
print(f"MAE_test: {mae:.6f}")

# 绘图
util.draw(y_test,y_pred,'GBR_test','yellow')


#------------------------------------------------------------------------------------------------------- 9. 模型评估_train

print('train----------------------------')
y_pred1 = model.predict(x_train)
# 计算指标
r2 = r2_score(y_train, y_pred1)
mse = mean_squared_error(y_train, y_pred1)
mae = mean_absolute_error(y_train, y_pred1)

print(f"R2_test: {r2:.6f}")
print(f"MSE_test: {mse:.6f}")
print(f"MAE_test: {mae:.6f}")

# 绘图
util.draw(y_train,y_pred1,'GBR_training','yellow')


# ------------------------------------------------------------------------------------------------------------

# K折交叉验证
# kf = KFold(n_splits=10, shuffle=True, random_state=1)
# scores_kf = cross_val_score(model, df1,df2, cv=kf)#目前最优参数：n_estimators=400,max_depth=20,random_state=53,min_samples_leaf=1,min_samples_split=2
# print(scores_kf)


# ---------------------------------------------------------------------------------------------------------------
# # 重要性
# importances = model.feature_importances_
# importances = list(map(lambda x:round(x*100,3),importances[:8]))
# print(importances)
# # 绘制重要性图
# import matplotlib.pyplot as plt
# import matplotlib

# # 设置中文字体（SimHei 是黑体，适用于大多数中文系统）
# matplotlib.rcParams['font.family'] = 'SimHei'
# matplotlib.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# # 特征名称和对应的数值
# features = [
#     '基底-热导率', '基底-密度',
#     '填料1-热导率', '填料1-比例',
#     '填料2-热导率', '填料2-直径',
#     '填料2-长度', '填料2-比例'
# ]
# values = importances

# # 绘制横向条形图
# plt.figure(figsize=(10, 6))
# plt.barh(features, values, color='skyblue')
# plt.xlabel('数值')
# plt.title('各特征对应的数值条形图')
# plt.tight_layout()
# plt.show()
