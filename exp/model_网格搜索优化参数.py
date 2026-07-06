from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
import data_handling
from sklearn.kernel_ridge import KernelRidge

# 数据准备
df_sum = data_handling.handling()
df1 = df_sum.iloc[:, 1:10].to_numpy()
df2 = df_sum['导热率'].to_numpy()



x_train, x_test, y_train, y_test = train_test_split(df1, df2, test_size=0.3, random_state=53)

model =  DecisionTreeRegressor(
    criterion='squared_error',  # 分裂标准：MSE（均方误差）
    splitter='best',           # 分裂策略：'best'（最优分裂）或 'random'（随机分裂）
    max_features=None,         # 寻找最优分裂时考虑的特征数（None=全部）     
)



# 参数网格
param_grid = {
    'max_depth':[2,3,4,5,6],  
    'min_samples_split':[2,3,4,5],       # 内部节点分裂所需最小样本数
    'min_samples_leaf':[1,2,3,4],        # 叶节点所需最小样本数
    'random_state':[42,35,53,3,5,234]   ,

}

# 网格搜索
grid_search = GridSearchCV(
    estimator = model
,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring='r2',
    verbose=1
)

grid_search.fit(x_train, y_train)

# 最佳模型评估
best_model = grid_search.best_estimator_
y_pred = best_model.predict(x_test)
print("Best Parameters:", grid_search.best_params_)
print('MSE:{}'.format(mean_squared_error(y_test, y_pred)))
print('MAE:{}'.format(mean_absolute_error(y_test, y_pred)))
print('R2:{}'.format(r2_score(y_test, y_pred)))

# K折交叉验证（使用最佳模型）
kf = KFold(n_splits=5, shuffle=True, random_state=35)
scores_kf = cross_val_score(best_model, df1, df2, cv=kf)
print("K-Fold CV Scores:", scores_kf)
