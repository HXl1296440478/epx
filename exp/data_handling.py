import pandas as pd
import os


# def handling():
#     if not os.path.exists("handled.xlsx"):
#         df = pd.read_excel('data.xlsx')

#         # 基底字典
#         jidi_trf = {'Epoxy':'0','PC':'1','PVDF':'2','PC':'3','PP':'4','PCM':'5'}
#         df1 = df['基底'].map(jidi_trf)

#         # 填料1
#         filler1_trf = {'GO':'0','GNP':'1','EG':'2','Al':'3','sio2':'4','Si3N4':'5'}
#         df2 = df['填料1'].map(filler1_trf)
#         df3 = df['填料1-比例']

#         # 填料2
#         filler2_trf = {'MWCNT':'0','SWCTN':'1'}
#         df4 = df['填料2'].map(filler2_trf)
#         df5 = df['填料2-比例']

#         # 导热率
#         df6 = df['导热率']
#         df_sum = pd.concat([df1,df2,df3,df4,df5,df6],axis=1)
#         df_sum.to_excel('handled.xlsx')
#         return df_sum
#     else:
#         df_sum = pd.read_excel('handled.xlsx')
#         return df_sum


# def handling():
#     if not os.path.exists("handled.xlsx"):
#         df = pd.read_excel('data.xlsx')

#         # 基底字典
#         jidi_trf = {'Epoxy':'0','PC':'1','PVDF':'2','PC':'3','PP':'4','PCM':'5'}
#         df1 = df['基底'].map(jidi_trf)
#         df2 = df['基底-热导率']
#         df3 = df['基底-密度']


#         # 填料1
#         filler1_trf = {'GO':'0','GNP':'1','EG':'2','Al':'3','sio2':'4','Si3N4':'5'}
#         df4 = df['填料1'].map(filler1_trf)
#         df5 = df['填料1-热导率']
#         df6 = df['填料1-比例']

#         # 填料2
#         filler2_trf = {'MWCNT':'0','SWCTN':'1'}
#         df7 = df['填料2'].map(filler2_trf)
#         df8 = df['填料2-热导率']
#         df9 = df['填料2-直径'].fillna(df['填料2-直径'].dropna().mean())
#         df10 = df['填料2-长度'].fillna(df['填料2-长度'].dropna().mean())
#         df11 = df['填料2-比例']
#         # 成型方式
#         cxfs_strf = {'湿法渗透-固化法':'0','溶液混合-固化法':'1','溶液混合-超声分散-固化法':'2','熔融共混-热压成型':'3','熔融复合-热压成型':'4','溶液共混-热压成型':'5','熔融共混-压缩成型':'6',
                     
#                      '球磨预混-熔融挤出':'7','溶液混合-压缩成型':'8','溶液混合-剪切分散-模压固化成型​':'9','浇铸成型':'10'}
#         df12 = df['成型方法'].map(cxfs_strf)
#         # 导热率
#         df13 = df['导热率']
#         df_sum = pd.concat([df1,df2,df3,df4,df5,df6,df7,df8,df9,df10,df11,df12,df13],axis=1)
#         df_sum.to_excel('handled.xlsx')
#         return df_sum
#     else:
#         df_sum = pd.read_excel('handled.xlsx')
#         return df_sum



def handling():
    if not os.path.exists("handled1.xlsx"):
        df = pd.read_excel('ddata-215-copy.xlsx')

        # 基底字典
        # jidi_trf = {'Epoxy':'0','PC':'1','PVDF':'2','PC':'3','PP':'4','PCM':'5','HDPE':6,'PU':7,'Pwax':8,'PLA':9,'ABS':10,'PDMS':11}
        df1 = df['基底']
        df2 = df['基底-热导率'].fillna(df['基底-热导率'].mean())
        df3 = df['基底-密度'].fillna(df['基底-密度'].mean())


        # 填料1
        # filler1_trf = {'GO':'0','GNP':'1','EG':'2','Al':'3','sio2':'4','Si3N4':'5','GE':6,'cu':7,}
        df4 = df['填料1']
        df5 = df['填料1-热导率'].fillna(df['填料1-热导率'].dropna().mean())
        df6 = df['填料1-比例']

        # 填料2
        # filler2_trf = {'MWCNT':'0','SWCTN':'1'}
        df7 = df['填料2']
        df8 = df['填料2-热导率']
        df9 = df['填料2-直径'].fillna(df['填料2-直径'].dropna().mean())
        df10 = df['填料2-长度'].fillna(df['填料2-长度'].dropna().mean())
        df11 = df['填料2-比例']
        # 成型方式
        # cxfs_strf = {'湿法渗透-固化法':'0','溶液混合-固化法':'1','溶液混合-超声分散-固化法':'2','熔融共混-热压成型':'3','熔融复合-热压成型':'4','溶液共混-热压成型':'5','熔融共混-压缩成型':'6',
                     
        #              '球磨预混-熔融挤出':'7','溶液混合-压缩成型':'8','溶液混合-剪切分散-模压固化成型​':'9','浇铸成型':'10'
        #              ,'自由发泡法':11,'真空分散-高温固化':12,'溶液混合-加热固化':13,'溶液共混-干燥固化':14,
        #              '冻干法构建3D网络支撑体-​​真空辅助树脂传递模塑':15,'溶液混合-常温固化':16,'熔融混合-冷却固化':17,'溶液混合-模压成型':18,
        #              '熔融共混-注射成型':19}
        df12 = df['成型方法']
        # 导热率
        df13 = df['导热率']
        df_sum = pd.concat([df1,df2,df3,df4,df5,df6,df7,df8,df9,df10,df11,df12,df13],axis=1)
        df_sum.to_excel('handled1.xlsx')
        return df_sum
    else:
        df_sum = pd.read_excel('handled1.xlsx')
        return df_sum
    

handling()

# 读取Excel文件
df = pd.read_excel('handled.xlsx')

# # 识别分类列（根据实际情况调整）
# categorical_cols = ['基底', '填料1', '填料2', '成型方法']

# # 对分类列进行独热编码
# df_encoded = pd.get_dummies(df, columns=categorical_cols)

# 保存结果
# df_encoded.to_excel('encoded_data.xlsx', index=False)

     
    





















