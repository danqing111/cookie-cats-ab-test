# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']   # 中文显示
plt.rcParams['axes.unicode_minus'] = False      # 负号正常显示
import seaborn as sns

# ===== 路径 =====
DATA_PATH = r"D:\DataAnalysis\cookiecats\data\cookie_cats.csv"
OUT_DIR   = r"D:\DataAnalysis\cookiecats\output"
os.makedirs(OUT_DIR, exist_ok=True)

# ===== 第1步：读数据 + 体检 =====
df = pd.read_csv(DATA_PATH)
print("形状:", df.shape)
print(df.head())
print(df.isna().sum())
print(df["version"].value_counts())
print(df["sum_gamerounds"].describe())

# ===== 第2步：清洗异常值 =====
print("\n===== 数据清洗 =====")
print("局数 > 1000 的玩家数:", (df["sum_gamerounds"] > 1000).sum())
print("局数 = 0 的玩家数:", (df["sum_gamerounds"] == 0).sum())

df_clean = df[df["sum_gamerounds"] <= 1000].copy()
print(f"清洗前 {len(df)} 行，清洗后 {len(df_clean)} 行，剔除 {len(df)-len(df_clean)} 行")
print("\n清洗后描述统计:")
print(df_clean["sum_gamerounds"].describe().round(2))

# ===== 第3步：核心指标对比 =====
print("\n===== 次日留存 =====")
r1 = df_clean.groupby("version")["retention_1"].mean().round(4)
print(r1)
ct1 = pd.crosstab(df_clean["version"], df_clean["retention_1"])
chi2, p1, dof, exp = stats.chi2_contingency(ct1)
print(f"次日留存 卡方 p = {p1:.4f}")

print("\n===== 7日留存 =====")
r7 = df_clean.groupby("version")["retention_7"].mean().round(4)
print(r7)
ct7 = pd.crosstab(df_clean["version"], df_clean["retention_7"])
chi2, p7, dof, exp = stats.chi2_contingency(ct7)
print(f"7日留存 卡方 p = {p7:.4f}")

print("\n===== 平均游戏局数 =====")
print(df_clean.groupby("version")["sum_gamerounds"].mean().round(2))
g30 = df_clean[df_clean["version"]=="gate_30"]["sum_gamerounds"]
g40 = df_clean[df_clean["version"]=="gate_40"]["sum_gamerounds"]
u_stat, p_u = stats.mannwhitneyu(g30, g40)
print(f"游戏局数 曼-惠特尼 p = {p_u:.4f}")

# ===== 第4步：可视化 =====
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
r1.plot(kind="bar", ax=axes[0], title="次日留存率")
r7.plot(kind="bar", ax=axes[1], title="7日留存率")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "retention_compare.png"), dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
sns.boxplot(x="version", y="sum_gamerounds", data=df_clean)
plt.title("Game Rounds by Group")
plt.savefig(os.path.join(OUT_DIR, "gamerounds_boxplot.png"), dpi=150)
plt.close()

# ===== 第5步：汇总输出 =====
summary = df_clean.groupby("version").agg(
    players=("userid", "count"),
    avg_rounds=("sum_gamerounds", "mean"),
    retention_1=("retention_1", "mean"),
    retention_7=("retention_7", "mean"),
).round(4)
print("\n===== 最终汇总 =====")
print(summary)
summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), encoding="utf-8-sig")
print("\n全部完成，结果在:", OUT_DIR)
