import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys


try:
    dataset = int(sys.argv[1])
except:
    dataset = 62

print("Using dataset "+ str(dataset))

path = "D_all_R_100_A_"
bisect_base = "bisect_T_"

# valid data files
linear = "linear"
orig = "orig"
bisect_1 = bisect_base + "1"
bisect_10 = bisect_base + "10"
bisect_100 = bisect_base + "100"
bisect_1000 = bisect_base + "1000"
bisect_n1 = bisect_base + "n1"
bisect_n2 = bisect_base + "n2"
bisect_n4 = bisect_base + "n4"
bisect_n8 = bisect_base + "n8"
bisect_n16 = bisect_base + "n16"
bisect_n32 = bisect_base + "n32"
bisect_n64 = bisect_base + "n64"
bisect_n128 = bisect_base + "n128"
bisect_n256 = bisect_base + "n256"
bisect_n512 = bisect_base + "n512"
bisect_n1024 = bisect_base + "n1024"

df_names = [linear, 
       orig, 
       bisect_1,
       bisect_10,
       bisect_100,
       bisect_1000,
       bisect_n1,
       bisect_n2,
       bisect_n4,
       bisect_n8,
       bisect_n16,
       bisect_n32,
       bisect_n64,
       bisect_n128,
       bisect_n256,
       bisect_n512,
       bisect_n1024]
dfs = []

for name in df_names:
    dfs.append(pd.read_csv(path + name + ".csv"))

figure, ax = plt.subplots()
cost = 0

avg = []
xupper = -np.inf
xlower = np.inf
xlower_q = 0.05
xupper_q = 1-xlower_q
qupper = []
qlower = []

xlowerquarter_q = 0.25
xupperquarter_q = 0.75
qquanter_upper = []
qquanter_lower = []


# ====== scatter ======== #
for i in range(len(dfs)):
    # new dataset
    df = dfs[i][dfs[i]["dataset"] == dataset]
    # print(df.head())

    # if empty (data not recorded) or cost is different
    if df.empty:
        raise Exception("no data from dataset " + str(dataset) +" found")
    if cost == 0:
        cost = list(df["cost"])[0] 
    elif cost != list(df["cost"])[0]:
        raise Exception("incorrect cost detected " + str(dataset) +" found")

    n = list(df["n"])[0] 
    p = list(df["p"])[0] 

    lower = df["time"].quantile(q=xlower_q)
    upper = df["time"].quantile(q=xupper_q)
    quarter_lower = df["time"].quantile(q=xlowerquarter_q)
    quarter_upper = df["time"].quantile(q=xupperquarter_q)

    qupper.append(upper)
    qlower.append(lower)
    qquanter_upper.append(quarter_upper)
    qquanter_lower.append(quarter_lower)
    if lower < xlower:
        xlower = lower
    if upper > xupper:
        xupper = upper


    # calculate mean based on quantiles; only plot those
    df_t = df["time"][df["time"] <= xupper]
    df_t = df_t[df_t >= xlower]
    avg.append(df_t.mean())
    x = list(df_t)
    ax.scatter(x, [df_names[i]] * len(x), alpha=0.2, s=5, c="k")

ax.scatter(qlower, df_names, s=10, c="b")
ax.scatter(qupper, df_names, s=10, c="b")
ax.scatter(qquanter_upper, df_names, s=10, c="b")
ax.scatter(qquanter_lower, df_names, s=10, c="b")
ax.scatter(avg, df_names, s=10, c="r")
ax.grid(alpha=0.3)
ax.set_title("dataset " + str(dataset) + " n " + str(n) + " p " + str(p))

plt.tight_layout()
figure.savefig(str(dataset)+'.png')