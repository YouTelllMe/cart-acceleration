import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math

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
    #    bisect_1,
    #    bisect_10,
    #    bisect_100,
    #    bisect_1000,
    #    bisect_n1,
    #    bisect_n2,
    #    bisect_n4,
    #    bisect_n8,
    #    bisect_n16,
    #    bisect_n32,
    #    bisect_n64,
    #    bisect_n128,
    #    bisect_n256,
    #    bisect_n512,
       bisect_n1024]
dfs = []
for name in df_names:
    dfs.append(pd.read_csv(path + name + ".csv"))
num_dfs = len(dfs) 

# df_linear = df_linear.groupby('dataset').mean().reset_index()
# df_orig = df_orig.groupby('dataset').mean().reset_index()
# df_bisect_n1 = df_bisect_n1.groupby('dataset').mean().reset_index()
# df_bisect_n256 = df_bisect_n256.groupby('dataset').mean().reset_index()


times = []
n = []
p = []
ntimesp = []
for i in range(len(dfs)):
    # new dataset
    df = dfs[i]
    df = df.groupby(['dataset']).mean().groupby(by=['n']).first().sort_values(by=["n"])
    # print(df.index)
    times.append(list(df['time']))
    n = list(df.index)
    p = list(df["p"])
    ntimesp = list(df.index * df["p"])
# print(len(n))
num_datasets = 61

ntimesp_log = [math.log(i, 2) for i in ntimesp]
nlog = [math.log(i, 2) for i in n]
times_normalized = [] # no really normalizing anymore

for i in range(len(times)):
    # times_normalized.append([math.log(times[i][j], 2) for j in range(num_datasets)])
    times_normalized.append([times[i][j] for j in range(num_datasets)])

colors = ['#7198c8', '#e8cd75', '#1a4383'] # make sure has the same number as num_dfs

#===== TRANPOSE =====
figure, ax = plt.subplots(figsize=(10,5))

for i in range(num_dfs):
    ax.plot(nlog, times_normalized[i], color=colors[i], label=df_names[i],
            linewidth=1, markersize=5, marker='.')
    # ax.scatter(nlog, times_normalized[i], color=colors[i], label=df_names[i],
    #         s=10)
    coefficients = np.polyfit(nlog, times_normalized[i], 1) 
    poly = np.poly1d(coefficients)
    ax.plot(nlog, poly(nlog), color=colors[i], linewidth=1, linestyle='dashed')

ax.grid(alpha=0.3)
ax.legend()
figure.suptitle("Latency vs Log N")
ax.set_xlabel("Log N")
ax.set_ylabel("Latency (Seconds)")
plt.tight_layout()
# plt.show()
figure.savefig('latency_logn.png')