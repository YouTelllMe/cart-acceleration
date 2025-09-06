import pandas as pd
import numpy as np

# path = "D_all_R_100_A_"
# bisect_base = "bisect_T_"
# df_names = ["linear", 
#        "orig", 
#        bisect_base+ "n1024",
#        ]
path = ""
df_names = ["linear", 
       "orig", 
       "stable_1",
       "stable_half"
       ]
dfs = []

for name in df_names:
    dfs.append(pd.read_csv(path + name + ".csv"))

# ====== scatter ======== #
for seed in range(10):
    cost_values = np.array([])
    for i in range(len(dfs)):
        df_seed = dfs[i][dfs[i]["seed"] == seed+1]
        df = df_seed.groupby(by=["dataset"]).mean()
        if len(cost_values) == 0:
            cost_values = df["cost"].to_numpy()
        else:
            if not (cost_values == df["cost"].to_numpy()).all():
                print((cost_values == df["cost"].to_numpy()))
                raise Exception("incorrect cost detected found at Seed " + str(seed+1) + 
                                " Algorithm " + str(df_names[i]))
            
