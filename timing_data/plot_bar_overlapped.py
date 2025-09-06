import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

num_datasets = 64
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
one = "stable_1"
half = "stable_half"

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
    #    bisect_n1024,
    # one, 
    half
       ]
dfs = []

for name in df_names:
    # dfs.append(pd.read_csv(path + name + ".csv"))
    dfs.append(pd.read_csv(name + ".csv"))
num_dfs = len(dfs) 

# df_linear = df_linear.groupby('dataset').mean().reset_index()
# df_orig = df_orig.groupby('dataset').mean().reset_index()
# df_bisect_n1 = df_bisect_n1.groupby('dataset').mean().reset_index()
# df_bisect_n256 = df_bisect_n256.groupby('dataset').mean().reset_index()


times = []
for i in range(len(dfs)):
    # new dataset
    df = dfs[i]
    df = df.groupby(['dataset']).mean().sort_values(by=['dataset'])
    times.append(list(df['time']))
times_denomiator = times[1] # using original
times_normalized = []

for i in range(len(times)):
    times_normalized.append([times[i][j] / times_denomiator[j] * 100 for j in range(num_datasets)])

sorted_dataset_time = []
sorted_dataset_colors = []
colors = ['#7198c8', '#e8cd75', '#1a4383'] # make sure has the same number as num_dfs

for i in range(num_datasets):
    dataset_time = []
    for j in range(num_dfs):
        dataset_time.append(times_normalized[j][i])
    zipped_pairs = zip(dataset_time[:], colors[:])
    sorted_colors = [col for _, col in sorted(zipped_pairs, key = lambda x: x[0], reverse = True)]
    # print(sorted_colors)
    sorted_dataset_colors.append(sorted_colors)
    sorted_dataset_time.append(dataset_time)
    dataset_time.sort(reverse = True)
    # print(dataset_time, '\n')


#===== TRANPOSE =====
tranpose_dataset_time = []
tranpose_dataset_colors = []
for i in range(num_dfs):
    tranpose_color = []
    tranpose_data = []
    for j in range(num_datasets):
        tranpose_color.append(sorted_dataset_colors[j][i])
        tranpose_data.append(sorted_dataset_time[j][i])
    tranpose_dataset_time.append(tranpose_data)
    tranpose_dataset_colors.append(tranpose_color)

figure, ax = plt.subplots(figsize=(15,3))
ax.grid(alpha=0.3)
print(df_names)

for i in range(num_dfs):
    if i != 1: # filter orig
        ax.bar([dataset_id for dataset_id in range(num_datasets)], times_normalized[i], 
            color=colors[i], label=df_names[i])



filter_tranpose_x = []
filter_tranpose_y = []
filter_tranpose_color = []
# filtering out orig
for i in range(num_dfs):
    filtered_tranpose_ind = []
    filtered_tranpose = []
    filtered_tranpose_col = []
    tranposed = tranpose_dataset_time[i]
    for j in range(num_datasets):
        if tranposed[j] != 100:
            filtered_tranpose_ind.append(j)
            filtered_tranpose.append(tranposed[j])
            filtered_tranpose_col.append(tranpose_dataset_colors[i][j])
    filter_tranpose_x.append(filtered_tranpose_ind)
    filter_tranpose_y.append(filtered_tranpose)
    filter_tranpose_color.append(filtered_tranpose_col)


for i in range(num_dfs):
    ax.bar(filter_tranpose_x[i], 
           filter_tranpose_y[i], 
           color=filter_tranpose_color[i])
    
ax.legend()
# ax.set_ybound(0, 150)
ax.set_ylabel("%")
ax.set_xlabel("Dataset ID")
ax.set_title("Comparison of CART 1-split Implementations Runtimes on Datasets")
plt.tight_layout()
# plt.show()
figure.savefig('overlapping_plot.png')