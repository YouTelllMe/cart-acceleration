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
    half
       ]
dfs = []

for name in df_names:
    # dfs.append(pd.read_csv(path + name + ".csv"))
    dfs.append(pd.read_csv(name + ".csv"))
num_dfs = len(dfs) 

def tranpose_time_color(sorted_dataset_time, sorted_dataset_colors):
    tranpose_dataset_time = []
    tranpose_dataset_colors = []
    for i in range(len(sorted_dataset_time[0])):
        tranpose_color = []
        tranpose_data = []
        for j in range(len(sorted_dataset_time)):
            tranpose_color.append(sorted_dataset_colors[j][i])
            tranpose_data.append(sorted_dataset_time[j][i])
        tranpose_dataset_time.append(tranpose_data)
        tranpose_dataset_colors.append(tranpose_color)
    return (tranpose_dataset_time, tranpose_dataset_colors)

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
times_max = list(pd.DataFrame(times).max())
times_normalized = []

for i in range(len(times)):
    times_normalized.append([times[i][j] / times_max[j] * 100 for j in range(num_datasets)])

sorted_dataset_time = []
sorted_dataset_colors = []
colors = ['#7198c8', '#1a4383', '#e8cd75'] # make sure has the same number as num_dfs


# from this point on assumes num_dfs == 3
assert(num_dfs == 3)
ax1_x = []
ax2_x = []
ax3_x = []
ax1_colors = []
ax2_colors = []
ax3_colors = []
ax1_y = []
ax2_y = []
ax3_y = []

for i in range(num_datasets):
    dataset_time = []
    for j in range(num_dfs):
        dataset_time.append(times_normalized[j][i])
    min_ind = np.argmin(dataset_time)

    if min_ind == 0:
        ax1_x.append(i+1)
    elif min_ind == 1:
        ax2_x.append(i+1)
    elif min_ind == 2:
        ax3_x.append(i+1)

    zipped_pairs = zip(dataset_time[:], colors[:])
    sorted_colors = [col for _, col in sorted(zipped_pairs, key = lambda x: x[0], reverse = True)]
    dataset_time.sort(reverse = True)
    print(sorted_colors)
    if min_ind == 0:
        ax1_colors.append(sorted_colors)
        ax1_y.append(dataset_time)
    elif min_ind == 1:
        ax2_colors.append(sorted_colors)
        ax2_y.append(dataset_time)
    elif min_ind == 2:
        ax3_colors.append(sorted_colors)
        ax3_y.append(dataset_time)


#===== TRANPOSE =====
ax1_y, ax1_colors = tranpose_time_color(ax1_y, ax1_colors)
ax2_y, ax2_colors = tranpose_time_color(ax2_y, ax2_colors)
ax3_y, ax3_colors = tranpose_time_color(ax3_y, ax3_colors)

print(ax3_colors)


#======= PLOT =======
figure, (ax1, ax2, ax3) = plt.subplots(3, figsize=(15,6))
ax1.grid(alpha=0.3)
ax2.grid(alpha=0.3)
ax3.grid(alpha=0.3)

alpha =0.05
for i in range(num_dfs):
    ax1.bar(ax1_x, ax1_y[i], color=ax1_colors[i], width=0.95)
    ax1.bar(ax2_x, ax2_y[i], color=ax2_colors[i], width=0.95, alpha=alpha)
    ax1.bar(ax3_x, ax3_y[i], color=ax3_colors[i], width=0.95, alpha=alpha)

    ax2.bar(ax1_x, ax1_y[i], color=ax1_colors[i], width=0.95, alpha=alpha)
    ax2.bar(ax2_x, ax2_y[i], color=ax2_colors[i], width=0.95)
    ax2.bar(ax3_x, ax3_y[i], color=ax3_colors[i], width=0.95, alpha=alpha)

    ax3.bar(ax1_x, ax1_y[i], color=ax1_colors[i], width=0.95, alpha=alpha)
    ax3.bar(ax2_x, ax2_y[i], color=ax2_colors[i], width=0.95, alpha=alpha)
    ax3.bar(ax3_x, ax3_y[i], color=ax3_colors[i], width=0.95)

    
ax1.set_ybound(0, 110)
ax2.set_ybound(0, 110)
ax3.set_ybound(0, 110)

ax1.set_xbound(1, 64)
ax2.set_xbound(1, 64)
ax3.set_xbound(1, 64)

figure.suptitle("Comparison of CART 1-split Implementations Runtimes on Datasets")
figure.supxlabel('Dataset ID')
figure.supylabel('%')
plt.tight_layout()
# plt.show()
figure.savefig('overlapping_plot_multi.png')