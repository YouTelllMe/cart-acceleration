import pandas as pd
from bokeh.plotting import figure, show
from bokeh.models import ColumnDataSource
from bokeh.transform import dodge
from bokeh.palettes import HighContrast3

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
    one, half
       ]
dfs = []

for name in df_names:
    # dfs.append(pd.read_csv(path + name + ".csv"))
    dfs.append(pd.read_csv(name + ".csv"))

dfs_count = len(dfs)

# df_linear = df_linear.groupby('dataset').mean().reset_index()
# df_orig = df_orig.groupby('dataset').mean().reset_index()
# df_bisect_n1 = df_bisect_n1.groupby('dataset').mean().reset_index()
# df_bisect_n256 = df_bisect_n256.groupby('dataset').mean().reset_index()

times = []
for i in range(dfs_count):
    # new dataset
    df = dfs[i]
    df = df.groupby(['dataset']).mean().sort_values(by=['dataset'])
    times.append(list(df['time']))

times_max = list(pd.DataFrame(times).max())
times_normalized = []

for i in range(dfs_count):
    times_normalized.append([times[i][j] / times_max[j] for j in range(num_datasets)])


data = {'dataset':[str(i+1) for i in range(num_datasets)] }
for i in range(dfs_count):
    data[df_names[i]] = times_normalized[i]
source = ColumnDataSource(data=data)
p = figure(x_range=data['dataset'], y_range=(0,1.1), width=1500, height=300)


# for i in range(dfs_count):
p.vbar(x=dodge('dataset', -0.2, range=p.x_range), top = df_names[0], source=source,
        width=0.3, color="#7198c8", legend_label=df_names[0])
p.vbar(x=dodge('dataset',  0.0,  range=p.x_range), top = df_names[1], source=source,
       width=0.3, color="#1a4383", legend_label=df_names[1])
p.vbar(x=dodge('dataset',  0.2, range=p.x_range), top = df_names[2], source=source,
       width=0.3, color="#e8cd75", legend_label=df_names[2])

p.x_range.range_padding = 0.05
p.xgrid.grid_line_color = None
p.legend.location = "top_left"
p.legend.orientation = "horizontal"

show(p)
