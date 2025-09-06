using LinearAlgebra
using Printf
using Random, StatsBase, CSV, DataFrames
using Dates
push!(LOAD_PATH, "./src_cart/")
using DecisionTree_modified
include("route.jl")
include("get_ab.jl")
include("gen_splits.jl")


function loadDataset(dataset, run, dir_path)
    data_path = dir_path * string(dataset) * "_" * string(run) * "_"
    train = DataFrame(CSV.File(data_path * "train", header=false, missingstring="?"))
    train = Matrix(train)
    val = DataFrame(CSV.File(data_path * "val", header=false, missingstring="?"))
    val = Matrix(val)
    test = DataFrame(CSV.File(data_path * "test", header=false, missingstring="?"))
    test = Matrix(test)
    return train, val, test
end

dir_path = "./new_data/"
dataset = 64
run = 1
alg_flag_ind = findlast(==("-a"), ARGS)
if !isnothing(alg_flag_ind)
    alg = ARGS[alg_flag_ind+1]
    if !(alg in ["orig", "linear", "bisect"])
        throw("specifiy a known algorithm for file name (orig, linear, bisect)")
    end
else
    alg = "orig"
    println("algorithm not specified: 'orig' used in naming")
end
# dataset_flag_ind = findlast(==("-d"), ARGS)
# if !isnothing(dataset_flag_ind)
#     dataset = parse(Int, ARGS[dataset_flag_ind+1])
# end
run_flag_ind = findlast(==("-r"), ARGS)
if !isnothing(run_flag_ind)
    run = parse(Int, ARGS[run_flag_ind+1])
end


data_time = []
data_loss = []
data_cost = []
# data_a = []
# data_b = []
data_feature_id = []
data_feature_val = []
data_seed = []
data_n = []
data_p = []
data_dataset = []

# result_train = zeros(100, 12)
# result_test = zeros(100, 12)
# train_accs = zeros(100, 12)
# test_accs = zeros(100, 12)
# greedy_accs = zeros(100, 12)
# train_times = zeros(100, 12)
#for run = 1:1

for set in 1:dataset
    println("## Dataset: ", set, " | Runs Per Seed: ", div(run, 10), " | Removing first run ##")
    for i in 1:10
        Random.seed!(i)
        train, val, test = loadDataset(set, i, dir_path)
        println("## Seed: ", i,
        " | Path: ", dir_path * string(set) * "_" * string(i) * "_", " ##")
        p = size(train, 2) - 1
        X = vcat(train[:, 1:p], val[:, 1:p])
        Y = Int.(vcat(train[:, p+1], val[:, p+1]))
        X_test = test[:, 1:p]
        Y_test = Int.(test[:, p+1])
        n, p = size(X)
        for j in 1:div(run, 10)+1
            start = time()
            tree = DecisionTree_modified.build_tree(Y, X, 0, 1)
            cost = sum(DecisionTree_modified.apply_tree(tree, X) .!= Y)
            endtime = time() - start
            if j != 1
                push!(data_time, endtime)
                push!(data_loss, 1 - cost / n)
                push!(data_cost, cost)
                push!(data_feature_id, tree.node.featid)
                push!(data_feature_val, tree.node.featval)
                push!(data_seed, i)
                push!(data_dataset, set)
                push!(data_n, n)
                push!(data_p, p)
            end
        end
    end
end

df = DataFrame(
    time=data_time,
    dataset=data_dataset,
    n=data_n,
    p=data_p,
    loss=data_loss,
    cost=data_cost,
    feature_id=data_feature_id,
    feature_val=data_feature_val,
    seed=data_seed,
)

@show(df)
CSV.write("D_all_R_$(run)_A_stack.csv", df)