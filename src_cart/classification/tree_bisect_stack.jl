# The code in this file is a small port from scikit-learn's and numpy's
# library which is distributed under the 3-Clause BSD license.
# The rest of DecisionTree_modified.jl is released under the MIT license.

# written by Poom Chiarawongse <eight1911@gmail.com>

module treeclassifier
include("../util.jl")
using Random: Random

export fit

mutable struct NodeMeta{S}
    l::NodeMeta{S}      # right child
    r::NodeMeta{S}      # left child
    label::Int              # most likely label
    feature::Int            # feature used for splitting
    threshold::S                # threshold value
    eveloss::Vector{Float64}               # second best feature
    threbound::Vector{Float64}          # second best threshold
    is_leaf::Bool
    depth::Int
    region::UnitRange{Int}     # a slice of the samples used to decide the split of the node
    features::Vector{Int}      # a list of features not known to be constant
    split_at::Int              # index of samples
    node_impurity::Float64
    function NodeMeta{S}(
        features::Vector{Int},
        region::UnitRange{Int},
        depth::Int,
        node_impurity::Float64=0.0,
    ) where {S}
        node = new{S}()
        node.depth = depth
        node.region = region
        node.features = features
        node.is_leaf = false
        node.node_impurity = node_impurity
        node
    end
end

struct Tree{S,T}
    root::NodeMeta{S}
    list::Vector{T}
    labels::Vector{Int}
end

# find an optimal split that satisfy the given constraints
# (max_depth, min_samples_split, min_purity_increase)
function _split!(
    X::AbstractArray{S},   # the feature array
    Y::AbstractVector{Int}, # the label array
    W::AbstractVector{U},   # the weight vector
    purity_function::Function,
    node::NodeMeta{S}, # the node to split
    max_features::Int,         # number of features to consider
    max_depth::Int,            # the maximum depth of the resultant tree
    min_samples_leaf::Int,            # the minimum number of samples each leaf needs to have
    min_samples_split::Int,           # the minimum number of samples in needed for a split
    min_purity_increase::Float64,     # minimum purity needed for a split
    indX::AbstractVector{Int}, # an array of sample indices,
    # we split using samples in indX[node.region]
    # the six arrays below are given for optimization purposes
    nc::AbstractVector{U},    # nc maintains a dictionary of all labels in the samples
    ncl::AbstractVector{U},   # ncl maintains the counts of labels on the left
    ncr::AbstractVector{U},   # ncr maintains the counts of labels on the right
    Xf::AbstractVector{S},
    Yf::AbstractVector{Int},
    Wf::AbstractVector{U},
    rng::Random.AbstractRNG,
) where {S,U}
    region = node.region
    # println(collect(region), "\n")
    n_samples = length(region)
    n_classes = length(nc)

    nc[:] .= zero(U)
    @simd for i in region
        @inbounds nc[Y[indX[i]]] += W[indX[i]]
    end
    nt = sum(nc)
    node.label = argmax(nc)
    node.node_impurity = nt - maximum(nc)
    if (
        min_samples_leaf * 2 > n_samples ||
        min_samples_split > n_samples ||
        max_depth <= node.depth ||
        nc[node.label] == nt
    )
        node.is_leaf = true
        return nothing
    end

    r_start = region.start - 1
    features = node.features
    n_features = length(features)
    best_feature = -1
    eveloss = -Inf * ones(Int, n_features)
    threshold_hi = X[1]
    threshold_lo = X[1]
    best_purity = typemin(U)
    linear_eval_threshold = 1 # >= 1
    indf = 1
    # the number of new constants found during this split
    n_const = 0
    # true if every feature is constant
    unsplittable = true
    # the number of non constant features we will see if
    # only sample n_features used features
    # is a hypergeometric random variable
    total_features = size(X, 2) # total num of features
    # this is the total number of features that we expect to not
    # be one of the known constant features. since we know exactly
    # what the non constant features are, we can sample at 'non_consts_used'
    # non constant features instead of going through every feature randomly.
    non_consts_used = util.hypergeometric(
        n_features, total_features - n_features, max_features, rng
    )
    k = 0
    @inbounds while (unsplittable || indf <= non_consts_used) && indf <= n_features
        feature = let
            indr = rand(rng, indf:n_features) # random from indf to n_features
            features[indf], features[indr] = features[indr], features[indf] # switch random with next pos
            features[indf] # return that feature num
            k += 1 # increment k by 1? for hypergeometric?
        end

        ncl[:] .= zero(U)
        ncr[:] = nc
        @simd for i in 1:n_samples
            Xf[i] = X[indX[i+r_start], feature] # get the feature values, put into Xfs
        end

        # sort Yf and indX by Xf
        util.q_bi_sort!(Xf, indX, 1, n_samples, r_start)
        @simd for i in 1:n_samples
            Yf[i] = Y[indX[i+r_start]]
            Wf[i] = W[indX[i+r_start]]
        end

        is_constant = true
        # INITIALIZE STORAGE STRUCTURE
        stored_classification = Dict{Int, AbstractVector{U}}()
        for i in 1:n_samples
            ncl[Yf[i]] += Wf[i]
            stored_classification[i] = copy(ncl)
        end
        # STACK
        stack = Vector{NTuple{2, Int}}()
        push!(stack, (1, nt))
        evals = 0 # stores number of evaluations
        while !isempty(stack)
            sample_start, sample_end = popfirst!(stack)
            sub_n_samples = sample_end - sample_start + 1
            if sub_n_samples <= linear_eval_threshold
                while sample_start <= sample_end
                    nl = sample_start # number of samples sorted left
                    nr = nt - nl
                    ncl = stored_classification[nl]
                    ncr[:] .= zero(U)
                    @simd for lab in 1:n_classes
                        ncr[lab] = nc[lab] - ncl[lab]
                    end
                    purity = -(nt - maximum(ncl) - maximum(ncr))
                    if nl >= min_samples_leaf && nr >= min_samples_leaf # if passes
                        unsplittable = false
                        if purity > best_purity && !isapprox(purity, best_purity)
                            best_purity = purity
                            best_feature = feature
                            threshold_hi = Xf[min(searchsortedlast(Xf, Xf[nl], nl, sample_end, Base.Order.Forward) + 1, nt)]
                            threshold_lo = Xf[nl]
                        end
                    end
                    delta = max(Int(best_purity - purity), 0) 
                    indnext = min(sample_start + delta, sample_end)
                    sample_start = searchsortedlast(Xf, Xf[indnext], indnext, sample_end, Base.Order.Forward) + 1
                end
            else 
                # BISECT 
                nl = div(sample_end + sample_start, 2)
                nl = min(searchsortedlast(Xf, Xf[nl], nl, sample_end, Base.Order.Forward) + 1, sample_end)
                nr = nt - nl
                ncl = stored_classification[nl]
                ncr[:] .= zero(U)
                @simd for lab in 1:n_classes
                    ncr[lab] = nc[lab] - ncl[lab]
                end
                purity = -(nt - maximum(ncl) - maximum(ncr))    # negative or 0
                if nl >= min_samples_leaf && nr >= min_samples_leaf
                    unsplittable = false
                    if purity > best_purity && !isapprox(purity, best_purity)
                        best_purity = purity
                        best_feature = feature
                        threshold_hi = Xf[min(searchsortedlast(Xf, Xf[nl], nl, nt, Base.Order.Forward) + 1, nt)]
                        threshold_lo = Xf[nl]
                    end
                end
                delta = max(Int(best_purity - purity), 0)
                left_indnext = searchsortedfirst(
                    Xf,
                    Xf[max(nl - delta, 1)], # <= Xf[nl]
                    sample_start,
                    nl - 1,
                    Base.Order.Forward) - 1 
                right_indnext = searchsortedlast( 
                    Xf,
                    Xf[min(nl + delta, nt)], # >= Xf[nl]
                    nl + 1, 
                    sample_end,
                    Base.Order.Forward) + 1 
                if left_indnext >= sample_start
                    push!(stack, (sample_start, left_indnext))
                end
                if right_indnext <= sample_end
                    push!(stack, (right_indnext, sample_end))
                end
            end
            evals += 1
        end
        (evals > 1) && (is_constant = false)

        if is_constant
            n_const += 1
            features[indf], features[n_const] = features[n_const], features[indf]
        end

        indf += 1
    end

    # no splits honor min_samples_leaf
    @inbounds if (
        unsplittable || (best_purity + node.node_impurity < min_purity_increase * nt)
        # if a split is found but the best split doesn't increase the purity enough
        # don't split
    )
        node.is_leaf = true
        return nothing   ### stop as a leaf node
    else
        # otherwise, SPLIT!

        @simd for i in 1:n_samples
            Xf[i] = X[indX[i+r_start], best_feature]
        end

        try
            # why would this fail? why is try catch needed?
            node.threshold = (threshold_lo + threshold_hi) / 2.0
            node.threbound = [threshold_lo, threshold_hi]
        catch
            node.threshold = threshold_hi
            node.threbound = [threshold_hi, threshold_hi]
        end
        # split the samples into two parts: ones that are greater than
        # the threshold and ones that are less than or equal to the threshold
        #                                 ---------------------
        # (so we partition at threshold_lo instead of node.threshold)
        node.split_at = util.partition!(indX, Xf, threshold_lo, region)
        node.feature = best_feature
        node.eveloss = eveloss
        node.features = features[(n_const+1):n_features]
    end
    return _split! #?
end
@inline function fork!(node::NodeMeta{S}) where {S}
    ind = node.split_at
    region = node.region
    features = node.features
    # no need to copy because we will copy at the end
    node.l = NodeMeta{S}(features, region[1:ind], node.depth + 1)
    node.r = NodeMeta{S}(features, region[(ind+1):end], node.depth + 1)
end

function _fit(
    X::AbstractArray{S},
    Y::AbstractVector{Int},
    W::AbstractVector{U},
    loss::Function,
    n_classes::Int,
    max_features::Int,
    max_depth::Int,
    min_samples_leaf::Int,
    min_samples_split::Int,
    min_purity_increase::Float64,
    rng=Random.GLOBAL_RNG::Random.AbstractRNG,
) where {S,U}
    if X isa AbstractMatrix
        n_samples, n_features = size(X)
    else
        n_samples = length(X)
        n_features = 1
    end
    #n_samples, n_features = size(X)
    nc = Array{U}(undef, n_classes)
    ncl = Array{U}(undef, n_classes)
    ncr = Array{U}(undef, n_classes)
    Wf = Array{U}(undef, n_samples)
    Xf = Array{S}(undef, n_samples)
    Yf = Array{Int}(undef, n_samples)
    indX = collect(1:n_samples)
    root = NodeMeta{S}(collect(1:n_features), 1:n_samples, 0)
    stack = NodeMeta{S}[root]
    @inbounds while length(stack) > 0
        node = pop!(stack)
        _split!(
            X,
            Y,
            W,
            loss,
            node,
            max_features,
            max_depth,
            min_samples_leaf,
            min_samples_split,
            min_purity_increase,
            indX,
            nc,
            ncl,
            ncr,
            Xf,
            Yf,
            Wf,
            rng,
        )
        if !node.is_leaf
            fork!(node)
            push!(stack, node.r)
            push!(stack, node.l)
        end
    end

    return (root, indX)
end

function fit(;
    X::AbstractArray{S},
    Y::AbstractVector{T},
    W::Union{Nothing,AbstractVector{U}},
    loss=util.normal_loss::Function,
    max_features::Int,
    max_depth::Int,
    min_samples_leaf::Int,
    min_samples_split::Int,
    min_purity_increase::Float64,
    rng=Random.GLOBAL_RNG::Random.AbstractRNG,
) where {S,T,U}
    if X isa AbstractMatrix
        n_samples, n_features = size(X)
    else
        n_samples = length(X)
        n_features = 1
    end
    list, Y_ = util.assign(Y)
    if isnothing(W)
        W = fill(1, n_samples)
    end

    util.check_input(
        X,
        Y,
        W,
        max_features,
        max_depth,
        min_samples_leaf,
        min_samples_split,
        min_purity_increase,
    )

    root, indX = _fit(
        X,
        Y_,
        W,
        loss,
        length(list),
        max_features,
        max_depth,
        min_samples_leaf,
        min_samples_split,
        min_purity_increase,
        rng,
    )

    return Tree{S,T}(root, list, indX)
end
end