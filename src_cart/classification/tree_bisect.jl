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

function _update_nclr!(
    Yf::AbstractVector{Int},
    Wf::AbstractVector{U},
    prev_nl::Int,
    nl::Int,
    ncl::AbstractVector{S},
    ncr::AbstractVector{S}
) where {U,S}
    if prev_nl < nl
        @simd for i in prev_nl+1:nl
            ncl[Yf[i]] += Wf[i]
            ncr[Yf[i]] -= Wf[i]
        end
    elseif prev_nl > nl
        @simd for i in nl+1:prev_nl
            ncl[Yf[i]] -= Wf[i]
            ncr[Yf[i]] += Wf[i]
        end
    end
end

function _split_on_feature_linear!(
    thresholds::AbstractVector{Int},
    nt::Int,
    nc::AbstractVector{U},    # nc maintains a dictionary of all labels in the samples
    ncl::AbstractVector{U},
    ncr::AbstractVector{U},
    Xf::AbstractVector{S},
    Yf::AbstractVector{Int},
    Wf::AbstractVector{U},
    prev_nl::Int,
    best_purity::Int,
    threshold_hi::S,
    threshold_lo::S,
)::Tuple{Int,S,S} where {U,S}

    n_thresholds = length(thresholds)
    _ncl = copy(ncl)
    _ncr = copy(ncr)

    if (abs(prev_nl - thresholds[1]) < abs(prev_nl - thresholds[n_thresholds]))
        # closer to thresholds[1], start from 1
        curr_threshold_ind = 1
        nl = thresholds[curr_threshold_ind]
        _update_nclr!(Yf, Wf, prev_nl, nl, _ncl, _ncr)
        prev_nl = nl # update prev
        purity = -(nt - maximum(_ncl) - maximum(_ncr)) # calc purity
        if purity > best_purity && !isapprox(purity, best_purity)
            best_purity = purity
            threshold_hi = Xf[min(nl + 1, nt)]
            threshold_lo = Xf[nl]
        end
        if purity < best_purity # can prune
            delta = best_purity - purity
            # bin search
            curr_threshold_ind = searchsortedfirst(
                thresholds,
                nl + delta,
                curr_threshold_ind + 1,
                n_thresholds,
                Base.Order.Forward)
        else
            curr_threshold_ind += 1
        end

        while curr_threshold_ind <= n_thresholds
            nl = thresholds[curr_threshold_ind]
            @simd for i in prev_nl+1:nl
                _ncl[Yf[i]] += Wf[i]
                _ncr[Yf[i]] -= Wf[i]
            end
            prev_nl = nl # update prev
            purity = -(nt - maximum(_ncl) - maximum(_ncr)) # calc purity
            if purity > best_purity && !isapprox(purity, best_purity)
                best_purity = purity
                threshold_hi = Xf[min(nl + 1, nt)]
                threshold_lo = Xf[nl]
            end
            if purity < best_purity # can prune
                delta = best_purity - purity
                # bin search
                curr_threshold_ind = searchsortedfirst(
                    thresholds,
                    nl + delta,
                    curr_threshold_ind + 1,
                    n_thresholds,
                    Base.Order.Forward)
                continue
            end
            curr_threshold_ind += 1
        end
    else
        # closer to thresholds[n_thresholds], start from n_thresholds
        curr_threshold_ind = n_thresholds
        nl = thresholds[curr_threshold_ind]
        _update_nclr!(Yf, Wf, prev_nl, nl, _ncl, _ncr)
        prev_nl = nl # update prev
        purity = -(nt - maximum(_ncl) - maximum(_ncr)) # calc purity
        if purity > best_purity && !isapprox(purity, best_purity)
            best_purity = purity
            threshold_hi = Xf[min(nl + 1, nt)]
            threshold_lo = Xf[nl]
        end
        if purity < best_purity # can prune
            delta = best_purity - purity
            # bin search
            curr_threshold_ind = searchsortedlast(
                thresholds,
                nl - delta,
                1,
                curr_threshold_ind - 1,
                Base.Order.Forward)
        else
            curr_threshold_ind -= 1
        end
        while curr_threshold_ind >= 1
            nl = thresholds[curr_threshold_ind]
            @simd for i in nl+1:prev_nl
                _ncl[Yf[i]] -= Wf[i]
                _ncr[Yf[i]] += Wf[i]
            end
            prev_nl = nl # update prev
            purity = -(nt - maximum(_ncl) - maximum(_ncr)) # calc purity
            if purity > best_purity && !isapprox(purity, best_purity)
                best_purity = purity
                threshold_hi = Xf[min(nl + 1, nt)]
                threshold_lo = Xf[nl]
            end
            if purity < best_purity # can prune
                delta = best_purity - purity
                # bin search
                curr_threshold_ind = searchsortedlast(
                    thresholds,
                    nl - delta,
                    1,
                    curr_threshold_ind - 1,
                    Base.Order.Forward)
                continue
            end
            curr_threshold_ind -= 1
        end
    end

    return (best_purity, threshold_lo, threshold_hi)
end


# returns Int or -Inf; best_purity
function _split_on_feature!(
    thresholds::AbstractVector{Int},
    nt::Int,
    nc::AbstractVector{U},    # nc maintains a dictionary of all labels in the samples
    ncl::AbstractVector{U},
    ncr::AbstractVector{U},
    Xf::AbstractVector{S},
    Yf::AbstractVector{Int},
    Wf::AbstractVector{U},
    prev_nl::Int,
    linear_eval_threshold::Int,
    best_purity::Int,
    threshold_hi::S,
    threshold_lo::S,
)::Tuple{Int,S,S} where {U,S}
    n_thresholds = length(thresholds)
    (n_thresholds == 0) && (return (best_purity, threshold_lo, threshold_hi))
    (n_thresholds <= linear_eval_threshold) && (return _split_on_feature_linear!(
        thresholds,
        nt,
        nc,
        ncl,
        ncr,
        Xf,
        Yf,
        Wf,
        prev_nl,
        best_purity,
        threshold_hi,
        threshold_lo
    ))

    # Invariant: n_thresholds > 1
    # set nt, nl, nr
    # curr_threshold_ind = div(n_thresholds, 2)
    (n_thresholds == 1) ? (curr_threshold_ind = 1) : (curr_threshold_ind = div(n_thresholds, 2))
    nl = thresholds[curr_threshold_ind] # sorts current index left
    # nr = nt - nl
    _ncl = copy(ncl)
    _ncr = copy(ncr)
    _update_nclr!(Yf, Wf, prev_nl, nl, _ncl, _ncr)

    # best purity update order: mid -> left -> right

    purity = -(nt - maximum(_ncl) - maximum(_ncr))
    left_most_ind = curr_threshold_ind - 1
    right_most_ind = curr_threshold_ind + 1
    # update purity if needed
    if purity > best_purity && !isapprox(purity, best_purity)
        best_purity = purity
        threshold_hi = Xf[min(nl + 1, nt)]
        threshold_lo = Xf[nl]
    end

    if purity < best_purity
        delta = best_purity - purity  # >= 0 
        prune_upper_b = nl + delta
        prune_lower_b = nl - delta

        # bin search
        left_most_ind = searchsortedlast(
            thresholds,
            prune_lower_b,
            1,
            left_most_ind,
            Base.Order.Forward)
        right_most_ind = searchsortedfirst(
            thresholds,
            prune_upper_b,
            right_most_ind,
            n_thresholds,
            Base.Order.Forward)

    end

    # right search
    if right_most_ind <= n_thresholds
        best_purity, threshold_lo, threshold_hi = _split_on_feature!(
            thresholds[right_most_ind:n_thresholds],
            nt,
            nc,
            _ncl,
            _ncr,
            Xf,
            Yf,
            Wf,
            nl,
            linear_eval_threshold,
            best_purity,
            threshold_hi,
            threshold_lo)
    end

    # left search
    if left_most_ind >= 1
        best_purity, threshold_lo, threshold_hi = _split_on_feature!(
            thresholds[1:left_most_ind],
            nt,
            nc,
            _ncl,
            _ncr,
            Xf,
            Yf,
            Wf,
            nl,
            linear_eval_threshold,
            best_purity,
            threshold_hi,
            threshold_lo)
    end

    return (best_purity, threshold_lo, threshold_hi)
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
    linear_eval_threshold = 1000 #1:typemax(Int)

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

        # initialize thresholds-vector
        threshold_ind = 1
        thresholds = Vector{Int}() # each threshold splits x <= threshold | x > threshold
        while threshold_ind < n_samples
            curr_fval = Xf[threshold_ind]
            (threshold_ind != 1) && (is_constant = false) # if goes to the second iteration or later
            if threshold_ind < n_samples && curr_fval == Xf[threshold_ind+1]
                threshold_ind = searchsortedlast(Xf, curr_fval, threshold_ind, n_samples, Base.Order.Forward)
            end
            if (threshold_ind != n_samples) && # Invariant: threshold_ind != n_samples
               (threshold_ind >= min_samples_leaf) &&
               (n_samples - threshold_ind >= min_samples_leaf)
                push!(thresholds, threshold_ind)
            end
            threshold_ind += 1
        end

        (length(thresholds) != 0) && (unsplittable = false)
        # println("=========================================")
        # println("Feature: ", feature)
        # println(thresholds)
        # println(Xf)


        purity, threshold_lo, threshold_hi = _split_on_feature!(
            thresholds,
            nt,
            nc,
            ncl,
            ncr,
            Xf,
            Yf,
            Wf,
            0, # 0 because all samples are sorted right
            linear_eval_threshold,
            best_purity,
            threshold_hi,
            threshold_lo)

        # update feature if needed (if a better purity is found)
        if !isapprox(purity, best_purity)
            best_feature = feature
            best_purity = purity
            # if feature == 3
            #     println(best_purity)
            # end
        end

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




# linear traversal
# while (curr_threshold_ind < n_thresholds &&
#        (thresholds[curr_threshold_ind] < nl + delta))
#     curr_threshold_ind += 1
# end
# continue


# function _split_on_feature_one!(
#     thresholds::AbstractVector{Int}, # must have length 1
#     nt::Int,
#     nc::AbstractVector{U},    # nc maintains a dictionary of all labels in the samples
#     ncl::AbstractVector{U},
#     ncr::AbstractVector{U},
#     Xf::AbstractVector{S},
#     Yf::AbstractVector{Int},
#     Wf::AbstractVector{U},
#     prev_nl::Int,
#     best_purity::Int,
#     threshold_hi::S,
#     threshold_lo::S,
# )::Tuple{Int,S,S} where {U,S}
#     # @assert length(thresholds) == 1
#     nl = thresholds[1] # sorts current index left
#     # nr = nt - nl
#     _ncl = copy(ncl)
#     _ncr = copy(ncr)
#     _update_nclr!(Yf, Wf, prev_nl, nl, _ncl, _ncr)
#     purity = -(nt - maximum(_ncl) - maximum(_ncr)) # calc purity
#     if purity > best_purity && !isapprox(purity, best_purity)
#         best_purity = purity
#         threshold_hi = Xf[min(nl + 1, nt)]
#         threshold_lo = Xf[nl]
#     end
#     return (best_purity, threshold_lo, threshold_hi)
# end