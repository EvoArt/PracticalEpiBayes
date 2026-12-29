# Where a model's parameters go in its epidemic, for drawing the two together. The drawing
# is in ext/PracticalEpiBayesStateDiagramsExt.jl.

const EpiData = Union{EpidemicTrajectories.EpidemicData,EpidemicTrajectories.LatentHMMData}

# Lets `visualize_model(model)` find the epidemic among the model's arguments.
PracticalBayes.graph_component(data::EpiData) = data

# Stands in for a likelihood among the arguments, and keeps the parameters it is called with.
struct _Listener
    heard::Base.RefValue{Any}
end
function (l::_Listener)(pars, args...)
    pars isa NamedTuple && l.heard[] === nothing && (l.heard[] = pars)
    0.0
end
_is_likelihood(v) = !(v isa Type) && (v isa Function || !isempty(methods(v)))

# The parameters as the rate functions take them, at a draw from the prior, and the sampled
# variables behind each. The model body is run without its likelihoods: once for the draw,
# then once with each variable moved, to see which of the parameters change.
function _epidemic_pars(model::PracticalBayes.Model; rng=Random.Xoshiro(1))
    listener = _Listener(Ref{Any}(nothing))
    args = map(v -> _is_likelihood(v) ? listener : v, model.args)
    quiet = PracticalBayes.Model(model.f, args, model.conditioned)
    draw = rand(rng, quiet)
    function pars_at(values)
        listener.heard[] = nothing
        PracticalBayes.returned(quiet, values)
        something(listener.heard[], values)
    end
    pars = pars_at(draw)
    behind = Dict{Symbol,Vector{Symbol}}(k => Symbol[] for k in keys(pars))
    for name in keys(draw)
        moved = _nudge(draw[name])
        moved === nothing && continue
        after = try
            pars_at(merge(draw, NamedTuple{(name,)}((moved,))))
        catch err
            err isa InterruptException && rethrow()
            continue
        end
        for k in keys(pars)
            haskey(after, k) && !isequal(after[k], pars[k]) && push!(behind[k], name)
        end
    end
    pars, behind, keys(draw)
end
_nudge(x::AbstractFloat) = x + oftype(x, 0.01) * (iszero(x) ? 1 : abs(x))
_nudge(x::AbstractArray{<:AbstractFloat}) = map(_nudge, x)
_nudge(x) = nothing

"""
    model_parts(model, data; pars=nothing) -> Vector{NamedTuple}

[`EpidemicTrajectories.model_parts`](@ref) with the priors: a `(; name, moves, lines)` for
each part of the epidemic, one line for each parameter it reads, e.g. `"β ~ Exponential(1)"`.
Parameters that no part reads directly, such as the mean of a group effect, come last, under
"other parameters".

The parameters as the rate functions take them are found by running the model body, without
its likelihoods, at a draw from the prior. It is run again with each variable moved a little,
to find what a derived value such as `β = R0 / τ` depends on. Variables the run does not
reach, in a branch that is off, are left out. Give `pars` to skip all this and go by the
source alone.
"""
function EpidemicTrajectories.model_parts(model::PracticalBayes.Model, data::EpiData; pars=nothing)
    sites = PracticalBayes._graph_sites(PracticalBayes._model_info(model.f).source.body)
    graph = PracticalBayes.model_graph(model; data=false)
    pars, behind, live = pars === nothing ? _epidemic_pars(model) : (pars, nothing, nothing)
    prior = Dict(n.id => "$(n.label) ~ $(n.detail)" for n in graph.nodes
                 if n.kind === :parameter && (live === nothing || n.id in live))
    # `pars = (; tau, rate = 1 / tau)`: where each field comes from
    fields = Dict{Symbol,Any}()
    for s in sites
        merge!(fields, s.fields)
    end

    used = Set{Symbol}()
    function lines(name)
        name in used || push!(used, name)
        haskey(prior, name) && !(haskey(fields, name) && fields[name] !== name) && return [prior[name]]
        from = behind !== nothing ? filter(n -> haskey(prior, n), get(behind, name, Symbol[])) :
               haskey(fields, name) ? _behind(fields[name], sites, prior) : Symbol[]
        union!(used, from)
        head = haskey(fields, name) ? "$name = $(_written(fields[name], sites))" :
               isempty(from) ? string(name) : "$name, from $(join(from, ", "))"
        [head; [prior[n] for n in from]]
    end
    parts = [(; p.name, p.moves, lines=unique(reduce(vcat, map(lines, p.reads); init=String[])))
             for p in EpidemicTrajectories.model_parts(data; pars, step_logprob=_model_step(model))]
    rest = [prior[n.id] for n in graph.nodes
            if haskey(prior, n.id) && !(n.id in used) && !_is_trajectory(n.detail)]
    push!(parts, (; name="other parameters", moves=Tuple{Symbol,Symbol}[], lines=rest))
    filter(p -> !isempty(p.lines), parts)
end

# From the likelihoods among the arguments.
function _model_step(model)
    for v in values(model.args)
        _is_likelihood(v) || continue
        slp = EpidemicTrajectories._own_step(v)
        slp === nothing || return slp
    end
    nothing
end

_is_trajectory(text) = occursin(r"\b(TrajectoryLatent|LatentBlock)\b", text)

# An expression, or for a plain name the one it was assigned.
function _written(x, sites)
    if x isa Symbol
        given = [s.text for s in sites if s.name === x && s.kind === :assign]
        length(given) == 1 && return given[1]
    end
    PracticalBayes._source_text(x)
end

# The parameters an expression depends on, through plain assignments.
function _behind(x, sites, prior)
    out, seen, todo = Symbol[], Set{Symbol}(), collect(PracticalBayes._names(x))
    while !isempty(todo)
        n = pop!(todo)
        n in seen && continue
        push!(seen, n)
        haskey(prior, n) && push!(out, n)
        for s in sites
            s.name === n && s.kind in (:assign, :derived) && append!(todo, s.deps)
        end
    end
    sort!(out)
end
