# The priors joined to the epidemic they drive.

using StateDiagramsSVG: visualize_model, svg

_s_curve(p, n; k=1) = [exp(p.ν * j / k) for j in 1:n]
function _s_tables(p0)
    p = merge(p0, (;))
    r = p.β + p.ν
    merge(p, (; both=r^2, curve=_s_curve(p, 3; k=2)))
end
@model function _s_epi(data, T, N, ll, priors)
    μ ~ Normal(0, 1)
    z ~ filldist(Normal(0, 1), 2)
    R0 ~ Gamma(2, 1)
    τ ~ priors.τ
    ν ~ Beta(1, 9)
    idle ~ Normal(0, 1)
    if T > 100
        off ~ Normal(0, 1)
    end
    X ~ TrajectoryLatent(T, N)
    α = exp.(μ .+ z)
    pars = (; α, β=R0 / τ, τ, ν)
    @addlogprob! ll(_s_tables(pars), data, X)
end

@model function _s_derived(data, ll)
    τ0 ~ Gamma(2, 1)
    τ := τ0 + 1
    pars = (; τ=τ, α=[0.1, 0.1], β=0.1, ν=0.1, both=0.1, curve=[1.0])
    @addlogprob! ll(pars, data)
end

@testset "model parts with priors" begin
    infection(m, d, i, t) = 1 - exp(-m.α[d.group[i]] - m.β)
    progression(m, d, i, t) = 1 - exp(-1 / m.τ)
    weight(m, d, X, i, t, s) = m.both * m.curve[1]
    spec = @transitions [:S, :E, :I] begin
        S -> E = infection
        E -> I = progression
    end
    data = epidemic_data(; n_individuals=4, n_timepoints=5, trans_mat=spec, group=[1, 1, 2, 2],
                         aggregates=(@aggregate [:S, :E, :I] begin
                             @array n_inf Int (2, 5)
                             n_inf[data.group[i], t] += (state == :I)
                         end),
                         starting_state=(m, d, X, i, t) -> [1 - m.ν, m.ν, 0.0], observation_weight=weight)
    calls = Ref(0)
    ll = (p, d, X) -> (calls[] += 1; 0.0)
    m = _s_epi(data, 5, 4, ll, (; τ=Exponential(10.0)))
    parts = Dict(p.name => p.lines for p in model_parts(m, data))
    @test calls[] == 0                                 # the likelihood is not run
    @test parts["infection"] == ["α = exp.(μ .+ z)", "μ ~ Normal(0, 1)", "z ~ filldist(Normal(0, 1), 2)",
                                 "β = R0 / τ", "R0 ~ Gamma(2, 1)", "τ ~ Exponential(10.0)"]
    @test parts["progression"] == ["τ ~ Exponential(10.0)"]
    @test parts["starting state"] == ["ν ~ Beta(1, 9)"]
    # through a function of the model's own
    formula = Dict(p.name => p.formula for p in model_parts(m, data))
    @test formula["observation"] == ["weight = both * curve[1]", "r = β + ν", "both = r ^ 2",
                                     "curve = _s_curve", "_s_curve = [exp((ν * j) / 2) for j in 1:3]"]
    @test formula["progression"] == ["progression = 1 - exp(-1 / τ)"]
    @test parts["observation"] == ["both, from R0, τ, ν", "R0 ~ Gamma(2, 1)", "τ ~ Exponential(10.0)", "ν ~ Beta(1, 9)", "curve, from ν"]
    @test parts["other parameters"] == ["idle ~ Normal(0, 1)"]      # not X, nor `off`
    given = Dict(p.name => p.lines for p in model_parts(m, data; pars=(; α=[0.1, 0.1], β=0.1, τ=2.0, ν=0.1, both=0.1, curve=[1.0, 1.0, 1.0])))
    @test given["infection"][1] == "α = exp.(μ .+ z)" && "R0 ~ Gamma(2, 1)" in given["infection"]
    # a derived value is written out, not `τ = τ`
    derived = Dict(p.name => p.lines for p in model_parts(_s_derived(data, (p, d) -> 0.0), data))
    @test derived["progression"] == ["τ = τ0 + 1", "τ0 ~ Gamma(2, 1)"]
    # a semi-Markov likelihood's step function
    slp(p, d, X, i, t) = X[t, i] == 2 ? -p.both : EpidemicTrajectories.default_step_logprob(p, d, X, i, t)
    semi = _s_epi(data, 5, 4, epidemic_loglik(data; step_logprob=slp), (; τ=Exponential(10.0)))
    own = only(p for p in model_parts(semi, data) if p.name == "slp")
    @test own.moves == [(:E, :I)] && own.lines[1] == "both, from R0, τ, ν"
    d = visualize_model(m)
    @test occursin("R0 ~ Gamma(2, 1)", svg(d)) && occursin("progression", svg(d))
    s = svg(visualize_model(m; priors=false, formulas=(infection=raw"α + β ~ $\alpha+\beta$",),
                            labels=(progression="onset",), cards=[(title="more", lines=["here"])]))
    @test occursin(">α + β<", s) && occursin(">onset<", s) && occursin("here", s)
    @test !occursin("Gamma(2, 1)", s) && !occursin("other parameters", s)
    @test_throws "no part called" visualize_model(m; formulas=(nope="x",))
    @test occursin("TrajectoryLatent", svg(visualize_model(m; parts=false)))
end
