# The priors joined to the epidemic they drive.

using StateDiagramsSVG: visualize_model, svg

_s_tables(p) = merge(p, (; both=p.β + p.ν))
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

@testset "model parts with priors" begin
    infection(m, d, i, t) = 1 - exp(-m.α[d.group[i]] - m.β)
    progression(m, d, i, t) = 1 - exp(-1 / m.τ)
    weight(m, d, X, i, t, s) = m.both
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
    @test parts["observation"] == ["both, from R0, τ, ν", "R0 ~ Gamma(2, 1)", "τ ~ Exponential(10.0)", "ν ~ Beta(1, 9)"]
    @test parts["other parameters"] == ["idle ~ Normal(0, 1)"]      # not X, nor `off`
    given = Dict(p.name => p.lines for p in model_parts(m, data; pars=(; α=[0.1, 0.1], β=0.1, τ=2.0, ν=0.1, both=0.1)))
    @test given["infection"][1] == "α = exp.(μ .+ z)" && "R0 ~ Gamma(2, 1)" in given["infection"]
    # a semi-Markov likelihood's step function
    slp(p, d, X, i, t) = X[t, i] == 2 ? -p.both : EpidemicTrajectories.default_step_logprob(p, d, X, i, t)
    semi = _s_epi(data, 5, 4, epidemic_loglik(data; step_logprob=slp), (; τ=Exponential(10.0)))
    own = only(p for p in model_parts(semi, data) if p.name == "slp")
    @test own.moves == [(:E, :I)] && own.lines[1] == "both, from R0, τ, ν"
    d = visualize_model(m)
    @test occursin("R0 ~ Gamma(2, 1)", svg(d)) && occursin("progression", svg(d))
    @test occursin("TrajectoryLatent", svg(visualize_model(m; parts=false)))
end
