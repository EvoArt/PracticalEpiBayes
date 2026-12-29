module PracticalEpiBayesStateDiagramsExt

using PracticalEpiBayes: PracticalEpiBayes, EpiData
using PracticalBayes: PracticalBayes
using EpidemicTrajectories: EpidemicTrajectories
import StateDiagramsSVG: StateDiagramsSVG, visualize_model

"""
    visualize_model(model::PracticalBayes.Model, data; pars=nothing, names=(;), title=<its name>)

Draw the epidemic a model is fitted to, with a card for each part of it (each rate, survival,
the starting state, the observations) with its formula, the parameters it reads and their priors.
`visualize_model(model)` does this when `data` is one of the model's arguments; for the graph
of the variables use `visualize_model(model; parts=false)`.

See `model_parts` for `pars` and for what can be missed.
"""
function visualize_model(model::PracticalBayes.Model, data::EpiData; pars=nothing, title=nothing, kwargs...)
    cards = map(EpidemicTrajectories.model_parts(model, data; pars)) do p
        note = length(p.moves) > 3 ? "$(length(p.moves)) transitions" :
               join(("$a to $b" for (a, b) in p.moves), ", ")
        (; title=length(p.name) <= 34 ? p.name : first(p.name, 33) * "…", p.lines, note, p.formula)
    end
    name = String(PracticalBayes._model_info(model.f).source.name)
    visualize_model(data; title=something(title, name), cards, kwargs...)
end

end
