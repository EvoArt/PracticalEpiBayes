# PracticalEpiBayes.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://EvoArt.github.io/PracticalEpiBayes/dev/)
[![CI](https://github.com/EvoArt/PracticalEpiBayes/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/EvoArt/PracticalEpiBayes/actions/workflows/CI.yml?query=branch%3Amaster)
[![Coverage](https://codecov.io/gh/EvoArt/PracticalEpiBayes/branch/master/graph/badge.svg)](https://codecov.io/gh/EvoArt/PracticalEpiBayes)

**Placeholder — not yet implemented.**

The glue package that will automate and simplify integrating
[EpidemicTrajectories.jl](https://github.com/EvoArt/EpidemicTrajectories) (epidemic
simulators / likelihoods / iFFBS latent samplers) with
[PracticalBayes.jl](https://github.com/EvoArt/PracticalBayes) (the fast
Turing-like PPL with a first-class latent-kernel Gibbs seam).

Planned: reusable `TrajectoryLatent` distribution + `iFFBSKernel <:
AbstractGibbsKernel` + conjugate-Gibbs kernels, so wiring an EpidemicTrajectories
model into a PracticalBayes `@model` is a couple of lines rather than the
hand-written boilerplate currently shown in
`EpidemicTrajectories/examples/cattle_ecoli_iffbs.jl`.

## Drawing a model

With [StateDiagramsSVG.jl](https://github.com/EvoArt/StateDiagramsSVG.jl) loaded,
`visualize_model(model)` draws the epidemic behind a model, with the formula of
each rate and of the observation model, the parameters they read, and their priors. The epidemic data must be one of
the model's arguments. `visualize_model(model; parts = false)` draws the variables of the
model instead. `formulas` and `labels` put equations of your own in place of the code; see
the README of EpidemicTrajectories.
