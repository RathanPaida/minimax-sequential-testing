# Prior-art review of the sequential reduction in Paper A

## Conclusion

The earlier assessment overstated the originality of Theorem 5. An equivalent rule that preserves conditional first-stop probabilities already follows from Bahadur's theory in this observation model. The paper can explain exactly how this works for positive-group inspection and combine it with a finite reduction of the composite null. A promising separate contribution is the fixed-cap comparison with two binomial experiments in Proposition 1. No literature priority claim is warranted from this targeted review.

## Claim-level comparison

| Paper A step | Closest source and correspondence | Assessment |
|---|---|---|
| Retain only current composition while preserving first-stop probabilities | [Bahadur, 1954, original paper](https://repository.ias.ac.in/27030/1/318.pdf), Theorems 8.2 and 11.4, especially pages 457–459. See also the finite-horizon qualification in section 8. | Direct specialization of the sufficient and transitive sequence argument. With terminal completion, we only need the forward implication. |
| Recover the hazard by dividing stopping mass by survival | Bahadur, equations (11.19)–(11.22). In our notation his two conditional expectations are the first-stop mass and probability of still being at risk. | Direct predecessor. Any hazard on states with zero survival gives the same law. |
| Calculate earlier stopping mass conditional on a later state | Bahadur, Theorem 11.1 and the induction after (11.22). Independent group tags give the explicit reverse product-binomial kernel used in the manuscript. | The conditioning identity is classical. The concrete kernel is a calculation for the sampling design. |
| Optimize constrained sequential decisions by linear programming | [Fauß and Zoubir, 2015](https://doi.org/10.1080/07474946.2015.1030981), also [author preprint](https://arxiv.org/abs/1501.05870). The setting concerns two simple hypotheses and an optimal stopping formulation. [Multiobjective stopping for discrete-time Markov processes](https://doi.org/10.1239/jap/1294170511) treats constrained stopping through occupation measures. | Broad methodological precedent. The objective, state probabilities and constraint parametrization differ. |
| Minimax decisions with dependent observations | [Fauß, Zoubir and Poor, 2020](https://doi.org/10.1214/19-AOS1899), [sections 2, 5 and 6](https://arxiv.org/abs/1811.04286). Their sufficient conditions involve uncertainty sets and least favorable laws. | The minimax framing is established. Our fixed population must describe every look jointly. |
| One finite risk box for all looks and nonmonotone tests | The earlier inspection probability bounds the likelihood ratios coordinate by coordinate at every later look. This additional step is needed even after reducing the histories. | A model-specific application of the binomial likelihood ratio. I did not identify the same box for this quota experiment in the reviewed papers. This does not establish first discovery. |
| Excess over a level coin | The all-singleton upper comparison uses the standard most-powerful binomial test. The lower comparison constructs an independent count for an observed group, with the unseen group contributing zero. | The interesting step is the choice of the thinning probability that works simultaneously for every allowed group size. The order follows using a local binomial approximation. No claim of an exact asymptotic constant for larger caps. |

## Why the theorem applies

With the unknown population fixed, the times before a look conditional on the counts do not depend on the remaining population. The future conditional on the current counts depends on the population but has no additional dependence on how the counts were reached. These are distinct properties. The argument does not require a parameter-independent forward transition, nor does it assert the scalar total is sufficient. The scalar solver retains its full history precisely because different decompositions can induce different reverse distributions.

## Scope and search record

Targeted web and primary-source review used searches on sufficient and transitive statistics, equivalent sequential sampling rules, conditional stopping probabilities, linear programs for constrained and minimax Markov tests, discrete-time occupation measures, grouped binomial thinning and quota feasibility. The review checked Bahadur's original theorem and proof, the scope of the sequential LP papers, and related minimax and constrained-stopping work. It was not an exhaustive systematic review of every publication or citation chain. A matching theorem could appear under different language in survey sampling or comparison of experiments.

The archive includes the retrospective evaluation plan and frozen policies. Public repository details are withheld for review. The plan covers only the original three external sources.
