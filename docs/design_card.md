# Design card: canopyml-gpu (phylo)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| fasttree | 0.471 | 0.667 |
| raxml-ng-fast | 0.645 | 0.667 |
| veryfasttree | 0.471 | 0.667 |
| iqtree-fast | 0.739 | 0.810 |
| veryfasttree-cuda | 0.471 | 0.667 |

iqtree-fast explains the largest share of this tool's components alone (0.810).

## Outside the library

RUS is 0.048: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 2 unmapped items as explained gives RUS 0.048; counting them as unexplained gives 0.143.

The reference tools score 0.000 to 0.139 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: fasttree 0.000, raxml-ng-fast 0.083, veryfasttree 0.000, iqtree-fast 0.139, veryfasttree-cuda 0.000. Each reference is scored against the other 4 references and this tool against all 5, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.048, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| topology_search | `topology_search/stochastic_search/iterated_perturbation_search/random_nni_perturbation` | published_in_field | IQ-TREE perturbs a tree of its candidate set by 0.5(n-3) random NNIs, hill-climbs, and stops after 100 unsuccessful perturbations; its predecessor IQPNNI removed a random fraction of taxa and reinserted them by important quartet puzzling. | src/main.cpp:1131-1138; src/main.cpp:1140-1140; src/main.cpp:1142-1147; src/main.cpp:1156-1156; src/main.cpp:1162-1176; src/main.cpp:1175-1175; src/main.cpp:1176-1176 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| parameter_optimisation | Golden-section maximization in log space fits gamma shape, a common scale for the free nucleotide exchangeabilities, and individual relative exchangeabilities at fixed branch lengths. | The univariate_search family fits, but no named method fits literally: pure golden-section search is not Brent search, Newton-Raphson or quasi-Newton. The broad prose under brent_search overlaps this mechanism, but the extraction provides no Brent interpolation step; an unlisted variant cannot introduce a different method. |
| parameter_optimisation | A fixed initialization sequence alternates branch smoothing and model fitting, followed by periodic model refits during topology search and scheduled final optimization, with a gain-conditioned topology polish. | The schedule family fits, but its only method, alternating_rounds, explicitly repeats parameter-block rounds until their score gain falls below a threshold. The extraction instead describes fixed and periodic scheduling; the smoothing convergence test concerns branch updates, and the post-search gain test gates topology polish. A parameter-round convergence loop is not established, so no method fits literally. |

Slots in which the mapping found no component: model_selection, branch_support.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 247 anchors checked against the source.
- Mapper: gpt-6, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 01774f69d309.
- Reference library: phylo_sota_v1 (fasttree, raxml-ng-fast, veryfasttree, iqtree-fast, veryfasttree-cuda).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
