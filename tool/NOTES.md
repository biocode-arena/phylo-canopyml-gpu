# CanopyML-GPU 0.1.0

Maximum-likelihood phylogenetic tree inference (GTR+G4 for nucleotides, LG+F+G4 for amino acids) in which
*every* likelihood computation — partial-likelihood (CLV) updates, SPR candidate scoring, branch-length
derivatives, transition matrices — runs as batched CUDA kernels. The CPU only does tree bookkeeping,
the distance/NJ starting tree and the small eigen-decomposition.

All code in `src/` was written from scratch for this task (no code from, calls to, or links against any
phylogenetics package). The only external data are the published LG exchangeabilities/frequencies
(Le & Gascuel 2008) embedded in `src/lg.h`.

## Files

- `build.sh` – compiles `src/host.cpp` (g++) and `src/main.cpp` (nvcc, `-x cu -std=c++17`) into `bin/treebuild`,
  plus `bin/treebuild_cpu`, the same kernels compiled without CUDA (`-DNO_CUDA`, OpenMP), used only as an
  emergency fallback. If `nvcc` is missing or fails, the CPU build becomes `bin/treebuild`. ~17 s.
- `run.sh <msa.fasta> <out.nwk> <threads>` – runs the binary (builds first if the binary is missing).
- `src/main.cpp` – engine: kernels, model, branch-length optimisation, SPR search, I/O.
- `src/host.cpp` – CPU helpers: pairwise distances and neighbor joining (OpenMP, AVX2 function clones).
- `src/lg.h` – LG matrix.
- `tool.json` – name/version.

## Algorithm

1. **Input.** FASTA is read, the data type is detected (>90 % of letters in ACGTUN -> DNA), characters are
   encoded (IUPAC ambiguity codes supported; gaps/unknown = all states), identical columns are compressed
   into weighted patterns.
2. **Starting tree.** Pairwise distances (p-distance over shared non-gap columns, JC/Poisson-type log
   correction, capped at 4) and exact neighbor joining (Saitou & Nei 1987; Studier & Keppler 1988) on the CPU
   (OpenMP). Row minima of the Q criterion are cached with a lower bound that stays valid across joins, so only
   rows whose bound drops below the current best pair are rescanned (about half of the row scans on my test
   data). The NJ tree is written to the output path immediately (safety net). The unrooted tree is stored
   rooted at tip 0 (every internal node has a parent and two children), so every branch is "the edge above
   node v".
3. **Model.** GTR (5 free exchangeabilities, empirical base frequencies) or LG with empirical amino-acid
   frequencies; discrete Gamma with 4 mean-rate categories (Yang 1994). Q is symmetrised and eigen-decomposed
   with a Jacobi solver on the CPU. alpha and the GTR rates (plus a joint rate-scale step) are optimised by
   golden-section search on the GPU likelihood: twice before the search, every 6 search rounds, and at the end.
4. **Likelihood engine (GPU).** For the current tree two sets of conditional likelihood vectors (CLVs) are
   kept on the device for all nodes: `down[v]` (subtree below v) and `up[v]` (everything else, seen from the
   parent end of v's branch). Both are filled level by level (one kernel launch per tree depth level, all
   nodes of a level in one batch). CLVs are float32 with a per-(pattern, rate-category) integer exponent
   (rescaled at every update with `frexp`); tips are stored as 1 byte per pattern and handled by a P-matrix
   column lookup. Site log-likelihoods are accumulated in float64. I checked the kernel against an independent
   float64 numpy implementation on the dev tree: -39418.7642 (numpy) vs -39418.765 (GPU).
5. **Branch lengths.** With `down`/`up` available for every branch, lnL and its first and second derivatives
   for *all* branches are computed in one batched kernel (P, dP/dt, d2P/dt2 per branch) and all branches take
   a simultaneous (Jacobi-style) safeguarded Newton step; the pass is repeated, with step halving when the
   total likelihood decreases.
6. **Tree search: batched SPR hill climbing.** One round =
   - *Lazy scan*: for every subtree that can be pruned — each "down" subtree and each complement ("up"
     subtree, i.e. re-rooting moves) — regraft branches around the pruning point are scored with fixed branch
     lengths (insertion at the branch midpoint, pruned branches merged). This is done for thousands of pruned
     subtrees simultaneously: the traversal away from every pruning point is level-synchronous, each level
     being one batched "combine" kernel (new partials of the pruned tree) and one batched "evaluate" kernel
     (3-way likelihood at the insertion point). Up to radius 4 every branch is scored; beyond that a direction
     is only extended while its lazy score is within 80 lnL units of the current tree (likelihood cutoff as in
     lazy-SPR implementations), up to the current radius limit.
   - *Thorough re-scoring*: the 6 best insertions per pruned subtree (if within 40 lnL) get two rounds of
     Newton optimisation of the three branches around the insertion node (batched combine + derivative
     kernels, per-candidate transition matrices computed on the GPU), then an exact score.
   - *Batched application*: all moves with gain > 0.05 lnL are sorted by gain and applied greedily if they do
     not share nodes with an already applied move; all branch lengths are re-optimised (3 passes) and the batch
     is accepted only if the total likelihood improved (otherwise it backs off to a quarter of the moves, ...,
     the single best move).
   - Later rounds only re-scan subtrees within distance 7 of the last changes; when nothing improves, a full
     scan is done and the radius limit is escalated 8 -> 12 -> 18 -> 27 -> 40 -> 60 -> 64. Escalation stops as
     soon as no traversal was stopped by the radius limit.
   - If the final model optimisation changes lnL noticeably, one more search pass is run. The search is capped
     at 3000 rounds and by a wall-clock limit (2400 s up to 2500 taxa, 4 h above), after which the current
     tree is finalised.
7. **Stochastic phase** (<= 4000 taxa, skipped when one iteration is expensive, e.g. the 41k-column
   supermatrix). Random NNIs on 2 % of the internal branches, local SPR hill climbing around them, accepted
   only if lnL improves (stops after 40 consecutive failures or a time budget of 0.5 x search time, clamped to
   6..25 s). It buys only a few lnL units; see measurements. Because it is time-budgeted, the number of
   iterations — and therefore the exact final tree — can differ slightly between runs on the same input.
8. **Output.** Final model + branch-length optimisation; Newick with a trifurcating root, all taxa, fully
   resolved, branch lengths in expected substitutions per site. The tree file is rewritten (temp file +
   rename) after every improving round, so the output path always holds a complete tree.
   `run.sh` returns success with the last complete tree if the engine aborts after the search has started
   (e.g. a CUDA error), and retries with the CPU kernels if no tree was written at all.

### CUDA kernels (all in `src/main.cpp`, device 0 only, no device selection or CUDA_VISIBLE_DEVICES changes)

| kernel | one GPU thread per | work |
|---|---|---|
| `PmatK` | (matrix, rate category, row) | P(t) = U exp(Lambda r t) U^-1 and its 1st/2nd time derivatives, float64 arithmetic, float32 storage |
| `CombineK` | (CLV op, pattern, rate) | new CLV = (P_a a) * (P_b b), rescale, exponent bookkeeping; used for the down pass, the up pass, pruned-tree partials of SPR candidates and the thorough-insertion partials |
| `EvalK` | (candidate, pattern) | site log-likelihood of a 2- or 3-way join (SPR insertion scores, baselines) |
| `DerivK` | (branch, pattern) | site lnL, d lnL/dt and d2 lnL/dt2 for a branch |
| `RowSumK1/2` | (row, segment) / row | deterministic two-stage float64 reduction of the per-site buffer |

Everything that touches alignment columns runs in these kernels; the CPU builds the operation lists
(which partial combines with which), picks candidates and applies moves.

Memory is planned from `cudaMemGetInfo`: persistent CLVs (3n slots) plus as many temporary CLV slots as fit in
88 % of the free memory (retrying with less if an allocation fails); SPR scans are chunked to the temporary
capacity. If the persistent CLVs do not fit, the patterns are processed in blocks (then lazy SPR scoring only,
radius 5). Note the tool therefore *reserves most of the free GPU memory* regardless of data size.

Things I tried that did not help (measured, see below): gamma-corrected NJ distances, still larger thorough-K /
cutoff (K=10, cutoff 150, full radius 6: +25 lnL on d10k for 1.7x the time), a rate-major CLV memory layout and explicit loop unrolling in the kernels (no speed change), global
unconstrained SPR scans (+8 lnL for 12 s per scan), greedy consensus of 8 independent runs (runs agree on
97 % of splits, consensus RF equal to a single run).

## Commands run during development

```
./treebuild/build.sh
./treebuild/run.sh ../dev/mini/msa.fasta out_mini.nwk 8
python3 devtools/rf.py ../dev/mini/true.nwk out_mini.nwk            # my own RF script (not shipped)
python3 devtools/sim.py 1000 600 dna 1 0.3 sim/d1k                   # own simulator (not shipped): n, sites, type, seed, gap fraction
python3 devtools/sim.py 1000 400 aa 2 0.3 sim/p1k
python3 devtools/sim.py 1250 800 aa 12 0.6 sim/p1250g
python3 devtools/sim.py 1250 41000 aa 5 0.8 sim/super 100           # 100 genes, 70 % gaps realised
python3 devtools/sim.py 10000 1000 dna 3 0.4 sim/d10k
python3 devtools/sim.py 10000 600 aa 6 0.3 sim/p10k
./treebuild/run.sh sim/<set>.fasta out_<set>.nwk 8                   # each set; python3 devtools/rf.py sim/<set>.nwk out_<set>.nwk
TB_START=sim/<set>.nwk TB_ROUNDS=0 TB_PITER=0 ./treebuild/run.sh ... # lnL of the true topology (diagnostic)
TB_START=sim/<set>.nwk ./treebuild/run.sh ...                        # search started from the true tree (diagnostic)
TB_FORCE_BLOCKS=3 ./treebuild/run.sh sim/d1k.fasta out.nwk 8         # exercise the pattern-block path
g++ -O3 -std=c++17 -fopenmp -DNO_CUDA treebuild/src/main.cpp treebuild/src/host.cpp -o cpu_test/treebuild_cpu   # CPU fallback check
python3 devtools/check_lnl.py ../dev/mini/msa.fasta suite/mini.nwk 0.6239 1.222 3.477 0.795 0.816 4.523     # numpy lnL cross-check (DNA)
python3 devtools/check_lnl_aa.py tiny/pamb.fasta tiny/pamb.nwk 0.6948                                        # numpy lnL cross-check (protein)
```

Diagnostic environment variables (not needed for normal use): `TB_START` (start tree), `TB_ROUNDS`, `TB_R0`,
`TB_RMAX`, `TB_K`, `TB_CUT`, `TB_RFULL`, `TB_PITER`, `TB_PTIME`, `TB_PFRAC`, `TB_DALPHA`, `TB_TIME_LIMIT`
(seconds; default 2400 for <= 2500 taxa, 14400 otherwise — the search stops and the current tree is finalised),
`TB_NOGPU`, `TB_FORCE_BLOCKS`, `TB_DEBUG`.

## Measured results (this session; RTX PRO 6000 Blackwell, 8 CPU threads, final build)

Wall time is one `run.sh` call including CUDA start-up; nRF = RF / (2(n-3)) against the true tree, computed
with my own script. "true-tree lnL" is the likelihood of the true topology with my model after branch/model
optimisation; "from-truth" is the result of the same search started from the true tree (a diagnostic of
how much of the error is search and how much is data).

| set | taxa x sites | type | wall | peak host RAM | final lnL | nRF | true-tree lnL | from-truth lnL / nRF |
|---|---|---|---|---|---|---|---|---|
| dev/mini (supplied) | 60 x 800 | DNA | 0.8 s | 0.2 GB | -39418.8 | 0.105 | -39422.7 | -39418.8 / 0.088 |
| d1k (own sim, 30 % gaps) | 1000 x 600 | DNA | 7.2 s | 0.2 GB | -336283.1 | 0.265 | -336482.6 | -336284.8 / 0.254 |
| p1k (own sim, 30 % gaps) | 1000 x 400 | AA | 10.5 s | 0.2 GB | -359343.9 | 0.179 | -359452.1 | -359347.0 / 0.128 |
| p1250g (own sim, 60 % gaps) | 1250 x 800 | AA | 36 s | 0.2 GB | -556269.2 | 0.355 | -556459.7 | -556251.5 / 0.264 |
| super (own sim, 100 genes, 70 % gaps) | 1250 x 41000 | AA | 96 s | 0.4 GB | -21704248 | 0.042 | not run | not run |
| d10k (own sim, 40 % gaps) | 10000 x 1000 | DNA | 52 s | 0.6 GB | -4858669 | 0.231 | -4859928 | -4858545 / 0.170 |
| p10k (own sim, 30 % gaps) | 10000 x 600 | AA | 91 s | 0.6 GB | -5465473 | 0.136 | not run | not run |

(mini/d1k/p1k/p1250g rows: very last build; super/d10k/p10k rows and the from-truth column: the build just
before it, which differs only in the rule that decides whether the stochastic phase is skipped — not
triggered differently for those three sets.)

GPU memory: ~85 GB reserved in every run (by design, see above). GPU utilisation: I only took single
`nvidia-smi` samples — 84 % during a supermatrix run and 96 % during a 10k-protein run; on the small sets the
kernels finish in milliseconds and the CPU-side list building dominates, so average utilisation is certainly
much lower there (not measured).

Observations (honest reading of the table):

- The found trees always have a higher likelihood than the true topology. On mini, d1k and p1k a search
  started from the true tree ends at practically the same likelihood (within 1-3 lnL units) as the search from
  NJ; on d1k also at about the same nRF (0.254 vs 0.256-0.265 over my last builds), and eight d1k runs with
  different start trees/settings shared 97 % of their splits. There the remaining RF error is mostly what the
  likelihood prefers, not a search failure. On p1k the from-truth tree has the same lnL but clearly lower nRF
  (0.128 vs 0.179), i.e. many splits are nearly neutral in likelihood and keep their starting state.
- On the two harder sets the search from NJ is measurably worse than the search from the truth: p1250g
  -556269 vs -556252 (nRF 0.355 vs 0.264) and d10k -4858669 vs -4858545 (nRF 0.231 vs 0.170). So the hill
  climber does leave some likelihood (and accuracy) on the table for gappy / very large data.
- Run-to-run / setting-to-setting noise is about +-0.005 nRF on the 1k sets and +-0.01 on d10k. Raising the
  thorough K from 3 to 6 and the cutoff from 30 to 80 lnL improved d10k (lnL -4859240 -> -4858669, nRF
  0.239 -> 0.231, 44 s -> 52 s) and changed the other sets only within that noise.
- A pathological set of mine (500 taxa x 400 sites DNA, 80 % gaps as windows, >50 % of sequence pairs without
  any shared column) gives nRF 0.96 — also 0.94 when started from the truth; such data carry no signal.
- Stochastic phase: on d1k/p1k it costs ~6 s of the 7-10 s and changed nRF by 0.00-0.01 in my runs.
- Speed history on the supermatrix-like set: 206 s -> 97 s after (i) replacing a float64 eigen-space
  derivative kernel by the float32 P/P'/P'' form and (ii) replacing a sequential per-row reduction (41k adds
  in one GPU thread) by the two-stage reduction; same likelihoods to 3 decimals.
- Likelihood cross-checks against an independent float64 numpy implementation (my own, `devtools`, not
  shipped): DNA/GTR+G4 on mini -39418.7642 vs -39418.765; protein/LG+F+G4 with ambiguity codes on a 40-taxon
  subset -18137.9241 vs -18137.924.
- No head-to-head numbers against IQ-TREE, RAxML-NG, FastTree or VeryFastTree: none of them was available in
  the sandbox and none was downloaded or run.

## Limits / honest caveats

- NJ is worst-case O(n^3): 11-15 s of the run for 10,000 taxa.
- The search is a hill climber plus a short stochastic phase; on the gappy and the 10,000-taxon test sets it
  ends below the likelihood reached when starting from the true tree (see table), i.e. start-tree dependence
  remains.
- float32 CLVs: likelihood differences below about 0.01 lnL are noise; moves need a gain > 0.05.
- In pattern-block mode (CLVs larger than GPU memory) only lazy SPR scoring with radius 5 is used; that path
  was only exercised with a forced 3-block run on d1k (nRF 0.275 vs 0.256 in normal mode; measured on an
  earlier build of this session).
- The CPU fallback (no GPU) runs the same kernels with OpenMP and a reduced search; it is slow.
- No partitioned models, no invariant sites, no bootstrap/support values.

## References

- Felsenstein 1981 (pruning algorithm); Yang 1994 (discrete Gamma); Saitou & Nei 1987, Studier & Keppler 1988 (NJ).
- Le & Gascuel 2008 (LG matrix; the 190 exchangeabilities + 20 frequencies were taken from the public parameter
  file https://raw.githubusercontent.com/abacus-gene/paml/master/dat/lg.dat — data only, no code).
- Stamatakis 2006/2014 (RAxML: lazy SPR with likelihood cutoff, Newton-Raphson branch lengths) — ideas only.
- Nguyen et al. 2015 (IQ-TREE: random-NNI perturbation + hill climbing, simultaneous application of
  non-conflicting moves) — ideas only.
- Price et al. 2010 (FastTree 2) and Ayres et al. 2012 (BEAGLE: GPU partial-likelihood kernels with per-site
  rescaling) — ideas only.
