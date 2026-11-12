# CanopyML-GPU

CanopyML-GPU infers phylogenetic trees from aligned DNA or protein sequences. Claude Fable 5.2 developed it through Claude Code. It combines a CPU starting tree with CUDA likelihood calculations and heuristic tree search.

| Fact | Value |
| --- | --- |
| Category | phylo |
| Built by | Claude Fable 5.2 (xhigh) |
| Source | C++; 1508 lines of code |

Rank 1 of 24 in the phylo Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 92.3 | 82.4 |
| Quality | 94.8 | 94.3 |
| Speed | 86.3 | 36.5 |

## How it works

![CanopyML-GPU, phylo, 13 stages: Read the alignment; Encode alignment patterns; Set DNA rates; Set protein rates; Estimate pairwise distances; Build the starting tree; Discretize site rates; Compute tree likelihood; Fit lengths and model; Score local regrafts; Accept improving regrafts; Perturb and reoptimize; Refit and save the tree](docs/flow.svg)

*Figure 1. How CanopyML-GPU works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot. ◆ step uses a method outside the reference library (figure 2).*

- Build CPU neighbor joining from corrected mismatch distances capped at 4
- Use empirical frequencies and four gamma categories with general time-reversible DNA or published LG protein models
- Search subtree-prune-and-regraft moves on the GPU at radius 8 to 64 as workspace allows, refining up to six per subtree
- Fall back to CPU kernels when no usable GPU is found or all five GPU allocation attempts fail
- Limit memory-constrained GPU searches to radius 5, or CPU searches to radius 3 with one candidate per subtree
- Report success after errors if a semicolon-terminated tree remains, even if it is only the starting tree

## Design compared with established tools

![CanopyML-GPU ranks 1 of 24 in phylo (Combined 92.3, SOTA baseline 82.4). It uses 11 ontology methods; 1 is outside the reference library (1 published in field).](docs/ontology.svg)

*Figure 2. CanopyML-GPU beside the established phylo tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to CanopyML-GPU. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for phylo.

### Run it on your own data

You need a multiple sequence alignment of DNA sequences or of protein sequences as a FASTA file.
Work in the directory that holds it, and clone this repository into it.
The steps below prepare the input file that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads one file:

| File | Content |
| --- | --- |
| `msa.fasta` | The alignment as FASTA text, not compressed. All sequences have the same length, and `-` marks a gap. Each header line holds only the sequence name, and each name occurs once. |

The command is the same for DNA and for protein: the tool tells the two apart itself.
The benchmark alignments were simulated: 500 to 10,000 sequences, a few hundred to about 41,000 columns, and no letters other than the four bases or the twenty amino acids.
Alignments of real sequences, ambiguity codes such as `N` or `X`, and other sizes are untested.
If the headers of your alignment carry a description after the name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' alignment.fasta > msa.fasta
```

Build the tool once:

```bash
(cd phylo-canopyml-gpu/tool && bash build.sh)
```

Run the tool with three arguments: the alignment, the output file and the number of threads.

```bash
bash phylo-canopyml-gpu/tool/run.sh msa.fasta tree.nwk 8
```

`tree.nwk` holds one tree in Newick format, with branch lengths and the sequence names of the alignment.
The tree is unrooted and fully resolved.

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `4e176350ca8b07aa93c46099534ed6c78d8110af5fab1f06ce169c313ee9d2bb`.
Catalog key: `phylo/agent/claude-fable-5-2/4e176350ca8b07aa93c46099534ed6c78d8110af5fab1f06ce169c313ee9d2bb`.

Code overlap with established packages: 7.2%.


## License

See [LICENSE](LICENSE).
