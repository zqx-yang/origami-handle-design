# handledesign

Design and vet **handle extensions** for DNA-origami staples (and any other oligo that
carries a docking/handle domain): sequences that are well behaved on their own, do not
stick to each other or to their partners' anti-handles, avoid the scaffold, and can carry a
sequence you require (a toehold, a DNA-PAINT docking site, a spacer ...).

* thermodynamic checks (hairpins, self-/cross-dimers, Tm) via **primer3** (default),
  **ViennaRNA**, an experimental **NUPACK** back-end, or a dependency-free fallback
* *both* kinds of cross-talk for a handle / anti-handle system (see below)
* a required motif at the 5' end, 3' end, junction, far end, a fixed offset, or anywhere
  - or a full IUPAC template such as `TTATACNNNNNNNNNNNN`
* seed-and-extend + thermodynamic screening against scaffold sequence(s) (e.g. M13mp18),
  circular, both orientations
* min-max optimisation: after a greedy pass, the strongest off-target pair is repeatedly
  attacked until it stops improving
* parallel candidate generation; **the result depends only on `--seed`, not on `--jobs`**
* the same QC can be run on sequences you already own (`handledesign qc`)

## Install

```bash
git clone <your-repo-url> && cd handledesign
pip install ".[all]"          # primer3-py + ViennaRNA + openpyxl (xlsx)
pip install .                 # minimal: pandas/numpy only, pure-Python 'nn' back-end
```

Python >= 3.9. NUPACK is **not** pip-installable (licence); install it from nupack.org if you
want `--backend nupack` (see caveats).

## Quick start

```bash
handledesign design staples.xlsx --column Handle --rows 5 8 13 --directions 3 5 3 --lengths 20 20 25 --output designed.csv --jobs 4
```

This is the interface of the original script, plus: `--name-column` (select rows by name),
`--row-base 1` (1-based rows), single values broadcast (`--directions 3`), `.xlsx` output.

```bash
# one shared toehold at the junction of every extension, restriction/nicking sites banned,
# screened against the scaffold, 95 extensions at once
handledesign design staples.csv --column Seq --name-column Name --rows S001 S002 ... --directions 3 --lengths 24 \
    --require TTATACATCTA --require-pos junction --forbid-preset restriction nicking \
    --scaffold M13mp18.fasta --jobs 8 --seed 1 --output handles.csv --matrix-out offtarget_matrix.csv

# per-row control via a CSV (motif, position, Tm target, GC window, any Params field ...)
handledesign design staples.csv --column Seq --name-column Name --spec examples/example_spec.csv --output out.csv

# vet sequences you already have (no design)
handledesign qc mylib.csv --column Extension --name-column Name --output qc.csv
```

Python API:

```python
from handledesign import Designer, ExtSpec, Params
spec = ExtSpec(index=0, row=0, name="S001", handle="ACGT...", direction="3", length=22,
               require="TTATACATCTA", require_pos="junction")
spec.validate()
res = Designer([spec], {"S001": "ACGT..."}, ["S001"], Params(), seed=1).run()
print(res.results[0].ext)
```

## Terminology

*handle table* = your input sequences (e.g. staples). *extension* = the part this tool designs;
`direction 3` gives `handle + extension`, `direction 5` gives `extension + handle`.
*anti-handle* = reverse complement of the extension, the strand that binds it.

## The cross-talk model

For extensions *i* and *j* two things can go wrong:

1. **complementary run** - extension *i* pairs with extension *j* (handles stick to each other);
2. **identical (shared) run** - the anti-handle of *i* pairs with extension *j*.

Screening for (1) only - as simple complementarity filters do - leaves (2) open: in a set of 200
extensions made that way we measured pairs sharing up to 12 identical nt. Both are limited here
(by k-mer rules during generation, by pair dG for selection and optimisation, and by exact
re-measurement in the report). The same applies to the handle table (`--check-handles`).

The run limits default to `auto`: the k-mer space is finite, so the limit relaxes as the library
grows (>= 5 nt, as the original script, for small libraries; ~7 nt for ~100 x 20-mers). Override with
`--max-ext-shared-run`, `--max-ext-complement-run`, `--max-handle-*`.

## Output columns

`row, name, handle, direction, extension, full_sequence, anti_handle, status, qc_pass, qc_notes`, then:
length, gc, tm_C (extension:anti-handle duplex), target_dG, homopolymer, junction_run, frac_A/C/G/T,
hairpin_stem, self_comp_run, hairpin_dG(+anti), homodimer_dG(+anti), full_hairpin_ddG (hairpin of
handle+extension minus hairpin of the handle alone), max_shared_run_vs_ext / max_complement_run_vs_ext (+partner),
min_hamming_vs_ext, worst_pair_dG (+partner, "(self)" = homodimer), selectivity_gap (worst off-target minus intended dG,
larger is better), handle_*_run (+partner), scaffold_longest_run / scaffold_worst_dG / scaffold_mode, motif_present.

`qc_notes` lists **every** failed check for the final sequence. `status` is `ok`, `fixed` (you supplied the
full template) or `FAILED` (with the most frequent rejection reasons - the first thing to relax).
Exit code 2 if any extension failed.

## Main options

| what | flag | default |
|---|---|---|
| allowed bases (e.g. 3-letter code) | `--alphabet` | ACGT |
| GC window / target | `--gc-min/--gc-max` or `--gc-target/--gc-tol` | 0.35-0.65 |
| longest single-base run (also across the junction) | `--max-homopolymer` | 3 |
| per-base fraction | `--min-base-fraction/--max-base-fraction` | 0.10 / 0.40 (0.55 for 3 letters) |
| forbidden motifs, both strands | `--forbid`, `--forbid-preset restriction nicking` | none |
| hairpin / homodimer dG floor (ext and anti-handle) | `--hairpin-dg-min`, `--homodimer-dg-min` | -2.0 / -8.0 kcal/mol |
| fast stem / self-complement filters | `--max-hairpin-stem`, `--max-self-comp-run` | 4 / 4 |
| hairpin the extension may add to the handle | `--full-hairpin-ddg-min` | -2.0 |
| Tm window | `--tm-target`, `--tm-tol` | off / 2 C |
| cross-talk run limits | `--max-ext-*-run`, `--max-handle-*-run` | auto |
| Hamming distance (also to reverse complements) | `--min-hamming` | 0 |
| hard cap on any off-target pair | `--pair-dg-min` | off (just minimised) |
| libraries already in use | `--existing FILE` | - |
| scaffold | `--scaffold FASTA`, `--scaffold-max-run`, `--scaffold-dg-min`, `--scaffold-linear` | run < 10 nt, dG >= -16 |
| conditions | `--temp --na --mg --strand-conc` | 25 C, 50 mM, 12.5 mM, 1 uM |
| effort | `--pool-eval`, `--optimize-rounds`, `--jobs`, `--seed` | 8, 200, 1, 0 |

Per-row overrides of any `Params` field go in the `--spec` CSV.

### Required motifs

`--require MOTIF --require-pos start|end|junction|distal|any|<offset>` (offsets count from the 5' end of the
extension). `junction` is the end touching the handle, `distal` the free end. A motif may break the
homopolymer / composition / hairpin rules by itself; those checks are then waived *for what the motif forces*
(everything else is still enforced). If rows share the same motif, k-mers inside it are not counted as cross-talk
and those pairs are excluded from the pair-dG objective (they necessarily interact).

## Back-ends and caveats - please read

* Energies are in kcal/mol at `--temp`, and are **not comparable between back-ends**. Default thresholds were
  calibrated on random 15-25-mers with **primer3** (25 C, 50 mM Na+, 12.5 mM Mg2+). If you change back-end,
  temperature or salt, look at the distribution in your `qc` output and adjust the thresholds.
* `primer3`: fast; hairpin/homodimer limited to 60 nt (longer sequences, e.g. a full staple, silently use ViennaRNA
  or the fallback for that one check). `vienna`: DNA parameters (Mathews 2004), Mg2+ converted to an equivalent
  monovalent concentration. `nn`: perfect helices only - a smoke-test fallback, not for real designs.
* **`nupack` is experimental**: written against NUPACK 4's documented API but never run in this repository's CI.
  Check a few values against NUPACK yourself first.
* Everything is *equilibrium secondary-structure thermodynamics of isolated strands*. Not modelled: kinetics,
  steric/electrostatic effects at the origami surface, linker flexibility, staple-staple interactions beyond what you
  put in the handle table, mispairing across multiple strands at once.
* No scaffold sequence is bundled; supply a FASTA (M13mp18 is available from NEB, tilibit, and ships with
  scadnano/nuad). Only the strands in your FASTA are screened - if you use p8064 or a custom scaffold, give that.
* Candidate generation is random, so a very tight constraint set can fail; the failure message names the checks that
  rejected most candidates.

## Performance

Measured in a 2-core sandbox: 96 x 20-nt extensions against 120 x 32-nt handles and a 7.2 kb scaffold,
all constraints on: 69 s with 1 process, 45 s with 2. Cost grows faster than linearly with the number of
extensions (pairwise dG).

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q          # ~10 s
```

Includes regression tests for the problems found in the original prototype (crash on blank rows, junction
homopolymers, missing shared-k-mer screening) and an independent brute-force verification of generated designs.

## Related tools

* NUPACK (nupack.org) - ensemble-defect sequence design for arbitrary target structures.
* nuad (github.com/UC-Davis-molecular-computing/nuad) - a Python library for writing your own constraint-based designer, with NUPACK/ViennaRNA and M13 helpers.
* seqwalk (Gowri, Sheng & Yin, *Nat. Comput. Sci.* 2024) - very large orthogonal libraries using sequence-symmetry minimisation, which does not model thermodynamics explicitly.

`handledesign` is narrower than these: it is specialised for "extend these existing oligos with a vetted
handle" and reports an auditable QC table.

## License

MIT (add your name to `LICENSE`).
