# AuxARG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25533134.svg)](https://doi.org/10.5281/zenodo.25533134)

**AuxARG** is a zero-dependency, pure-Rust (`std` only, zero external crates, zero C/C++ FFI) Bayesian Ancestral Recombination Graph (ARG) inference engine designed for scalable full-topology posterior sampling (`n = 200` to `n = 2,000+` haplotypes on standard workstations).

## Key Algorithmic & Systems Features

1. **PBWT Bernoulli Auxiliary-Set Gibbs-MH (`--pbwt-k`, `--pbwt-a`, `--p-bern`)**:
   - Reduces per-step initialization and shallow-cut threading state space from $O(n)$ to $O(K + |R|)$ by combining a deterministic PBWT haplotype neighborhood core $S_0$ with a $\gamma$-independent Bernoulli random auxiliary set $R \subseteq \mathcal{B}_{\mathrm{valid}} \setminus S_0$.
   - Enforces strict allowed-set invariance (`allow_set = S_0 ∪ R`, zero out-of-set transitions) with an exact Metropolis–Hastings correction $p_{\mathrm{eff}}^{|\gamma \cap \mathcal{O}| - |\gamma' \cap \mathcal{O}|}$ preserving detailed balance with respect to the unpruned, unrescaled fixed-bin BSP+TSP kernel.
2. **Event-Coalesced Forward Stepping (`--coalesced`, `--max-snps-per-step 2`)**:
   - Analytically coalesces monomorphic / low-SNP intervals between active ARG recombination breakpoints, delivering a `~3.3×` pure algorithmic speedup across both initialization and MCMC while cutting peak RAM by `~2.5×` with `<0.1%` posterior mean distortion.
3. **Production-Ready Genomics I/O (Zero External Dependencies)**:
   - Native pure-Rust `kastore` v1.0 / `tskit 1.0` `.trees` binary writer (`--out-trees`), verified bit-exact with `tskit 1.0.4` and directly compatible with downstream tools such as `CLUES2`.
   - Piecewise recombination maps (`-map`, supporting HapMap/Relate 3-column, SHAPEIT 3-column, 4-column, and 2-column formats).
   - Symmetric missing-genotype masking/marginalization (`.`, `./.`, `.|.`) across both query and already-threaded leaves.
   - Zero-dependency `stdin` VCF streaming (`-vcf -`), supporting direct piping from `gzip -dc` or `bcftools view`.
   - Built-in multi-chain (`--chains`) and multi-window (`--window-bp`) `std::thread::scope` parallelism, burn-in (`--burnin`), and Gelman–Rubin split-$\hat{R}$ / multi-chain ESS diagnostics.

## Build & Test

Requires only a standard Rust toolchain (`rustc >= 1.86`, `edition = 2021`). Zero external crates are downloaded.

```bash
cargo test
cargo build --release
```

The compiled standalone binary is at `target/release/auxarg`.

## Quick Start

### 1. Multi-chain posterior inference with a HapMap recombination map
```bash
./target/release/auxarg \
  -vcf input.vcf \
  -map genetic_map.map \
  -r 1.2e-8 -m 1.25e-8 -Ne 10000 \
  -start 0 -end 1000000 \
  -n 25 -thin 40 --burnin 5 \
  --pbwt-k 48 --pbwt-a 20 --coalesced \
  --chains 4 --threads 4 \
  --out-trees output_prefix \
  -seed 42
```

### 2. Streaming compressed `.vcf.gz` via `stdin` (`-vcf -`)
```bash
gzip -dc cohort.vcf.gz | ./target/release/auxarg \
  -vcf - -map genetic_map.map \
  -r 1.2e-8 -m 1.25e-8 -Ne 10000 \
  -start 0 -end 1000000 \
  -n 25 -thin 40 --burnin 5 \
  --pbwt-k 48 --pbwt-a 20 --coalesced \
  --chains 4 --threads 4 \
  --out-trees output_prefix
```

### 3. Strict unrescaled stationary mode (`--no-rescale`)
```bash
./target/release/auxarg \
  -vcf input.vcf -r 1.2e-8 -m 1.2e-8 -Ne 10000 \
  -start 0 -end 1000000 \
  -n 40 -thin 40 --burnin 10 \
  --pbwt-k 48 --pbwt-a 20 --fixed-bins \
  -hmm_epsilon 0.0 --no-rescale \
  --chains 4 --threads 4
```

## Key CLI Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `-vcf <path\|->` | required | Phased diploid VCF file path, or `-` to read from `stdin` |
| `-map <path>` | optional | Piecewise genetic recombination map (HapMap/Relate/SHAPEIT) |
| `-Ne <f64>` | `10000.0` | Reference diploid effective population size |
| `-m <f64>` / `-r <f64>` | `1.2e-8` | Per-bp per-generation mutation / fallback recombination rate |
| `-start <f64>` / `-end <f64>` | `0` / `1e6` | Genomic interval `[start, end)` |
| `-n <usize>` / `-thin <usize>` | `10` / `10` | Total MCMC iterations per chain & thinning interval |
| `--burnin <usize>` | `0` | Burn-in draws discarded per chain (applies to both TMRCA diagnostics and `--out-trees` prefix exports) |
| `--full` | default | Exact unpruned full-tree BSP (enabled unless a `--pbwt-*` / `--p-bern` flag is passed) |
| `--pbwt-k <usize>` / `--pbwt-a <usize>` | opt-in (`48` / `20`) | Enable PBWT auxiliary-set mode; haplotype neighborhood size & top ancient branches ($A_{\mathrm{anc}}$) |
| `--p-bern <f64>` | opt-in (`0.02`) | Enable PBWT auxiliary-set mode; floor for $\gamma$-independent Bernoulli auxiliary-set rate |
| `-hmm_epsilon <f64>` | `0.1` | BSP forward-probability pruning floor (`0.0` disables pruning for strict detailed balance) |
| `--coalesced` / `--fixed-bins` | `--fixed-bins` | Toggle event-coalesced stepping vs fixed bins |
| `--max-snps-per-step <usize>` | `2` | Maximum SNPs per coalesced forward step |
| `--no-rescale` | off | Disable periodic quantile rescaling (`Scaler`) |
| `--no-simd` | off | Force scalar inner loops (for algorithmic ablations) |
| `--chains <usize>` / `--threads <usize>` | `1` / `1` | Independent MCMC chains & worker threads |
| `--window-bp <f64>` | `0` | Split region into parallel genomic windows of width `window-bp` |
| `--out-trees <prefix\|file.trees>` | optional | Export native `tskit 1.0` `.trees` post-burn-in ensemble (or final tree if `.trees`) |
| `-seed <u64>` | `42` | Deterministic PRNG seed |
| `-h` / `--help`, `-V` / `--version` | — | Print CLI usage or version and exit |

## Source Data

Source Data CSV files underlying Figures 1–4 of the manuscript are archived in [`source_data/`](source_data/):
- `source_data/Source_Data_Fig1_Ablation_Scaling.csv`
- `source_data/Source_Data_Fig2_Parity_Demographies_CI.csv`
- `source_data/Source_Data_Fig3_Robustness_Noise_Switch.csv`
- `source_data/Source_Data_Fig4_1000G_CLUES2.csv`

## Docker Reproducibility Verification

Because `Cargo.toml` has an empty `[dependencies]` table, building and testing inside Docker requires zero external crates:

```bash
docker build -t auxarg:1.0.0 .
docker run --rm auxarg:1.0.0 --help
```

## Citation

If you use AuxARG in academic work, please cite:

- Liu, J. *Exact Bernoulli auxiliary-set MCMC enables scalable full-topology Bayesian ancestral recombination graph inference* (2026). Code: `https://github.com/offbybit/auxarg` (Zenodo DOI: `10.5281/zenodo.25533134`).

## License

Released under the MIT License (`LICENSE-MIT`).
