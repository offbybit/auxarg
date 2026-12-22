mod arg;
mod bsp;
mod coal;
mod emission;
mod eval;
mod pbwt;
mod rate_map;
mod rng;
mod sampler;
mod scaler;
mod tskit_writer;
mod tsp;
mod vcf;

use std::env;
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eval::{compute_convergence_diagnostics, score_tmrca_samples, write_tmrca_bin, TruthData};
use pbwt::BidirectionalPbwt;
use rate_map::RateMap;
use sampler::{Sampler, SamplerConfig, SamplerStats};
use tskit_writer::write_tskit_trees;
use vcf::VcfData;

fn get_peak_rss_mb() -> f64 {
    if let Ok(content) = std::fs::read_to_string("/proc/self/status") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> &'a str {
    if *i + 1 >= args.len() {
        eprintln!("Error: missing value for argument {}", flag);
        process::exit(1);
    }
    *i += 1;
    &args[*i]
}

fn export_trees_for_iter(
    arg: &arg::Arg,
    out_trees: &str,
    coord_offset: f64,
    iter: usize,
    burnin: usize,
    num_iters: usize,
    chain_opt: Option<usize>,
    win_opt: Option<usize>,
) {
    if out_trees.is_empty() {
        return;
    }
    let is_final_only = out_trees.ends_with(".trees");
    if is_final_only && iter + 1 != num_iters {
        return;
    }
    if !is_final_only && iter < burnin {
        return;
    }
    let path = if is_final_only {
        let stem = out_trees.trim_end_matches(".trees");
        match (win_opt, chain_opt) {
            (None, None) => out_trees.to_string(),
            (None, Some(c)) => format!("{}_c{}.trees", stem, c),
            (Some(w), None) => format!("{}_w{}.trees", stem, w),
            (Some(w), Some(c)) => format!("{}_w{}_c{}.trees", stem, w, c),
        }
    } else {
        match (win_opt, chain_opt) {
            (None, None) => format!("{}_iter{}.trees", out_trees, iter),
            (None, Some(c)) => format!("{}_c{}_iter{}.trees", out_trees, c, iter),
            (Some(w), None) => format!("{}_w{}_iter{}.trees", out_trees, w, iter),
            (Some(w), Some(c)) => format!("{}_w{}_c{}_iter{}.trees", out_trees, w, c, iter),
        }
    };
    if let Err(e) = write_tskit_trees(arg, &path, coord_offset) {
        eprintln!("Error writing tskit .trees file {}: {}", path, e);
        process::exit(1);
    }
}

struct ChainResult {
    samples: Vec<Vec<f64>>,
    stats: SamplerStats,
    n_nodes: usize,
    n_recombs: usize,
    init_s: f64,
    mcmc_s: f64,
}

struct WindowResult {
    eval_indices: Vec<usize>,
    samples: Vec<Vec<f64>>, // (chains * num_iters) x (eval_indices.len() * n_pairs)
    stats: SamplerStats,
    n_nodes: usize,
    n_recombs: usize,
    pbwt_s: f64,
    init_s: f64,
    mcmc_s: f64,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut vcf_path = String::new();
    let mut map_path = String::new();
    let mut truth_path = String::new();
    let mut out_path = String::new();
    let mut out_trees = String::new();
    let mut diploid_ne = 10000.0_f64;
    let mut recomb_rate = 1.2e-8_f64;
    let mut mut_rate = 1.2e-8_f64;
    let mut start_pos = 0.0_f64;
    let mut end_pos = 1_000_000.0_f64;
    let mut num_iters = 10usize;
    let mut thin = 10usize;
    let mut polar = 0.5_f64;
    let mut penalty = 0.01_f64;
    let mut bsp_c = 0.1_f64;
    let mut tsp_q = 0.05_f64;
    let mut seed = 42u64;

    // PBWT auxiliary-set and event-coalesced stepping options (default = exact full-tree baseline unless toggled)
    let mut use_pbwt = false;
    let mut pbwt_k = 48usize;
    let mut pbwt_a = 20usize;
    let mut p_bern = 0.02_f64;
    let mut pbwt_refresh_bp = 10000.0_f64;
    let mut coalesced = false;
    let mut max_step_bp = 200.0_f64;
    let mut use_simd = true;
    let mut thin_scale = 1.0_f64;

    // Terminal-leaf sweep and parallelism options
    let mut leaf_sweep_frac = 0.0_f64;
    let mut leaf_moves_per_iter = 0usize;
    let mut chains = 1usize;
    let mut threads = 1usize;
    let mut window_bp = 0.0_f64;

    // Coalescing cap, quantile rescaling, and burn-in options
    let mut max_snps_per_step = 2usize;
    let mut do_rescale = true;
    let mut burnin = 0usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-vcf" => {
                vcf_path = next_arg(&args, &mut i, "-vcf").to_string();
            }
            "-map" => {
                map_path = next_arg(&args, &mut i, "-map").to_string();
            }
            "-truth" => {
                truth_path = next_arg(&args, &mut i, "-truth").to_string();
            }
            "-out" => {
                out_path = next_arg(&args, &mut i, "-out").to_string();
            }
            "--out-trees" => {
                out_trees = next_arg(&args, &mut i, "--out-trees").to_string();
            }
            "-Ne" => {
                diploid_ne = next_arg(&args, &mut i, "-Ne").parse().expect("invalid -Ne");
            }
            "-r" => {
                recomb_rate = next_arg(&args, &mut i, "-r").parse().expect("invalid -r");
            }
            "-m" => {
                mut_rate = next_arg(&args, &mut i, "-m").parse().expect("invalid -m");
            }
            "-start" => {
                start_pos = next_arg(&args, &mut i, "-start").parse().expect("invalid -start");
            }
            "-end" => {
                end_pos = next_arg(&args, &mut i, "-end").parse().expect("invalid -end");
            }
            "-n" => {
                num_iters = next_arg(&args, &mut i, "-n").parse().expect("invalid -n");
            }
            "-thin" => {
                thin = next_arg(&args, &mut i, "-thin").parse().expect("invalid -thin");
            }
            "--thin-scale" => {
                thin_scale = next_arg(&args, &mut i, "--thin-scale").parse().expect("invalid --thin-scale");
            }
            "-polar" => {
                polar = next_arg(&args, &mut i, "-polar").parse().expect("invalid -polar");
            }
            "-penalty" => {
                penalty = next_arg(&args, &mut i, "-penalty").parse().expect("invalid -penalty");
            }
            "-hmm_epsilon" => {
                bsp_c = next_arg(&args, &mut i, "-hmm_epsilon").parse().expect("invalid -hmm_epsilon");
            }
            "-psmc_bins" => {
                let bins: f64 = next_arg(&args, &mut i, "-psmc_bins").parse().expect("invalid -psmc_bins");
                if !(bins > 0.0 && bins.is_finite()) {
                    eprintln!("Error: -psmc_bins must be a finite positive number");
                    process::exit(1);
                }
                tsp_q = 1.0 / bins;
            }
            "-seed" => {
                seed = next_arg(&args, &mut i, "-seed").parse().expect("invalid -seed");
            }
            "--full" => {
                use_pbwt = false;
            }
            "--pbwt-k" => {
                pbwt_k = next_arg(&args, &mut i, "--pbwt-k").parse().expect("invalid --pbwt-k");
                use_pbwt = true;
            }
            "--pbwt-a" => {
                pbwt_a = next_arg(&args, &mut i, "--pbwt-a").parse().expect("invalid --pbwt-a");
                use_pbwt = true;
            }
            "--p-bern" => {
                p_bern = next_arg(&args, &mut i, "--p-bern").parse().expect("invalid --p-bern");
                use_pbwt = true;
            }
            "--pbwt-refresh" => {
                pbwt_refresh_bp = next_arg(&args, &mut i, "--pbwt-refresh").parse().expect("invalid --pbwt-refresh");
                use_pbwt = true;
            }
            "--fixed-bins" => {
                coalesced = false;
            }
            "--coalesced" => {
                coalesced = true;
            }
            "--max-step-bp" => {
                max_step_bp = next_arg(&args, &mut i, "--max-step-bp").parse().expect("invalid --max-step-bp");
            }
            "--no-simd" => {
                use_simd = false;
            }
            "--leaf-sweep-frac" => {
                leaf_sweep_frac = next_arg(&args, &mut i, "--leaf-sweep-frac").parse().expect("invalid --leaf-sweep-frac");
            }
            "--leaf-moves" => {
                leaf_moves_per_iter = next_arg(&args, &mut i, "--leaf-moves").parse().expect("invalid --leaf-moves");
            }
            "--chains" => {
                chains = next_arg(&args, &mut i, "--chains").parse().expect("invalid --chains");
                if chains == 0 {
                    chains = 1;
                }
            }
            "--threads" => {
                threads = next_arg(&args, &mut i, "--threads").parse().expect("invalid --threads");
                if threads == 0 {
                    threads = 1;
                }
            }
            "--window-bp" => {
                window_bp = next_arg(&args, &mut i, "--window-bp").parse().expect("invalid --window-bp");
            }
            "--max-snps-per-step" => {
                max_snps_per_step = next_arg(&args, &mut i, "--max-snps-per-step").parse().expect("invalid --max-snps-per-step");
            }
            "--no-rescale" => {
                do_rescale = false;
            }
            "--burnin" => {
                burnin = next_arg(&args, &mut i, "--burnin").parse().expect("invalid --burnin");
            }
            "-h" | "--help" => {
                println!(
                    "AuxARG v{} — Zero-dependency pure-Rust Bayesian ARG MCMC engine\n\nUsage: {} -vcf <file.vcf|-> [-map <genetic_map.txt>] [-truth <truth.json>] [-out <samples.bin>] [--out-trees <path|prefix>] [-Ne 10000] [-r 1.2e-8] [-m 1.2e-8] [-start 0] [-end 1000000] [-n 10] [--burnin 0] [-thin 10] [-hmm_epsilon 0.1] [--full | --pbwt-k 48 --pbwt-a 20 --p-bern 0.02 --pbwt-refresh 10000] [--fixed-bins | --coalesced --max-step-bp 200 --max-snps-per-step 2] [--leaf-sweep-frac 0.0 | --leaf-moves 0] [--chains 1] [--threads 1] [--window-bp 0] [--no-rescale] [--no-simd] [-seed 42]",
                    env!("CARGO_PKG_VERSION"),
                    args[0]
                );
                process::exit(0);
            }
            "-V" | "--version" => {
                println!("auxarg {}", env!("CARGO_PKG_VERSION"));
                process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                process::exit(1);
            }
        }
        i += 1;
    }

    if vcf_path.is_empty() {
        eprintln!(
            "Usage: {} -vcf <file.vcf|-> [-map <genetic_map.txt>] [-truth <truth.json>] [-out <samples.bin>] [--out-trees <path|prefix>] [-Ne 10000] [-r 1.2e-8] [-m 1.2e-8] [-start 0] [-end 1000000] [-n 10] [--burnin 0] [-thin 10] [-hmm_epsilon 0.1] [--full | --pbwt-k 48 --pbwt-a 20 --p-bern 0.02 --pbwt-refresh 10000] [--fixed-bins | --coalesced --max-step-bp 200 --max-snps-per-step 2] [--leaf-sweep-frac 0.0 | --leaf-moves 0] [--chains 1] [--threads 1] [--window-bp 0] [--no-rescale] [--no-simd] [-seed 42]",
            args[0]
        );
        process::exit(1);
    }

    if end_pos <= start_pos {
        eprintln!(
            "Error: -end ({}) must be strictly greater than -start ({})",
            end_pos, start_pos
        );
        process::exit(1);
    }

    if burnin >= num_iters {
        eprintln!(
            "Error: --burnin ({}) must be strictly less than -n ({})",
            burnin, num_iters
        );
        process::exit(1);
    }

    let eff_thin = ((thin as f64) * thin_scale).round().max(1.0) as usize;
    let t_total = Instant::now();

    let t0 = Instant::now();
    let vcf = VcfData::load_diploid(&vcf_path, start_pos, end_pos).unwrap_or_else(|e| {
        eprintln!("Error loading VCF: {}", e);
        process::exit(1);
    });
    let vcf_s = t0.elapsed().as_secs_f64();

    let truth = if !truth_path.is_empty() {
        Some(TruthData::load(&truth_path).unwrap_or_else(|e| {
            eprintln!("Error loading truth JSON: {}", e);
            process::exit(1);
        }))
    } else {
        None
    };

    let rate_map = if !map_path.is_empty() {
        Some(
            RateMap::load(&map_path, start_pos, recomb_rate).unwrap_or_else(|e| {
                eprintln!("Error loading genetic map: {}", e);
                process::exit(1);
            }),
        )
    } else {
        None
    };

    let base_cfg = SamplerConfig {
        diploid_ne,
        recomb_rate_bp: recomb_rate,
        mut_rate_bp: mut_rate,
        sequence_length: end_pos - start_pos,
        bsp_c,
        tsp_q,
        penalty,
        polar,
        seed,
        use_pbwt,
        pbwt_k,
        pbwt_a,
        p_bern,
        pbwt_refresh_bp,
        coalesced,
        max_step_bp,
        max_snps_per_step,
        use_simd,
        leaf_sweep_frac,
        leaf_moves_per_iter,
        do_rescale,
        rate_map,
    };

    // =========================================================================
    // Mode 1: Multi-Window Chromosome Parallelism (--window-bp)
    // =========================================================================
    if window_bp > 0.0 && (end_pos - start_pos) > window_bp {
        let mut windows: Vec<(f64, f64)> = Vec::new();
        let mut ws = start_pos;
        while ws < end_pos {
            let we = (ws + window_bp).min(end_pos);
            windows.push((ws, we));
            ws = we;
        }
        let n_windows = windows.len();
        let n_workers = n_windows.min(threads.max(1));
        let next_win = AtomicUsize::new(0);
        let results: Mutex<Vec<Option<WindowResult>>> =
            Mutex::new((0..n_windows).map(|_| None).collect());

        std::thread::scope(|scope| {
            for _ in 0..n_workers {
                scope.spawn(|| loop {
                    let w_idx = next_win.fetch_add(1, Ordering::Relaxed);
                    if w_idx >= n_windows {
                        break;
                    }
                    let (w_start, w_end) = windows[w_idx];
                    let w_vcf = vcf.slice_window(w_start - start_pos, w_end - start_pos);

                    let tp = Instant::now();
                    let w_pbwt = Arc::new(BidirectionalPbwt::build(
                        &w_vcf,
                        BidirectionalPbwt::DEFAULT_STRIDE,
                    ));
                    let pbwt_s = tp.elapsed().as_secs_f64();

                    let (eval_indices, local_eval_pos) = if let Some(ref tr) = truth {
                        let mut idxs = Vec::new();
                        let mut lpos = Vec::new();
                        for (pi, &ep) in tr.eval_pos.iter().enumerate() {
                            let in_win = if w_idx + 1 == n_windows {
                                ep >= w_start && ep <= w_end
                            } else {
                                ep >= w_start && ep < w_end
                            };
                            if in_win {
                                idxs.push(pi);
                                lpos.push((ep - w_start).clamp(0.0, w_end - w_start));
                            }
                        }
                        (idxs, lpos)
                    } else {
                        (Vec::new(), Vec::new())
                    };

                    let kept_per_chain = num_iters - burnin;
                    let mut w_samples: Vec<Vec<f64>> = Vec::with_capacity(chains * kept_per_chain);
                    let mut w_stats = SamplerStats::default();
                    let mut w_nodes = 0usize;
                    let mut w_recombs = 0usize;
                    let mut init_s = 0.0_f64;
                    let mut mcmc_s = 0.0_f64;

                    for c in 0..chains {
                        let mut w_cfg = base_cfg.clone();
                        w_cfg.sequence_length = w_end - w_start;
                        w_cfg.rate_map = base_cfg
                            .rate_map
                            .as_ref()
                            .map(|m| m.shift(w_start - start_pos));
                        w_cfg.seed = seed
                            .wrapping_add((w_idx as u64).wrapping_mul(100003))
                            .wrapping_add(c as u64);
                        let mut sampler = Sampler::new(w_cfg, &w_vcf, Arc::clone(&w_pbwt));

                        let ti = Instant::now();
                        sampler.iterative_start();
                        init_s += ti.elapsed().as_secs_f64();

                        let tm = Instant::now();
                        let chain_opt = if chains > 1 { Some(c) } else { None };
                        let s_rows = sampler.internal_sample_with_hook(
                            num_iters,
                            eff_thin,
                            if !local_eval_pos.is_empty() {
                                Some(local_eval_pos.as_slice())
                            } else {
                                None
                            },
                            truth.as_ref().map(|t| t.pairs.as_slice()),
                            |iter, arg| {
                                export_trees_for_iter(
                                    arg,
                                    &out_trees,
                                    w_start,
                                    iter,
                                    burnin,
                                    num_iters,
                                    chain_opt,
                                    Some(w_idx),
                                );
                            },
                        );
                        mcmc_s += tm.elapsed().as_secs_f64();

                        w_samples.extend(s_rows.into_iter().skip(burnin));
                        w_stats.merge(&sampler.stats);
                        w_nodes += sampler.arg.num_active_nodes();
                        w_recombs += sampler.arg.num_recombinations();
                    }

                    let mut guard = results.lock().unwrap();
                    guard[w_idx] = Some(WindowResult {
                        eval_indices,
                        samples: w_samples,
                        stats: w_stats,
                        n_nodes: w_nodes,
                        n_recombs: w_recombs,
                        pbwt_s,
                        init_s,
                        mcmc_s,
                    });
                });
            }
        });

        let results = results.into_inner().unwrap();
        let mut agg_stats = SamplerStats::default();
        let mut tot_nodes = 0usize;
        let mut tot_recombs = 0usize;
        let mut sum_pbwt_s = 0.0_f64;
        let mut sum_init_s = 0.0_f64;
        let mut sum_mcmc_s = 0.0_f64;

        let n_rows = chains * (num_iters - burnin);
        let mut full_samples: Vec<Vec<f64>> = if let Some(ref tr) = truth {
            vec![vec![0.0_f64; tr.eval_pos.len() * tr.pairs.len()]; n_rows]
        } else {
            Vec::new()
        };

        for res_opt in results {
            let res = res_opt.unwrap();
            agg_stats.merge(&res.stats);
            tot_nodes += res.n_nodes;
            tot_recombs += res.n_recombs;
            sum_pbwt_s += res.pbwt_s;
            sum_init_s += res.init_s;
            sum_mcmc_s += res.mcmc_s;

            if let Some(ref tr) = truth {
                let n_pairs = tr.pairs.len();
                if !res.eval_indices.is_empty() {
                    for (r_idx, row) in res.samples.iter().enumerate() {
                        for (loc_i, &glob_pi) in res.eval_indices.iter().enumerate() {
                            let src_off = loc_i * n_pairs;
                            let dst_off = glob_pi * n_pairs;
                            full_samples[r_idx][dst_off..dst_off + n_pairs]
                                .copy_from_slice(&row[src_off..src_off + n_pairs]);
                        }
                    }
                }
            }
        }

        let total_s = t_total.elapsed().as_secs_f64();
        let rss_mb = get_peak_rss_mb();
        let total_mb = (end_pos - start_pos) / 1e6;
        let throughput_mb_per_min = if total_s > 0.0 {
            total_mb / (total_s / 60.0)
        } else {
            0.0
        };

        if !out_path.is_empty() && !full_samples.is_empty() {
            if let Err(e) = write_tmrca_bin(&out_path, &full_samples) {
                eprintln!("Error writing output binary: {}", e);
                process::exit(1);
            }
        }

        if let Some(ref tr) = truth {
            let m = score_tmrca_samples(&full_samples, &tr.truth_flat);
            let diag = if chains >= 2 {
                let kept_per_chain = num_iters - burnin;
                let per_chain: Vec<Vec<Vec<f64>>> = (0..chains)
                    .map(|c| {
                        full_samples[c * kept_per_chain..(c + 1) * kept_per_chain].to_vec()
                    })
                    .collect();
                compute_convergence_diagnostics(&per_chain)
            } else {
                None
            };
            let diag_suffix = if let Some(d) = diag {
                format!(
                    ", \"split_rhat_median\": {:.4}, \"split_rhat_q95\": {:.4}, \"ess_median\": {:.2}",
                    d.split_rhat_median, d.split_rhat_q95, d.ess_median
                )
            } else {
                String::new()
            };
            println!(
                "{{\"n_haps\": {}, \"n_sites\": {}, \"n_windows\": {}, \"chains\": {}, \"threads\": {}, \"burnin\": {}, \"total_mb\": {:.4}, \"vcf_s\": {:.4}, \"pbwt_s\": {:.4}, \"init_s\": {:.4}, \"mcmc_s\": {:.4}, \"total_s\": {:.4}, \"throughput_mb_per_min\": {:.4}, \"rss_mb\": {:.2}, \"n_nodes\": {}, \"n_recombs\": {}, \"mcmc_pruned_calls\": {}, \"mcmc_full_calls\": {}, \"mcmc_k_out_zero\": {}, \"mcmc_accepts\": {}, \"mcmc_total\": {}, \"leaf_mcmc_calls\": {}, \"leaf_mcmc_accepts\": {}, \"leaf_mcmc_k_out_zero\": {}, \"bsp_mean_dim_init\": {:.2}, \"bsp_mean_dim_mcmc\": {:.2}, \"pearson_r_log10\": {:.4}, \"spearman_rho\": {:.4}, \"rmse_log10\": {:.4}, \"bias_log10\": {:.4}, \"ci95_coverage\": {:.4}{}}}",
                vcf.n_haps,
                vcf.n_sites(),
                n_windows,
                chains,
                n_workers,
                burnin,
                total_mb,
                vcf_s,
                sum_pbwt_s,
                sum_init_s,
                sum_mcmc_s,
                total_s,
                throughput_mb_per_min,
                rss_mb,
                tot_nodes,
                tot_recombs,
                agg_stats.mcmc_pruned_calls,
                agg_stats.mcmc_full_calls,
                agg_stats.mcmc_k_out_zero,
                agg_stats.mcmc_accepts,
                agg_stats.mcmc_total,
                agg_stats.leaf_mcmc_calls,
                agg_stats.leaf_mcmc_accepts,
                agg_stats.leaf_mcmc_k_out_zero,
                agg_stats.bsp_mean_dim_init(),
                agg_stats.bsp_mean_dim_mcmc(),
                m.pearson_r_log10,
                m.spearman_rho,
                m.rmse_log10,
                m.bias_log10,
                m.ci95_coverage,
                diag_suffix
            );
        } else {
            println!(
                "{{\"n_haps\": {}, \"n_sites\": {}, \"n_windows\": {}, \"chains\": {}, \"threads\": {}, \"burnin\": {}, \"total_mb\": {:.4}, \"vcf_s\": {:.4}, \"pbwt_s\": {:.4}, \"init_s\": {:.4}, \"mcmc_s\": {:.4}, \"total_s\": {:.4}, \"throughput_mb_per_min\": {:.4}, \"rss_mb\": {:.2}, \"n_nodes\": {}, \"n_recombs\": {}, \"mcmc_pruned_calls\": {}, \"mcmc_full_calls\": {}, \"mcmc_k_out_zero\": {}, \"mcmc_accepts\": {}, \"mcmc_total\": {}, \"leaf_mcmc_calls\": {}, \"leaf_mcmc_accepts\": {}, \"leaf_mcmc_k_out_zero\": {}, \"bsp_mean_dim_init\": {:.2}, \"bsp_mean_dim_mcmc\": {:.2}}}",
                vcf.n_haps,
                vcf.n_sites(),
                n_windows,
                chains,
                n_workers,
                burnin,
                total_mb,
                vcf_s,
                sum_pbwt_s,
                sum_init_s,
                sum_mcmc_s,
                total_s,
                throughput_mb_per_min,
                rss_mb,
                tot_nodes,
                tot_recombs,
                agg_stats.mcmc_pruned_calls,
                agg_stats.mcmc_full_calls,
                agg_stats.mcmc_k_out_zero,
                agg_stats.mcmc_accepts,
                agg_stats.mcmc_total,
                agg_stats.leaf_mcmc_calls,
                agg_stats.leaf_mcmc_accepts,
                agg_stats.leaf_mcmc_k_out_zero,
                agg_stats.bsp_mean_dim_init(),
                agg_stats.bsp_mean_dim_mcmc()
            );
        }
        return;
    }

    // =========================================================================
    // Mode 2 & 3: Single-Window (1 or Multi-Chain)
    // =========================================================================
    let t_pbwt = Instant::now();
    let pbwt = Arc::new(BidirectionalPbwt::build(
        &vcf,
        BidirectionalPbwt::DEFAULT_STRIDE,
    ));
    let pbwt_s = t_pbwt.elapsed().as_secs_f64();

    if chains > 1 {
        let n_workers = chains.min(threads.max(1));
        let next_chain = AtomicUsize::new(0);
        let chain_results: Mutex<Vec<Option<ChainResult>>> =
            Mutex::new((0..chains).map(|_| None).collect());

        std::thread::scope(|scope| {
            for _ in 0..n_workers {
                scope.spawn(|| loop {
                    let c = next_chain.fetch_add(1, Ordering::Relaxed);
                    if c >= chains {
                        break;
                    }
                    let mut cfg = base_cfg.clone();
                    cfg.seed = seed.wrapping_add(c as u64);
                    let mut sampler = Sampler::new(cfg, &vcf, Arc::clone(&pbwt));

                    let ti = Instant::now();
                    sampler.iterative_start();
                    let init_s = ti.elapsed().as_secs_f64();

                    let tm = Instant::now();
                    let samples = sampler.internal_sample_with_hook(
                        num_iters,
                        eff_thin,
                        truth.as_ref().map(|t| t.eval_pos.as_slice()),
                        truth.as_ref().map(|t| t.pairs.as_slice()),
                        |iter, arg| {
                            export_trees_for_iter(
                                arg,
                                &out_trees,
                                start_pos,
                                iter,
                                burnin,
                                num_iters,
                                Some(c),
                                None,
                            );
                        },
                    );
                    let mcmc_s = tm.elapsed().as_secs_f64();

                    let mut guard = chain_results.lock().unwrap();
                    guard[c] = Some(ChainResult {
                        samples: samples.into_iter().skip(burnin).collect(),
                        stats: sampler.stats,
                        n_nodes: sampler.arg.num_active_nodes(),
                        n_recombs: sampler.arg.num_recombinations(),
                        init_s,
                        mcmc_s,
                    });
                });
            }
        });

        let chain_results = chain_results.into_inner().unwrap();
        let mut per_chain_samples: Vec<Vec<Vec<f64>>> = Vec::with_capacity(chains);
        let mut pooled_samples: Vec<Vec<f64>> = Vec::with_capacity(chains * (num_iters - burnin));
        let mut agg_stats = SamplerStats::default();
        let mut tot_nodes = 0usize;
        let mut tot_recombs = 0usize;
        let mut max_init_s = 0.0_f64;
        let mut max_mcmc_s = 0.0_f64;

        for cr_opt in chain_results {
            let cr = cr_opt.unwrap();
            per_chain_samples.push(cr.samples);
            agg_stats.merge(&cr.stats);
            tot_nodes += cr.n_nodes;
            tot_recombs += cr.n_recombs;
            max_init_s = max_init_s.max(cr.init_s);
            max_mcmc_s = max_mcmc_s.max(cr.mcmc_s);
        }

        let diag = if truth.is_some() && chains >= 2 {
            compute_convergence_diagnostics(&per_chain_samples)
        } else {
            None
        };
        for chain_rows in per_chain_samples {
            pooled_samples.extend(chain_rows);
        }

        let total_s = t_total.elapsed().as_secs_f64();
        let rss_mb = get_peak_rss_mb();

        if !out_path.is_empty() && !pooled_samples.is_empty() {
            if let Err(e) = write_tmrca_bin(&out_path, &pooled_samples) {
                eprintln!("Error writing output binary: {}", e);
                process::exit(1);
            }
        }

        if let Some(ref tr) = truth {
            let m = score_tmrca_samples(&pooled_samples, &tr.truth_flat);
            let diag_suffix = if let Some(d) = diag {
                format!(
                    ", \"split_rhat_median\": {:.4}, \"split_rhat_q95\": {:.4}, \"ess_median\": {:.2}",
                    d.split_rhat_median, d.split_rhat_q95, d.ess_median
                )
            } else {
                String::new()
            };
            println!(
                "{{\"n_haps\": {}, \"n_sites\": {}, \"chains\": {}, \"threads\": {}, \"burnin\": {}, \"vcf_s\": {:.4}, \"pbwt_s\": {:.4}, \"init_s\": {:.4}, \"mcmc_s\": {:.4}, \"total_s\": {:.4}, \"rss_mb\": {:.2}, \"n_nodes\": {}, \"n_recombs\": {}, \"mcmc_pruned_calls\": {}, \"mcmc_full_calls\": {}, \"mcmc_k_out_zero\": {}, \"mcmc_accepts\": {}, \"mcmc_total\": {}, \"leaf_mcmc_calls\": {}, \"leaf_mcmc_accepts\": {}, \"leaf_mcmc_k_out_zero\": {}, \"bsp_mean_dim_init\": {:.2}, \"bsp_mean_dim_mcmc\": {:.2}, \"pearson_r_log10\": {:.4}, \"spearman_rho\": {:.4}, \"rmse_log10\": {:.4}, \"bias_log10\": {:.4}, \"ci95_coverage\": {:.4}{}}}",
                vcf.n_haps,
                vcf.n_sites(),
                chains,
                n_workers,
                burnin,
                vcf_s,
                pbwt_s,
                max_init_s,
                max_mcmc_s,
                total_s,
                rss_mb,
                tot_nodes / chains,
                tot_recombs / chains,
                agg_stats.mcmc_pruned_calls,
                agg_stats.mcmc_full_calls,
                agg_stats.mcmc_k_out_zero,
                agg_stats.mcmc_accepts,
                agg_stats.mcmc_total,
                agg_stats.leaf_mcmc_calls,
                agg_stats.leaf_mcmc_accepts,
                agg_stats.leaf_mcmc_k_out_zero,
                agg_stats.bsp_mean_dim_init(),
                agg_stats.bsp_mean_dim_mcmc(),
                m.pearson_r_log10,
                m.spearman_rho,
                m.rmse_log10,
                m.bias_log10,
                m.ci95_coverage,
                diag_suffix
            );
        } else {
            println!(
                "{{\"n_haps\": {}, \"n_sites\": {}, \"chains\": {}, \"threads\": {}, \"burnin\": {}, \"vcf_s\": {:.4}, \"pbwt_s\": {:.4}, \"init_s\": {:.4}, \"mcmc_s\": {:.4}, \"total_s\": {:.4}, \"rss_mb\": {:.2}, \"n_nodes\": {}, \"n_recombs\": {}, \"mcmc_pruned_calls\": {}, \"mcmc_full_calls\": {}, \"mcmc_k_out_zero\": {}, \"mcmc_accepts\": {}, \"mcmc_total\": {}, \"leaf_mcmc_calls\": {}, \"leaf_mcmc_accepts\": {}, \"leaf_mcmc_k_out_zero\": {}, \"bsp_mean_dim_init\": {:.2}, \"bsp_mean_dim_mcmc\": {:.2}}}",
                vcf.n_haps,
                vcf.n_sites(),
                chains,
                n_workers,
                burnin,
                vcf_s,
                pbwt_s,
                max_init_s,
                max_mcmc_s,
                total_s,
                rss_mb,
                tot_nodes / chains,
                tot_recombs / chains,
                agg_stats.mcmc_pruned_calls,
                agg_stats.mcmc_full_calls,
                agg_stats.mcmc_k_out_zero,
                agg_stats.mcmc_accepts,
                agg_stats.mcmc_total,
                agg_stats.leaf_mcmc_calls,
                agg_stats.leaf_mcmc_accepts,
                agg_stats.leaf_mcmc_k_out_zero,
                agg_stats.bsp_mean_dim_init(),
                agg_stats.bsp_mean_dim_mcmc()
            );
        }
        return;
    }

    // Single chain, single window
    let mut sampler = Sampler::new(base_cfg, &vcf, pbwt);

    let t_init = Instant::now();
    sampler.iterative_start();
    let init_s = t_init.elapsed().as_secs_f64();

    let t_mcmc = Instant::now();
    let raw_samples = sampler.internal_sample_with_hook(
        num_iters,
        eff_thin,
        truth.as_ref().map(|t| t.eval_pos.as_slice()),
        truth.as_ref().map(|t| t.pairs.as_slice()),
        |iter, arg| {
            export_trees_for_iter(arg, &out_trees, start_pos, iter, burnin, num_iters, None, None);
        },
    );
    let samples: Vec<Vec<f64>> = raw_samples.into_iter().skip(burnin).collect();
    let mcmc_s = t_mcmc.elapsed().as_secs_f64();
    let total_s = t_total.elapsed().as_secs_f64();
    let rss_mb = get_peak_rss_mb();

    if !out_path.is_empty() && !samples.is_empty() {
        if let Err(e) = write_tmrca_bin(&out_path, &samples) {
            eprintln!("Error writing output binary: {}", e);
            process::exit(1);
        }
    }

    let n_nodes = sampler.arg.num_active_nodes();
    let n_recombs = sampler.arg.num_recombinations();
    let st = &sampler.stats;

    if let Some(ref tr) = truth {
        let m = score_tmrca_samples(&samples, &tr.truth_flat);
        println!(
            "{{\"n_haps\": {}, \"n_sites\": {}, \"burnin\": {}, \"vcf_s\": {:.4}, \"pbwt_s\": {:.4}, \"init_s\": {:.4}, \"mcmc_s\": {:.4}, \"total_s\": {:.4}, \"rss_mb\": {:.2}, \"n_nodes\": {}, \"n_recombs\": {}, \"mcmc_pruned_calls\": {}, \"mcmc_full_calls\": {}, \"mcmc_k_out_zero\": {}, \"mcmc_accepts\": {}, \"mcmc_total\": {}, \"leaf_mcmc_calls\": {}, \"leaf_mcmc_accepts\": {}, \"leaf_mcmc_k_out_zero\": {}, \"bsp_mean_dim_init\": {:.2}, \"bsp_mean_dim_mcmc\": {:.2}, \"pearson_r_log10\": {:.4}, \"spearman_rho\": {:.4}, \"rmse_log10\": {:.4}, \"bias_log10\": {:.4}, \"ci95_coverage\": {:.4}}}",
            vcf.n_haps,
            vcf.n_sites(),
            burnin,
            vcf_s,
            pbwt_s,
            init_s,
            mcmc_s,
            total_s,
            rss_mb,
            n_nodes,
            n_recombs,
            st.mcmc_pruned_calls,
            st.mcmc_full_calls,
            st.mcmc_k_out_zero,
            st.mcmc_accepts,
            st.mcmc_total,
            st.leaf_mcmc_calls,
            st.leaf_mcmc_accepts,
            st.leaf_mcmc_k_out_zero,
            st.bsp_mean_dim_init(),
            st.bsp_mean_dim_mcmc(),
            m.pearson_r_log10,
            m.spearman_rho,
            m.rmse_log10,
            m.bias_log10,
            m.ci95_coverage
        );
    } else {
        println!(
            "{{\"n_haps\": {}, \"n_sites\": {}, \"burnin\": {}, \"vcf_s\": {:.4}, \"pbwt_s\": {:.4}, \"init_s\": {:.4}, \"mcmc_s\": {:.4}, \"total_s\": {:.4}, \"rss_mb\": {:.2}, \"n_nodes\": {}, \"n_recombs\": {}, \"mcmc_pruned_calls\": {}, \"mcmc_full_calls\": {}, \"mcmc_k_out_zero\": {}, \"mcmc_accepts\": {}, \"mcmc_total\": {}, \"leaf_mcmc_calls\": {}, \"leaf_mcmc_accepts\": {}, \"leaf_mcmc_k_out_zero\": {}, \"bsp_mean_dim_init\": {:.2}, \"bsp_mean_dim_mcmc\": {:.2}}}",
            vcf.n_haps,
            vcf.n_sites(),
            burnin,
            vcf_s,
            pbwt_s,
            init_s,
            mcmc_s,
            total_s,
            rss_mb,
            n_nodes,
            n_recombs,
            st.mcmc_pruned_calls,
            st.mcmc_full_calls,
            st.mcmc_k_out_zero,
            st.mcmc_accepts,
            st.mcmc_total,
            st.leaf_mcmc_calls,
            st.leaf_mcmc_accepts,
            st.leaf_mcmc_k_out_zero,
            st.bsp_mean_dim_init(),
            st.bsp_mean_dim_mcmc()
        );
    }
}
