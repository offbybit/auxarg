use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

/// Parsed ground truth from `bench_n*_truth.json`.
#[derive(Clone, Debug)]
pub struct TruthData {
    pub eval_pos: Vec<f64>,
    pub pairs: Vec<(usize, usize)>,
    pub truth_flat: Vec<f64>, // length = eval_pos.len() * pairs.len()
}

#[derive(Clone, Debug)]
pub struct EvalMetrics {
    pub pearson_r_log10: f64,
    pub spearman_rho: f64,
    pub rmse_log10: f64,
    pub bias_log10: f64,
    pub ci95_coverage: f64,
}

#[derive(Clone, Debug)]
pub struct ConvergenceDiagnostics {
    pub split_rhat_median: f64,
    pub split_rhat_q95: f64,
    pub ess_median: f64,
}

impl TruthData {
    /// Zero-dependency parser for `bench_n*_truth.json` (`eval_pos`, `pairs`, `truth_coal_t`).
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut s = String::new();
        File::open(path.as_ref())
            .map_err(|e| format!("Failed to open truth JSON {:?}: {}", path.as_ref(), e))?
            .read_to_string(&mut s)
            .map_err(|e| format!("Failed to read truth JSON: {}", e))?;

        let eval_pos = extract_f64_array(&s, "\"eval_pos\"")?;
        let pairs_flat = extract_nested_usize_pairs(&s, "\"pairs\"")?;
        let truth_flat = extract_nested_f64_flat(&s, "\"truth_coal_t\"")?;

        if truth_flat.len() != eval_pos.len() * pairs_flat.len() {
            return Err(format!(
                "truth_coal_t len {} != eval_pos({}) * pairs({})",
                truth_flat.len(),
                eval_pos.len(),
                pairs_flat.len()
            ));
        }

        Ok(Self {
            eval_pos,
            pairs: pairs_flat,
            truth_flat,
        })
    }
}

fn find_array_slice<'a>(json: &'a str, key: &str) -> Result<&'a str, String> {
    let pos = json
        .find(key)
        .ok_or_else(|| format!("Key {} not found in truth JSON", key))?;
    let rest = &json[pos + key.len()..];
    let start = rest
        .find('[')
        .ok_or_else(|| format!("Opening '[' not found for {}", key))?;
    let bytes = rest.as_bytes();
    let mut depth = 0i32;
    for i in start..bytes.len() {
        match bytes[i] {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(&rest[start..=i]);
                }
            }
            _ => {}
        }
    }
    Err(format!("Unclosed array for {}", key))
}

fn extract_f64_array(json: &str, key: &str) -> Result<Vec<f64>, String> {
    let slice = find_array_slice(json, key)?;
    let inner = &slice[1..slice.len() - 1];
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            let v: f64 = t
                .parse()
                .map_err(|e| format!("Invalid f64 '{}' in {}: {}", t, key, e))?;
            out.push(v);
        }
    }
    Ok(out)
}

fn extract_nested_usize_pairs(json: &str, key: &str) -> Result<Vec<(usize, usize)>, String> {
    let slice = find_array_slice(json, key)?;
    let mut out = Vec::new();
    let mut nums = Vec::new();
    let mut cur = String::new();
    for ch in slice.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            let v: usize = cur.parse().map_err(|e| format!("Invalid usize: {}", e))?;
            nums.push(v);
            cur.clear();
        }
    }
    for chunk in nums.chunks_exact(2) {
        out.push((chunk[0], chunk[1]));
    }
    Ok(out)
}

fn extract_nested_f64_flat(json: &str, key: &str) -> Result<Vec<f64>, String> {
    let slice = find_array_slice(json, key)?;
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in slice.chars() {
        if ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == '+' || ch == 'e' || ch == 'E' {
            cur.push(ch);
        } else if !cur.is_empty() {
            let v: f64 = cur
                .parse()
                .map_err(|e| format!("Invalid f64 '{}': {}", cur, e))?;
            out.push(v);
            cur.clear();
        }
    }
    Ok(out)
}

fn rankdata(arr: &[f64]) -> Vec<f64> {
    let n = arr.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| arr[a].total_cmp(&arr[b]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && arr[idx[j]] == arr[idx[i]] {
            j += 1;
        }
        let r = 0.5 * ((i + j - 1) as f64) + 1.0;
        for k in i..j {
            ranks[idx[k]] = r;
        }
        i = j;
    }
    ranks
}

fn pearson_r(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx = 0.0;
    let mut dy = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let da = a - mx;
        let db = b - my;
        num += da * db;
        dx += da * da;
        dy += db * db;
    }
    num / (dx.sqrt() * dy.sqrt()).max(1e-30)
}

pub fn score_tmrca_samples(samples: &[Vec<f64>], truth_flat: &[f64]) -> EvalMetrics {
    let eps = 1e-4_f64;
    let ns = samples.len();
    let m = truth_flat.len();
    let mut post_mean = vec![0.0; m];
    let mut cov95 = 0usize;
    let mut vals = vec![0.0; ns];

    for j in 0..m {
        for s in 0..ns {
            vals[s] = samples[s][j];
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        post_mean[j] = vals.iter().sum::<f64>() / (ns as f64);
        let lo_i = ((0.025 * (ns as f64)).floor() as isize).max(0) as usize;
        let hi_i = (((0.975 * (ns as f64)).ceil() as isize) - 1)
            .clamp(0, (ns as isize) - 1) as usize;
        if vals[lo_i] <= truth_flat[j] && truth_flat[j] <= vals[hi_i] {
            cov95 += 1;
        }
    }

    let lt: Vec<f64> = truth_flat.iter().map(|&v| v.max(eps).log10()).collect();
    let lp: Vec<f64> = post_mean.iter().map(|&v| v.max(eps).log10()).collect();
    let r = pearson_r(&lt, &lp);
    let rho = pearson_r(&rankdata(truth_flat), &rankdata(&post_mean));
    let mut sq = 0.0;
    let mut bias = 0.0;
    for (&p, &t) in lp.iter().zip(lt.iter()) {
        let d = p - t;
        sq += d * d;
        bias += d;
    }
    let rmse = (sq / (m as f64)).sqrt();
    bias /= m as f64;

    EvalMetrics {
        pearson_r_log10: r,
        spearman_rho: rho,
        rmse_log10: rmse,
        bias_log10: bias,
        ci95_coverage: (cov95 as f64) / (m as f64),
    }
}

/// Write binary TMRCA samples: `i32 n_samples, i32 n_vals, f64[n_samples * n_vals]` (little-endian).
pub fn write_tmrca_bin<P: AsRef<Path>>(path: P, samples: &[Vec<f64>]) -> Result<(), String> {
    let f = File::create(path.as_ref())
        .map_err(|e| format!("Failed to create {:?}: {}", path.as_ref(), e))?;
    let mut w = BufWriter::new(f);
    let ns = samples.len() as i32;
    let nv = samples.first().map_or(0, |r| r.len()) as i32;
    w.write_all(&ns.to_le_bytes())
        .map_err(|e| format!("Write error: {}", e))?;
    w.write_all(&nv.to_le_bytes())
        .map_err(|e| format!("Write error: {}", e))?;
    for row in samples {
        for &v in row {
            w.write_all(&v.to_le_bytes())
                .map_err(|e| format!("Write error: {}", e))?;
        }
    }
    w.flush().map_err(|e| format!("Flush error: {}", e))
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/// Compute Gelman-Rubin split-Rhat and multi-chain autocorrelation ESS across evaluated TMRCA
/// coordinates (on the `log10(val.max(1e-4))` scale).
///
/// `chains_samples` has shape `[n_chains][n_post_burnin_iters][n_eval_vals]`.
/// Returns `None` if `n_chains < 2`, `n_post_burnin_iters < 4`, or `n_eval_vals == 0`.
pub fn compute_convergence_diagnostics(
    chains_samples: &[Vec<Vec<f64>>],
) -> Option<ConvergenceDiagnostics> {
    let n_chains = chains_samples.len();
    if n_chains < 2 {
        return None;
    }
    let n_iters = chains_samples.iter().map(|c| c.len()).min().unwrap_or(0);
    if n_iters < 4 {
        return None;
    }
    let m = n_iters / 2;
    let n_eval_vals = chains_samples[0].first()?.len();
    if n_eval_vals == 0 {
        return None;
    }
    for chain in chains_samples {
        for row in chain.iter().take(2 * m) {
            if row.len() < n_eval_vals {
                return None;
            }
        }
    }

    let n_split = 2 * n_chains;
    let total_draws = (n_split * m) as f64;
    let n_coords = n_eval_vals.min(2000);
    let eps = 1e-4_f64;

    let mut rhats = Vec::with_capacity(n_coords);
    let mut esses = Vec::with_capacity(n_coords);
    let mut centered = vec![vec![0.0_f64; m]; n_split];
    let mut means = vec![0.0_f64; n_split];

    for idx in 0..n_coords {
        let j = if n_eval_vals <= 2000 {
            idx
        } else {
            idx * n_eval_vals / 2000
        };

        let mut w = 0.0_f64;
        let mut grand_mean = 0.0_f64;
        for c in 0..n_chains {
            for half in 0..2 {
                let s = 2 * c + half;
                let offset = half * m;
                let mut sum = 0.0_f64;
                for t in 0..m {
                    let v = chains_samples[c][offset + t][j].max(eps).log10();
                    centered[s][t] = v;
                    sum += v;
                }
                let mean = sum / (m as f64);
                means[s] = mean;
                grand_mean += mean;
                let mut sq = 0.0_f64;
                for t in 0..m {
                    let d = centered[s][t] - mean;
                    centered[s][t] = d;
                    sq += d * d;
                }
                w += sq / ((m - 1) as f64);
            }
        }
        w /= n_split as f64;
        grand_mean /= n_split as f64;

        let mut b_over_m = 0.0_f64;
        for &mu in &means {
            let d = mu - grand_mean;
            b_over_m += d * d;
        }
        b_over_m /= (n_split - 1) as f64;

        let var_hat = (((m - 1) as f64) / (m as f64)) * w + b_over_m;
        if w <= 1e-18 || var_hat <= 1e-18 {
            rhats.push(1.0);
            esses.push(total_draws);
            continue;
        }

        let rhat = (var_hat / w).sqrt();
        rhats.push(rhat);

        let compute_rho = |lag: usize| -> f64 {
            let mut mean_autocov = 0.0_f64;
            for s in 0..n_split {
                let row = &centered[s];
                let mut acc = 0.0_f64;
                for t in 0..(m - lag) {
                    acc += row[t] * row[t + lag];
                }
                mean_autocov += acc / (m as f64);
            }
            mean_autocov /= n_split as f64;
            1.0 - (w - mean_autocov) / var_hat
        };

        let mut rho_sum = 0.0_f64;
        let mut k = 1usize;
        while k < m {
            let rho1 = compute_rho(k);
            let rho2 = if k + 1 < m { compute_rho(k + 1) } else { 0.0 };
            if rho1 + rho2 < 0.0 {
                break;
            }
            rho_sum += rho1 + rho2;
            k += 2;
        }
        let ess = (total_draws / (1.0 + 2.0 * rho_sum)).clamp(1.0, total_draws);
        esses.push(ess);
    }

    rhats.sort_by(|a, b| a.total_cmp(b));
    esses.sort_by(|a, b| a.total_cmp(b));

    Some(ConvergenceDiagnostics {
        split_rhat_median: quantile_sorted(&rhats, 0.50),
        split_rhat_q95: quantile_sorted(&rhats, 0.95),
        ess_median: quantile_sorted(&esses, 0.50),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_convergence_diagnostics_iid_and_shifted() {
        let mut rng = Rng::new(2026);
        let n_chains = 4usize;
        let n_iters = 200usize;
        let n_coords = 50usize;

        // 1. Independent i.i.d. chains around the same distribution -> split_rhat ≈ 1.0, high ESS
        let mut iid_chains = vec![vec![vec![0.0_f64; n_coords]; n_iters]; n_chains];
        for c in 0..n_chains {
            for t in 0..n_iters {
                for j in 0..n_coords {
                    // Uniform log10-scale draws in [1.0, 3.0] -> values in [10, 1000]
                    let u = 1.0 + 2.0 * rng.uniform();
                    iid_chains[c][t][j] = 10.0_f64.powf(u);
                }
            }
        }
        let diag_iid = compute_convergence_diagnostics(&iid_chains)
            .expect("expected Some diagnostics for i.i.d. chains");
        assert!(
            (diag_iid.split_rhat_median - 1.0).abs() < 0.05,
            "i.i.d. split_rhat_median = {}",
            diag_iid.split_rhat_median
        );
        assert!(
            diag_iid.split_rhat_q95 < 1.08,
            "i.i.d. split_rhat_q95 = {}",
            diag_iid.split_rhat_q95
        );
        assert!(
            diag_iid.ess_median > 300.0,
            "i.i.d. ess_median = {}",
            diag_iid.ess_median
        );

        // 2. Shifted non-converged chains -> split_rhat > 1.5
        let mut shifted_chains = vec![vec![vec![0.0_f64; n_coords]; n_iters]; n_chains];
        for c in 0..n_chains {
            let shift = (c as f64) * 1.5;
            for t in 0..n_iters {
                for j in 0..n_coords {
                    let u = shift + 0.2 * rng.uniform();
                    shifted_chains[c][t][j] = 10.0_f64.powf(u);
                }
            }
        }
        let diag_shifted = compute_convergence_diagnostics(&shifted_chains)
            .expect("expected Some diagnostics for shifted chains");
        assert!(
            diag_shifted.split_rhat_median > 1.5,
            "shifted split_rhat_median = {}",
            diag_shifted.split_rhat_median
        );
        assert!(
            diag_shifted.split_rhat_q95 > 1.5,
            "shifted split_rhat_q95 = {}",
            diag_shifted.split_rhat_q95
        );
    }
}
