use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Piecewise-linear genetic recombination map (supports HapMap/Relate 3-col,
/// SHAPEIT 3-col, PLINK 4-col, and 2-col `pos cM` formats).
#[derive(Clone, Debug)]
pub struct RateMap {
    pub pos: Vec<f64>,        // relative to start_pos, strictly increasing
    pub cum_morgan: Vec<f64>, // cumulative genetic distance in Morgans (cM / 100.0)
    pub fallback_rate: f64,   // per-bp per-gen recombination rate outside map bounds
}

impl RateMap {
    /// Constant per-bp per-generation recombination rate (zero-cost fast path).
    pub fn constant(rate_bp: f64) -> Self {
        Self {
            pos: Vec::new(),
            cum_morgan: Vec::new(),
            fallback_rate: rate_bp,
        }
    }

    /// Load a genetic map from disk, shifting physical positions by `-start_pos`.
    /// Auto-detects:
    /// - HapMap / Relate 3-col: `Position(bp) Rate(cM/Mb) Map(cM)`
    /// - SHAPEIT 3-col: `pos chr cM`
    /// - 4-col: `chr pos rate cM`
    /// - 2-col: `pos cM`
    pub fn load<P: AsRef<Path>>(
        path: P,
        start_pos: f64,
        fallback_rate: f64,
    ) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open genetic map {:?}: {}", path.as_ref(), e))?;
        let reader = BufReader::with_capacity(1 << 20, file);

        let mut pos_col: Option<usize> = None;
        let mut cm_col: Option<usize> = None;
        let mut pos = Vec::new();
        let mut cum_morgan = Vec::new();

        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| format!("IO error reading genetic map: {}", e))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split_whitespace().collect();
            if cols.len() < 2 {
                continue;
            }

            // Detect header on first non-empty line if first column is not numeric
            if pos_col.is_none() {
                let first_is_num = cols[0].parse::<f64>().is_ok();
                if !first_is_num {
                    let lower: Vec<String> = cols.iter().map(|s| s.to_ascii_lowercase()).collect();
                    if cols.len() == 2 {
                        pos_col = Some(0);
                        cm_col = Some(1);
                    } else if cols.len() >= 4
                        && (lower[0].contains("chr") || lower[1].contains("pos"))
                    {
                        pos_col = Some(1);
                        cm_col = Some(cols.len() - 1);
                    } else {
                        // Both HapMap (`Position.bp. Rate.cM.Mb. Map.cM.`) and
                        // SHAPEIT (`pos chr cM`) have physical pos in col 0 and cM in col 2.
                        pos_col = Some(0);
                        cm_col = Some(2);
                    }
                    continue;
                } else {
                    if cols.len() == 2 {
                        pos_col = Some(0);
                        cm_col = Some(1);
                    } else if cols.len() == 3 {
                        pos_col = Some(0);
                        cm_col = Some(2);
                    } else {
                        // 4+ columns without header: assume `chr pos rate cM` if col 0 is not strictly increasing pos,
                        // otherwise `pos rate cM ...`
                        pos_col = Some(1);
                        cm_col = Some(cols.len() - 1);
                    }
                }
            }

            let pc = pos_col.unwrap();
            let cc = cm_col.unwrap();
            if cols.len() <= pc || cols.len() <= cc {
                return Err(format!(
                    "Genetic map line {} has too few columns ({})",
                    line_no + 1,
                    cols.len()
                ));
            }
            let p_bp: f64 = cols[pc].parse().map_err(|e| {
                format!(
                    "Invalid physical position '{}' at line {}: {}",
                    cols[pc],
                    line_no + 1,
                    e
                )
            })?;
            let cm: f64 = cols[cc].parse().map_err(|e| {
                format!(
                    "Invalid genetic map cM '{}' at line {}: {}",
                    cols[cc],
                    line_no + 1,
                    e
                )
            })?;

            let rel_pos = p_bp - start_pos;
            let morgans = cm / 100.0;
            if let Some(&last_p) = pos.last() {
                if rel_pos <= last_p {
                    // Deduplicate equal positions by taking the latest monotonic cM
                    if (rel_pos - last_p).abs() <= 1e-9 {
                        if let Some(last_m) = cum_morgan.last_mut() {
                            if morgans > *last_m {
                                *last_m = morgans;
                            }
                        }
                    }
                    continue;
                }
            }
            let m_clamped = cum_morgan
                .last()
                .map_or(morgans, |&prev_m| morgans.max(prev_m));
            pos.push(rel_pos);
            cum_morgan.push(m_clamped);
        }

        Ok(Self {
            pos,
            cum_morgan,
            fallback_rate,
        })
    }

    /// Shift map coordinates by `-delta` (for multi-window slicing).
    pub fn shift(&self, delta: f64) -> Self {
        Self {
            pos: self.pos.iter().map(|&p| p - delta).collect(),
            cum_morgan: self.cum_morgan.clone(),
            fallback_rate: self.fallback_rate,
        }
    }

    /// Cumulative genetic position in Morgans at relative physical coordinate `x`.
    #[inline]
    pub fn morgan_at(&self, x: f64) -> f64 {
        if self.pos.is_empty() {
            return x * self.fallback_rate;
        }
        let first_p = self.pos[0];
        if x <= first_p {
            return self.cum_morgan[0] + (x - first_p) * self.fallback_rate;
        }
        let last = self.pos.len() - 1;
        let last_p = self.pos[last];
        if x >= last_p {
            return self.cum_morgan[last] + (x - last_p) * self.fallback_rate;
        }
        let idx = self.pos.partition_point(|&p| p <= x);
        let x0 = self.pos[idx - 1];
        let x1 = self.pos[idx];
        let frac = (x - x0) / (x1 - x0);
        self.cum_morgan[idx - 1] + frac * (self.cum_morgan[idx] - self.cum_morgan[idx - 1])
    }

    /// Integrated population-scaled recombination rate `ne * (M(x1) - M(x0))`,
    /// where `ne = 2 * diploid_Ne`.
    #[inline]
    pub fn integrated_rho(&self, x0: f64, x1: f64, ne: f64) -> f64 {
        let dm = self.morgan_at(x1) - self.morgan_at(x0);
        let floor = 1e-12 * (x1 - x0).max(0.0);
        ne * dm.max(floor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbwt::BidirectionalPbwt;
    use crate::sampler::{Sampler, SamplerConfig};
    use crate::vcf::VcfData;
    use std::io::Write;
    use std::sync::Arc;

    #[test]
    fn test_rate_map_hotspot_interpolation() {
        // Create a temporary 3-column HapMap-style map with a 100x hotspot in [5000, 6000]
        // Background rate = 1 cM/Mb = 1e-8 M/bp; Hotspot rate = 100 cM/Mb = 1e-6 M/bp
        let tmp_path = std::env::temp_dir().join("auxarg_test_hotspot_map.txt");
        {
            let mut f = File::create(&tmp_path).expect("create temp map");
            writeln!(f, "Position.bp. Rate.cM.Mb. Map.cM.").unwrap();
            writeln!(f, "1000 1.0 0.001").unwrap();
            writeln!(f, "5000 100.0 0.005").unwrap(); // +4000 bp @ 1 cM/Mb = +0.004 cM
            writeln!(f, "6000 1.0 0.105").unwrap(); // +1000 bp @ 100 cM/Mb = +0.100 cM
            writeln!(f, "10000 1.0 0.109").unwrap(); // +4000 bp @ 1 cM/Mb = +0.004 cM
        }

        let ne = 20_000.0; // 2 * diploid_Ne
        let fallback = 1e-8;
        let rm = RateMap::load(&tmp_path, 0.0, fallback).expect("load map");
        let _ = std::fs::remove_file(&tmp_path);

        // 1. Inside background [2000, 4000]: 2000 bp * 1e-8 * 20000 = 0.4
        let rho_bg = rm.integrated_rho(2000.0, 4000.0, ne);
        assert!(
            (rho_bg - 0.4).abs() < 1e-10,
            "bg rho expected 0.4, got {}",
            rho_bg
        );

        // 2. Inside 100x hotspot [5200, 5700]: 500 bp * 1e-6 * 20000 = 10.0
        let rho_hot = rm.integrated_rho(5200.0, 5700.0, ne);
        assert!(
            (rho_hot - 10.0).abs() < 1e-10,
            "hotspot rho expected 10.0, got {}",
            rho_hot
        );

        // 3. Spanning left boundary [0, 2000]: 1000 bp fallback (1e-8) + 1000 bp map (1e-8) = 0.4
        let rho_left = rm.integrated_rho(0.0, 2000.0, ne);
        assert!(
            (rho_left - 0.4).abs() < 1e-10,
            "left boundary rho expected 0.4, got {}",
            rho_left
        );

        // 4. Spanning hotspot boundary [4500, 6500]: 500*1e-8 + 1000*1e-6 + 500*1e-8 = 1.01e-3 M -> *20000 = 20.2
        let rho_cross = rm.integrated_rho(4500.0, 6500.0, ne);
        assert!(
            (rho_cross - 20.2).abs() < 1e-9,
            "cross hotspot rho expected 20.2, got {}",
            rho_cross
        );

        // 5. Beyond right boundary [10000, 12000]: 2000 bp * fallback(1e-8) * 20000 = 0.4
        let rho_right = rm.integrated_rho(10000.0, 12000.0, ne);
        assert!(
            (rho_right - 0.4).abs() < 1e-10,
            "right boundary rho expected 0.4, got {}",
            rho_right
        );

        // 6. Smoke run Sampler with hotspot map in both coalesced and fixed-bins modes
        let n_haps = 8;
        let site_pos = vec![1500.0, 3500.0, 5500.0, 7500.0, 9500.0];
        let site_carriers = vec![
            vec![0, 1, 2],
            vec![0, 1, 3],
            vec![4, 5, 6],
            vec![2, 3, 7],
            vec![1, 5, 6],
        ];
        let mut hap_sites = vec![Vec::new(); n_haps];
        for (si, cs) in site_carriers.iter().enumerate() {
            for &h in cs {
                hap_sites[h as usize].push(si as u32);
            }
        }
        let vcf = VcfData {
            n_haps,
            site_pos,
            site_carriers,
            hap_sites,
            site_missing: vec![Vec::new(); 5],
            hap_missing: vec![Vec::new(); n_haps],
            removed_mutations: 0,
        };
        let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, 4));
        for &coalesced in &[false, true] {
            let cfg = SamplerConfig {
                diploid_ne: 10_000.0,
                recomb_rate_bp: fallback,
                mut_rate_bp: 1.2e-8,
                sequence_length: 12_000.0,
                bsp_c: 0.1,
                tsp_q: 0.05,
                penalty: 0.01,
                polar: 0.5,
                seed: 123,
                use_pbwt: false,
                pbwt_k: 4,
                pbwt_a: 2,
                p_bern: 0.05,
                pbwt_refresh_bp: 5000.0,
                coalesced,
                max_step_bp: 200.0,
                max_snps_per_step: 2,
                use_simd: true,
                leaf_sweep_frac: 0.0,
                leaf_moves_per_iter: 0,
                do_rescale: false,
                rate_map: Some(rm.clone()),
            };
            let mut sampler = Sampler::new(cfg, &vcf, Arc::clone(&pbwt));
            sampler.iterative_start();
            let eval_pos = vec![2000.0, 5500.0, 9000.0];
            let pairs = vec![(0, 1), (2, 4), (5, 7)];
            let samples = sampler.internal_sample(3, 2, Some(&eval_pos), Some(&pairs));
            assert_eq!(samples.len(), 3);
            for row in &samples {
                for &v in row {
                    assert!(v.is_finite() && v > 0.0);
                }
            }
        }
    }
}
