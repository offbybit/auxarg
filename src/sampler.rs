use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use crate::arg::{Arg, Branch, NodeId, OrdF64, Tree, NO_NODE, ROOT_NODE};
use crate::bsp::ApproxBsp;
use crate::emission::PolarEmission;
use crate::pbwt::{BidirectionalPbwt, PbwtScratch};
use crate::rate_map::RateMap;
use crate::rng::Rng;
use crate::scaler::Scaler;
use crate::tsp::Tsp;
use crate::vcf::VcfData;

#[derive(Clone, Debug)]
pub struct SamplerConfig {
    pub diploid_ne: f64,
    pub recomb_rate_bp: f64,
    pub mut_rate_bp: f64,
    pub sequence_length: f64,
    pub bsp_c: f64,
    pub tsp_q: f64,
    pub penalty: f64,
    pub polar: f64,
    pub seed: u64,
    // PBWT auxiliary-set and event-coalesced stepping options
    pub use_pbwt: bool,
    pub pbwt_k: usize,
    pub pbwt_a: usize,
    pub p_bern: f64,
    pub pbwt_refresh_bp: f64,
    pub coalesced: bool,
    pub max_step_bp: f64,
    pub max_snps_per_step: usize,
    pub use_simd: bool,
    // Terminal-leaf sweep options
    pub leaf_sweep_frac: f64,
    pub leaf_moves_per_iter: usize,
    // Quantile rescaling and recombination map options
    pub do_rescale: bool,
    pub rate_map: Option<RateMap>,
}

#[derive(Clone, Debug, Default)]
pub struct SamplerStats {
    pub mcmc_pruned_calls: usize,
    pub mcmc_full_calls: usize,
    pub mcmc_k_out_zero: usize,
    pub mcmc_accepts: usize,
    pub mcmc_total: usize,
    pub leaf_mcmc_calls: usize,
    pub leaf_mcmc_accepts: usize,
    pub leaf_mcmc_k_out_zero: usize,
    pub bsp_dim_sum_init: u64,
    pub bsp_steps_init: u64,
    pub bsp_dim_sum_mcmc: u64,
    pub bsp_steps_mcmc: u64,
}

impl SamplerStats {
    pub fn merge(&mut self, other: &SamplerStats) {
        self.mcmc_pruned_calls += other.mcmc_pruned_calls;
        self.mcmc_full_calls += other.mcmc_full_calls;
        self.mcmc_k_out_zero += other.mcmc_k_out_zero;
        self.mcmc_accepts += other.mcmc_accepts;
        self.mcmc_total += other.mcmc_total;
        self.leaf_mcmc_calls += other.leaf_mcmc_calls;
        self.leaf_mcmc_accepts += other.leaf_mcmc_accepts;
        self.leaf_mcmc_k_out_zero += other.leaf_mcmc_k_out_zero;
        self.bsp_dim_sum_init += other.bsp_dim_sum_init;
        self.bsp_steps_init += other.bsp_steps_init;
        self.bsp_dim_sum_mcmc += other.bsp_dim_sum_mcmc;
        self.bsp_steps_mcmc += other.bsp_steps_mcmc;
    }

    pub fn bsp_mean_dim_init(&self) -> f64 {
        if self.bsp_steps_init == 0 {
            0.0
        } else {
            self.bsp_dim_sum_init as f64 / self.bsp_steps_init as f64
        }
    }

    pub fn bsp_mean_dim_mcmc(&self) -> f64 {
        if self.bsp_steps_mcmc == 0 {
            0.0
        } else {
            self.bsp_dim_sum_mcmc as f64 / self.bsp_steps_mcmc as f64
        }
    }
}

/// Strictly gamma-independent active-branch builder:
/// Top-A_anc oldest branches (demography-prior-free) U PBWT K-NN with induced-subtree closure U extra_r.
/// Returns `None` if `n_valid <= k_nn + a_anc + 8` (signals 100% exact full-tree mode).
#[allow(clippy::too_many_arguments)]
pub fn build_active_branches(
    tree: &Tree,
    node_time: &[f64],
    cut_time: f64,
    site_idx: usize,
    rep_leaf: u32,
    allowed_mask: &[bool],
    pbwt: &BidirectionalPbwt,
    pbwt_scratch: &mut PbwtScratch,
    k_nn: usize,
    a_anc: usize,
    extra_r: Option<&HashSet<Branch>>,
    neighbors_buf: &mut Vec<u32>,
    valid_buf: &mut Vec<Branch>,
) -> Option<HashSet<Branch>> {
    valid_buf.clear();
    for b in tree.iter_branches() {
        if node_time[b.upper as usize] > cut_time {
            valid_buf.push(b);
        }
    }
    if valid_buf.len() <= k_nn + a_anc + 8 {
        return None;
    }

    let extra_cap = extra_r.map_or(0, |er| er.len());
    let mut active = HashSet::with_capacity(k_nn * 3 + a_anc + extra_cap + 16);

    // 1. Top-A oldest branches (by upper time descending, tie-break lower time descending)
    if a_anc > 0 {
        let cmp = |a: &Branch, b: &Branch| {
            node_time[b.upper as usize]
                .total_cmp(&node_time[a.upper as usize])
                .then_with(|| {
                    node_time[b.lower as usize].total_cmp(&node_time[a.lower as usize])
                })
                .then_with(|| b.upper.cmp(&a.upper))
                .then_with(|| b.lower.cmp(&a.lower))
        };
        if a_anc < valid_buf.len() {
            valid_buf.select_nth_unstable_by(a_anc - 1, cmp);
            for &b in &valid_buf[..a_anc] {
                active.insert(b);
            }
        } else {
            for &b in valid_buf.iter() {
                active.insert(b);
            }
        }
    }

    // 2. PBWT K-NN + induced subtree closure
    pbwt.query_neighbors(
        rep_leaf,
        site_idx,
        k_nn,
        allowed_mask,
        pbwt_scratch,
        neighbors_buf,
    );
    for &h in neighbors_buf.iter() {
        let mut curr = (h + 1) as NodeId; // leaf node_id == h + 1 in Arg
        let mut p = tree.parent(curr);
        if p == NO_NODE {
            continue;
        }
        while p != NO_NODE && node_time[p as usize] <= cut_time {
            curr = p;
            p = tree.parent(curr);
        }
        while p != NO_NODE {
            let b = Branch::new(curr, p);
            if !active.insert(b) {
                break;
            }
            curr = p;
            p = tree.parent(curr);
        }
    }

    // 3. Union with valid branches in extra_r present in tree
    if let Some(er) = extra_r {
        for &b in er {
            if node_time[b.upper as usize] > cut_time && tree.parent(b.lower) == b.upper {
                active.insert(b);
            }
        }
    }

    Some(active)
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    pub ne: f64,          // 2 * diploid_Ne
    pub recomb_rate: f64, // r * 2 * Ne
    pub mut_rate: f64,    // m * 2 * Ne
    pub rate_map: RateMap,
    pub rho_unit: f64,
    pub arg: Arg,
    pub rng: Rng,
    pub ordered_leaves: Vec<NodeId>,
    pub pbwt: Arc<BidirectionalPbwt>,
    pub stats: SamplerStats,
    // Terminal-leaf sweep permutation schedule
    leaf_order: Vec<NodeId>,
    leaf_cursor: usize,
    // Reusable scratch buffers
    pbwt_scratch: PbwtScratch,
    neighbors_buf: Vec<u32>,
    valid_buf: Vec<Branch>,
    clade_buf: Vec<NodeId>,
    allowed_mask: Vec<bool>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig, vcf: &VcfData, pbwt: Arc<BidirectionalPbwt>) -> Self {
        let ne = 2.0 * cfg.diploid_ne;
        let recomb_rate = cfg.recomb_rate_bp * ne;
        let mut_rate = cfg.mut_rate_bp * ne;
        let rate_map = cfg
            .rate_map
            .clone()
            .unwrap_or_else(|| RateMap::constant(cfg.recomb_rate_bp));
        // Match SINGER Sampler::naive_read_vcf (default-seeded shuffle) + iterative_start (seeded RNG)
        let mut shuffle_rng = Rng::new(5489);
        let mut ordered_leaves: Vec<NodeId> = (1..=(vcf.n_haps as NodeId)).collect();
        shuffle_rng.shuffle(&mut ordered_leaves);
        let mut rng = Rng::new(cfg.seed);
        let mut leaf_order: Vec<NodeId> = (1..=(vcf.n_haps as NodeId)).collect();
        rng.shuffle(&mut leaf_order);
        let arg = Arg::new(ne, cfg.sequence_length, vcf);
        let n_haps = vcf.n_haps;
        Self {
            cfg,
            ne,
            recomb_rate,
            mut_rate,
            rate_map,
            rho_unit: 4e-3,
            arg,
            rng,
            ordered_leaves,
            pbwt,
            stats: SamplerStats::default(),
            leaf_order,
            leaf_cursor: 0,
            pbwt_scratch: PbwtScratch::new(n_haps),
            neighbors_buf: Vec::with_capacity(128),
            valid_buf: Vec::with_capacity(2 * n_haps + 8),
            clade_buf: Vec::with_capacity(n_haps),
            allowed_mask: vec![false; n_haps],
        }
    }

    #[inline]
    fn pos_to_site_idx(&self, pos: f64) -> usize {
        if self.arg.site_pos.is_empty() {
            return 0;
        }
        let idx = self.arg.site_pos.partition_point(|&p| p < pos);
        idx.min(self.arg.site_pos.len() - 1)
    }

    pub fn iterative_start(&mut self) {
        let bin_size = if self.cfg.coalesced {
            self.cfg.max_step_bp
        } else {
            (self.rho_unit / self.recomb_rate).clamp(1.0, 100.0)
        };
        self.arg.discretize(bin_size);
        let first_leaf = self.ordered_leaves[0];
        self.arg.build_singleton_arg(first_leaf);
        self.arg
            .compute_rhos_thetas_with_map(&self.rate_map, self.ne, self.mut_rate);

        let rest: Vec<NodeId> = self.ordered_leaves[1..].to_vec();
        for leaf in rest {
            self.thread_leaf(leaf);
        }
        if self.cfg.do_rescale {
            self.rescale();
        }
    }

    pub fn rescale(&mut self) {
        let mut scaler = Scaler::default();
        scaler.rescale(&mut self.arg, self.mut_rate);
    }

    fn thread_leaf(&mut self, leaf: NodeId) {
        let cut_time = 0.0;
        self.arg.cut_time = cut_time;
        self.arg.add_sample(leaf);
        let start = self.arg.start;
        let end = self.arg.end;
        let start_index = self.arg.get_index(start);
        let end_index = self.arg.get_index(end);
        let check_points = BTreeSet::new();

        let use_active = self.cfg.use_pbwt
            && self.arg.start_tree.count_valid_branches(cut_time, &self.arg.node_time)
                > self.cfg.pbwt_k + self.cfg.pbwt_a + 8;

        let new_joining_branches = if use_active {
            let rep_leaf = (leaf - 1) as u32;
            self.allowed_mask.fill(false);
            for &s in &self.arg.sample_nodes {
                if s != leaf {
                    self.allowed_mask[(s - 1) as usize] = true;
                }
            }
            let site_idx = self.pos_to_site_idx(start);
            let initial_active = build_active_branches(
                &self.arg.start_tree,
                &self.arg.node_time,
                cut_time,
                site_idx,
                rep_leaf,
                &self.allowed_mask,
                &self.pbwt,
                &mut self.pbwt_scratch,
                self.cfg.pbwt_k,
                self.cfg.pbwt_a,
                None,
                &mut self.neighbors_buf,
                &mut self.valid_buf,
            );
            if let Some(init_set) = initial_active {
                self.run_bsp_and_sample_active(
                    cut_time,
                    start,
                    end,
                    start_index,
                    end_index,
                    &check_points,
                    rep_leaf,
                    &init_set,
                    None,
                    true,
                )
            } else {
                self.run_bsp_and_sample(
                    cut_time,
                    start,
                    end,
                    start_index,
                    end_index,
                    &check_points,
                    true,
                )
            }
        } else {
            self.run_bsp_and_sample(
                cut_time,
                start,
                end,
                start_index,
                end_index,
                &check_points,
                true,
            )
        };

        let added_branches = self.run_tsp_and_sample(
            cut_time,
            start,
            end,
            start_index,
            end_index,
            &check_points,
            &new_joining_branches,
        );

        self.arg.add(&new_joining_branches, &added_branches);
        self.arg.approx_sample_recombinations();
        self.arg.clear_remove_info();
    }

    /// Exact Terminal-Leaf Gibbs-MH kernel: removes `leaf` across `[0, L)` at `cut_time = 0.0`
    /// and re-threads via exact (or PBWT Bernoulli AuxSet) BSP+TSP with `base_ratio = 1.0`.
    pub fn leaf_rethread(&mut self, leaf: NodeId) -> f64 {
        self.arg.cut_pos = 0.0;
        self.arg.cut_tree = self.arg.get_tree_at(0.0);
        let parent = self.arg.cut_tree.parent(leaf);
        if parent == ROOT_NODE || parent == NO_NODE {
            return 0.0;
        }
        let b0 = Branch::new(leaf, parent);
        self.rethread_common((0.0, b0, 0.0), true)
    }

    fn internal_rethread(&mut self, cut_point: (f64, Branch, f64)) -> f64 {
        self.rethread_common(cut_point, false)
    }

    fn rethread_common(&mut self, cut_point: (f64, Branch, f64), is_leaf_move: bool) -> f64 {
        let cut_time = cut_point.2;

        // BEFORE arg.remove(cut_point), collect clade leaves below cut_point.1.lower in cut_tree
        // (100% invariant to the joining path gamma!)
        if self.cfg.use_pbwt {
            if is_leaf_move {
                self.clade_buf.clear();
                self.clade_buf.push(cut_point.1.lower);
            } else {
                let n_haps = self.pbwt.n_haps;
                self.arg
                    .cut_tree
                    .collect_leaves_below(cut_point.1.lower, n_haps, &mut self.clade_buf);
            }
        }

        self.arg.remove(cut_point);
        let start = self.arg.start;
        let end = self.arg.end;
        let start_index = self.arg.get_index(start);
        let end_index = self.arg.get_index(end);
        let check_points = self.arg.get_check_points();

        let n_valid = if self.cfg.use_pbwt {
            self.arg
                .start_tree
                .count_valid_branches(cut_time, &self.arg.node_time)
        } else {
            0
        };

        let do_pruned = self.cfg.use_pbwt
            && !self.clade_buf.is_empty()
            && n_valid > self.cfg.pbwt_k + self.cfg.pbwt_a + 8;

        let (new_joining_branches, k_cur, k_cand, p_eff) = if !do_pruned {
            if self.cfg.use_pbwt {
                self.stats.mcmc_full_calls += 1;
            }
            let jb = self.run_bsp_and_sample(
                cut_time,
                start,
                end,
                start_index,
                end_index,
                &check_points,
                false,
            );
            (jb, 0usize, 0usize, 1.0_f64)
        } else {
            self.stats.mcmc_pruned_calls += 1;
            let rep_leaf = (*self.clade_buf.iter().min().unwrap() - 1) as u32;
            self.allowed_mask.fill(false);
            for &s in &self.arg.sample_nodes {
                self.allowed_mask[(s - 1) as usize] = true;
            }
            for &c in &self.clade_buf {
                self.allowed_mask[(c - 1) as usize] = false;
            }

            // Deterministic walk over [start, end) to compute S0_union and all valid branches
            let mut chk_tree = self.arg.start_tree.clone();
            let start_site = self.pos_to_site_idx(start);
            let s0_start = build_active_branches(
                &chk_tree,
                &self.arg.node_time,
                cut_time,
                start_site,
                rep_leaf,
                &self.allowed_mask,
                &self.pbwt,
                &mut self.pbwt_scratch,
                self.cfg.pbwt_k,
                self.cfg.pbwt_a,
                None,
                &mut self.neighbors_buf,
                &mut self.valid_buf,
            )
            .unwrap_or_else(|| {
                chk_tree
                    .iter_branches()
                    .filter(|b| self.arg.node_time[b.upper as usize] > cut_time)
                    .collect()
            });

            let mut s0_curr = s0_start.clone();
            let mut s0_union = s0_start.clone();
            let mut all_valid: Vec<Branch> = chk_tree
                .iter_branches()
                .filter(|b| self.arg.node_time[b.upper as usize] > cut_time)
                .collect();

            let mut last_refresh = start;
            let recomb_keys: Vec<OrdF64> = self
                .arg
                .recombinations
                .range((
                    std::ops::Bound::Excluded(OrdF64(start)),
                    std::ops::Bound::Excluded(OrdF64(end)),
                ))
                .map(|(&k, _)| k)
                .collect();

            for rpos in recomb_keys {
                let r = self.arg.recombinations.get(&rpos).unwrap();
                let touched = s0_curr.contains(&r.source_branch)
                    || s0_curr.contains(&r.target_branch)
                    || s0_curr.contains(&r.source_sister_branch)
                    || s0_curr.contains(&r.source_parent_branch);
                chk_tree.forward_update(r);
                for &b in &r.inserted_branches {
                    if self.arg.node_time[b.upper as usize] > cut_time {
                        all_valid.push(b);
                    }
                }
                if rpos.0 - last_refresh >= self.cfg.pbwt_refresh_bp {
                    let sidx = self.pos_to_site_idx(rpos.0);
                    s0_curr = build_active_branches(
                        &chk_tree,
                        &self.arg.node_time,
                        cut_time,
                        sidx,
                        rep_leaf,
                        &self.allowed_mask,
                        &self.pbwt,
                        &mut self.pbwt_scratch,
                        self.cfg.pbwt_k,
                        self.cfg.pbwt_a,
                        None,
                        &mut self.neighbors_buf,
                        &mut self.valid_buf,
                    )
                    .unwrap_or_else(|| {
                        chk_tree
                            .iter_branches()
                            .filter(|b| self.arg.node_time[b.upper as usize] > cut_time)
                            .collect()
                    });
                    s0_union.extend(s0_curr.iter().copied());
                    last_refresh = rpos.0;
                } else if touched {
                    for &b in &r.deleted_branches {
                        s0_curr.remove(&b);
                    }
                    for &b in &r.inserted_branches {
                        if self.arg.node_time[b.upper as usize] > cut_time {
                            s0_curr.insert(b);
                            s0_union.insert(b);
                        }
                    }
                }
            }

            // Collect out_cur = distinct branches in old joining_branches outside S0_union
            let mut out_cur: HashSet<Branch> = HashSet::new();
            for (&pos, &b) in &self.arg.joining_branches {
                if pos.0 < end && b.is_some() && !s0_union.contains(&b) {
                    out_cur.insert(b);
                }
            }
            let k_cur = out_cur.len();
            if k_cur == 0 {
                if is_leaf_move {
                    self.stats.leaf_mcmc_k_out_zero += 1;
                } else {
                    self.stats.mcmc_k_out_zero += 1;
                }
            }

            // Build auxiliary set R = out_cur U Bernoulli(p_eff) over all_valid \ (S0_union U out_cur)
            // Note: all_valid and s0_union depend ONLY on G_{-gamma}, so n_out_total and p_eff are strictly gamma-independent!
            let mut extra_r: HashSet<Branch> = out_cur;
            all_valid.sort_unstable();
            all_valid.dedup();
            let n_out_total = all_valid.iter().filter(|b| !s0_union.contains(b)).count();
            let p_eff = if self.cfg.p_bern >= 1.0 {
                1.0
            } else if self.cfg.p_bern <= 0.0 {
                0.0
            } else {
                (8.0 / (n_out_total.max(1) as f64))
                    .min(0.25)
                    .max(self.cfg.p_bern)
            };

            let outside_cands: Vec<Branch> = all_valid
                .into_iter()
                .filter(|b| !s0_union.contains(b) && !extra_r.contains(b))
                .collect();

            if p_eff >= 1.0 {
                extra_r.extend(outside_cands);
            } else if p_eff > 0.0 && !outside_cands.is_empty() {
                let log_1mp = (1.0 - p_eff).ln();
                let mut idx = 0usize;
                while idx < outside_cands.len() {
                    let u = self.rng.uniform().max(1e-16);
                    let skip = (u.ln() / log_1mp).floor() as usize;
                    idx = idx.saturating_add(skip);
                    if idx < outside_cands.len() {
                        extra_r.insert(outside_cands[idx]);
                        idx += 1;
                    }
                }
            }

            // Strict segment-wide allowed set A = S0_union U extra_r
            let mut strict_allowed: HashSet<Branch> = s0_union.clone();
            strict_allowed.extend(extra_r.iter().copied());

            // Initial active set at start = { b in start_tree : upper_time > cut_time && b in strict_allowed }
            let init_active: HashSet<Branch> = self
                .arg
                .start_tree
                .iter_branches()
                .filter(|b| {
                    self.arg.node_time[b.upper as usize] > cut_time && strict_allowed.contains(b)
                })
                .collect();

            let jb = self.run_bsp_and_sample_active(
                cut_time,
                start,
                end,
                start_index,
                end_index,
                &check_points,
                rep_leaf,
                &init_active,
                Some(&strict_allowed),
                false,
            );

            let mut out_cand: HashSet<Branch> = HashSet::new();
            for (&pos, &b) in &jb {
                if pos.0 < end && b.is_some() && !s0_union.contains(&b) {
                    out_cand.insert(b);
                }
            }
            let k_cand = out_cand.len();
            (jb, k_cur, k_cand, p_eff)
        };

        let added_branches = self.run_tsp_and_sample(
            cut_time,
            start,
            end,
            start_index,
            end_index,
            &check_points,
            &new_joining_branches,
        );

        let mut ar = if is_leaf_move {
            // Leaf i and cut_time = 0.0 are chosen independently of tree height/branch lengths
            1.0
        } else {
            self.acceptance_ratio(&new_joining_branches, &added_branches)
        };
        if do_pruned && k_cur != k_cand {
            ar *= p_eff.powi(k_cur as i32 - k_cand as i32);
        }
        let q = self.rng.uniform();
        if is_leaf_move {
            self.stats.leaf_mcmc_calls += 1;
        } else {
            self.stats.mcmc_total += 1;
        }
        if q < ar {
            if is_leaf_move {
                self.stats.leaf_mcmc_accepts += 1;
            } else {
                self.stats.mcmc_accepts += 1;
            }
            self.arg.add(&new_joining_branches, &added_branches);
        } else {
            let old_j = self.arg.joining_branches.clone();
            let old_r = self.arg.removed_branches.clone();
            self.arg.add(&old_j, &old_r);
        }
        self.arg.approx_sample_recombinations();
        self.arg.clear_remove_info();
        end - start
    }

    #[allow(dead_code)]
    pub fn internal_sample(
        &mut self,
        num_iters: usize,
        spacing: usize,
        eval_pos: Option<&[f64]>,
        pairs: Option<&[(usize, usize)]>,
    ) -> Vec<Vec<f64>> {
        self.internal_sample_with_hook(num_iters, spacing, eval_pos, pairs, |_, _| {})
    }

    pub fn internal_sample_with_hook<F>(
        &mut self,
        num_iters: usize,
        spacing: usize,
        eval_pos: Option<&[f64]>,
        pairs: Option<&[(usize, usize)]>,
        mut on_iter: F,
    ) -> Vec<Vec<f64>>
    where
        F: FnMut(usize, &Arg),
    {
        let mut tmrca_samples = Vec::with_capacity(num_iters);
        let n_haps = self.pbwt.n_haps;
        let n_leaf = if self.cfg.leaf_moves_per_iter > 0 {
            self.cfg.leaf_moves_per_iter
        } else {
            (self.cfg.leaf_sweep_frac * n_haps as f64).round() as usize
        };

        for iter in 0..num_iters {
            // 1. Exact terminal-leaf Gibbs-MH moves (shuffled permutation scan)
            for _ in 0..n_leaf {
                if self.leaf_cursor >= self.leaf_order.len() {
                    self.leaf_cursor = 0;
                    self.rng.shuffle(&mut self.leaf_order);
                }
                let leaf = self.leaf_order[self.leaf_cursor];
                self.leaf_cursor += 1;
                self.leaf_rethread(leaf);
            }

            // 2. Standard SGPR internal rethreading
            let mut updated_length = 0.0;
            let target_length = (spacing as f64) * self.arg.sequence_length;
            while updated_length < target_length {
                let cut_point = self.arg.sample_internal_cut(&mut self.rng);
                updated_length += self.internal_rethread(cut_point);
            }
            if self.cfg.do_rescale {
                self.rescale();
            }
            if let (Some(ep), Some(ps)) = (eval_pos, pairs) {
                tmrca_samples.push(self.arg.compute_pairwise_tmrca(ep, ps));
            }
            on_iter(iter, &self.arg);
        }
        tmrca_samples
    }

    fn acceptance_ratio(
        &self,
        new_joining_branches: &BTreeMap<OrdF64, Branch>,
        added_branches: &BTreeMap<OrdF64, Branch>,
    ) -> f64 {
        let cut_height = self.arg.node_time[self.arg.cut_tree.local_root() as usize];
        let mut old_height = cut_height;
        let mut new_height = cut_height;
        let cp = OrdF64(self.arg.cut_pos);

        let old_join = *self.arg.joining_branches.range(..=cp).next_back().unwrap().1;
        let new_join = *new_joining_branches.range(..=cp).next_back().unwrap().1;
        let old_add = *self.arg.removed_branches.range(..=cp).next_back().unwrap().1;
        let new_add = *added_branches.range(..=cp).next_back().unwrap().1;

        if old_join.upper == ROOT_NODE {
            old_height = self.arg.node_time[old_add.upper as usize];
        }
        if new_join.upper == ROOT_NODE {
            new_height = self.arg.node_time[new_add.upper as usize];
        }
        old_height / new_height
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bsp_and_sample(
        &mut self,
        cut_time: f64,
        start: f64,
        end: f64,
        start_index: usize,
        end_index: usize,
        check_points: &BTreeSet<OrdF64>,
        is_init: bool,
    ) -> BTreeMap<OrdF64, Branch> {
        if self.cfg.coalesced {
            return self.run_bsp_and_sample_coalesced(
                cut_time,
                start,
                end,
                check_points,
                None,
                is_init,
            );
        }
        let pe = PolarEmission::new(self.cfg.penalty, self.cfg.polar);
        let mut bsp = ApproxBsp::new(self.cfg.bsp_c, pe, self.cfg.coalesced, self.cfg.use_simd);
        let est_dim = self
            .arg
            .start_tree
            .count_valid_branches(cut_time, &self.arg.node_time)
            .max(1);
        bsp.reserve_memory(end_index - start_index, est_dim);
        bsp.set_check_points(check_points.clone());
        bsp.start(&self.arg.start_tree, cut_time, &self.arg.node_time);

        let mut recomb_iter = self
            .arg
            .recombinations
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Unbounded,
            ))
            .peekable();
        let mut query_iter = self.arg.removed_branches.iter().peekable();
        let mut mi = self
            .arg
            .active_sites
            .partition_point(|&s| self.arg.site_pos[s as usize] < start);
        let mut query_node = NO_NODE;
        let mut mut_sites = Vec::new();
        let mut dim_sum = 0u64;
        let mut steps = 0u64;

        for i in start_index..end_index {
            let coord = self.arg.coordinates[i];
            if let Some(&(&qpos, &qb)) = query_iter.peek() {
                if coord == qpos.0 {
                    query_node = qb.lower;
                    query_iter.next();
                }
            }
            if let Some(&(&rpos, r)) = recomb_iter.peek() {
                if coord == rpos.0 {
                    bsp.transfer(r, &self.arg.node_time);
                    recomb_iter.next();
                } else if coord != start {
                    bsp.forward(self.arg.rhos[i - 1], &self.arg.node_time);
                }
            } else if coord != start {
                bsp.forward(self.arg.rhos[i - 1], &self.arg.node_time);
            }

            dim_sum += bsp.dim() as u64;
            steps += 1;

            mut_sites.clear();
            let next_coord = self.arg.coordinates[i + 1];
            while mi < self.arg.active_sites.len() {
                let s_idx = self.arg.active_sites[mi];
                if self.arg.site_pos[s_idx as usize] < next_coord {
                    mut_sites.push(s_idx);
                    mi += 1;
                } else {
                    break;
                }
            }
            if !mut_sites.is_empty() {
                bsp.mut_emit(
                    &self.arg,
                    self.arg.thetas[i],
                    next_coord - coord,
                    &mut_sites,
                    query_node,
                );
            } else {
                bsp.null_emit(&self.arg, self.arg.thetas[i], query_node);
            }
        }

        if is_init {
            self.stats.bsp_dim_sum_init += dim_sum;
            self.stats.bsp_steps_init += steps;
        } else {
            self.stats.bsp_dim_sum_mcmc += dim_sum;
            self.stats.bsp_steps_mcmc += steps;
        }

        if check_points.contains(&OrdF64(end)) {
            if let Some(r) = self.arg.recombinations.get(&OrdF64(end)) {
                bsp.sanity_check(r, &self.arg.node_time);
            }
        }

        bsp.sample_joining_branches(
            start_index,
            &self.arg.coordinates,
            &self.arg.node_time,
            &mut self.rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bsp_and_sample_active(
        &mut self,
        cut_time: f64,
        start: f64,
        end: f64,
        start_index: usize,
        end_index: usize,
        check_points: &BTreeSet<OrdF64>,
        rep_leaf: u32,
        initial_active: &HashSet<Branch>,
        strict_allowed: Option<&HashSet<Branch>>,
        is_init: bool,
    ) -> BTreeMap<OrdF64, Branch> {
        if self.cfg.coalesced {
            return self.run_bsp_and_sample_coalesced(
                cut_time,
                start,
                end,
                check_points,
                Some((rep_leaf, initial_active, strict_allowed)),
                is_init,
            );
        }
        let pe = PolarEmission::new(self.cfg.penalty, self.cfg.polar);
        let mut bsp = ApproxBsp::new(self.cfg.bsp_c, pe, self.cfg.coalesced, self.cfg.use_simd);
        bsp.reserve_memory(end_index - start_index, initial_active.len().max(1) + 16);
        bsp.set_check_points(check_points.clone());
        let n_valid_full = self
            .arg
            .start_tree
            .count_valid_branches(cut_time, &self.arg.node_time);
        bsp.start_active(
            &self.arg.start_tree,
            cut_time,
            &self.arg.node_time,
            initial_active,
            n_valid_full,
        );

        let mut chk_tree = if strict_allowed.is_none() {
            Some(self.arg.start_tree.clone())
        } else {
            None
        };
        let mut last_refresh_pos = start;

        let recomb_keys: Vec<OrdF64> = self
            .arg
            .recombinations
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Unbounded,
            ))
            .map(|(&k, _)| k)
            .collect();
        let mut ri = 0usize;

        let mut query_iter = self.arg.removed_branches.iter().peekable();
        let mut mi = self
            .arg
            .active_sites
            .partition_point(|&s| self.arg.site_pos[s as usize] < start);
        let mut query_node = NO_NODE;
        let mut mut_sites = Vec::new();
        let mut dim_sum = 0u64;
        let mut steps = 0u64;

        for i in start_index..end_index {
            let coord = self.arg.coordinates[i];
            if let Some(&(&qpos, &qb)) = query_iter.peek() {
                if coord == qpos.0 {
                    query_node = qb.lower;
                    query_iter.next();
                }
            }
            if ri < recomb_keys.len() && coord == recomb_keys[ri].0 {
                let r = self.arg.recombinations.get(&recomb_keys[ri]).unwrap();
                if let Some(allow_set) = strict_allowed {
                    bsp.transfer_strict(r, &self.arg.node_time, allow_set);
                } else if let Some(ref mut ctree) = chk_tree {
                    ctree.forward_update(r);
                    if coord - last_refresh_pos >= self.cfg.pbwt_refresh_bp {
                        let sidx = self.pos_to_site_idx(coord);
                        let target = build_active_branches(
                            ctree,
                            &self.arg.node_time,
                            cut_time,
                            sidx,
                            rep_leaf,
                            &self.allowed_mask,
                            &self.pbwt,
                            &mut self.pbwt_scratch,
                            self.cfg.pbwt_k,
                            self.cfg.pbwt_a,
                            None,
                            &mut self.neighbors_buf,
                            &mut self.valid_buf,
                        )
                        .unwrap_or_else(|| {
                            ctree
                                .iter_branches()
                                .filter(|b| self.arg.node_time[b.upper as usize] > cut_time)
                                .collect()
                        });
                        bsp.transfer_refresh(r, &self.arg.node_time, &target);
                        last_refresh_pos = coord;
                    } else {
                        bsp.transfer(r, &self.arg.node_time);
                    }
                }
                ri += 1;
            } else if coord != start {
                bsp.forward(self.arg.rhos[i - 1], &self.arg.node_time);
            }

            dim_sum += bsp.dim() as u64;
            steps += 1;

            mut_sites.clear();
            let next_coord = self.arg.coordinates[i + 1];
            while mi < self.arg.active_sites.len() {
                let s_idx = self.arg.active_sites[mi];
                if self.arg.site_pos[s_idx as usize] < next_coord {
                    mut_sites.push(s_idx);
                    mi += 1;
                } else {
                    break;
                }
            }
            if !mut_sites.is_empty() {
                bsp.mut_emit(
                    &self.arg,
                    self.arg.thetas[i],
                    next_coord - coord,
                    &mut_sites,
                    query_node,
                );
            } else {
                bsp.null_emit(&self.arg, self.arg.thetas[i], query_node);
            }
        }

        if is_init {
            self.stats.bsp_dim_sum_init += dim_sum;
            self.stats.bsp_steps_init += steps;
        } else {
            self.stats.bsp_dim_sum_mcmc += dim_sum;
            self.stats.bsp_steps_mcmc += steps;
        }

        if check_points.contains(&OrdF64(end)) {
            if let Some(r) = self.arg.recombinations.get(&OrdF64(end)) {
                bsp.sanity_check(r, &self.arg.node_time);
            }
        }

        bsp.sample_joining_branches(
            start_index,
            &self.arg.coordinates,
            &self.arg.node_time,
            &mut self.rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bsp_and_sample_coalesced(
        &mut self,
        cut_time: f64,
        start: f64,
        end: f64,
        check_points: &BTreeSet<OrdF64>,
        active_ctx: Option<(u32, &HashSet<Branch>, Option<&HashSet<Branch>>)>,
        is_init: bool,
    ) -> BTreeMap<OrdF64, Branch> {
        let pe = PolarEmission::new(self.cfg.penalty, self.cfg.polar);
        let mut bsp = ApproxBsp::new(self.cfg.bsp_c, pe, true, self.cfg.use_simd);
        let est_steps = ((end - start) / self.cfg.max_step_bp).ceil() as usize + 64;
        let n_valid_full = self
            .arg
            .start_tree
            .count_valid_branches(cut_time, &self.arg.node_time);
        let est_dim = match active_ctx {
            Some((_, init_set, _)) => init_set.len().max(1) + 16,
            None => n_valid_full.max(1),
        };
        bsp.reserve_memory(est_steps, est_dim);
        bsp.set_check_points(check_points.clone());

        let mut chk_tree = if let Some((_, init_set, strict_allowed)) = active_ctx {
            bsp.start_active(
                &self.arg.start_tree,
                cut_time,
                &self.arg.node_time,
                init_set,
                n_valid_full,
            );
            if strict_allowed.is_none() {
                Some(self.arg.start_tree.clone())
            } else {
                None
            }
        } else {
            bsp.start(&self.arg.start_tree, cut_time, &self.arg.node_time);
            None
        };

        let recomb_keys: Vec<OrdF64> = self
            .arg
            .recombinations
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Excluded(OrdF64(end)),
            ))
            .map(|(&k, _)| k)
            .collect();
        let mut ri = 0usize;

        let mut query_iter = self
            .arg
            .removed_branches
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Excluded(OrdF64(end)),
            ))
            .peekable();
        let mut query_node = self.arg.get_query_node_at(start);

        let mut mi = self
            .arg
            .active_sites
            .partition_point(|&s| self.arg.site_pos[s as usize] < start);
        let mut mut_sites = Vec::new();
        let mut step_coords = Vec::with_capacity(est_steps + 2);
        step_coords.push(start);

        let mut curr_pos = start;
        let mut last_refresh_pos = start;
        let mut dim_sum = 0u64;
        let mut steps = 0u64;
        let max_step = self.cfg.max_step_bp;

        while curr_pos < end {
            let mut next_grid = (curr_pos + max_step).min(end);
            while next_grid < end
                && next_grid > curr_pos
                && self.arg.recombinations.contains_key(&OrdF64(next_grid))
            {
                next_grid = 0.5 * (curr_pos + next_grid);
            }
            let next_q = query_iter.peek().map_or(end, |&(&qp, _)| qp.0.min(end));
            let mut limit = next_grid.min(next_q);
            let max_snps = self.cfg.max_snps_per_step;
            if max_snps > 0 && mi + max_snps < self.arg.active_sites.len() {
                let snp_limit = self.arg.site_pos[self.arg.active_sites[mi + max_snps] as usize];
                if snp_limit > curr_pos {
                    limit = limit.min(snp_limit);
                }
            }

            // In active mode, fast-skip untouched recombinations strictly before `limit`
            if let Some((_, _, strict_allowed)) = active_ctx {
                if let Some(allow_set) = strict_allowed {
                    // Strict MCMC mode: never refresh; skip iff !is_cp && !touched && none of inserted branches in allow_set
                    while ri < recomb_keys.len() && recomb_keys[ri].0 < limit {
                        let rpos = recomb_keys[ri];
                        let r = self.arg.recombinations.get(&rpos).unwrap();
                        let is_cp = check_points.contains(&rpos);
                        let touched = bsp.touches_recomb(r);
                        let in_allow = allow_set.contains(&r.merging_branch)
                            || allow_set.contains(&r.recombined_branch)
                            || allow_set.contains(&r.lower_transfer_branch)
                            || allow_set.contains(&r.upper_transfer_branch);
                        if !is_cp && !touched && !in_allow {
                            bsp.cc.update(
                                self.arg.node_time[r.deleted_node as usize],
                                self.arg.node_time[r.inserted_node as usize],
                            );
                            ri += 1;
                        } else {
                            break;
                        }
                    }
                } else if let Some(ref mut ctree) = chk_tree {
                    while ri < recomb_keys.len() && recomb_keys[ri].0 < limit {
                        let rpos = recomb_keys[ri];
                        let r = self.arg.recombinations.get(&rpos).unwrap();
                        let is_refresh = rpos.0 - last_refresh_pos >= self.cfg.pbwt_refresh_bp;
                        let is_cp = check_points.contains(&rpos);
                        let touched = bsp.touches_recomb(r);
                        if !is_refresh && !is_cp && !touched {
                            ctree.forward_update(r);
                            bsp.cc.update(
                                self.arg.node_time[r.deleted_node as usize],
                                self.arg.node_time[r.inserted_node as usize],
                            );
                            ri += 1;
                        } else {
                            break;
                        }
                    }
                }
            }

            let next_r = if ri < recomb_keys.len() {
                recomb_keys[ri].0.min(end)
            } else {
                end
            };
            let target_pos = limit.min(next_r);

            if target_pos >= end {
                // Final interval [curr_pos, end)
                let dx = end - curr_pos;
                mut_sites.clear();
                while mi < self.arg.active_sites.len() {
                    let s_idx = self.arg.active_sites[mi];
                    if self.arg.site_pos[s_idx as usize] < end {
                        mut_sites.push(s_idx);
                        mi += 1;
                    } else {
                        break;
                    }
                }
                if !mut_sites.is_empty() {
                    bsp.mut_emit(&self.arg, self.mut_rate * dx, dx, &mut_sites, query_node);
                } else {
                    bsp.null_emit(&self.arg, self.mut_rate * dx, query_node);
                }
                dim_sum += bsp.dim() as u64;
                steps += 1;
                step_coords.push(end);
                break;
            }

            let is_recomb_event = ri < recomb_keys.len() && target_pos == recomb_keys[ri].0;
            if is_recomb_event {
                let dx = target_pos - curr_pos;
                let eps = (dx * 1e-4).min(1e-3).max(1e-7);
                let mut pre_pos = target_pos - eps;
                while pre_pos > curr_pos && self.arg.recombinations.contains_key(&OrdF64(pre_pos)) {
                    pre_pos = 0.5 * (curr_pos + pre_pos);
                }

                // 1. Emit mutations in [curr_pos, pre_pos)
                mut_sites.clear();
                while mi < self.arg.active_sites.len() {
                    let s_idx = self.arg.active_sites[mi];
                    if self.arg.site_pos[s_idx as usize] < pre_pos {
                        mut_sites.push(s_idx);
                        mi += 1;
                    } else {
                        break;
                    }
                }
                if !mut_sites.is_empty() {
                    bsp.mut_emit(
                        &self.arg,
                        self.mut_rate * (pre_pos - curr_pos),
                        pre_pos - curr_pos,
                        &mut_sites,
                        query_node,
                    );
                } else if pre_pos > curr_pos {
                    bsp.null_emit(&self.arg, self.mut_rate * (pre_pos - curr_pos), query_node);
                }
                dim_sum += bsp.dim() as u64;
                steps += 1;

                // 2. Advance continuous-time forward across [curr_pos, target_pos) to pre_pos (zero dropped rho, zero collision!)
                if dx > 0.0 && pre_pos > curr_pos {
                    let rho_step = self.rate_map.integrated_rho(curr_pos, target_pos, self.ne);
                    bsp.forward(rho_step, &self.arg.node_time);
                    step_coords.push(pre_pos);
                    // Emit any mutation sitting in [pre_pos, target_pos)
                    mut_sites.clear();
                    while mi < self.arg.active_sites.len() {
                        let s_idx = self.arg.active_sites[mi];
                        if self.arg.site_pos[s_idx as usize] < target_pos {
                            mut_sites.push(s_idx);
                            mi += 1;
                        } else {
                            break;
                        }
                    }
                    if !mut_sites.is_empty() {
                        bsp.mut_emit(
                            &self.arg,
                            self.mut_rate * (target_pos - pre_pos),
                            target_pos - pre_pos,
                            &mut_sites,
                            query_node,
                        );
                    }
                    dim_sum += bsp.dim() as u64;
                    steps += 1;
                }

                // 3. Cross recombination r at target_pos
                let rpos = recomb_keys[ri];
                ri += 1;
                let r = self.arg.recombinations.get(&rpos).unwrap();
                if let Some((rep_leaf, _, strict_allowed)) = active_ctx {
                    if let Some(allow_set) = strict_allowed {
                        bsp.transfer_strict(r, &self.arg.node_time, allow_set);
                    } else if let Some(ref mut ctree) = chk_tree {
                        ctree.forward_update(r);
                        if target_pos - last_refresh_pos >= self.cfg.pbwt_refresh_bp {
                            let sidx = self.pos_to_site_idx(target_pos);
                            let target = build_active_branches(
                                ctree,
                                &self.arg.node_time,
                                cut_time,
                                sidx,
                                rep_leaf,
                                &self.allowed_mask,
                                &self.pbwt,
                                &mut self.pbwt_scratch,
                                self.cfg.pbwt_k,
                                self.cfg.pbwt_a,
                                None,
                                &mut self.neighbors_buf,
                                &mut self.valid_buf,
                            )
                            .unwrap_or_else(|| {
                                ctree
                                    .iter_branches()
                                    .filter(|b| self.arg.node_time[b.upper as usize] > cut_time)
                                    .collect()
                            });
                            bsp.transfer_refresh(r, &self.arg.node_time, &target);
                            last_refresh_pos = target_pos;
                        } else {
                            bsp.transfer(r, &self.arg.node_time);
                        }
                    }
                } else {
                    bsp.transfer(r, &self.arg.node_time);
                }
                step_coords.push(target_pos);
            } else {
                // Coarse grid step or query_node change at target_pos (no recombination)
                let dx = target_pos - curr_pos;
                mut_sites.clear();
                while mi < self.arg.active_sites.len() {
                    let s_idx = self.arg.active_sites[mi];
                    if self.arg.site_pos[s_idx as usize] < target_pos {
                        mut_sites.push(s_idx);
                        mi += 1;
                    } else {
                        break;
                    }
                }
                if !mut_sites.is_empty() {
                    bsp.mut_emit(&self.arg, self.mut_rate * dx, dx, &mut_sites, query_node);
                } else {
                    bsp.null_emit(&self.arg, self.mut_rate * dx, query_node);
                }
                dim_sum += bsp.dim() as u64;
                steps += 1;

                let rho_step = self.rate_map.integrated_rho(curr_pos, target_pos, self.ne);
                bsp.forward(rho_step, &self.arg.node_time);
                step_coords.push(target_pos);
            }

            if let Some(&(&qpos, &qb)) = query_iter.peek() {
                if qpos.0 <= target_pos {
                    query_node = qb.lower;
                    query_iter.next();
                }
            }
            curr_pos = target_pos;
        }

        if is_init {
            self.stats.bsp_dim_sum_init += dim_sum;
            self.stats.bsp_steps_init += steps;
        } else {
            self.stats.bsp_dim_sum_mcmc += dim_sum;
            self.stats.bsp_steps_mcmc += steps;
        }

        if check_points.contains(&OrdF64(end)) {
            if let Some(r) = self.arg.recombinations.get(&OrdF64(end)) {
                bsp.sanity_check(r, &self.arg.node_time);
            }
        }

        bsp.sample_joining_branches(0, &step_coords, &self.arg.node_time, &mut self.rng)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tsp_and_sample(
        &mut self,
        cut_time: f64,
        start: f64,
        end: f64,
        start_index: usize,
        end_index: usize,
        check_points: &BTreeSet<OrdF64>,
        new_joining_branches: &BTreeMap<OrdF64, Branch>,
    ) -> BTreeMap<OrdF64, Branch> {
        if self.cfg.coalesced {
            return self.run_tsp_and_sample_coalesced(
                cut_time,
                start,
                end,
                check_points,
                new_joining_branches,
            );
        }
        let mut tsp = Tsp::new(self.cfg.tsp_q);
        tsp.reserve_memory(end_index - start_index);
        tsp.set_check_points(check_points.clone());
        let start_branch = *new_joining_branches.values().next().unwrap();
        tsp.start(start_branch, cut_time, &self.arg.node_time);

        let mut recomb_iter = self
            .arg
            .recombinations
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Unbounded,
            ))
            .peekable();
        let mut join_iter = new_joining_branches
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Unbounded,
            ))
            .peekable();
        let mut query_iter = self.arg.removed_branches.range(OrdF64(start)..).peekable();
        let mut mi = self
            .arg
            .active_sites
            .partition_point(|&s| self.arg.site_pos[s as usize] < start);

        let mut prev_branch = start_branch;
        let mut next_branch = start_branch;
        let mut query_node = NO_NODE;
        let mut mut_sites = Vec::new();

        for i in start_index..end_index {
            let coord = self.arg.coordinates[i];
            if let Some(&(&qpos, &qb)) = query_iter.peek() {
                if coord == qpos.0 {
                    query_node = qb.lower;
                    query_iter.next();
                }
            }
            if let Some(&(&jpos, &jb)) = join_iter.peek() {
                if coord == jpos.0 {
                    next_branch = jb;
                    join_iter.next();
                }
            }
            let is_recomb = recomb_iter
                .peek()
                .map_or(false, |&(&rpos, _)| coord == rpos.0);
            if is_recomb {
                let (_, r) = recomb_iter.next().unwrap();
                tsp.transfer(r, prev_branch, next_branch, &self.arg.node_time);
                prev_branch = next_branch;
            } else if prev_branch != next_branch {
                tsp.recombine(prev_branch, next_branch, &self.arg.node_time);
                prev_branch = next_branch;
            } else if coord != start {
                tsp.forward(self.arg.rhos[i]);
            }

            mut_sites.clear();
            let next_coord = self.arg.coordinates[i + 1];
            while mi < self.arg.active_sites.len() {
                let s_idx = self.arg.active_sites[mi];
                if self.arg.site_pos[s_idx as usize] < next_coord {
                    mut_sites.push(s_idx);
                    mi += 1;
                } else {
                    break;
                }
            }
            if !mut_sites.is_empty() {
                tsp.mut_emit(
                    &self.arg,
                    self.arg.thetas[i],
                    next_coord - coord,
                    &mut_sites,
                    query_node,
                );
            } else {
                tsp.null_emit(&self.arg, self.arg.thetas[i], query_node);
            }
        }

        if check_points.contains(&OrdF64(end)) {
            if let Some(r) = self.arg.recombinations.get(&OrdF64(end)) {
                tsp.sanity_check(r, &self.arg.node_time);
            }
        }

        let coords = self.arg.coordinates.clone();
        let added_nodes =
            tsp.sample_joining_nodes(start_index, &coords, &mut self.arg, &mut self.rng);
        let mut added_branches = BTreeMap::new();
        for (pos, added_node) in &added_nodes {
            let qnode = self.arg.get_query_node_at(pos.0);
            added_branches.insert(*pos, Branch::new(qnode, *added_node));
        }
        for (&qpos, &qb) in self.arg.removed_branches.range((
            std::ops::Bound::Excluded(OrdF64(start)),
            std::ops::Bound::Excluded(OrdF64(end)),
        )) {
            if !added_branches.contains_key(&qpos) {
                if let Some((_, &prev_node)) = added_nodes.range(..=qpos).next_back() {
                    added_branches.insert(qpos, Branch::new(qb.lower, prev_node));
                }
            }
        }
        added_branches
    }

    fn run_tsp_and_sample_coalesced(
        &mut self,
        cut_time: f64,
        start: f64,
        end: f64,
        check_points: &BTreeSet<OrdF64>,
        new_joining_branches: &BTreeMap<OrdF64, Branch>,
    ) -> BTreeMap<OrdF64, Branch> {
        let mut tsp = Tsp::new(self.cfg.tsp_q);
        let est_steps = ((end - start) / self.cfg.max_step_bp).ceil() as usize + 64;
        tsp.reserve_memory(est_steps);
        tsp.set_check_points(check_points.clone());
        let start_branch = *new_joining_branches.values().next().unwrap();
        tsp.start(start_branch, cut_time, &self.arg.node_time);

        let mut recomb_iter = self
            .arg
            .recombinations
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Excluded(OrdF64(end)),
            ))
            .peekable();
        let mut join_iter = new_joining_branches
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Excluded(OrdF64(end)),
            ))
            .peekable();
        let mut query_iter = self
            .arg
            .removed_branches
            .range((
                std::ops::Bound::Excluded(OrdF64(start)),
                std::ops::Bound::Excluded(OrdF64(end)),
            ))
            .peekable();
        let mut query_node = self.arg.get_query_node_at(start);
        let mut mi = self
            .arg
            .active_sites
            .partition_point(|&s| self.arg.site_pos[s as usize] < start);

        let mut prev_branch = start_branch;
        let mut mut_sites = Vec::new();
        let mut step_coords = Vec::with_capacity(est_steps + 2);
        step_coords.push(start);
        let mut curr_pos = start;
        let max_step = self.cfg.max_step_bp;

        while curr_pos < end {
            let mut next_grid = (curr_pos + max_step).min(end);
            if next_grid >= end
                && check_points.contains(&OrdF64(end))
                && tsp.is_at_breakpoint()
                && end - curr_pos > 1e-6
            {
                next_grid = 0.5 * (curr_pos + end);
            }
            while next_grid < end
                && next_grid > curr_pos
                && self.arg.recombinations.contains_key(&OrdF64(next_grid))
            {
                next_grid = 0.5 * (curr_pos + next_grid);
            }
            let next_q = query_iter.peek().map_or(end, |&(&qp, _)| qp.0.min(end));
            let next_j = join_iter.peek().map_or(end, |&(&jp, _)| jp.0.min(end));
            let mut limit = next_grid.min(next_q).min(next_j);
            let max_snps = self.cfg.max_snps_per_step;
            if max_snps > 0 && mi + max_snps < self.arg.active_sites.len() {
                let snp_limit = self.arg.site_pos[self.arg.active_sites[mi + max_snps] as usize];
                if snp_limit > curr_pos {
                    limit = limit.min(snp_limit);
                }
            }

            // Fast-skip recombinations strictly before `limit` that do not touch `prev_branch`
            while let Some(&(&rpos, r)) = recomb_iter.peek() {
                if rpos.0 >= limit {
                    break;
                }
                let touches = prev_branch == r.source_branch
                    || prev_branch == r.target_branch
                    || prev_branch == r.source_sister_branch
                    || prev_branch == r.source_parent_branch
                    || check_points.contains(&rpos);
                if !touches {
                    recomb_iter.next();
                } else {
                    break;
                }
            }

            let next_r = recomb_iter.peek().map_or(end, |&(&rp, _)| rp.0.min(end));
            let target_pos = limit.min(next_r);

            if target_pos >= end {
                let dx = end - curr_pos;
                mut_sites.clear();
                while mi < self.arg.active_sites.len() {
                    let s_idx = self.arg.active_sites[mi];
                    if self.arg.site_pos[s_idx as usize] < end {
                        mut_sites.push(s_idx);
                        mi += 1;
                    } else {
                        break;
                    }
                }
                if !mut_sites.is_empty() {
                    tsp.mut_emit(&self.arg, self.mut_rate * dx, dx, &mut_sites, query_node);
                } else {
                    tsp.null_emit(&self.arg, self.mut_rate * dx, query_node);
                }
                step_coords.push(end);
                break;
            }

            let is_recomb = recomb_iter
                .peek()
                .map_or(false, |&(&rpos, _)| rpos.0 == target_pos);
            let is_join_change = join_iter
                .peek()
                .map_or(false, |&(&jpos, _)| jpos.0 == target_pos);
            let next_branch = if is_join_change {
                let (_, &jb) = join_iter.next().unwrap();
                jb
            } else {
                prev_branch
            };

            if is_recomb || prev_branch != next_branch {
                let dx = target_pos - curr_pos;
                let eps = (dx * 1e-4).min(1e-3).max(1e-7);
                let mut pre_pos = target_pos - eps;
                while pre_pos > curr_pos && self.arg.recombinations.contains_key(&OrdF64(pre_pos)) {
                    pre_pos = 0.5 * (curr_pos + pre_pos);
                }

                // 1. Emit [curr_pos, pre_pos)
                mut_sites.clear();
                while mi < self.arg.active_sites.len() {
                    let s_idx = self.arg.active_sites[mi];
                    if self.arg.site_pos[s_idx as usize] < pre_pos {
                        mut_sites.push(s_idx);
                        mi += 1;
                    } else {
                        break;
                    }
                }
                if !mut_sites.is_empty() {
                    tsp.mut_emit(
                        &self.arg,
                        self.mut_rate * (pre_pos - curr_pos),
                        pre_pos - curr_pos,
                        &mut_sites,
                        query_node,
                    );
                } else if pre_pos > curr_pos {
                    tsp.null_emit(&self.arg, self.mut_rate * (pre_pos - curr_pos), query_node);
                }

                // 2. Forward across [curr_pos, target_pos) to pre_pos (preserves exact rho)
                if dx > 0.0 && pre_pos > curr_pos {
                    let rho_step = self.rate_map.integrated_rho(curr_pos, target_pos, self.ne);
                    tsp.forward(rho_step);
                    step_coords.push(pre_pos);
                    mut_sites.clear();
                    while mi < self.arg.active_sites.len() {
                        let s_idx = self.arg.active_sites[mi];
                        if self.arg.site_pos[s_idx as usize] < target_pos {
                            mut_sites.push(s_idx);
                            mi += 1;
                        } else {
                            break;
                        }
                    }
                    if !mut_sites.is_empty() {
                        tsp.mut_emit(
                            &self.arg,
                            self.mut_rate * (target_pos - pre_pos),
                            target_pos - pre_pos,
                            &mut_sites,
                            query_node,
                        );
                    }
                }

                // 3. Transfer or recombine at target_pos
                if is_recomb {
                    let (_, r) = recomb_iter.next().unwrap();
                    tsp.transfer(r, prev_branch, next_branch, &self.arg.node_time);
                } else {
                    tsp.recombine(prev_branch, next_branch, &self.arg.node_time);
                }
                prev_branch = next_branch;
                step_coords.push(target_pos);
            } else {
                // Coarse grid step or query_node change
                let dx = target_pos - curr_pos;
                mut_sites.clear();
                while mi < self.arg.active_sites.len() {
                    let s_idx = self.arg.active_sites[mi];
                    if self.arg.site_pos[s_idx as usize] < target_pos {
                        mut_sites.push(s_idx);
                        mi += 1;
                    } else {
                        break;
                    }
                }
                if !mut_sites.is_empty() {
                    tsp.mut_emit(&self.arg, self.mut_rate * dx, dx, &mut_sites, query_node);
                } else {
                    tsp.null_emit(&self.arg, self.mut_rate * dx, query_node);
                }
                let rho_step = self.rate_map.integrated_rho(curr_pos, target_pos, self.ne);
                tsp.forward(rho_step);
                step_coords.push(target_pos);
            }

            if let Some(&(&qpos, &qb)) = query_iter.peek() {
                if qpos.0 <= target_pos {
                    query_node = qb.lower;
                    query_iter.next();
                }
            }
            curr_pos = target_pos;
        }

        if check_points.contains(&OrdF64(end)) {
            if let Some(r) = self.arg.recombinations.get(&OrdF64(end)) {
                tsp.sanity_check(r, &self.arg.node_time);
            }
        }

        let added_nodes =
            tsp.sample_joining_nodes(0, &step_coords, &mut self.arg, &mut self.rng);
        let mut added_branches = BTreeMap::new();
        for (pos, added_node) in &added_nodes {
            let qnode = self.arg.get_query_node_at(pos.0);
            added_branches.insert(*pos, Branch::new(qnode, *added_node));
        }
        for (&qpos, &qb) in self.arg.removed_branches.range((
            std::ops::Bound::Excluded(OrdF64(start)),
            std::ops::Bound::Excluded(OrdF64(end)),
        )) {
            if !added_branches.contains_key(&qpos) {
                if let Some((_, &prev_node)) = added_nodes.range(..=qpos).next_back() {
                    added_branches.insert(qpos, Branch::new(qb.lower, prev_node));
                }
            }
        }
        added_branches
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_vcf(n_haps: usize, n_sites: usize, seq_len: f64) -> VcfData {
        let mut rng = Rng::new(2025);
        let mut site_pos = Vec::with_capacity(n_sites);
        let mut site_carriers = Vec::with_capacity(n_sites);
        let mut hap_sites = vec![Vec::new(); n_haps];
        for s in 0..n_sites {
            site_pos.push(((s + 1) as f64) * seq_len / ((n_sites + 1) as f64));
            let mut carriers = Vec::new();
            let p = 0.1 + 0.4 * rng.uniform();
            for h in 0..n_haps {
                if rng.uniform() < p {
                    carriers.push(h as u32);
                    hap_sites[h].push(s as u32);
                }
            }
            if carriers.is_empty() {
                carriers.push(0);
                hap_sites[0].push(s as u32);
            }
            site_carriers.push(carriers);
        }
        VcfData {
            n_haps,
            site_pos,
            site_carriers,
            hap_sites,
            site_missing: vec![Vec::new(); n_sites],
            hap_missing: vec![Vec::new(); n_haps],
            removed_mutations: 0,
        }
    }

    fn default_test_cfg(seq_len: f64) -> SamplerConfig {
        SamplerConfig {
            diploid_ne: 10000.0,
            recomb_rate_bp: 1.2e-8,
            mut_rate_bp: 1.2e-8,
            sequence_length: seq_len,
            bsp_c: 0.1,
            tsp_q: 0.05,
            penalty: 0.01,
            polar: 0.5,
            seed: 42,
            use_pbwt: false,
            pbwt_k: 48,
            pbwt_a: 20,
            p_bern: 0.02,
            pbwt_refresh_bp: 10000.0,
            coalesced: false,
            max_step_bp: 200.0,
            max_snps_per_step: 2,
            use_simd: true,
            leaf_sweep_frac: 0.0,
            leaf_moves_per_iter: 0,
            do_rescale: true,
            rate_map: None,
        }
    }

    #[test]
    fn test_bsp_tsp_sampler_smoke() {
        let vcf = VcfData {
            n_haps: 6,
            site_pos: vec![1000.0, 2500.0, 4000.0, 6000.0, 8500.0],
            site_carriers: vec![
                vec![0, 1],
                vec![0, 1, 2],
                vec![3, 4],
                vec![2, 3, 4, 5],
                vec![0, 5],
            ],
            hap_sites: vec![
                vec![0, 1, 4],
                vec![0, 1],
                vec![1, 3],
                vec![2, 3],
                vec![2, 3],
                vec![3, 4],
            ],
            site_missing: vec![Vec::new(); 5],
            hap_missing: vec![Vec::new(); 6],
            removed_mutations: 0,
        };
        let cfg = default_test_cfg(10000.0);
        let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, BidirectionalPbwt::DEFAULT_STRIDE));
        let mut sampler = Sampler::new(cfg, &vcf, pbwt);
        sampler.iterative_start();
        let eval_pos = vec![2000.0, 5000.0, 8000.0];
        let pairs = vec![(0, 1), (0, 3), (3, 4)];
        let samples = sampler.internal_sample(2, 2, Some(&eval_pos), Some(&pairs));
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].len(), 9);
        for s in &samples {
            for &v in s {
                assert!(v > 0.0 && v.is_finite());
            }
        }
    }

    #[test]
    fn test_pbwt_active_set_smoke() {
        // 40 haplotypes -> ~79 branches; K=4, A=2 -> threshold K+A+8 = 14
        let vcf = make_synthetic_vcf(40, 60, 30000.0);
        let mut cfg = default_test_cfg(30000.0);
        cfg.use_pbwt = true;
        cfg.pbwt_k = 4;
        cfg.pbwt_a = 2;
        cfg.p_bern = 0.05;
        cfg.pbwt_refresh_bp = 5000.0;
        let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, BidirectionalPbwt::DEFAULT_STRIDE));
        let mut sampler = Sampler::new(cfg, &vcf, pbwt);
        sampler.iterative_start();

        // Direct test of build_active_branches at cut_time = 0.0
        let tree = sampler.arg.get_tree_at(15000.0);
        let mut allowed = vec![true; 40];
        allowed[0] = false;
        let mut nbuf = Vec::new();
        let mut vbuf = Vec::new();
        let mut pscratch = PbwtScratch::new(40);
        let active = build_active_branches(
            &tree,
            &sampler.arg.node_time,
            0.0,
            30,
            0,
            &allowed,
            &sampler.pbwt,
            &mut pscratch,
            4,
            2,
            None,
            &mut nbuf,
            &mut vbuf,
        )
        .expect("should return active set when n_valid > K+A+8");
        assert!(active.len() >= 6 && active.len() < vbuf.len());

        let eval_pos = vec![5000.0, 15000.0, 25000.0];
        let pairs = vec![(0, 1), (2, 15), (10, 39)];
        let samples = sampler.internal_sample(2, 6, Some(&eval_pos), Some(&pairs));
        assert_eq!(samples.len(), 2);
        assert!(
            sampler.stats.mcmc_pruned_calls > 0,
            "expected pruned MCMC calls, got pruned={} full={}",
            sampler.stats.mcmc_pruned_calls,
            sampler.stats.mcmc_full_calls
        );
        for s in &samples {
            for &v in s {
                assert!(v > 0.0 && v.is_finite());
            }
        }
    }

    #[test]
    fn test_coalesced_mode_smoke() {
        let vcf = make_synthetic_vcf(24, 50, 40000.0);
        let mut cfg = default_test_cfg(40000.0);
        cfg.use_pbwt = true;
        cfg.pbwt_k = 6;
        cfg.pbwt_a = 4;
        cfg.coalesced = true;
        cfg.max_step_bp = 200.0;
        let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, BidirectionalPbwt::DEFAULT_STRIDE));
        let mut sampler = Sampler::new(cfg, &vcf, pbwt);
        sampler.iterative_start();
        assert!(sampler.arg.bin_num < 300, "coalesced mode should have coarse grid");
        let eval_pos = vec![10000.0, 20000.0, 30000.0];
        let pairs = vec![(0, 1), (4, 12), (7, 20)];
        let samples = sampler.internal_sample(2, 2, Some(&eval_pos), Some(&pairs));
        assert_eq!(samples.len(), 2);
        for s in &samples {
            for &v in s {
                assert!(v > 0.0 && v.is_finite());
            }
        }
    }

    /// Exact analytical verification of detailed balance for the Bernoulli Auxiliary-Set Gibbs-MH kernel:
    /// |pi(x) P(x, y) - pi(y) P(y, x)| < 1e-15 across all state pairs (x, y),
    /// including states with multiple outside-S0 branches (k_cur != k_cand) and non-uniform proposal bias h(x).
    #[test]
    fn test_bernoulli_aux_set_exact_detailed_balance() {
        // Universe of 8 branches: S0 = {0, 1, 2}, outside U = {3, 4, 5, 6, 7} (5 outside branches -> 2^5 = 32 subsets R).
        // Each state x is a "path" using a subset of branches `outside_mask[x]` from U (0..=5 outside branches).
        // Target distribution: pi(x) = w(x) / h(x) where exact Gibbs on S0 U R proposes y proportional to w(y)
        // and the base SINGER MH ratio is h(x) / h(y) (like old_height / new_height).
        let outside_masks: [u8; 8] = [
            0b00000, // state 0: inside S0 (k=0)
            0b00000, // state 1: inside S0 (k=0)
            0b00001, // state 2: uses {3} (k=1)
            0b00010, // state 3: uses {4} (k=1)
            0b00011, // state 4: uses {3, 4} (k=2)
            0b01100, // state 5: uses {5, 6} (k=2)
            0b10101, // state 6: uses {3, 5, 7} (k=3)
            0b11110, // state 7: uses {4, 5, 6, 7} (k=4)
        ];
        let w: [f64; 8] = [1.7, 0.9, 2.3, 0.5, 1.1, 0.8, 1.9, 0.4];
        let h: [f64; 8] = [1.0, 1.4, 0.7, 2.1, 1.3, 0.9, 1.6, 0.6];

        let n_states = 8usize;
        let n_out = 5usize;
        let p_bern = 0.02_f64;

        let mut pi = [0.0; 8];
        let mut z = 0.0;
        for x in 0..n_states {
            pi[x] = w[x] / h[x];
            z += pi[x];
        }
        for v in &mut pi {
            *v /= z;
        }

        // Exact transition matrix P[x][y] by summing over all 2^5 realizations of R containing outside_masks[x]
        let mut trans = [[0.0_f64; 8]; 8];
        for x in 0..n_states {
            let mx = outside_masks[x];
            let kx = mx.count_ones() as i32;
            for r_mask in 0u8..(1u8 << n_out) {
                if (r_mask & mx) != mx {
                    continue;
                }
                let r_size = r_mask.count_ones() as i32;
                let q_r_given_x = p_bern.powi(r_size - kx) * (1.0 - p_bern).powi(n_out as i32 - r_size);

                // Conditional Gibbs normalization over all y with outside_masks[y] subset of r_mask
                let mut z_r = 0.0;
                for y in 0..n_states {
                    if (outside_masks[y] & r_mask) == outside_masks[y] {
                        z_r += w[y];
                    }
                }

                for y in 0..n_states {
                    if (outside_masks[y] & r_mask) != outside_masks[y] {
                        continue;
                    }
                    let prop_y = w[y] / z_r;
                    let ky = outside_masks[y].count_ones() as i32;
                    let ar = ((h[x] / h[y]) * p_bern.powi(kx - ky)).min(1.0);
                    trans[x][y] += q_r_given_x * prop_y * ar;
                    trans[x][x] += q_r_given_x * prop_y * (1.0 - ar);
                }
            }
        }

        let mut max_err = 0.0_f64;
        for x in 0..n_states {
            let row_sum: f64 = trans[x].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-14, "row {} sum = {}", x, row_sum);
            for y in 0..n_states {
                let lhs = pi[x] * trans[x][y];
                let rhs = pi[y] * trans[y][x];
                let err = (lhs - rhs).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 1e-15,
                    "Detailed balance violated at ({}, {}): lhs={} rhs={} err={}",
                    x,
                    y,
                    lhs,
                    rhs,
                    err
                );
            }
        }
        assert!(max_err < 1e-15);
    }

    fn verify_arg_tree_and_genotypes(arg: &Arg, vcf: &VcfData) {
        let n_haps = vcf.n_haps;
        // 1. Verify tree validity at start, mid, and near-end
        for &pos in &[0.0, arg.sequence_length * 0.5, arg.sequence_length - 1.0] {
            let tree = arg.get_tree_at(pos);
            let root = tree.local_root();
            assert!(root != NO_NODE && root != ROOT_NODE);
            for h in 1..=(n_haps as NodeId) {
                let mut curr = h;
                let mut steps = 0usize;
                while curr != ROOT_NODE {
                    let p = tree.parent(curr);
                    assert!(p != NO_NODE, "disconnected node {} at pos {}", curr, pos);
                    if p != ROOT_NODE {
                        assert!(
                            arg.node_time[p as usize] > arg.node_time[curr as usize],
                            "non-monotone time: parent {} ({}) <= child {} ({})",
                            p,
                            arg.node_time[p as usize],
                            curr,
                            arg.node_time[curr as usize]
                        );
                    }
                    curr = p;
                    steps += 1;
                    assert!(steps <= n_haps + 4, "cycle detected at pos {}", pos);
                }
            }
        }

        // 2. Verify genotype reconstruction at every site via mutation_branches
        let mut tree = Tree::with_capacity(2 * n_haps + 4);
        let recombs: Vec<(f64, &crate::arg::Recombination)> = arg
            .recombinations
            .iter()
            .filter(|(k, _)| k.0 < arg.sequence_length)
            .map(|(k, r)| (k.0, r))
            .collect();
        let mut ri = 0usize;
        for (s_idx, &spos) in vcf.site_pos.iter().enumerate() {
            while ri < recombs.len() && recombs[ri].0 <= spos {
                tree.forward_update(recombs[ri].1);
                ri += 1;
            }
            let mb = &arg.mutation_branches[s_idx];
            for h in 0..n_haps {
                let mut curr = (h + 1) as NodeId;
                let mut mut_count = 0usize;
                while curr != ROOT_NODE {
                    let p = tree.parent(curr);
                    let b = Branch::new(curr, p);
                    if mb.contains(&b) {
                        mut_count += 1;
                    }
                    curr = p;
                }
                let expected = if vcf.site_carriers[s_idx].binary_search(&(h as u32)).is_ok() {
                    1
                } else {
                    0
                };
                assert_eq!(
                    mut_count % 2,
                    expected,
                    "genotype mismatch at site {} hap {}",
                    s_idx,
                    h
                );
            }
        }
    }

    #[test]
    fn test_leaf_rethread_roundtrip_and_smoke() {
        let vcf = make_synthetic_vcf(40, 50, 25000.0);
        let eval_pos = vec![5000.0, 12500.0, 20000.0];
        let pairs = vec![(0, 1), (5, 20), (10, 39)];

        // Mode 1: --full
        {
            let mut cfg = default_test_cfg(25000.0);
            cfg.leaf_sweep_frac = 0.25;
            let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, BidirectionalPbwt::DEFAULT_STRIDE));
            let mut sampler = Sampler::new(cfg, &vcf, pbwt);
            sampler.iterative_start();
            let span = sampler.leaf_rethread(1);
            assert!((span - 25000.0).abs() < 1e-6);
            let samples = sampler.internal_sample(2, 2, Some(&eval_pos), Some(&pairs));
            assert_eq!(samples.len(), 2);
            assert!(sampler.stats.leaf_mcmc_calls >= 21);
            assert!(sampler.stats.leaf_mcmc_accepts >= 21);
            for s in &samples {
                for &v in s {
                    assert!(v > 0.0 && v.is_finite());
                }
            }
            verify_arg_tree_and_genotypes(&sampler.arg, &vcf);
        }

        // Mode 2: --pbwt + --coalesced
        {
            let mut cfg = default_test_cfg(25000.0);
            cfg.use_pbwt = true;
            cfg.pbwt_k = 6;
            cfg.pbwt_a = 4;
            cfg.p_bern = 0.05;
            cfg.pbwt_refresh_bp = 5000.0;
            cfg.coalesced = true;
            cfg.max_step_bp = 200.0;
            cfg.leaf_sweep_frac = 0.25;
            let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, BidirectionalPbwt::DEFAULT_STRIDE));
            let mut sampler = Sampler::new(cfg, &vcf, pbwt);
            sampler.iterative_start();
            let span = sampler.leaf_rethread(1);
            assert!((span - 25000.0).abs() < 1e-6);
            let samples = sampler.internal_sample(2, 2, Some(&eval_pos), Some(&pairs));
            assert_eq!(samples.len(), 2);
            assert!(sampler.stats.leaf_mcmc_calls >= 21);
            assert!(sampler.stats.leaf_mcmc_accepts > 0);
            for s in &samples {
                for &v in s {
                    assert!(v > 0.0 && v.is_finite());
                }
            }
            verify_arg_tree_and_genotypes(&sampler.arg, &vcf);
        }
    }

    /// Analytical verification (< 1e-15) that:
    /// 1. Single-leaf Bernoulli AuxSet Gibbs-MH kernel (h(x) == 1, alpha = min(1, p^(kx - ky)))
    ///    satisfies exact detailed balance wrt pi.
    /// 2. Mixture kernel P_mix = (1 - q) P_SGPR + q P_leaf preserves pi.
    /// 3. Composition kernel P_comp = P_leaf * P_SGPR preserves pi.
    #[test]
    fn test_leaf_mixture_exact_detailed_balance() {
        let outside_masks: [u8; 8] = [
            0b00000, 0b00000, 0b00001, 0b00010, 0b00011, 0b01100, 0b10101, 0b11110,
        ];
        let n_states = 8usize;
        let n_out = 5usize;
        let p_bern = 0.03_f64;

        // True target pi(x)
        let raw_pi: [f64; 8] = [1.7, 0.9, 2.3, 0.5, 1.1, 0.8, 1.9, 0.4];
        let z_pi: f64 = raw_pi.iter().sum();
        let mut pi = [0.0_f64; 8];
        for i in 0..n_states {
            pi[i] = raw_pi[i] / z_pi;
        }

        // Kernel 1: P_leaf (h(x) == 1, w_leaf(x) = pi(x), alpha = min(1, p^(kx - ky)))
        let mut p_leaf = [[0.0_f64; 8]; 8];
        for x in 0..n_states {
            let mx = outside_masks[x];
            let kx = mx.count_ones() as i32;
            for r_mask in 0u8..(1u8 << n_out) {
                if (r_mask & mx) != mx {
                    continue;
                }
                let r_size = r_mask.count_ones() as i32;
                let q_r = p_bern.powi(r_size - kx) * (1.0 - p_bern).powi(n_out as i32 - r_size);
                let mut z_r = 0.0;
                for y in 0..n_states {
                    if (outside_masks[y] & r_mask) == outside_masks[y] {
                        z_r += pi[y];
                    }
                }
                for y in 0..n_states {
                    if (outside_masks[y] & r_mask) != outside_masks[y] {
                        continue;
                    }
                    let prop_y = pi[y] / z_r;
                    let ky = outside_masks[y].count_ones() as i32;
                    let ar = p_bern.powi(kx - ky).min(1.0);
                    p_leaf[x][y] += q_r * prop_y * ar;
                    p_leaf[x][x] += q_r * prop_y * (1.0 - ar);
                }
            }
        }

        // Verify exact detailed balance for P_leaf
        for x in 0..n_states {
            let row_sum: f64 = p_leaf[x].iter().sum();
            assert!((row_sum - 1.0).abs() < 1e-14);
            for y in 0..n_states {
                let err = (pi[x] * p_leaf[x][y] - pi[y] * p_leaf[y][x]).abs();
                assert!(err < 1e-15, "P_leaf DB error at ({}, {}): {}", x, y, err);
            }
        }

        // Kernel 2: P_SGPR with non-uniform height Jacobian h(x), w_sgpr(x) = pi(x) * h(x)
        let h: [f64; 8] = [1.0, 1.4, 0.7, 2.1, 1.3, 0.9, 1.6, 0.6];
        let mut p_sgpr = [[0.0_f64; 8]; 8];
        for x in 0..n_states {
            let mx = outside_masks[x];
            let kx = mx.count_ones() as i32;
            for r_mask in 0u8..(1u8 << n_out) {
                if (r_mask & mx) != mx {
                    continue;
                }
                let r_size = r_mask.count_ones() as i32;
                let q_r = p_bern.powi(r_size - kx) * (1.0 - p_bern).powi(n_out as i32 - r_size);
                let mut z_r = 0.0;
                for y in 0..n_states {
                    if (outside_masks[y] & r_mask) == outside_masks[y] {
                        z_r += pi[y] * h[y];
                    }
                }
                for y in 0..n_states {
                    if (outside_masks[y] & r_mask) != outside_masks[y] {
                        continue;
                    }
                    let prop_y = (pi[y] * h[y]) / z_r;
                    let ky = outside_masks[y].count_ones() as i32;
                    let ar = ((h[x] / h[y]) * p_bern.powi(kx - ky)).min(1.0);
                    p_sgpr[x][y] += q_r * prop_y * ar;
                    p_sgpr[x][x] += q_r * prop_y * (1.0 - ar);
                }
            }
        }

        // Verify mixture P_mix = (1 - q) P_SGPR + q P_leaf preserves pi
        let q_mix = 0.25_f64;
        for y in 0..n_states {
            let mut pi_next = 0.0;
            for x in 0..n_states {
                let pm = (1.0 - q_mix) * p_sgpr[x][y] + q_mix * p_leaf[x][y];
                pi_next += pi[x] * pm;
            }
            assert!(
                (pi_next - pi[y]).abs() < 1e-15,
                "P_mix invariance violated at {}: {}",
                y,
                (pi_next - pi[y]).abs()
            );
        }

        // Verify composition P_comp = P_leaf * P_SGPR preserves pi
        for z in 0..n_states {
            let mut pi_comp = 0.0;
            for x in 0..n_states {
                let mut p_xz = 0.0;
                for y in 0..n_states {
                    p_xz += p_leaf[x][y] * p_sgpr[y][z];
                }
                pi_comp += pi[x] * p_xz;
            }
            assert!(
                (pi_comp - pi[z]).abs() < 1e-15,
                "P_comp invariance violated at {}: {}",
                z,
                (pi_comp - pi[z]).abs()
            );
        }
    }

    #[test]
    fn test_vcf_slice_window_and_multi_chain_deterministic() {
        let vcf = make_synthetic_vcf(20, 60, 40000.0);

        // 1. Verify VcfData::slice_window preserves exact site positions and carriers
        let win = vcf.slice_window(10000.0, 25000.0);
        let expected_indices: Vec<usize> = vcf
            .site_pos
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| if p >= 10000.0 && p < 25000.0 { Some(i) } else { None })
            .collect();
        assert_eq!(win.n_haps, vcf.n_haps);
        assert_eq!(win.n_sites(), expected_indices.len());
        for (new_i, &old_i) in expected_indices.iter().enumerate() {
            assert!((win.site_pos[new_i] - (vcf.site_pos[old_i] - 10000.0)).abs() < 1e-12);
            assert_eq!(win.site_carriers[new_i], vcf.site_carriers[old_i]);
            for &h in &win.site_carriers[new_i] {
                assert!(win.hap_sites[h as usize].binary_search(&(new_i as u32)).is_ok());
            }
        }

        // 2. Verify 2 chains with shared Arc<BidirectionalPbwt> on 2 threads match single-threaded runs
        let pbwt = Arc::new(BidirectionalPbwt::build(&win, BidirectionalPbwt::DEFAULT_STRIDE));
        let eval_pos = vec![3000.0, 7500.0, 12000.0];
        let pairs = vec![(0, 1), (4, 10), (7, 19)];

        let run_one = |seed: u64, pbwt_ref: Arc<BidirectionalPbwt>| -> Vec<Vec<f64>> {
            let mut cfg = default_test_cfg(15000.0);
            cfg.seed = seed;
            cfg.use_pbwt = true;
            cfg.pbwt_k = 6;
            cfg.pbwt_a = 4;
            cfg.coalesced = true;
            cfg.leaf_sweep_frac = 0.1;
            let mut sampler = Sampler::new(cfg, &win, pbwt_ref);
            sampler.iterative_start();
            sampler.internal_sample(2, 2, Some(&eval_pos), Some(&pairs))
        };

        let seq0 = run_one(100, Arc::clone(&pbwt));
        let seq1 = run_one(101, Arc::clone(&pbwt));

        let (par0, par1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| run_one(100, Arc::clone(&pbwt)));
            let h1 = s.spawn(|| run_one(101, Arc::clone(&pbwt)));
            (h0.join().unwrap(), h1.join().unwrap())
        });

        assert_eq!(seq0, par0);
        assert_eq!(seq1, par1);
        for row in par0.iter().chain(par1.iter()) {
            for &v in row {
                assert!(v > 0.0 && v.is_finite());
            }
        }
    }

    #[test]
    fn test_real_arg_full_vs_pbwt_posterior_parity() {
        let n_haps = 24;
        let n_sites = 24;
        let seq_len = 20_000.0;
        // Generate a tree-structured synthetic VCF (4 clades of 6 haplotypes with nested
        // sub-clades and a local recombination topology shift at L/2) so posterior TMRCAs
        // have strong, realistic biological signal across pairs and loci.
        let mut site_pos = Vec::with_capacity(n_sites);
        let mut site_carriers = Vec::with_capacity(n_sites);
        let mut hap_sites = vec![Vec::new(); n_haps];
        for s in 0..n_sites {
            let pos = ((s + 1) as f64) * seq_len / ((n_sites + 1) as f64);
            site_pos.push(pos);
            let mut carriers = Vec::new();
            let left_half = pos < 0.5 * seq_len;
            match s % 6 {
                0 => {
                    // Deep split: clades {0,1} vs {2,3} (shifted on right half)
                    for h in 0..n_haps {
                        let in_c = if left_half { h < 12 } else { h >= 6 && h < 18 };
                        if in_c {
                            carriers.push(h as u32);
                        }
                    }
                }
                1 => {
                    // Clade 0 (0..6)
                    for h in 0..6 {
                        carriers.push(h as u32);
                    }
                }
                2 => {
                    // Clade 1 (6..12)
                    for h in 6..12 {
                        carriers.push(h as u32);
                    }
                }
                3 => {
                    // Clade 2 (12..18)
                    for h in 12..18 {
                        carriers.push(h as u32);
                    }
                }
                4 => {
                    // Clade 3 (18..24)
                    for h in 18..24 {
                        carriers.push(h as u32);
                    }
                }
                _ => {
                    // Young sub-clade of 3 haplotypes
                    let base = ((s / 6) * 6) % n_haps;
                    for h in base..base + 3 {
                        carriers.push(h as u32);
                    }
                }
            }
            for &h in &carriers {
                hap_sites[h as usize].push(s as u32);
            }
            site_carriers.push(carriers);
        }
        let vcf = VcfData {
            n_haps,
            site_pos,
            site_carriers,
            hap_sites,
            site_missing: vec![Vec::new(); n_sites],
            hap_missing: vec![Vec::new(); n_haps],
            removed_mutations: 0,
        };
        let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, BidirectionalPbwt::DEFAULT_STRIDE));

        let eval_pos: Vec<f64> = (0..10)
            .map(|i| 1000.0 + (i as f64) * 2000.0)
            .collect();
        let mut prng = Rng::new(777);
        let mut pairs = Vec::with_capacity(15);
        while pairs.len() < 15 {
            let a = (prng.uniform() * (n_haps as f64)) as usize;
            let b = (prng.uniform() * (n_haps as f64)) as usize;
            if a != b {
                let p = if a < b { (a, b) } else { (b, a) };
                if !pairs.contains(&p) {
                    pairs.push(p);
                }
            }
        }

        // 1. Full exact BSP+TSP mode (do_rescale = false, bsp_c = 0.0, fixed-bins)
        let mut cfg_full = default_test_cfg(seq_len);
        cfg_full.seed = 101;
        cfg_full.use_pbwt = false;
        cfg_full.coalesced = false;
        cfg_full.bsp_c = 0.0;
        cfg_full.do_rescale = false;
        cfg_full.leaf_moves_per_iter = 2;
        let mut s_full = Sampler::new(cfg_full, &vcf, Arc::clone(&pbwt));
        s_full.iterative_start();
        let rows_full = s_full.internal_sample(120, 4, Some(&eval_pos), Some(&pairs));

        // 2. PBWT Bernoulli AuxSet strict mode (do_rescale = false, bsp_c = 0.0, fixed-bins)
        let mut cfg_pbwt = default_test_cfg(seq_len);
        cfg_pbwt.seed = 202;
        cfg_pbwt.use_pbwt = true;
        cfg_pbwt.pbwt_k = 4;
        cfg_pbwt.pbwt_a = 2;
        cfg_pbwt.p_bern = 0.05;
        cfg_pbwt.coalesced = false;
        cfg_pbwt.bsp_c = 0.0;
        cfg_pbwt.do_rescale = false;
        cfg_pbwt.leaf_moves_per_iter = 2;
        let mut s_pbwt = Sampler::new(cfg_pbwt, &vcf, Arc::clone(&pbwt));
        s_pbwt.iterative_start();
        let rows_pbwt = s_pbwt.internal_sample(120, 4, Some(&eval_pos), Some(&pairs));

        assert!(
            s_pbwt.stats.mcmc_pruned_calls > 100,
            "expected > 100 pruned MCMC calls, got {}",
            s_pbwt.stats.mcmc_pruned_calls
        );

        let burnin = 30;
        let n_cells = eval_pos.len() * pairs.len();
        let mut mean_full = vec![0.0_f64; n_cells];
        let mut mean_pbwt = vec![0.0_f64; n_cells];
        let kept = (rows_full.len() - burnin) as f64;
        for row in &rows_full[burnin..] {
            for (c, &v) in row.iter().enumerate() {
                mean_full[c] += v / kept;
            }
        }
        for row in &rows_pbwt[burnin..] {
            for (c, &v) in row.iter().enumerate() {
                mean_pbwt[c] += v / kept;
            }
        }

        let g_full: f64 = mean_full.iter().sum::<f64>() / (n_cells as f64);
        let g_pbwt: f64 = mean_pbwt.iter().sum::<f64>() / (n_cells as f64);
        let rel_diff = ((g_pbwt - g_full) / g_full).abs();

        let mut num = 0.0;
        let mut df = 0.0;
        let mut dp = 0.0;
        for c in 0..n_cells {
            let a = mean_full[c] - g_full;
            let b = mean_pbwt[c] - g_pbwt;
            num += a * b;
            df += a * a;
            dp += b * b;
        }
        let pearson_r = num / (df * dp).sqrt();

        assert!(
            pearson_r > 0.92,
            "full vs PBWT posterior mean TMRCA pearson_r={:.4} <= 0.92 (rel_diff={:.4})",
            pearson_r,
            rel_diff
        );
        assert!(
            rel_diff < 0.12,
            "full vs PBWT global mean rel_diff={:.4} >= 0.12 (g_full={:.4}, g_pbwt={:.4})",
            rel_diff,
            g_full,
            g_pbwt
        );
    }

    #[test]
    fn test_missing_genotype_marginalization() {
        use std::io::Write;
        let tmp_vcf = std::env::temp_dir().join("auxarg_test_missing_gt.vcf");
        {
            let mut f = std::fs::File::create(&tmp_vcf).expect("create temp vcf");
            writeln!(f, "##fileformat=VCFv4.2").unwrap();
            writeln!(f, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tI0\tI1\tI2\tI3").unwrap();
            // Site 0 @ 1000: hap0=1, hap1=., hap2=0, hap3=0, hap4=., hap5=., hap6=1, hap7=0
            writeln!(f, "1\t1000\t.\tA\tG\t.\tPASS\t.\tGT\t1|.\t0|0\t.|.\t1/0").unwrap();
            // Site 1 @ 3000: hap0=0, hap1=1, hap2=., hap3=1, hap4=0, hap5=0, hap6=., hap7=.
            writeln!(f, "1\t3000\t.\tC\tT\t.\tPASS\t.\tGT\t0|1\t.|1\t0|0\t.").unwrap();
            // Site 2 @ 6000: hap0=1, hap1=1, hap2=0, hap3=0, hap4=1, hap5=0, hap6=0, hap7=0
            writeln!(f, "1\t6000\t.\tG\tA\t.\tPASS\t.\tGT\t1|1\t0|0\t1|0\t0|0").unwrap();
        }

        let vcf = VcfData::load_diploid(&tmp_vcf, 0.0, 10_000.0).expect("load missing vcf");
        let _ = std::fs::remove_file(&tmp_vcf);

        assert_eq!(vcf.n_haps, 8);
        assert_eq!(vcf.n_sites(), 3);
        // Verify carriers and missing are accurately parsed and NOT silently cast to 0
        assert_eq!(vcf.site_carriers[0], vec![0, 6]);
        assert_eq!(vcf.site_missing[0], vec![1, 4, 5]);
        assert_eq!(vcf.site_carriers[1], vec![1, 3]);
        assert_eq!(vcf.site_missing[1], vec![2, 6, 7]);
        assert_eq!(vcf.site_carriers[2], vec![0, 1, 4]);
        assert!(vcf.site_missing[2].is_empty());

        assert_eq!(vcf.hap_missing[1], vec![0]);
        assert_eq!(vcf.hap_missing[2], vec![1]);
        assert_eq!(vcf.hap_missing[4], vec![0]);
        assert_eq!(vcf.hap_missing[6], vec![1]);
        assert_eq!(vcf.hap_missing[7], vec![1]);

        // Verify slice_window preserves missing genotypes
        let sliced = vcf.slice_window(500.0, 4000.0);
        assert_eq!(sliced.n_sites(), 2);
        assert_eq!(sliced.site_missing[0], vec![1, 4, 5]);
        assert_eq!(sliced.site_missing[1], vec![2, 6, 7]);

        // Run through Sampler + tskit_writer cleanly
        let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, BidirectionalPbwt::DEFAULT_STRIDE));
        let mut cfg = default_test_cfg(10_000.0);
        cfg.coalesced = true;
        let mut sampler = Sampler::new(cfg, &vcf, pbwt);
        assert!(sampler.arg.is_missing(2, 0)); // leaf 2 = hap 1
        assert!(!sampler.arg.is_missing(1, 0)); // leaf 1 = hap 0
        sampler.iterative_start();
        let eval_pos = vec![1500.0, 4500.0, 8000.0];
        let pairs = vec![(0, 1), (2, 3), (4, 6)];
        let samples = sampler.internal_sample(3, 2, Some(&eval_pos), Some(&pairs));
        assert_eq!(samples.len(), 3);
        for row in &samples {
            for &v in row {
                assert!(v.is_finite() && v > 0.0);
            }
        }

        let tmp_trees = std::env::temp_dir().join("auxarg_test_missing_gt.trees");
        crate::tskit_writer::write_tskit_trees(&sampler.arg, &tmp_trees, 0.0)
            .expect("write tskit trees with missing gt");
        let meta = std::fs::metadata(&tmp_trees).expect("trees file metadata");
        assert!(meta.len() > 0);
        let _ = std::fs::remove_file(&tmp_trees);

        // Reverse-direction test: an already-threaded leaf (branch.lower) is missing at a
        // derived site (su = 1), and a new query leaf with s0 = 1 joins onto its branch.
        // Verify:
        // 1. Zero fake mutation is added on (joining_branch.lower, added_branch.upper).
        // 2. PolarEmission::mut_emit and Tsp::mut_emit give neutral / unpenalized likelihood
        //    identical to null_emit when s0 == su despite joining_branch.lower being missing.
        let mut rev_arg = Arg::new(20_000.0, 10_000.0, &vcf);
        let missing_leaf: NodeId = 2; // hap 1, missing at site 0
        let query_leaf: NodeId = 1; // hap 0, derived (s0 = 1) at site 0
        assert!(rev_arg.is_missing(missing_leaf, 0));
        assert!(!rev_arg.is_missing(query_leaf, 0));
        assert_eq!(rev_arg.get_state(query_leaf, 0), 1);

        let upper_node = rev_arg.alloc_node(2.0);
        rev_arg.write_state(upper_node, 0, 1); // su = 1
        let mid_node = rev_arg.alloc_node(1.0);
        let joining_branch = Branch::new(missing_leaf, upper_node);
        let added_branch = Branch::new(query_leaf, mid_node);

        // (1) map_mutation must NOT inject a fake terminal mutation on (missing_leaf, mid_node)
        rev_arg.map_mutation(0, joining_branch, added_branch);
        assert_eq!(rev_arg.get_state(mid_node, 0), 1);
        let lower_split = Branch::new(joining_branch.lower, added_branch.upper);
        let upper_split = Branch::new(added_branch.upper, joining_branch.upper);
        assert!(
            !rev_arg.mutation_branches[0].contains(&lower_split),
            "unexpected fake mutation on missing lower branch"
        );
        assert!(
            !rev_arg.mutation_branches[0].contains(&upper_split),
            "unexpected mutation on upper split branch"
        );
        assert!(
            !rev_arg.mutation_branches[0].contains(&added_branch),
            "unexpected mutation on added branch when s0 == su"
        );

        // (2a) PolarEmission::mut_emit must match null_emit (unpenalized)
        let pe = PolarEmission::new(0.01, 0.5);
        let theta = 0.01;
        let bin_size = 100.0;
        let p_mut = pe.mut_emit(&rev_arg, joining_branch, 1.0, theta, bin_size, &[0], query_leaf);
        let p_null = pe.null_emit(&rev_arg, joining_branch, 1.0, theta, query_leaf);
        assert!(
            (p_mut - p_null).abs() <= 1e-12,
            "PolarEmission::mut_emit ({}) != null_emit ({}) for missing branch.lower with s0 == su",
            p_mut,
            p_null
        );

        // (2b) Tsp::mut_emit must match Tsp::null_emit (zero mutation emissions)
        let mut tsp_mut = Tsp::new(0.05);
        tsp_mut.start(joining_branch, 0.0, &rev_arg.node_time);
        tsp_mut.mut_emit(&rev_arg, theta, bin_size, &[0], query_leaf);

        let mut tsp_null = Tsp::new(0.05);
        tsp_null.start(joining_branch, 0.0, &rev_arg.node_time);
        tsp_null.null_emit(&rev_arg, theta, query_leaf);

        assert!(!tsp_mut.forward_probs[0].is_empty());
        assert_eq!(tsp_mut.forward_probs[0].len(), tsp_null.forward_probs[0].len());
        for (a, b) in tsp_mut.forward_probs[0]
            .iter()
            .zip(tsp_null.forward_probs[0].iter())
        {
            assert!(
                (a - b).abs() <= 1e-12,
                "Tsp::mut_emit ({}) != Tsp::null_emit ({}) for missing branch.lower with s0 == su",
                a,
                b
            );
        }
    }
}
