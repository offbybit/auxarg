use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::arg::{Arg, Branch, NodeId, OrdF64, Recombination, Tree, NO_NODE, ROOT_NODE};
use crate::coal::ApproxCoalCalc;
use crate::emission::PolarEmission;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct BspInterval {
    pub branch: Branch,
    pub lb: f64,
    pub ub: f64,
    pub weight: f64,
    pub time: f64,
    pub start_pos: usize,
    pub node: NodeId,
    pub is_full: bool,
    pub source_weights: Vec<f64>,
    pub source_intervals: Vec<usize>,
}

impl BspInterval {
    #[allow(dead_code)]
    #[inline]
    pub fn full(&self, cut_time: f64, node_time: &[f64]) -> bool {
        self.lb == cut_time.max(node_time[self.branch.lower as usize])
            && self.ub == node_time[self.branch.upper as usize]
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct IntervalKey {
    branch: Branch,
    ub: OrdF64,
    lb: OrdF64,
}

/// Inline small-vector entry for `transfer` to avoid heap allocations per recombination.
struct TransferEntry {
    key: IntervalKey,
    len: usize,
    ws: [f64; 4],
    ivs: [usize; 4],
    extra_ws: Vec<f64>,
    extra_ivs: Vec<usize>,
}

impl TransferEntry {
    #[inline]
    fn new_empty(key: IntervalKey) -> Self {
        Self {
            key,
            len: 0,
            ws: [0.0; 4],
            ivs: [0; 4],
            extra_ws: Vec::new(),
            extra_ivs: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, w: f64, iv: usize) {
        if self.len < 4 {
            self.ws[self.len] = w;
            self.ivs[self.len] = iv;
        } else {
            self.extra_ws.push(w);
            self.extra_ivs.push(iv);
        }
        self.len += 1;
    }

    #[inline]
    fn sum_weights(&self) -> f64 {
        let mut s = 0.0;
        let n_in = self.len.min(4);
        for i in 0..n_in {
            s += self.ws[i];
        }
        for &w in &self.extra_ws {
            s += w;
        }
        s
    }

    #[inline]
    fn first_src(&self) -> usize {
        self.ivs[0]
    }

    #[inline]
    fn into_vecs(self) -> (Vec<f64>, Vec<usize>) {
        if self.len == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut wv = Vec::with_capacity(self.len);
        let mut iv = Vec::with_capacity(self.len);
        let n_in = self.len.min(4);
        wv.extend_from_slice(&self.ws[..n_in]);
        iv.extend_from_slice(&self.ivs[..n_in]);
        if self.len > 4 {
            wv.extend_from_slice(&self.extra_ws);
            iv.extend_from_slice(&self.extra_ivs);
        }
        (wv, iv)
    }
}

#[inline]
fn bsp_forward_scalar(
    prev: &[f64],
    recomb_probs: &[f64],
    recomb_weights: &[f64],
    next: &mut [f64],
) -> f64 {
    let dim = prev.len();
    let mut rsum = 0.0;
    for i in 0..dim {
        rsum += recomb_probs[i] * prev[i];
    }
    for i in 0..dim {
        next[i] = prev[i] * (1.0 - recomb_probs[i]) + rsum * recomb_weights[i];
    }
    rsum
}

#[inline]
fn bsp_scale_norm_scalar(curr: &mut [f64], emit: &[f64], epsilon: f64) {
    let dim = curr.len();
    let mut ws = 0.0;
    for i in 0..dim {
        if curr[i] > 0.0 {
            curr[i] = epsilon.max(curr[i] * emit[i]);
            ws += curr[i];
        }
    }
    debug_assert!(ws > 0.0);
    let inv = 1.0 / ws;
    for i in 0..dim {
        curr[i] *= inv;
    }
}

#[inline]
fn bsp_null_emit_exp_scalar(rates: &[f64], theta: f64, out: &mut [f64]) {
    let neg_theta = -theta;
    for i in 0..rates.len() {
        out[i] = (neg_theta * rates[i]).exp();
    }
}

#[inline]
fn bsp_recomb_probs_coalesced_scalar(
    time_points: &[f64],
    cut_time: f64,
    rho: f64,
    out: &mut [f64],
) {
    for i in 0..time_points.len() {
        let z = (rho * (time_points[i] - cut_time)).max(0.0);
        out[i] = (-(-z).exp_m1()).min(0.999999);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_neg_4pd_avx2(vx: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;

    // Compute exp(-x) for x >= 0 to < 1e-14 accuracy using Cody-Waite range reduction + degree-11 polynomial.
    let vzero = _mm256_setzero_pd();
    let vmax_x = _mm256_set1_pd(708.0);
    let x = _mm256_max_pd(vzero, vx);
    let underflow_mask = _mm256_cmp_pd(x, vmax_x, _CMP_LT_OQ);
    let x_clamped = _mm256_min_pd(x, vmax_x);

    let vneg_inv_ln2 = _mm256_set1_pd(-1.44269504088896340736_f64);
    let vln2_hi = _mm256_set1_pd(0.693147180369123816490_f64);
    let vln2_lo = _mm256_set1_pd(1.90821492927058770002e-10_f64);

    let k = _mm256_round_pd(
        _mm256_mul_pd(x_clamped, vneg_inv_ln2),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    // r = -x_clamped - k * LN2_HI - k * LN2_LO
    let neg_x = _mm256_sub_pd(vzero, x_clamped);
    let r = _mm256_fnmadd_pd(k, vln2_hi, neg_x);
    let r = _mm256_fnmadd_pd(k, vln2_lo, r);

    // Horner/Estrin degree-11 Taylor polynomial for exp(r) on |r| <= 0.347
    let c1 = _mm256_set1_pd(1.0);
    let c2 = _mm256_set1_pd(0.5);
    let c3 = _mm256_set1_pd(1.0 / 6.0);
    let c4 = _mm256_set1_pd(1.0 / 24.0);
    let c5 = _mm256_set1_pd(1.0 / 120.0);
    let c6 = _mm256_set1_pd(1.0 / 720.0);
    let c7 = _mm256_set1_pd(1.0 / 5040.0);
    let c8 = _mm256_set1_pd(1.0 / 40320.0);
    let c9 = _mm256_set1_pd(1.0 / 362880.0);
    let c10 = _mm256_set1_pd(1.0 / 3628800.0);
    let c11 = _mm256_set1_pd(1.0 / 39916800.0);

    let mut poly = _mm256_fmadd_pd(r, c11, c10);
    poly = _mm256_fmadd_pd(r, poly, c9);
    poly = _mm256_fmadd_pd(r, poly, c8);
    poly = _mm256_fmadd_pd(r, poly, c7);
    poly = _mm256_fmadd_pd(r, poly, c6);
    poly = _mm256_fmadd_pd(r, poly, c5);
    poly = _mm256_fmadd_pd(r, poly, c4);
    poly = _mm256_fmadd_pd(r, poly, c3);
    poly = _mm256_fmadd_pd(r, poly, c2);
    poly = _mm256_fmadd_pd(r, poly, c1);
    poly = _mm256_fmadd_pd(r, poly, c1);

    // Scale by 2^k
    let ki32 = _mm256_cvtpd_epi32(k);
    let ki64 = _mm256_cvtepi32_epi64(ki32);
    let bias = _mm256_set1_epi64x(1023);
    let pow2k = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(ki64, bias), 52));
    let res = _mm256_mul_pd(poly, pow2k);
    _mm256_and_pd(underflow_mask, res)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bsp_null_emit_exp_avx2(rates: &[f64], theta: f64, out: &mut [f64]) {
    use std::arch::x86_64::*;

    let dim = rates.len();
    let chunks = dim / 4;
    let r_ptr = rates.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let vtheta = _mm256_set1_pd(theta);

    let mut i = 0usize;
    for _ in 0..chunks {
        let vr = _mm256_loadu_pd(r_ptr.add(i));
        let vx = _mm256_mul_pd(vtheta, vr);
        let ve = exp_neg_4pd_avx2(vx);
        _mm256_storeu_pd(o_ptr.add(i), ve);
        i += 4;
    }
    let neg_theta = -theta;
    while i < dim {
        *o_ptr.add(i) = (neg_theta * *r_ptr.add(i)).exp();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bsp_recomb_probs_coalesced_avx2(
    time_points: &[f64],
    cut_time: f64,
    rho: f64,
    out: &mut [f64],
) {
    use std::arch::x86_64::*;

    let dim = time_points.len();
    let chunks = dim / 4;
    let t_ptr = time_points.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let vcut = _mm256_set1_pd(cut_time);
    let vrho = _mm256_set1_pd(rho);
    let vzero = _mm256_setzero_pd();
    let vone = _mm256_set1_pd(1.0);
    let vmax_p = _mm256_set1_pd(0.999999);

    let mut i = 0usize;
    for _ in 0..chunks {
        let vt = _mm256_loadu_pd(t_ptr.add(i));
        let vz = _mm256_max_pd(vzero, _mm256_mul_pd(vrho, _mm256_sub_pd(vt, vcut)));
        let ve = exp_neg_4pd_avx2(vz);
        let vp = _mm256_min_pd(vmax_p, _mm256_sub_pd(vone, ve));
        _mm256_storeu_pd(o_ptr.add(i), vp);
        i += 4;
    }
    while i < dim {
        let z = (rho * (*t_ptr.add(i) - cut_time)).max(0.0);
        *o_ptr.add(i) = (-(-z).exp_m1()).min(0.999999);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bsp_forward_avx2(
    prev: &[f64],
    recomb_probs: &[f64],
    recomb_weights: &[f64],
    next: &mut [f64],
) -> f64 {
    use std::arch::x86_64::*;

    let dim = prev.len();
    let chunks = dim / 4;
    let p_ptr = prev.as_ptr();
    let rp_ptr = recomb_probs.as_ptr();
    let rw_ptr = recomb_weights.as_ptr();
    let n_ptr = next.as_mut_ptr();

    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    for _ in 0..chunks {
        let vp = _mm256_loadu_pd(p_ptr.add(i));
        let vrp = _mm256_loadu_pd(rp_ptr.add(i));
        acc = _mm256_fmadd_pd(vrp, vp, acc);
        i += 4;
    }
    let hi = _mm256_extractf128_pd(acc, 1);
    let lo = _mm256_castpd256_pd128(acc);
    let sum2 = _mm_add_pd(lo, hi);
    let sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    let mut rsum = _mm_cvtsd_f64(sum1);

    while i < dim {
        rsum += *rp_ptr.add(i) * *p_ptr.add(i);
        i += 1;
    }

    let vrsum = _mm256_set1_pd(rsum);
    let mut j = 0usize;
    for _ in 0..chunks {
        let vp = _mm256_loadu_pd(p_ptr.add(j));
        let vrp = _mm256_loadu_pd(rp_ptr.add(j));
        let vrw = _mm256_loadu_pd(rw_ptr.add(j));
        let stay = _mm256_fnmadd_pd(vp, vrp, vp);
        let res = _mm256_fmadd_pd(vrsum, vrw, stay);
        _mm256_storeu_pd(n_ptr.add(j), res);
        j += 4;
    }
    while j < dim {
        let p = *p_ptr.add(j);
        let rp = *rp_ptr.add(j);
        let rw = *rw_ptr.add(j);
        *n_ptr.add(j) = p * (1.0 - rp) + rsum * rw;
        j += 1;
    }
    rsum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bsp_scale_norm_avx2(curr: &mut [f64], emit: &[f64], epsilon: f64) {
    use std::arch::x86_64::*;

    let dim = curr.len();
    let chunks = dim / 4;
    let c_ptr = curr.as_mut_ptr();
    let e_ptr = emit.as_ptr();

    let vzero = _mm256_setzero_pd();
    let veps = _mm256_set1_pd(epsilon);
    let mut vsum = _mm256_setzero_pd();

    let mut i = 0usize;
    for _ in 0..chunks {
        let vc = _mm256_loadu_pd(c_ptr.add(i));
        let ve = _mm256_loadu_pd(e_ptr.add(i));
        let mask = _mm256_cmp_pd(vc, vzero, _CMP_GT_OQ);
        let prod = _mm256_max_pd(veps, _mm256_mul_pd(vc, ve));
        let vnew = _mm256_and_pd(mask, prod);
        _mm256_storeu_pd(c_ptr.add(i), vnew);
        vsum = _mm256_add_pd(vsum, vnew);
        i += 4;
    }
    let hi = _mm256_extractf128_pd(vsum, 1);
    let lo = _mm256_castpd256_pd128(vsum);
    let sum2 = _mm_add_pd(lo, hi);
    let sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    let mut ws = _mm_cvtsd_f64(sum1);

    while i < dim {
        let c = *c_ptr.add(i);
        if c > 0.0 {
            let v = epsilon.max(c * *e_ptr.add(i));
            *c_ptr.add(i) = v;
            ws += v;
        }
        i += 1;
    }
    debug_assert!(ws > 0.0);
    let inv = 1.0 / ws;
    let vinv = _mm256_set1_pd(inv);
    let mut j = 0usize;
    for _ in 0..chunks {
        let vc = _mm256_loadu_pd(c_ptr.add(j));
        _mm256_storeu_pd(c_ptr.add(j), _mm256_mul_pd(vc, vinv));
        j += 4;
    }
    while j < dim {
        *c_ptr.add(j) *= inv;
        j += 1;
    }
}

/// Exact port of SINGER's `approx_BSP.{hpp,cpp}` with flat contiguous `forward_probs` & `state_spaces`,
/// continuous-time coalesced SMC mode, AVX2/FMA SIMD kernels (including vectorized exp),
/// O(1) stamp `mut_emit`, zero-allocation transfer scratch, and exact PBWT active-set support.
pub struct ApproxBsp {
    pub cut_time: f64,
    pub cutoff: f64,
    pub epsilon: f64,
    pub eh: PolarEmission,
    pub check_points: BTreeSet<OrdF64>,
    pub coalesced: bool,
    pub use_avx2: bool,
    pub active_mode: bool,

    pub rhos: Vec<f64>,
    pub recomb_sums: Vec<f64>,
    pub weight_sums: Vec<f64>,

    pub curr_index: usize,
    pub arena: Vec<BspInterval>,
    /// Flat contiguous storage for breakpoint state spaces: `(step_index, start, end)`.
    state_space_index: Vec<(usize, usize, usize)>,
    state_space_data: Vec<usize>,
    pub curr_intervals: Vec<usize>,

    pub cc: ApproxCoalCalc,

    prev_rho: f64,
    prev_theta: f64,
    prev_node: NodeId,
    rates_node: NodeId,

    dim: usize,
    recomb_sum: f64,
    weight_sum: f64,
    time_points: Vec<f64>,
    raw_weights: Vec<f64>,
    curr_branches: Vec<Branch>,
    interval_is_full: Vec<bool>,
    null_emit_rates: Vec<f64>,
    recomb_probs: Vec<f64>,
    recomb_weights: Vec<f64>,
    null_emit_probs: Vec<f64>,
    mut_emit_probs: Vec<f64>,
    sample_index: usize,

    /// Flat contiguous storage for all forward probability rows.
    pub forward_probs_data: Vec<f64>,
    pub row_offsets: Vec<usize>,
    /// Set of branches currently in `curr_intervals` for O(1) untouched-recombination detection.
    active_branch_set: HashSet<Branch>,

    /// Reusable scratch buffers for zero-allocation `transfer` and stamp-based `mut_emit`.
    transfer_entries: Vec<TransferEntry>,
    temp_probs: Vec<f64>,
    temp_intervals: Vec<usize>,
    node_stamp: Vec<u32>,
    cur_stamp: u32,
}

impl ApproxBsp {
    pub fn new(cutoff: f64, eh: PolarEmission, coalesced: bool, use_simd: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 =
            use_simd && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = {
            let _ = use_simd;
            false
        };

        let mut row_offsets = Vec::new();
        row_offsets.push(0);

        Self {
            cut_time: 0.0,
            cutoff,
            epsilon: 1e-30,
            eh,
            check_points: BTreeSet::new(),
            coalesced,
            use_avx2,
            active_mode: false,
            rhos: Vec::new(),
            recomb_sums: Vec::new(),
            weight_sums: Vec::new(),
            curr_index: 0,
            arena: Vec::new(),
            state_space_index: Vec::new(),
            state_space_data: Vec::new(),
            curr_intervals: Vec::new(),
            cc: ApproxCoalCalc::new(0.0),
            prev_rho: -1.0,
            prev_theta: -1.0,
            prev_node: NO_NODE,
            rates_node: NO_NODE,
            dim: 0,
            recomb_sum: 0.0,
            weight_sum: 0.0,
            time_points: Vec::new(),
            raw_weights: Vec::new(),
            curr_branches: Vec::new(),
            interval_is_full: Vec::new(),
            null_emit_rates: Vec::new(),
            recomb_probs: Vec::new(),
            recomb_weights: Vec::new(),
            null_emit_probs: Vec::new(),
            mut_emit_probs: Vec::new(),
            sample_index: 0,
            forward_probs_data: Vec::new(),
            row_offsets,
            active_branch_set: HashSet::new(),
            transfer_entries: Vec::with_capacity(8),
            temp_probs: Vec::with_capacity(256),
            temp_intervals: Vec::with_capacity(256),
            node_stamp: Vec::new(),
            cur_stamp: 0,
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn touches_recomb(&self, r: &Recombination) -> bool {
        self.active_branch_set.contains(&r.source_branch)
            || self.active_branch_set.contains(&r.target_branch)
            || self.active_branch_set.contains(&r.source_sister_branch)
            || self.active_branch_set.contains(&r.source_parent_branch)
    }

    #[inline]
    fn rebuild_active_branch_set(&mut self) {
        self.active_branch_set.clear();
        for &b in &self.curr_branches {
            self.active_branch_set.insert(b);
        }
    }

    #[inline]
    fn push_state_space(&mut self, idx: usize) {
        let s = self.state_space_data.len();
        self.state_space_data.extend_from_slice(&self.curr_intervals);
        let e = self.state_space_data.len();
        self.state_space_index.push((idx, s, e));
    }

    pub fn reserve_memory(&mut self, length: usize, est_dim: usize) {
        self.row_offsets.reserve(length + 1);
        self.forward_probs_data
            .reserve((length + 1).saturating_mul(est_dim.max(1)));
        self.rhos.reserve(length);
        self.recomb_sums.reserve(length);
        self.weight_sums.reserve(length + 1);
    }

    pub fn set_check_points(&mut self, cp: BTreeSet<OrdF64>) {
        self.check_points = cp;
    }

    #[inline]
    fn row(&self, r: usize) -> &[f64] {
        let s = self.row_offsets[r];
        let e = self.row_offsets[r + 1];
        &self.forward_probs_data[s..e]
    }

    #[inline]
    fn push_row(&mut self, slice: &[f64]) {
        self.forward_probs_data.extend_from_slice(slice);
        self.row_offsets.push(self.forward_probs_data.len());
    }

    #[inline]
    fn create_interval(
        &mut self,
        branch: Branch,
        lb: f64,
        ub: f64,
        init_pos: usize,
        is_full: bool,
    ) -> usize {
        let id = self.arena.len();
        self.arena.push(BspInterval {
            branch,
            lb,
            ub,
            weight: 0.0,
            time: 0.0,
            start_pos: init_pos,
            node: NO_NODE,
            is_full,
            source_weights: Vec::new(),
            source_intervals: Vec::new(),
        });
        id
    }

    #[inline]
    fn add_transfer_entry(&mut self, key: IntervalKey, weight: f64, src_id: usize) {
        for entry in &mut self.transfer_entries {
            if entry.key == key {
                entry.push(weight, src_id);
                return;
            }
        }
        let mut e = TransferEntry::new_empty(key);
        e.push(weight, src_id);
        self.transfer_entries.push(e);
    }

    #[inline]
    fn ensure_transfer_entry(&mut self, key: IntervalKey) {
        for entry in &self.transfer_entries {
            if entry.key == key {
                return;
            }
        }
        self.transfer_entries.push(TransferEntry::new_empty(key));
    }

    pub fn start(&mut self, tree: &Tree, cut_time: f64, node_time: &[f64]) {
        self.active_mode = false;
        self.cut_time = cut_time;
        self.curr_index = 0;
        self.cc = ApproxCoalCalc::new(cut_time);

        let mut branches: Vec<Branch> = tree
            .iter_branches()
            .filter(|b| node_time[b.upper as usize] > cut_time)
            .collect();
        branches.sort_by(|a, b| {
            node_time[a.upper as usize]
                .total_cmp(&node_time[b.upper as usize])
                .then_with(|| a.upper.cmp(&b.upper))
                .then_with(|| node_time[a.lower as usize].total_cmp(&node_time[b.lower as usize]))
                .then_with(|| a.lower.cmp(&b.lower))
        });

        let mut n0 = 0i32;
        for &b in &branches {
            if node_time[b.upper as usize] > cut_time && node_time[b.lower as usize] <= cut_time {
                n0 += 1;
            }
        }
        self.cc.set_n0(n0);

        let mut temp = Vec::with_capacity(branches.len());
        for &b in &branches {
            let lb = cut_time.max(node_time[b.lower as usize]);
            let ub = node_time[b.upper as usize];
            let p = self.cc.prob(lb, ub);
            let id = self.create_interval(b, lb, ub, 0, true);
            self.curr_intervals.push(id);
            temp.push(p);
        }
        self.cutoff = 0.01_f64.min(self.cutoff / (self.curr_intervals.len().max(1) as f64));
        self.push_row(&temp);
        self.weight_sums.push(0.0);
        self.set_dimensions();
        self.compute_interval_info();
        self.rebuild_active_branch_set();
        self.push_state_space(0);
    }

    pub fn start_active(
        &mut self,
        tree: &Tree,
        cut_time: f64,
        node_time: &[f64],
        active_branches: &HashSet<Branch>,
        n_valid_full: usize,
    ) {
        self.active_mode = true;
        self.cut_time = cut_time;
        self.curr_index = 0;
        self.cc = ApproxCoalCalc::new(cut_time);

        let mut n0 = 0i32;
        let mut branches: Vec<Branch> = Vec::with_capacity(active_branches.len());
        for b in tree.iter_branches() {
            if node_time[b.upper as usize] > cut_time {
                if node_time[b.lower as usize] <= cut_time {
                    n0 += 1;
                }
                if active_branches.contains(&b) {
                    branches.push(b);
                }
            }
        }
        self.cc.set_n0(n0);

        branches.sort_by(|a, b| {
            node_time[a.upper as usize]
                .total_cmp(&node_time[b.upper as usize])
                .then_with(|| a.upper.cmp(&b.upper))
                .then_with(|| node_time[a.lower as usize].total_cmp(&node_time[b.lower as usize]))
                .then_with(|| a.lower.cmp(&b.lower))
        });

        let mut temp = Vec::with_capacity(branches.len());
        let mut sum_p = 0.0;
        for &b in &branches {
            let lb = cut_time.max(node_time[b.lower as usize]);
            let ub = node_time[b.upper as usize];
            let p = self.cc.prob(lb, ub);
            let id = self.create_interval(b, lb, ub, 0, true);
            self.curr_intervals.push(id);
            temp.push(p);
            sum_p += p;
        }
        if sum_p > 0.0 {
            let inv = 1.0 / sum_p;
            for v in &mut temp {
                *v *= inv;
            }
        } else if !temp.is_empty() {
            let u = 1.0 / (temp.len() as f64);
            temp.fill(u);
        }

        self.cutoff = 0.01_f64.min(self.cutoff / (n_valid_full.max(1) as f64));
        self.push_row(&temp);
        self.weight_sums.push(0.0);
        self.set_dimensions();
        self.compute_interval_info();
        self.rebuild_active_branch_set();
        self.push_state_space(0);
    }

    #[inline]
    pub fn get_recomb_prob(&self, rho: f64, t: f64) -> f64 {
        if self.coalesced {
            let z = (rho * (t - self.cut_time)).max(0.0);
            (-(-z).exp_m1()).min(0.999999)
        } else {
            let dt = t - self.cut_time;
            rho * dt * (-rho * dt).exp()
        }
    }

    pub fn forward(&mut self, rho: f64, _node_time: &[f64]) {
        self.rhos.push(rho);
        if self.prev_rho != rho {
            self.compute_recomb_probs_and_weights(rho);
            self.prev_rho = rho;
        }
        self.curr_index += 1;

        let prev_start = self.row_offsets[self.curr_index - 1];
        let prev_end = self.row_offsets[self.curr_index];
        let next_start = self.forward_probs_data.len();
        self.forward_probs_data.resize(next_start + self.dim, 0.0);

        let (left, right) = self.forward_probs_data.split_at_mut(next_start);
        let prev = &left[prev_start..prev_end];
        let next = &mut right[..self.dim];

        let rsum = if self.use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                bsp_forward_avx2(prev, &self.recomb_probs, &self.recomb_weights, next)
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                bsp_forward_scalar(prev, &self.recomb_probs, &self.recomb_weights, next)
            }
        } else {
            bsp_forward_scalar(prev, &self.recomb_probs, &self.recomb_weights, next)
        };

        self.recomb_sum = rsum;
        self.row_offsets.push(next_start + self.dim);
        self.recomb_sums.push(rsum);
        self.weight_sums.push(self.weight_sum);
    }

    pub fn sanity_check(&mut self, r: &Recombination, node_time: &[f64]) {
        if r.inserted_node == NO_NODE {
            return;
        }
        let ins_t = node_time[r.inserted_node as usize];
        let row_s = self.row_offsets[self.curr_index];
        let row_e = self.row_offsets[self.curr_index + 1];
        let probs = &mut self.forward_probs_data[row_s..row_e];
        for (i, &iid) in self.curr_intervals.iter().enumerate() {
            let iv = &self.arena[iid];
            if iv.lb == iv.ub && iv.lb == ins_t {
                if iv.branch != r.target_branch
                    || (iv.branch == r.target_branch && iv.node != r.inserted_node)
                {
                    probs[i] = 0.0;
                }
            }
        }
    }

    pub fn transfer(&mut self, r: &Recombination, node_time: &[f64]) {
        self.transfer_inner(r, node_time, None, None);
    }

    pub fn transfer_strict(
        &mut self,
        r: &Recombination,
        node_time: &[f64],
        allow_set: &HashSet<Branch>,
    ) {
        self.transfer_inner(r, node_time, Some(allow_set), None);
    }

    pub fn transfer_refresh(
        &mut self,
        r: &Recombination,
        node_time: &[f64],
        target_branches: &HashSet<Branch>,
    ) {
        self.transfer_inner(r, node_time, None, Some(target_branches));
    }

    fn transfer_inner(
        &mut self,
        r: &Recombination,
        node_time: &[f64],
        strict_allowed: Option<&HashSet<Branch>>,
        refresh_target: Option<&HashSet<Branch>>,
    ) {
        if self.active_mode && refresh_target.is_none() && !self.touches_recomb(r) {
            let strict_needs = strict_allowed.map_or(false, |aset| {
                aset.contains(&r.merging_branch)
                    || aset.contains(&r.recombined_branch)
                    || aset.contains(&r.lower_transfer_branch)
                    || aset.contains(&r.upper_transfer_branch)
            });
            if !strict_needs {
                self.rhos.push(0.0);
                self.recomb_sums.push(0.0);
                self.weight_sums.push(0.0);
                self.sanity_check(r, node_time);
                self.curr_index += 1;
                let prev_s = self.row_offsets[self.curr_index - 1];
                let prev_e = self.row_offsets[self.curr_index];
                let next_s = self.forward_probs_data.len();
                self.forward_probs_data.resize(next_s + self.dim, 0.0);
                let (left, right) = self.forward_probs_data.split_at_mut(next_s);
                right[..self.dim].copy_from_slice(&left[prev_s..prev_e]);
                self.row_offsets.push(next_s + self.dim);
                self.cc.update(
                    node_time[r.deleted_node as usize],
                    node_time[r.inserted_node as usize],
                );
                return;
            }
        }

        self.rhos.push(0.0);
        self.prev_rho = -1.0;
        self.prev_theta = -1.0;
        self.rates_node = NO_NODE;
        self.recomb_sums.push(0.0);
        self.weight_sums.push(0.0);
        self.sanity_check(r, node_time);
        self.curr_index += 1;

        self.transfer_entries.clear();
        self.temp_probs.clear();
        self.temp_intervals.clear();

        let prev_row_s = self.row_offsets[self.curr_index - 1];
        let mut touched = false;

        for i in 0..self.curr_intervals.len() {
            let prev_id = self.curr_intervals[i];
            let prev_branch = self.curr_branches[i];
            let p = self.forward_probs_data[prev_row_s + i];

            if prev_branch != r.source_branch
                && prev_branch != r.target_branch
                && prev_branch != r.source_sister_branch
                && prev_branch != r.source_parent_branch
            {
                if self.interval_is_full[i] || p > self.cutoff {
                    self.temp_intervals.push(prev_id);
                    self.temp_probs.push(p);
                }
            } else if prev_branch == r.source_branch {
                touched = true;
                let prev_lb = self.arena[prev_id].lb;
                let prev_ub = self.arena[prev_id].ub;
                self.process_source_interval(r, prev_id, prev_lb, prev_ub, p, node_time);
            } else if prev_branch == r.target_branch {
                touched = true;
                let prev_lb = self.arena[prev_id].lb;
                let prev_ub = self.arena[prev_id].ub;
                self.process_target_interval(r, prev_id, prev_lb, prev_ub, p, node_time);
            } else {
                touched = true;
                if p > self.cutoff {
                    let prev_lb = self.arena[prev_id].lb;
                    let prev_ub = self.arena[prev_id].ub;
                    let key = IntervalKey {
                        branch: r.merging_branch,
                        ub: OrdF64(prev_ub),
                        lb: OrdF64(prev_lb),
                    };
                    self.add_transfer_entry(key, p, prev_id);
                }
            }
        }

        let (allow_merging, allow_recomb) = if let Some(aset) = strict_allowed {
            (
                aset.contains(&r.merging_branch),
                aset.contains(&r.recombined_branch),
            )
        } else {
            (
                !self.active_mode
                    || touched
                    || refresh_target.map_or(false, |t| t.contains(&r.merging_branch)),
                !self.active_mode
                    || touched
                    || refresh_target.map_or(false, |t| t.contains(&r.recombined_branch)),
            )
        };

        if allow_merging
            && r.merging_branch.is_some()
            && node_time[r.merging_branch.upper as usize] > self.cut_time
        {
            let lb = self.cut_time.max(node_time[r.merging_branch.lower as usize]);
            let ub = node_time[r.merging_branch.upper as usize];
            self.ensure_transfer_entry(IntervalKey {
                branch: r.merging_branch,
                ub: OrdF64(ub),
                lb: OrdF64(lb),
            });
        }
        if allow_recomb
            && r.recombined_branch.is_some()
            && node_time[r.recombined_branch.upper as usize] > self.cut_time
        {
            let lb = self
                .cut_time
                .max(node_time[r.recombined_branch.lower as usize]);
            let ub = node_time[r.recombined_branch.upper as usize];
            self.ensure_transfer_entry(IntervalKey {
                branch: r.recombined_branch,
                ub: OrdF64(ub),
                lb: OrdF64(lb),
            });
        }

        if let Some(aset) = strict_allowed {
            for &b in &[r.lower_transfer_branch, r.upper_transfer_branch] {
                if b.is_some()
                    && node_time[b.upper as usize] > self.cut_time
                    && aset.contains(&b)
                {
                    let lb = self.cut_time.max(node_time[b.lower as usize]);
                    let ub = node_time[b.upper as usize];
                    self.ensure_transfer_entry(IntervalKey {
                        branch: b,
                        ub: OrdF64(ub),
                        lb: OrdF64(lb),
                    });
                }
            }
        }

        self.transfer_entries
            .sort_unstable_by(|a, b| a.key.cmp(&b.key));

        if refresh_target.is_none() {
            self.active_branch_set.remove(&r.source_branch);
            self.active_branch_set.remove(&r.target_branch);
            self.active_branch_set.remove(&r.source_sister_branch);
            self.active_branch_set.remove(&r.source_parent_branch);
        }

        // Drain transfer_entries while keeping its Vec capacity allocated!
        let mut entries = std::mem::take(&mut self.transfer_entries);
        for entry in entries.drain(..) {
            let b = entry.key.branch;
            if let Some(aset) = strict_allowed {
                if !aset.contains(&b) {
                    continue;
                }
            }
            let lb = entry.key.lb.0;
            let ub = entry.key.ub.0;
            let p = entry.sum_weights();
            debug_assert!(!p.is_nan());
            let is_full_lb = lb == self.cut_time.max(node_time[b.lower as usize]);
            if is_full_lb || p > self.cutoff {
                let is_full = is_full_lb && ub == node_time[b.upper as usize];
                let new_id = self.create_interval(b, lb, ub, self.curr_index, is_full);
                let first_src = if entry.len > 0 {
                    Some(entry.first_src())
                } else {
                    None
                };
                if entry.len > 0 {
                    let (ws, ivs) = entry.into_vecs();
                    self.arena[new_id].source_weights = ws;
                    self.arena[new_id].source_intervals = ivs;
                }
                if !is_full_lb && lb == ub {
                    if b == r.merging_branch && lb == node_time[r.deleted_node as usize] {
                        self.arena[new_id].node = r.deleted_node;
                    } else if let Some(src0) = first_src {
                        self.arena[new_id].node = self.arena[src0].node;
                    }
                }
                self.temp_intervals.push(new_id);
                self.temp_probs.push(p);
                if refresh_target.is_none() {
                    self.active_branch_set.insert(b);
                }
            }
        }
        self.transfer_entries = entries; // Put the allocated Vec right back!

        // Defensive guard: in strict MCMC mode, temp_intervals should never be empty
        // because gamma_cur \subseteq allow_set is alive at every locus.
        // Strictly restrict any fallback to branches inside `aset` that are alive on
        // the post-recombination tree so no out-of-set branch can ever leak in.
        if let Some(aset) = strict_allowed {
            if self.temp_intervals.is_empty() {
                let fallback_b = r
                    .inserted_branches
                    .iter()
                    .copied()
                    .find(|b| {
                        b.is_some()
                            && node_time[b.upper as usize] > self.cut_time
                            && aset.contains(b)
                    })
                    .or_else(|| {
                        self.curr_branches.iter().copied().find(|b| {
                            b.is_some()
                                && *b != r.source_branch
                                && *b != r.target_branch
                                && *b != r.source_sister_branch
                                && *b != r.source_parent_branch
                                && node_time[b.upper as usize] > self.cut_time
                                && aset.contains(b)
                        })
                    });
                if let Some(b) = fallback_b {
                    let lb = self.cut_time.max(node_time[b.lower as usize]);
                    let ub = node_time[b.upper as usize];
                    let new_id = self.create_interval(b, lb, ub, self.curr_index, true);
                    self.temp_intervals.push(new_id);
                    self.temp_probs.push(1.0);
                    self.active_branch_set.insert(b);
                }
            }
            debug_assert!(self
                .temp_intervals
                .iter()
                .all(|&iid| aset.contains(&self.arena[iid].branch)));
        }

        if let Some(target_branches) = refresh_target {
            let mut filt_intervals = Vec::with_capacity(target_branches.len() + 8);
            let mut filt_probs = Vec::with_capacity(target_branches.len() + 8);
            let mut has_full: HashSet<Branch> = HashSet::with_capacity(target_branches.len() + 8);
            let mut keep_sum = 0.0;

            for (i, &iid) in self.temp_intervals.iter().enumerate() {
                let b = self.arena[iid].branch;
                if target_branches.contains(&b) {
                    let p = self.temp_probs[i];
                    filt_intervals.push(iid);
                    filt_probs.push(p);
                    keep_sum += p;
                    if self.arena[iid].is_full {
                        has_full.insert(b);
                    }
                }
            }

            if keep_sum <= 1e-30 && !self.temp_intervals.is_empty() {
                let mut best_i = 0usize;
                let mut best_p = -1.0_f64;
                for (i, &p) in self.temp_probs.iter().enumerate() {
                    if p > best_p {
                        best_p = p;
                        best_i = i;
                    }
                }
                let best_id = self.temp_intervals[best_i];
                let best_b = self.arena[best_id].branch;
                let p_use = if best_p > 0.0 { best_p } else { 1.0 };
                if let Some(pos) = filt_intervals.iter().position(|&id| id == best_id) {
                    filt_probs[pos] = p_use;
                    keep_sum = filt_probs.iter().sum();
                } else {
                    filt_intervals.push(best_id);
                    filt_probs.push(p_use);
                    keep_sum += p_use;
                    if self.arena[best_id].is_full {
                        has_full.insert(best_b);
                    }
                }
            }

            if keep_sum > 0.0 {
                let inv = 1.0 / keep_sum;
                for p in &mut filt_probs {
                    *p *= inv;
                }
            }

            let mut entering: Vec<Branch> = target_branches
                .iter()
                .copied()
                .filter(|b| {
                    node_time[b.upper as usize] > self.cut_time && !has_full.contains(b)
                })
                .collect();
            entering.sort_by(|a, b| {
                node_time[a.upper as usize]
                    .total_cmp(&node_time[b.upper as usize])
                    .then_with(|| a.upper.cmp(&b.upper))
                    .then_with(|| {
                        node_time[a.lower as usize].total_cmp(&node_time[b.lower as usize])
                    })
                    .then_with(|| a.lower.cmp(&b.lower))
            });
            for b in entering {
                let lb = self.cut_time.max(node_time[b.lower as usize]);
                let ub = node_time[b.upper as usize];
                let new_id = self.create_interval(b, lb, ub, self.curr_index, true);
                filt_intervals.push(new_id);
                filt_probs.push(0.0);
            }

            self.temp_intervals = filt_intervals;
            self.temp_probs = filt_probs;
        }

        self.forward_probs_data.extend_from_slice(&self.temp_probs);
        self.row_offsets.push(self.forward_probs_data.len());
        std::mem::swap(&mut self.curr_intervals, &mut self.temp_intervals);
        self.set_dimensions();
        self.cc.update(
            node_time[r.deleted_node as usize],
            node_time[r.inserted_node as usize],
        );
        self.compute_interval_info();
        if refresh_target.is_some() {
            self.rebuild_active_branch_set();
        }
        self.push_state_space(self.curr_index);
    }

    #[allow(clippy::too_many_arguments)]
    fn process_source_interval(
        &mut self,
        r: &Recombination,
        prev_id: usize,
        prev_lb: f64,
        prev_ub: f64,
        p: f64,
        node_time: &[f64],
    ) {
        let point_time = node_time[r.source_branch.upper as usize];
        let break_time = r.start_time;
        if prev_ub <= break_time {
            let key = IntervalKey {
                branch: r.recombined_branch,
                ub: OrdF64(prev_ub),
                lb: OrdF64(prev_lb),
            };
            self.add_transfer_entry(key, p, prev_id);
        } else if prev_lb >= break_time {
            let key = IntervalKey {
                branch: r.merging_branch,
                ub: OrdF64(point_time),
                lb: OrdF64(point_time),
            };
            self.add_transfer_entry(key, p, prev_id);
        } else {
            let mut w1 = self.cc.prob(prev_lb, break_time);
            let mut w2 = self.cc.prob(break_time, prev_ub);
            if w1 == 0.0 && w2 == 0.0 {
                w1 = 1.0;
                w2 = 0.0;
            } else {
                w1 = w1 / (w1 + w2);
                w2 = 1.0 - w1;
            }
            let k1 = IntervalKey {
                branch: r.recombined_branch,
                ub: OrdF64(break_time),
                lb: OrdF64(prev_lb),
            };
            self.add_transfer_entry(k1, w1 * p, prev_id);

            let k2 = IntervalKey {
                branch: r.merging_branch,
                ub: OrdF64(point_time),
                lb: OrdF64(point_time),
            };
            self.add_transfer_entry(k2, w2 * p, prev_id);
        }
    }

    fn get_overwrite_prob(&self, r: &Recombination, lb: f64, ub: f64, node_time: &[f64]) -> f64 {
        if self.check_points.contains(&OrdF64(r.pos)) {
            return 0.0;
        }
        let join_time = node_time[r.inserted_node as usize];
        let p1 = self.cc.prob(lb, ub);
        let p2 = self.cc.prob(self.cut_time.max(r.start_time), join_time);
        if p1 == 0.0 && p2 == 0.0 {
            return 1.0;
        }
        p2 / (p1 + p2)
    }

    #[allow(clippy::too_many_arguments)]
    fn process_target_interval(
        &mut self,
        r: &Recombination,
        prev_id: usize,
        prev_lb: f64,
        prev_ub: f64,
        p: f64,
        node_time: &[f64],
    ) {
        let join_time = node_time[r.inserted_node as usize];
        if prev_lb == prev_ub && prev_lb == join_time {
            let lb = self.cut_time.max(r.start_time);
            let ub = node_time[r.recombined_branch.upper as usize];
            let key = IntervalKey {
                branch: r.recombined_branch,
                ub: OrdF64(ub),
                lb: OrdF64(lb),
            };
            self.add_transfer_entry(key, p, prev_id);
        } else if prev_lb >= join_time {
            let key = IntervalKey {
                branch: r.upper_transfer_branch,
                ub: OrdF64(prev_ub),
                lb: OrdF64(prev_lb),
            };
            self.add_transfer_entry(key, p, prev_id);
        } else if prev_ub <= join_time {
            let key = IntervalKey {
                branch: r.lower_transfer_branch,
                ub: OrdF64(prev_ub),
                lb: OrdF64(prev_lb),
            };
            self.add_transfer_entry(key, p, prev_id);
        } else {
            let mut w0 = self.get_overwrite_prob(r, prev_lb, prev_ub, node_time);
            let mut w1 = self.cc.prob(prev_lb, join_time);
            let mut w2 = self.cc.prob(join_time, prev_ub);
            if w1 + w2 == 0.0 {
                w1 = 0.0;
                w2 = 0.0;
                w0 = 1.0;
            } else {
                w1 = w1 / (w1 + w2);
                w2 = 1.0 - w1;
                w1 *= 1.0 - w0;
                w2 *= 1.0 - w0;
            }
            let k1 = IntervalKey {
                branch: r.lower_transfer_branch,
                ub: OrdF64(join_time),
                lb: OrdF64(prev_lb),
            };
            self.add_transfer_entry(k1, w1 * p, prev_id);

            let k2 = IntervalKey {
                branch: r.upper_transfer_branch,
                ub: OrdF64(prev_ub),
                lb: OrdF64(join_time),
            };
            self.add_transfer_entry(k2, w2 * p, prev_id);

            let k0 = IntervalKey {
                branch: r.recombined_branch,
                ub: OrdF64(node_time[r.recombined_branch.upper as usize]),
                lb: OrdF64(self.cut_time.max(r.start_time)),
            };
            self.add_transfer_entry(k0, w0 * p, prev_id);
        }
    }

    #[inline]
    fn ensure_null_emit_probs(&mut self, arg: &Arg, theta: f64, query_node: NodeId) {
        if self.rates_node != query_node {
            let qt = arg.node_time[query_node as usize];
            for i in 0..self.dim {
                let b = self.curr_branches[i];
                let t = self.time_points[i];
                let l0 = t - qt;
                self.null_emit_rates[i] = if b.upper != ROOT_NODE {
                    l0
                } else {
                    (t - arg.node_time[b.lower as usize]) + l0
                };
            }
            self.rates_node = query_node;
            self.prev_theta = -1.0;
        }
        if theta != self.prev_theta || query_node != self.prev_node {
            if self.use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    bsp_null_emit_exp_avx2(
                        &self.null_emit_rates[..self.dim],
                        theta,
                        &mut self.null_emit_probs[..self.dim],
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                bsp_null_emit_exp_scalar(
                    &self.null_emit_rates[..self.dim],
                    theta,
                    &mut self.null_emit_probs[..self.dim],
                );
            } else {
                bsp_null_emit_exp_scalar(
                    &self.null_emit_rates[..self.dim],
                    theta,
                    &mut self.null_emit_probs[..self.dim],
                );
            }
            self.prev_theta = theta;
            self.prev_node = query_node;
        }
    }

    pub fn null_emit(&mut self, arg: &Arg, theta: f64, query_node: NodeId) {
        self.ensure_null_emit_probs(arg, theta, query_node);
        let eps = self.epsilon;
        let use_avx2 = self.use_avx2;
        let row_s = self.row_offsets[self.curr_index];
        let row_e = self.row_offsets[self.curr_index + 1];
        let curr = &mut self.forward_probs_data[row_s..row_e];
        let emit = &self.null_emit_probs[..self.dim];
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                bsp_scale_norm_avx2(curr, emit, eps);
            }
            #[cfg(not(target_arch = "x86_64"))]
            bsp_scale_norm_scalar(curr, emit, eps);
        } else {
            bsp_scale_norm_scalar(curr, emit, eps);
        }
    }

    pub fn mut_emit(
        &mut self,
        arg: &Arg,
        theta: f64,
        bin_size: f64,
        mut_sites: &[u32],
        query_node: NodeId,
    ) {
        let n_nodes = arg.node_time.len();
        if self.node_stamp.len() < n_nodes {
            self.node_stamp.resize(n_nodes + 1024, 0);
        }

        self.ensure_null_emit_probs(arg, theta, query_node);
        self.mut_emit_probs[..self.dim].copy_from_slice(&self.null_emit_probs[..self.dim]);

        let qt = arg.node_time[query_node as usize];
        let unit_theta = theta / bin_size;
        let penalty = self.eh.penalty;
        let root_ratio = self.eh.ancestral_prob / (1.0 - self.eh.ancestral_prob);

        for &site_idx in mut_sites {
            if arg.is_missing(query_node, site_idx) {
                continue;
            }
            self.cur_stamp = self.cur_stamp.wrapping_add(1);
            if self.cur_stamp == 0 {
                self.node_stamp.fill(0);
                self.cur_stamp = 1;
            }
            let st = self.cur_stamp;
            for &nid in &arg.site_nodes[site_idx as usize] {
                let idx = nid as usize;
                if idx < self.node_stamp.len() {
                    self.node_stamp[idx] = st;
                }
            }
            let s0 = if query_node != ROOT_NODE
                && query_node != NO_NODE
                && self.node_stamp[query_node as usize] == st
            {
                1i32
            } else {
                0i32
            };

            for i in 0..self.dim {
                let b = self.curr_branches[i];
                let su = if b.upper != ROOT_NODE && self.node_stamp[b.upper as usize] == st {
                    1i32
                } else {
                    0i32
                };
                let missing_l = b.lower != ROOT_NODE && arg.is_missing(b.lower, site_idx);
                let sl = if missing_l {
                    su
                } else if b.lower != ROOT_NODE && self.node_stamp[b.lower as usize] == st {
                    1i32
                } else {
                    0i32
                };

                if (s0 | sl | su) == 0 {
                    continue;
                }

                let t = self.time_points[i];
                let ll = t - arg.node_time[b.lower as usize];
                let lu = arg.node_time[b.upper as usize] - t;
                let l0 = t - qt;
                let sm = if missing_l {
                    su
                } else if sl + su + s0 >= 2 {
                    1
                } else {
                    0
                };

                let d0 = (sl - sm).abs();
                let d1 = (sm - su).abs();
                let d2 = (s0 - sm).abs();
                let d3 = (sl - su).abs();

                let mut factor = 1.0;
                if d0 != 0 {
                    factor *= ll * unit_theta;
                }
                if d1 != 0 && !lu.is_infinite() {
                    factor *= lu * unit_theta;
                }
                if d2 != 0 {
                    factor *= l0 * unit_theta;
                    if s0 - sm >= 1 {
                        factor *= penalty;
                    }
                }
                if d3 != 0 && !lu.is_infinite() {
                    factor /= (ll + lu) * unit_theta;
                }
                if b.upper == ROOT_NODE && sm == 0 && sl == 1 {
                    factor *= root_ratio;
                }
                self.mut_emit_probs[i] *= factor;
            }
        }

        for v in &mut self.mut_emit_probs[..self.dim] {
            if *v < 1e-20 {
                *v = 1e-20;
            }
        }

        let eps = self.epsilon;
        let use_avx2 = self.use_avx2;
        let row_s = self.row_offsets[self.curr_index];
        let row_e = self.row_offsets[self.curr_index + 1];
        let curr = &mut self.forward_probs_data[row_s..row_e];
        let emit = &self.mut_emit_probs[..self.dim];
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                bsp_scale_norm_avx2(curr, emit, eps);
            }
            #[cfg(not(target_arch = "x86_64"))]
            bsp_scale_norm_scalar(curr, emit, eps);
        } else {
            bsp_scale_norm_scalar(curr, emit, eps);
        }
    }

    fn set_dimensions(&mut self) {
        self.dim = self.curr_intervals.len();
        self.time_points.resize(self.dim, 0.0);
        self.raw_weights.resize(self.dim, 0.0);
        self.curr_branches.resize(self.dim, Branch::NONE);
        self.interval_is_full.resize(self.dim, false);
        self.null_emit_rates.resize(self.dim, 0.0);
        self.recomb_probs.resize(self.dim, 0.0);
        self.recomb_weights.resize(self.dim, 0.0);
        self.null_emit_probs.resize(self.dim, 0.0);
        self.mut_emit_probs.resize(self.dim, 0.0);
    }

    fn compute_recomb_probs_and_weights(&mut self, rho: f64) {
        let mut ws = 0.0;
        let cut = self.cut_time;
        if self.coalesced {
            if self.use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    bsp_recomb_probs_coalesced_avx2(
                        &self.time_points[..self.dim],
                        cut,
                        rho,
                        &mut self.recomb_probs[..self.dim],
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                bsp_recomb_probs_coalesced_scalar(
                    &self.time_points[..self.dim],
                    cut,
                    rho,
                    &mut self.recomb_probs[..self.dim],
                );
            } else {
                bsp_recomb_probs_coalesced_scalar(
                    &self.time_points[..self.dim],
                    cut,
                    rho,
                    &mut self.recomb_probs[..self.dim],
                );
            }
            for i in 0..self.dim {
                if self.interval_is_full[i] {
                    let v = self.recomb_probs[i] * self.raw_weights[i];
                    self.recomb_weights[i] = v;
                    ws += v;
                } else {
                    self.recomb_weights[i] = 0.0;
                }
            }
        } else {
            for i in 0..self.dim {
                let dt = self.time_points[i] - cut;
                let rp = rho * dt * (-rho * dt).exp();
                self.recomb_probs[i] = rp;
                if self.interval_is_full[i] {
                    let v = rp * self.raw_weights[i];
                    self.recomb_weights[i] = v;
                    ws += v;
                } else {
                    self.recomb_weights[i] = 0.0;
                }
            }
        }
        let ws_use = if self.active_mode {
            ws.max(self.cc.expected_recomb_weight(rho, self.coalesced))
        } else {
            ws
        };
        self.weight_sum = ws_use;
        if ws_use > 0.0 {
            let inv = 1.0 / ws_use;
            for i in 0..self.dim {
                self.recomb_weights[i] *= inv;
            }
        }
    }

    fn compute_interval_info(&mut self) {
        for i in 0..self.curr_intervals.len() {
            let id = self.curr_intervals[i];
            let iv = &mut self.arena[id];
            if iv.start_pos == self.curr_index {
                let lb = iv.lb;
                let ub = iv.ub;
                let p = self.cc.prob(lb, ub);
                let t = self.cc.find_median(lb, ub);
                iv.weight = p;
                iv.time = t;
            }
            self.raw_weights[i] = iv.weight;
            self.time_points[i] = iv.time;
            self.curr_branches[i] = iv.branch;
            self.interval_is_full[i] = iv.is_full;
        }
    }

    #[inline]
    fn get_state_entry(&self, x: usize) -> (usize, usize, usize) {
        let p = self.state_space_index.partition_point(|&(idx, _, _)| idx <= x);
        self.state_space_index[p - 1]
    }

    #[inline]
    fn get_prev_breakpoint(&self, x: usize) -> usize {
        self.get_state_entry(x).0
    }

    #[inline]
    fn get_state_space(&self, x: usize) -> &[usize] {
        let (_, s, e) = self.get_state_entry(x);
        &self.state_space_data[s..e]
    }

    fn sample_curr_interval(&mut self, x: usize, rng: &mut Rng) -> usize {
        let row = self.row(x);
        let ws: f64 = row.iter().sum();
        let mut w = ws * rng.uniform();
        let intervals = self.get_state_space(x);
        let mut last_pos = 0usize;
        for (i, &iid) in intervals.iter().enumerate() {
            let fi = row[i];
            if fi > 0.0 {
                last_pos = i;
            }
            w -= fi;
            if w <= 0.0 {
                self.sample_index = i;
                return iid;
            }
        }
        let res = intervals[last_pos];
        self.sample_index = last_pos;
        res
    }

    fn sample_prev_interval(&mut self, x: usize, rng: &mut Rng) -> usize {
        let rho = self.rhos[x];
        let ws = self.recomb_sums[x];
        let mut w = ws * rng.uniform();
        let intervals = self.get_state_space(x);
        let row = self.row(x);
        let mut last_pos = 0usize;
        for (i, &iid) in intervals.iter().enumerate() {
            let rb = self.get_recomb_prob(rho, self.arena[iid].time);
            let val = rb * row[i];
            if val > 0.0 {
                last_pos = i;
            }
            w -= val;
            if w <= 0.0 {
                self.sample_index = i;
                return iid;
            }
        }
        let res = intervals[last_pos];
        self.sample_index = last_pos;
        res
    }

    fn sample_source_interval(&mut self, interval_id: usize, x: usize, rng: &mut Rng) -> usize {
        let start_pos = self.arena[interval_id].start_pos;
        if x + 1 == start_pos {
            let ws: f64 = self.arena[interval_id].source_weights.iter().sum();
            let mut w = ws * rng.uniform();
            let mut chosen = self.arena[interval_id].source_intervals[0];
            for (i, &sw) in self.arena[interval_id].source_weights.iter().enumerate() {
                if sw > 0.0 {
                    chosen = self.arena[interval_id].source_intervals[i];
                }
                w -= sw;
                if w <= 0.0 {
                    chosen = self.arena[interval_id].source_intervals[i];
                    break;
                }
            }
            let prev_intervals = self.get_state_space(x);
            self.sample_index = prev_intervals
                .iter()
                .position(|&id| id == chosen)
                .expect("source interval not found in prev state space");
            chosen
        } else {
            let prev_intervals = self.get_state_space(x);
            self.sample_index = prev_intervals
                .iter()
                .position(|&id| id == interval_id)
                .expect("persisted interval not found in prev state space");
            interval_id
        }
    }

    fn trace_back_helper(
        &self,
        interval_id: usize,
        mut x: usize,
        _node_time: &[f64],
        rng: &mut Rng,
    ) -> usize {
        let y = self.get_prev_breakpoint(x);
        if !self.arena[interval_id].is_full {
            return y;
        }
        let t = self.arena[interval_id].time;
        let w = self.arena[interval_id].weight;
        let p = rng.uniform();
        let mut q = 1.0;
        while x > y {
            let rsum = self.recomb_sums[x - 1];
            let wsum = self.weight_sums[x];
            let shrinkage = if rsum == 0.0 {
                1.0
            } else {
                let rp = self.get_recomb_prob(self.rhos[x - 1], t);
                let non_recomb = (1.0 - rp) * self.row(x - 1)[self.sample_index];
                let all = non_recomb + rsum * w * rp / wsum;
                if all > 0.0 {
                    non_recomb / all
                } else {
                    0.0
                }
            };
            q *= shrinkage;
            if p >= q {
                return x;
            }
            x -= 1;
        }
        y
    }

    pub fn sample_joining_branches(
        &mut self,
        start_index: usize,
        coordinates: &[f64],
        node_time: &[f64],
        rng: &mut Rng,
    ) -> BTreeMap<OrdF64, Branch> {
        self.prev_rho = -1.0;
        let mut joining_branches: BTreeMap<OrdF64, Branch> = BTreeMap::new();
        let mut x = self.curr_index;
        let pos = coordinates[x + start_index + 1];
        let mut interval_id = self.sample_curr_interval(x, rng);
        joining_branches.insert(OrdF64(pos), self.arena[interval_id].branch);

        loop {
            x = self.trace_back_helper(interval_id, x, node_time, rng);
            let b = self.arena[interval_id].branch;
            joining_branches.insert(OrdF64(coordinates[x + start_index]), b);
            if x == 0 {
                break;
            }
            let y = self.get_prev_breakpoint(x);
            if x == y {
                x -= 1;
                interval_id = self.sample_source_interval(interval_id, x, rng);
            } else {
                x -= 1;
                interval_id = self.sample_prev_interval(x, rng);
            }
        }
        Self::simplify(&mut joining_branches);
        joining_branches
    }

    fn simplify(joining_branches: &mut BTreeMap<OrdF64, Branch>) {
        if joining_branches.is_empty() {
            return;
        }
        let mut simplified = BTreeMap::new();
        let (&first_k, &first_b) = joining_branches.iter().next().unwrap();
        let mut curr_b = first_b;
        simplified.insert(first_k, curr_b);
        for (&k, &b) in joining_branches.iter() {
            if b != curr_b {
                simplified.insert(k, b);
                curr_b = b;
            }
        }
        let (&last_k, &last_b) = joining_branches.iter().next_back().unwrap();
        simplified.insert(last_k, last_b);
        *joining_branches = simplified;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_avx2_forward_and_scale_norm_parity() {
        let mut rng = Rng::new(7777);
        for &dim in &[1usize, 3, 4, 7, 16, 63, 129, 513] {
            let mut prev = vec![0.0; dim];
            let mut rp = vec![0.0; dim];
            let mut rw = vec![0.0; dim];
            let mut emit = vec![0.0; dim];
            let mut rates = vec![0.0; dim];
            let mut times = vec![0.0; dim];
            let mut sum_p = 0.0;
            let mut sum_w = 0.0;
            for i in 0..dim {
                prev[i] = if i % 7 == 0 { 0.0 } else { rng.uniform() };
                rp[i] = 0.001 + 0.5 * rng.uniform();
                rw[i] = rng.uniform();
                emit[i] = if i % 5 == 0 { 1e-40 } else { rng.uniform() };
                rates[i] = if i % 11 == 0 { 50.0 } else { 10.0 * rng.uniform() };
                times[i] = 0.1 + 15.0 * rng.uniform();
                sum_p += prev[i];
                sum_w += rw[i];
            }
            if sum_p == 0.0 {
                prev[0] = 1.0;
                sum_p = 1.0;
            }
            for i in 0..dim {
                prev[i] /= sum_p;
                rw[i] /= sum_w;
            }

            let mut next_scalar = vec![0.0; dim];
            let rsum_scalar = bsp_forward_scalar(&prev, &rp, &rw, &mut next_scalar);

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let mut next_avx2 = vec![0.0; dim];
                let rsum_avx2 = unsafe { bsp_forward_avx2(&prev, &rp, &rw, &mut next_avx2) };
                assert!(
                    (rsum_scalar - rsum_avx2).abs() < 1e-13,
                    "dim={} rsum mismatch: scalar={} avx2={}",
                    dim,
                    rsum_scalar,
                    rsum_avx2
                );
                for i in 0..dim {
                    assert!(
                        (next_scalar[i] - next_avx2[i]).abs() < 1e-13,
                        "dim={} next[{}] mismatch: scalar={} avx2={}",
                        dim,
                        i,
                        next_scalar[i],
                        next_avx2[i]
                    );
                }

                let mut curr_scalar = prev.clone();
                let mut curr_avx2 = prev.clone();
                bsp_scale_norm_scalar(&mut curr_scalar, &emit, 1e-30);
                unsafe { bsp_scale_norm_avx2(&mut curr_avx2, &emit, 1e-30) };
                for i in 0..dim {
                    assert!(
                        (curr_scalar[i] - curr_avx2[i]).abs() < 1e-13,
                        "dim={} scale_norm[{}] mismatch: scalar={} avx2={}",
                        dim,
                        i,
                        curr_scalar[i],
                        curr_avx2[i]
                    );
                }

                let mut exp_scalar = vec![0.0; dim];
                let mut exp_avx2 = vec![0.0; dim];
                bsp_null_emit_exp_scalar(&rates, 0.048, &mut exp_scalar);
                unsafe { bsp_null_emit_exp_avx2(&rates, 0.048, &mut exp_avx2) };
                for i in 0..dim {
                    assert!(
                        (exp_scalar[i] - exp_avx2[i]).abs() < 1e-13,
                        "dim={} null_emit_exp[{}] mismatch: scalar={} avx2={}",
                        dim,
                        i,
                        exp_scalar[i],
                        exp_avx2[i]
                    );
                }

                let mut rp_scalar = vec![0.0; dim];
                let mut rp_avx2 = vec![0.0; dim];
                bsp_recomb_probs_coalesced_scalar(&times, 0.05, 0.048, &mut rp_scalar);
                unsafe { bsp_recomb_probs_coalesced_avx2(&times, 0.05, 0.048, &mut rp_avx2) };
                for i in 0..dim {
                    assert!(
                        (rp_scalar[i] - rp_avx2[i]).abs() < 1e-13,
                        "dim={} recomb_probs[{}] mismatch: scalar={} avx2={}",
                        dim,
                        i,
                        rp_scalar[i],
                        rp_avx2[i]
                    );
                }
            }
        }
    }
}
