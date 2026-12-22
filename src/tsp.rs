use std::collections::{BTreeMap, BTreeSet};

use crate::arg::{Arg, Branch, NodeId, OrdF64, Recombination, NO_NODE};
use crate::emission::BinaryEmission;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct TspInterval {
    pub branch: Branch,
    pub lb: f64,
    pub ub: f64,
    pub time: f64,
    pub start_pos: usize,
    pub node: NodeId,
    pub source_interval: Option<usize>,
}

impl TspInterval {
    pub fn new(branch: Branch, lb: f64, ub: f64, start_pos: usize) -> Self {
        let mut iv = Self {
            branch,
            lb,
            ub,
            time: 0.0,
            start_pos,
            node: NO_NODE,
            source_interval: None,
        };
        iv.fill_time();
        iv
    }

    pub fn fill_time(&mut self) {
        if self.ub.is_infinite() {
            self.time = self.lb + 2.0_f64.ln();
        } else if (self.ub - self.lb).abs() < 1e-3 {
            self.time = 0.5 * (self.lb + self.ub);
        } else {
            let lq = 1.0 - (-self.lb).exp();
            let uq = 1.0 - (-self.ub).exp();
            if uq - lq < 1e-3 {
                self.time = 0.5 * (self.lb + self.ub);
            } else {
                let q = 0.5 * (lq + uq);
                self.time = -(1.0 - q).ln();
            }
        }
        debug_assert!(!self.time.is_infinite());
        debug_assert!(self.time >= self.lb && self.time <= self.ub);
    }
}

/// Exact port of SINGER's `TSP.{hpp,cpp}`: O(G) prefix-sum PSMC forward-backward.
pub struct Tsp {
    pub cut_time: f64,
    pub lower_bound: f64,
    pub gap: f64,
    pub epsilon: f64,
    pub check_points: BTreeSet<OrdF64>,

    pub curr_index: usize,
    pub curr_branch: Branch,
    pub arena: Vec<TspInterval>,
    pub curr_intervals: Vec<usize>,
    pub state_spaces: BTreeMap<usize, Vec<usize>>,

    pub rhos: Vec<f64>,
    lower_sums: Vec<f64>,
    upper_sums: Vec<f64>,
    diagonals: Vec<f64>,
    factors: Vec<f64>,
    lower_diagonals: Vec<f64>,
    upper_diagonals: Vec<f64>,

    prev_rho: f64,
    prev_theta: f64,
    prev_node: NodeId,

    dim: usize,
    temp: Vec<f64>,
    null_emit_probs: Vec<f64>,
    mut_emit_probs: Vec<f64>,
    sample_index: usize,
    trace_back_probs: Vec<f64>,
    pub forward_probs: Vec<Vec<f64>>,
}

impl Tsp {
    pub fn new(gap: f64) -> Self {
        Self {
            cut_time: 0.0,
            lower_bound: 0.0,
            gap,
            epsilon: 1e-7,
            check_points: BTreeSet::new(),
            curr_index: 0,
            curr_branch: Branch::NONE,
            arena: Vec::new(),
            curr_intervals: Vec::new(),
            state_spaces: BTreeMap::new(),
            rhos: Vec::new(),
            lower_sums: Vec::new(),
            upper_sums: Vec::new(),
            diagonals: Vec::new(),
            factors: Vec::new(),
            lower_diagonals: Vec::new(),
            upper_diagonals: Vec::new(),
            prev_rho: -1.0,
            prev_theta: -1.0,
            prev_node: NO_NODE,
            dim: 0,
            temp: Vec::new(),
            null_emit_probs: Vec::new(),
            mut_emit_probs: Vec::new(),
            sample_index: 0,
            trace_back_probs: Vec::new(),
            forward_probs: Vec::new(),
        }
    }

    pub fn reserve_memory(&mut self, length: usize) {
        self.forward_probs.reserve(length + 1);
        self.rhos.reserve(length);
    }

    pub fn set_check_points(&mut self, cp: BTreeSet<OrdF64>) {
        self.check_points = cp;
    }

    #[inline]
    fn alloc_interval(&mut self, branch: Branch, lb: f64, ub: f64) -> usize {
        let id = self.arena.len();
        self.arena
            .push(TspInterval::new(branch, lb, ub, self.curr_index));
        id
    }

    #[inline]
    fn get_exp_quantile(p: f64) -> f64 {
        if p < 1e-6 {
            return 0.0;
        }
        if 1.0 - p < 1e-6 {
            return f64::INFINITY;
        }
        -(1.0 - p).ln()
    }

    fn generate_grid(&self, lb: f64, ub: f64) -> Vec<f64> {
        debug_assert!(lb < ub);
        let mut points = vec![lb];
        let lq = 1.0 - (-lb).exp();
        let uq = 1.0 - (-ub).exp();
        let q = uq - lq;
        let n = (q / self.gap).ceil() as usize;
        for i in 1..n {
            let l = Self::get_exp_quantile(lq + (i as f64) * q / (n as f64));
            if l > *points.last().unwrap() && l < ub {
                points.push(l);
            }
        }
        points.push(ub);
        points
    }

    fn generate_intervals(&mut self, next_branch: Branch, lb_in: f64, ub_in: f64, node_time: &[f64]) {
        let lb = self.cut_time.max(lb_in);
        let ub = self.cut_time.max(ub_in);
        if lb == ub {
            let bl = self.cut_time.max(node_time[next_branch.lower as usize]);
            let bu = node_time[next_branch.upper as usize];
            if lb == bl || lb == bu {
                return;
            } else {
                let id = self.alloc_interval(next_branch, lb, ub);
                self.curr_intervals.push(id);
                self.temp.push(0.0);
                return;
            }
        }
        let points = self.generate_grid(lb, ub);
        for w in points.windows(2) {
            let id = self.alloc_interval(next_branch, w[0], w[1]);
            self.curr_intervals.push(id);
            self.temp.push(0.0);
        }
    }

    pub fn start(&mut self, branch: Branch, cut_time: f64, node_time: &[f64]) {
        self.cut_time = cut_time;
        self.curr_index = 0;
        self.curr_branch = branch;
        self.lower_bound = cut_time.max(node_time[branch.lower as usize]);
        self.generate_intervals(
            branch,
            node_time[branch.lower as usize],
            node_time[branch.upper as usize],
            node_time,
        );
        self.set_dimensions();
        self.compute_factors();
        for i in 0..self.curr_intervals.len() {
            let iv = &self.arena[self.curr_intervals[i]];
            self.temp[i] = (-iv.lb).exp() - (-iv.ub).exp();
        }
        self.state_spaces.insert(0, self.curr_intervals.clone());
        self.forward_probs.push(std::mem::take(&mut self.temp));
    }

    pub fn sanity_check(&mut self, r: &Recombination, node_time: &[f64]) {
        if r.inserted_node == NO_NODE {
            return;
        }
        let ins_t = node_time[r.inserted_node as usize];
        let probs = &mut self.forward_probs[self.curr_index];
        for (i, &iid) in self.curr_intervals.iter().enumerate() {
            let iv = &self.arena[iid];
            if iv.lb == iv.ub && iv.lb == ins_t && iv.branch != r.target_branch {
                probs[i] = 0.0;
            }
        }
    }

    fn set_interval_constraint(&mut self, r: &Recombination) {
        let prev_idx = self.curr_index - 1;
        let intervals = self.state_spaces.range(..=prev_idx).next_back().unwrap().1.clone();
        for (i, iid) in intervals.into_iter().enumerate() {
            if self.arena[iid].ub <= r.start_time {
                self.forward_probs[prev_idx][i] = 0.0;
            } else {
                let new_lb = self.arena[iid].lb.max(r.start_time);
                self.arena[iid].lb = new_lb;
                self.arena[iid].fill_time();
            }
        }
    }

    fn search_point_interval(&self, r: &Recombination, node_time: &[f64]) -> usize {
        let t = node_time[r.inserted_node as usize];
        let mut point_interval: Option<usize> = None;
        for &iid in &self.curr_intervals {
            let iv = &self.arena[iid];
            if iv.ub > t && iv.lb < t {
                point_interval = Some(iid);
            }
        }
        for &iid in &self.curr_intervals {
            let iv = &self.arena[iid];
            if iv.ub == iv.lb && iv.lb == t && iv.node == r.inserted_node {
                point_interval = Some(iid);
            }
        }
        if let Some(pid) = point_interval {
            return pid;
        }
        let mut cands = Vec::new();
        for &iid in &self.curr_intervals {
            let iv = &self.arena[iid];
            if iv.lb <= t && iv.ub >= t && iv.lb != iv.ub {
                cands.push(iid);
            }
        }
        if cands.len() == 1 {
            return cands[0];
        }
        debug_assert_eq!(cands.len(), 2);
        let mut test_id = cands[0];
        while let Some(src) = self.arena[test_id].source_interval {
            test_id = src;
            let b = self.arena[test_id].branch;
            if b.upper == r.inserted_node || b.lower == r.inserted_node {
                return cands[1];
            }
        }
        cands[0]
    }

    fn set_point_constraint(&mut self, r: &Recombination, node_time: &[f64]) {
        let point_id = self.search_point_interval(r, node_time);
        let prev_idx = self.curr_index - 1;
        let intervals = self.state_spaces.range(..=prev_idx).next_back().unwrap().1.clone();
        for (i, iid) in intervals.into_iter().enumerate() {
            if iid == point_id {
                self.forward_probs[prev_idx][i] = 1.0;
                self.arena[iid].node = r.inserted_node;
            } else {
                self.forward_probs[prev_idx][i] = 0.0;
            }
        }
    }

    #[inline]
    fn get_prop(lb1: f64, ub1: f64, lb2: f64, ub2: f64) -> f64 {
        if ub2 - lb2 < 1e-6 {
            1.0
        } else {
            let p1 = (-lb1).exp() - (-ub1).exp();
            let p2 = (-lb2).exp() - (-ub2).exp();
            if p2 > 0.0 {
                p1 / p2
            } else {
                1.0
            }
        }
    }

    fn transfer_intervals(
        &mut self,
        r: &Recombination,
        prev_branch: Branch,
        next_branch: Branch,
        node_time: &[f64],
    ) {
        let prev_idx = self.curr_index - 1;
        let prev_intervals = self
            .state_spaces
            .range(..=prev_idx)
            .next_back()
            .unwrap()
            .1
            .clone();
        let next_lower = node_time[next_branch.lower as usize];
        let next_upper = node_time[next_branch.upper as usize];
        for (i, prev_id) in prev_intervals.into_iter().enumerate() {
            let iv_lb = self.arena[prev_id].lb;
            let iv_ub = self.arena[prev_id].ub;
            let iv_node = self.arena[prev_id].node;
            let lb = iv_lb.max(next_lower);
            let mut ub = iv_ub.min(next_upper);
            if prev_branch == r.source_branch {
                ub = ub.min(r.start_time);
                if lb == r.start_time {
                    continue;
                }
            }
            if lb == ub && (ub == next_upper || ub == next_lower) {
                continue;
            }
            if ub >= lb {
                let w = Self::get_prop(lb, ub, iv_lb, iv_ub);
                let prev_p = self.forward_probs[prev_idx][i];
                let p = if w > 0.0 && prev_p > 0.0 {
                    self.epsilon.max(w * prev_p)
                } else {
                    0.0
                };
                let new_id = self.alloc_interval(next_branch, lb, ub);
                self.arena[new_id].node = iv_node;
                self.arena[new_id].source_interval = Some(prev_id);
                self.curr_intervals.push(new_id);
                self.temp.push(p);
            }
        }
    }

    pub fn transfer(
        &mut self,
        r: &Recombination,
        prev_branch: Branch,
        next_branch: Branch,
        node_time: &[f64],
    ) {
        if prev_branch == next_branch
            && prev_branch != r.source_branch
            && prev_branch != r.target_branch
            && prev_branch != r.source_sister_branch
            && prev_branch != r.source_parent_branch
        {
            self.sanity_check(r, node_time);
            self.rhos.push(0.0);
            self.curr_index += 1;
            let prev = self.forward_probs[self.curr_index - 1].clone();
            self.forward_probs.push(prev);
            return;
        }
        self.rhos.push(0.0);
        self.prev_rho = -1.0;
        self.prev_theta = -1.0;
        self.prev_node = NO_NODE;
        self.sanity_check(r, node_time);
        self.curr_index += 1;
        self.curr_branch = next_branch;
        self.lower_bound = self.cut_time.max(node_time[next_branch.lower as usize]);

        if prev_branch == r.source_branch && next_branch == r.merging_branch {
            self.set_interval_constraint(r);
        } else if prev_branch == r.target_branch && next_branch == r.recombined_branch {
            self.set_point_constraint(r, node_time);
        }

        self.curr_intervals.clear();
        self.temp.clear();

        let next_lower = node_time[next_branch.lower as usize];
        let next_upper = node_time[next_branch.upper as usize];
        if prev_branch == r.source_branch && next_branch == r.merging_branch {
            let t = node_time[r.deleted_node as usize];
            self.generate_intervals(next_branch, next_lower, t, node_time);
            let pt_t = self.cut_time.max(t);
            let pt_id = self.alloc_interval(next_branch, pt_t, pt_t);
            self.arena[pt_id].node = r.deleted_node;
            self.curr_intervals.push(pt_id);
            self.temp.push(1.0);
            self.generate_intervals(next_branch, t, next_upper, node_time);
        } else if prev_branch == r.target_branch && next_branch == r.recombined_branch {
            self.generate_intervals(next_branch, next_lower, r.start_time, node_time);
            self.generate_intervals(next_branch, r.start_time, next_upper, node_time);
            for (i, &iid) in self.curr_intervals.iter().enumerate() {
                if self.arena[iid].lb >= r.start_time {
                    self.temp[i] = 1.0;
                }
            }
        } else {
            let prev_lower = node_time[prev_branch.lower as usize];
            let lb = next_lower;
            let ub = prev_lower.max(next_lower);
            self.generate_intervals(next_branch, lb, ub, node_time);
            self.transfer_intervals(r, prev_branch, next_branch, node_time);
            let lb2 = self
                .curr_intervals
                .last()
                .map(|&id| self.arena[id].ub)
                .unwrap_or(next_lower)
                .min(next_upper);
            self.generate_intervals(next_branch, lb2, next_upper, node_time);
        }

        self.state_spaces
            .insert(self.curr_index, self.curr_intervals.clone());
        self.forward_probs.push(std::mem::take(&mut self.temp));
        self.set_dimensions();
        self.compute_factors();
    }

    pub fn recombine(&mut self, _prev_branch: Branch, next_branch: Branch, node_time: &[f64]) {
        debug_assert!(next_branch.is_some());
        let prev_intervals = std::mem::take(&mut self.curr_intervals);
        self.rhos.push(0.0);
        self.prev_rho = -1.0;
        self.prev_theta = -1.0;
        self.prev_node = NO_NODE;
        self.curr_branch = next_branch;
        self.curr_index += 1;
        self.lower_bound = self.cut_time.max(node_time[next_branch.lower as usize]);
        self.temp.clear();
        self.generate_intervals(
            next_branch,
            node_time[next_branch.lower as usize],
            node_time[next_branch.upper as usize],
            node_time,
        );
        self.forward_probs.push(std::mem::take(&mut self.temp));
        self.state_spaces
            .insert(self.curr_index, self.curr_intervals.clone());
        self.set_dimensions();
        self.compute_factors();

        let first_lb = self.arena[self.curr_intervals[0]].lb;
        let last_ub = self.arena[*self.curr_intervals.last().unwrap()].ub;
        let prev_idx = self.curr_index - 1;
        let curr_idx = self.curr_index;

        for (i, &pid) in prev_intervals.iter().enumerate() {
            let pt = self.arena[pid].time;
            let base = self.recomb_prob(pt, first_lb, last_ub);
            let prev_p = self.forward_probs[prev_idx][i];
            for (j, &cid) in self.curr_intervals.iter().enumerate() {
                let clb = self.arena[cid].lb;
                let cub = self.arena[cid].ub;
                let new_prob = if base == 0.0 {
                    1.0
                } else {
                    self.recomb_prob(pt, clb, cub) * prev_p / base
                };
                self.forward_probs[curr_idx][j] += new_prob + self.epsilon;
            }
        }
    }

    #[inline]
    fn recomb_cdf(&self, s: f64, t: f64) -> f64 {
        if t.is_infinite() {
            return 1.0;
        }
        if t == 0.0 {
            return 0.0;
        }
        let l = s - self.cut_time;
        let cdf = if s > t {
            t + (self.cut_time - t).exp_m1() - self.cut_time
        } else {
            s + (self.cut_time - t).exp_m1() - (s - t).exp_m1() - self.cut_time
        };
        cdf / l
    }

    #[inline]
    fn recomb_prob(&self, s: f64, t1: f64, t2: f64) -> f64 {
        if t1 == t2 {
            return 0.0;
        }
        if s - self.lower_bound.max(self.cut_time) < 0.005 {
            return self.epsilon.max((-t1).exp() - (-t2).exp());
        }
        let pl = self.recomb_cdf(s, t1);
        let pu = self.recomb_cdf(s, t2);
        (pu - pl).max(self.epsilon)
    }

    #[inline]
    fn non_recomb_prob(&self, rho: f64, s: f64) -> f64 {
        let l = 2.0 * s - self.lower_bound - self.cut_time;
        (-rho * l).exp()
    }

    #[inline]
    fn psmc_cdf(&self, rho: f64, s: f64, t: f64) -> f64 {
        if t == self.cut_time && t == self.lower_bound {
            return 0.0;
        }
        let l = if t <= s {
            2.0 * t - self.lower_bound - self.cut_time
        } else {
            2.0 * s - self.lower_bound - self.cut_time
        };
        let pre_factor = if l == 0.0 {
            rho
        } else {
            (1.0 - (-rho * l).exp()) / l
        };
        let integral = if t <= s {
            2.0 * t + (-t).exp() * (self.cut_time.exp() + self.lower_bound.exp())
                - self.cut_time
                - self.lower_bound
                - 2.0
        } else {
            2.0 * s + (self.cut_time - t).exp() + (self.lower_bound - t).exp()
                - 2.0 * (s - t).exp()
                - self.cut_time
                - self.lower_bound
        };
        pre_factor * integral
    }

    #[inline]
    fn psmc_prob(&self, rho: f64, s: f64, t1: f64, t2: f64) -> f64 {
        if t1 == t2 {
            return 0.0;
        }
        let uq = self.psmc_cdf(rho, s, t2);
        let lq = self.psmc_cdf(rho, s, t1);
        (uq - lq).max(self.epsilon)
    }

    fn set_dimensions(&mut self) {
        self.dim = self.curr_intervals.len();
        self.diagonals.clear();
        self.diagonals.resize(self.dim, 0.0);
        self.lower_diagonals.clear();
        self.lower_diagonals.resize(self.dim, 0.0);
        self.upper_diagonals.clear();
        self.upper_diagonals.resize(self.dim, 0.0);
        self.lower_sums.clear();
        self.lower_sums.resize(self.dim, 0.0);
        self.upper_sums.clear();
        self.upper_sums.resize(self.dim, 0.0);
        self.null_emit_probs.clear();
        self.null_emit_probs.resize(self.dim, 0.0);
        self.mut_emit_probs.clear();
        self.mut_emit_probs.resize(self.dim, 0.0);
        self.factors.clear();
        self.factors.resize(self.dim, 0.0);
    }

    fn compute_factors(&mut self) {
        if self.dim == 0 {
            return;
        }
        self.factors[0] = 0.0;
        for i in 1..self.dim {
            let prev = &self.arena[self.curr_intervals[i - 1]];
            let curr = &self.arena[self.curr_intervals[i]];
            if prev.ub == prev.lb {
                self.factors[i] = 0.0;
            } else if prev.ub - prev.lb < 1e-4 {
                self.factors[i] = 5.0;
            } else {
                let num = (-curr.lb).exp() - (-curr.ub).exp();
                let den = (-prev.lb).exp() - (-prev.ub).exp();
                self.factors[i] = if den > 0.0 { (num / den).min(5.0) } else { 5.0 };
            }
        }
    }

    fn compute_diagonals(&mut self, rho: f64) {
        if rho == self.prev_rho {
            return;
        }
        let lb = self.arena[self.curr_intervals[0]].lb;
        let ub = self.arena[*self.curr_intervals.last().unwrap()].ub;
        for i in 0..self.dim {
            let iv = &self.arena[self.curr_intervals[i]];
            let t = iv.time;
            let stay = self.non_recomb_prob(rho, t);
            let full_jump = self.psmc_prob(rho, t, lb, ub);
            let base = stay + full_jump;
            let jump = self.psmc_prob(rho, t, iv.lb, iv.ub);
            self.diagonals[i] = (stay + jump) / base;
        }
    }

    fn compute_lower_diagonals(&mut self, rho: f64) {
        if rho == self.prev_rho {
            return;
        }
        self.lower_diagonals[self.dim - 1] = 0.0;
        let lb = self.cut_time.max(self.arena[self.curr_intervals[0]].lb);
        let ub = self.arena[*self.curr_intervals.last().unwrap()].ub;
        for i in 0..self.dim - 1 {
            let t = self.arena[self.curr_intervals[i + 1]].time;
            let base = self.psmc_prob(rho, t, lb, ub) + self.non_recomb_prob(rho, t);
            let iv = &self.arena[self.curr_intervals[i]];
            self.lower_diagonals[i] = self.psmc_prob(rho, t, iv.lb, iv.ub) / base;
        }
    }

    fn compute_upper_diagonals(&mut self, rho: f64) {
        if rho == self.prev_rho {
            return;
        }
        self.upper_diagonals[0] = 0.0;
        let lb = self.cut_time.max(self.arena[self.curr_intervals[0]].lb);
        let ub = self.arena[*self.curr_intervals.last().unwrap()].ub;
        for i in 1..self.dim {
            let t = self.arena[self.curr_intervals[i - 1]].time;
            let base = self.psmc_prob(rho, t, lb, ub) + self.non_recomb_prob(rho, t);
            let iv = &self.arena[self.curr_intervals[i]];
            self.upper_diagonals[i] = self.psmc_prob(rho, t, iv.lb, iv.ub) / base;
        }
    }

    fn compute_lower_sums(&mut self) {
        self.lower_sums[0] = 0.0;
        let prev = &self.forward_probs[self.curr_index];
        for i in 1..self.dim {
            self.lower_sums[i] =
                self.upper_diagonals[i] * prev[i - 1] + self.factors[i] * self.lower_sums[i - 1];
        }
    }

    fn compute_upper_sums(&mut self) {
        self.upper_sums[self.dim - 1] = 0.0;
        let prev = &self.forward_probs[self.curr_index];
        let mut acc = 0.0;
        for i in (0..self.dim - 1).rev() {
            acc += prev[i + 1];
            self.upper_sums[i] = acc;
        }
    }

    pub fn forward(&mut self, rho: f64) {
        self.rhos.push(rho);
        self.compute_diagonals(rho);
        self.compute_lower_diagonals(rho);
        self.compute_upper_diagonals(rho);
        self.compute_lower_sums();
        self.compute_upper_sums();
        self.curr_index += 1;
        self.prev_rho = rho;

        let prev = &self.forward_probs[self.curr_index - 1];
        let mut next_probs = self.lower_sums.clone();
        for i in 0..self.dim {
            let mut v = next_probs[i]
                + self.diagonals[i] * prev[i]
                + self.lower_diagonals[i] * self.upper_sums[i];
            let iv = &self.arena[self.curr_intervals[i]];
            if iv.lb != iv.ub || v > 0.0 {
                v = v.max(self.epsilon);
            }
            next_probs[i] = v;
        }
        self.forward_probs.push(next_probs);
    }

    pub fn null_emit(&mut self, arg: &Arg, theta: f64, query_node: NodeId) {
        if theta != self.prev_theta || query_node != self.prev_node {
            for i in 0..self.dim {
                let t = self.arena[self.curr_intervals[i]].time;
                self.null_emit_probs[i] =
                    BinaryEmission::null_emit(arg, self.curr_branch, t, theta, query_node);
            }
            self.prev_theta = theta;
            self.prev_node = query_node;
        }
        let mut ws = 0.0;
        let curr = &mut self.forward_probs[self.curr_index];
        for i in 0..self.dim {
            ws += curr[i] * self.null_emit_probs[i];
        }
        if ws > 0.0 {
            let inv = 1.0 / ws;
            for i in 0..self.dim {
                curr[i] = curr[i] * self.null_emit_probs[i] * inv;
            }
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
        let mut emissions = [0i32; 4];
        for &site_idx in mut_sites {
            if arg.is_missing(query_node, site_idx) {
                continue;
            }
            let missing_l = arg.is_missing(self.curr_branch.lower, site_idx);
            let su = arg.get_state(self.curr_branch.upper, site_idx) as i32;
            let sl = if missing_l {
                su
            } else {
                arg.get_state(self.curr_branch.lower, site_idx) as i32
            };
            let s0 = arg.get_state(query_node, site_idx) as i32;
            let sm = if missing_l {
                su
            } else if sl + su + s0 >= 2 {
                1
            } else {
                0
            };
            emissions[0] += (sm - sl).abs();
            emissions[1] += (sm - su).abs();
            emissions[2] += (sm - s0).abs();
            emissions[3] += (sl - su).abs();
        }
        let mut ws = 0.0;
        let curr = &mut self.forward_probs[self.curr_index];
        for i in 0..self.dim {
            let t = self.arena[self.curr_intervals[i]].time;
            let e = BinaryEmission::emit(
                arg,
                self.curr_branch,
                t,
                theta,
                bin_size,
                emissions,
                query_node,
            );
            self.mut_emit_probs[i] = e;
            ws += curr[i] * e;
        }
        if ws > 0.0 {
            let inv = 1.0 / ws;
            for i in 0..self.dim {
                curr[i] = curr[i] * self.mut_emit_probs[i] * inv;
            }
        }
    }

    pub fn is_at_breakpoint(&self) -> bool {
        self.get_prev_breakpoint(self.curr_index) == self.curr_index
    }

    fn get_prev_breakpoint(&self, x: usize) -> usize {
        *self.state_spaces.range(..=x).next_back().unwrap().0
    }

    fn get_state_space(&self, x: usize) -> &[usize] {
        self.state_spaces.range(..=x).next_back().unwrap().1
    }

    fn compute_trace_back_probs(&mut self, rho: f64, interval_id: usize, intervals: &[usize]) {
        if rho == self.prev_rho {
            return;
        }
        let target_lb = self.arena[interval_id].lb;
        let target_ub = self.arena[interval_id].ub;
        self.trace_back_probs.resize(intervals.len(), 0.0);
        for (i, &iid) in intervals.iter().enumerate() {
            let t = self.arena[iid].time;
            let mut p = self.psmc_prob(rho, t, target_lb, target_ub);
            if iid == interval_id {
                p += self.non_recomb_prob(rho, t);
            }
            self.trace_back_probs[i] = p.max(self.epsilon);
        }
    }

    fn sample_curr_interval(&mut self, x: usize, rng: &mut Rng) -> usize {
        let ws: f64 = self.forward_probs[x].iter().sum();
        let mut w = ws * rng.uniform();
        let intervals = self.get_state_space(x);
        let mut last_pos = 0;
        for (i, &iid) in intervals.iter().enumerate() {
            let fi = self.forward_probs[x][i];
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

    fn sample_prev_interval(&mut self, interval_id: usize, x: usize, rng: &mut Rng) -> usize {
        let intervals = self.get_state_space(x).to_vec();
        self.lower_bound = self.arena[intervals[0]].lb;
        let rho = self.rhos[x];
        self.compute_trace_back_probs(rho, interval_id, &intervals);
        let mut ws = 0.0;
        for (i, &iid) in intervals.iter().enumerate() {
            if iid != interval_id {
                ws += self.trace_back_probs[i] * self.forward_probs[x][i];
            }
        }
        let mut w = ws * rng.uniform();
        let mut last_pos = 0;
        for (i, &iid) in intervals.iter().enumerate() {
            if iid != interval_id {
                let v = self.trace_back_probs[i] * self.forward_probs[x][i];
                if v > 0.0 {
                    last_pos = i;
                }
                w -= v;
                if w <= 0.0 {
                    self.sample_index = i;
                    return iid;
                }
            }
        }
        self.sample_index = last_pos;
        intervals[last_pos]
    }

    fn sample_source_interval(&mut self, interval_id: usize, x: usize) -> usize {
        let src = self.arena[interval_id]
            .source_interval
            .expect("source_interval missing");
        let intervals = self.get_state_space(x);
        self.sample_index = intervals
            .iter()
            .position(|&id| id == src)
            .expect("source interval not found in state space");
        src
    }

    fn sample_recomb_interval(&mut self, interval_id: usize, x: usize, rng: &mut Rng) -> usize {
        let tlb = self.arena[interval_id].lb;
        let tub = self.arena[interval_id].ub;
        if tlb == tub {
            return self.sample_curr_interval(x, rng);
        }
        let intervals = self.get_state_space(x).to_vec();
        self.lower_bound = self.arena[intervals[0]].lb;
        let mut ws = 0.0;
        for (i, &iid) in intervals.iter().enumerate() {
            let pt = self.arena[iid].time;
            ws += self.recomb_prob(pt, tlb, tub) * self.forward_probs[x][i];
        }
        let mut w = ws * rng.uniform();
        let mut last_pos = 0;
        for (i, &iid) in intervals.iter().enumerate() {
            let pt = self.arena[iid].time;
            let v = self.recomb_prob(pt, tlb, tub) * self.forward_probs[x][i];
            if v > 0.0 {
                last_pos = i;
            }
            w -= v;
            if w <= 0.0 {
                self.sample_index = i;
                return iid;
            }
        }
        self.sample_index = last_pos;
        intervals[last_pos]
    }

    fn trace_back_helper(&mut self, interval_id: usize, mut x: usize, rng: &mut Rng) -> usize {
        let y = self.get_prev_breakpoint(x);
        let q = rng.uniform();
        let mut p = 1.0;
        let intervals = self.get_state_space(x).to_vec();
        self.lower_bound = self.arena[intervals[0]].lb;
        self.trace_back_probs.clear();
        self.trace_back_probs.resize(intervals.len(), 0.0);

        while p > q && x > y {
            let rho = self.rhos[x - 1];
            if rho == 0.0 {
                x -= 1;
                continue;
            }
            self.compute_trace_back_probs(rho, interval_id, &intervals);
            self.prev_rho = rho;
            let prev_probs = &self.forward_probs[x - 1];
            let mut all_prob = 0.0;
            for i in 0..intervals.len() {
                all_prob += self.trace_back_probs[i] * prev_probs[i];
            }
            let non_recomb = self.trace_back_probs[self.sample_index] * prev_probs[self.sample_index];
            let shrinkage = if all_prob > 0.0 {
                non_recomb / all_prob
            } else {
                0.0
            };
            p *= shrinkage;
            if p <= q {
                return x;
            }
            x -= 1;
        }
        y
    }

    fn exp_median(lb: f64, ub: f64, rng: &mut Rng) -> f64 {
        debug_assert!(lb <= ub);
        if ub.is_infinite() {
            return lb + 2.0 * rng.uniform();
        }
        if ub - lb <= 0.005 || lb > 10.0 {
            return (0.45 + 0.1 * rng.uniform()) * (ub - lb) + lb;
        }
        let lq = 1.0 - (-lb).exp();
        let uq = 1.0 - (-ub).exp();
        let mq = (0.45 + 0.1 * rng.uniform()) * (uq - lq) + lq;
        let m = -(1.0 - mq).ln();
        m.clamp(lb, ub)
    }

    fn sample_joining_node(&self, interval_id: usize, arg: &mut Arg, rng: &mut Rng) -> NodeId {
        let iv = &self.arena[interval_id];
        if iv.node != NO_NODE {
            iv.node
        } else {
            let t = Self::exp_median(iv.lb, iv.ub, rng);
            arg.alloc_node(t)
        }
    }

    pub fn sample_joining_nodes(
        &mut self,
        start_index: usize,
        coordinates: &[f64],
        arg: &mut Arg,
        rng: &mut Rng,
    ) -> BTreeMap<OrdF64, NodeId> {
        self.prev_rho = -1.0;
        let mut joining_nodes: BTreeMap<OrdF64, NodeId> = BTreeMap::new();
        let mut x = self.curr_index;
        let pos = coordinates[x + start_index + 1];
        let mut interval_id = self.sample_curr_interval(x, rng);
        let mut n = self.sample_joining_node(interval_id, arg, rng);
        joining_nodes.insert(OrdF64(pos), NO_NODE);

        loop {
            x = self.trace_back_helper(interval_id, x, rng);
            joining_nodes.insert(OrdF64(coordinates[x + start_index]), n);
            if x == 0 {
                break;
            }
            let start_pos = self.arena[interval_id].start_pos;
            if x == start_pos {
                if self.arena[interval_id].source_interval.is_some() {
                    x -= 1;
                    interval_id = self.sample_source_interval(interval_id, x);
                } else {
                    x -= 1;
                    interval_id = self.sample_recomb_interval(interval_id, x, rng);
                    n = self.sample_joining_node(interval_id, arg, rng);
                }
            } else {
                x -= 1;
                interval_id = self.sample_prev_interval(interval_id, x, rng);
                n = self.sample_joining_node(interval_id, arg, rng);
            }
            self.prev_rho = -1.0;
        }
        joining_nodes
    }
}
