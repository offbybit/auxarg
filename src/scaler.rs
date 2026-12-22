use std::collections::HashMap;

use crate::arg::{Arg, NodeId, ROOT_NODE};

/// Exact port of SINGER's `Scaler.{hpp,cpp}` (piecewise time-quantile mutation rescaling).
pub struct Scaler {
    pub num_windows: usize,
    sorted_nodes: Vec<NodeId>,
    node_deltas: Vec<f64>,
    rates: Vec<f64>,
    accumulated_arg_length: Vec<f64>,
    old_grid: Vec<f64>,
    new_grid: Vec<f64>,
    expected_arg_length: Vec<f64>,
    observed_arg_length: Vec<f64>,
    scaling_factors: Vec<f64>,
}

impl Default for Scaler {
    fn default() -> Self {
        Self::new(100)
    }
}

impl Scaler {
    pub fn new(num_windows: usize) -> Self {
        Self {
            num_windows,
            sorted_nodes: Vec::new(),
            node_deltas: Vec::new(),
            rates: Vec::new(),
            accumulated_arg_length: Vec::new(),
            old_grid: vec![0.0],
            new_grid: vec![0.0],
            expected_arg_length: Vec::new(),
            observed_arg_length: Vec::new(),
            scaling_factors: Vec::new(),
        }
    }

    fn compute_deltas(&mut self, arg: &Arg) {
        let mut node_start: HashMap<NodeId, f64> = HashMap::new();
        let mut node_span: HashMap<NodeId, f64> = HashMap::new();

        let first_r = arg.recombinations.values().next().unwrap();
        for &b in &first_r.inserted_branches {
            if b.upper != ROOT_NODE {
                node_start.insert(b.upper, 0.0);
            }
        }
        for (&pos, r) in arg.recombinations.iter() {
            if pos.0 <= 0.0 || pos.0 >= arg.sequence_length {
                continue;
            }
            let dn = r.deleted_node;
            let ins = r.inserted_node;
            if let Some(st) = node_start.remove(&dn) {
                *node_span.entry(dn).or_insert(0.0) += pos.0 - st;
            }
            node_start.insert(ins, pos.0);
        }
        for (n, st) in node_start {
            *node_span.entry(n).or_insert(0.0) += arg.sequence_length - st;
        }

        // Root case
        let mut root_start: HashMap<NodeId, f64> = HashMap::new();
        if let Some(rb) = first_r
            .inserted_branches
            .iter()
            .find(|b| b.upper == ROOT_NODE)
        {
            root_start.insert(rb.lower, 0.0);
        }
        for (&pos, r) in arg.recombinations.iter() {
            if pos.0 <= 0.0 || pos.0 >= arg.sequence_length {
                continue;
            }
            let del_root = r.deleted_branches.iter().find(|b| b.upper == ROOT_NODE);
            let ins_root = r.inserted_branches.iter().find(|b| b.upper == ROOT_NODE);
            if let (Some(dr), Some(ir)) = (del_root, ins_root) {
                let dn = dr.lower;
                let ins = ir.lower;
                if let Some(st) = root_start.remove(&dn) {
                    *node_span.entry(dn).or_insert(0.0) += pos.0 - st;
                }
                root_start.insert(ins, pos.0);
            }
        }
        for (n, st) in root_start {
            *node_span.entry(n).or_insert(0.0) += arg.sequence_length - st;
        }

        let mut internal: Vec<(NodeId, f64)> = node_span.into_iter().collect();
        internal.sort_by(|a, b| {
            arg.node_time[a.0 as usize]
                .total_cmp(&arg.node_time[b.0 as usize])
                .then_with(|| a.0.cmp(&b.0))
        });

        let num_samples = arg.sample_nodes.len();
        self.sorted_nodes.clear();
        self.sorted_nodes.reserve(num_samples + internal.len());
        self.node_deltas.clear();
        self.node_deltas.resize(num_samples + internal.len(), 0.0);

        for &sn in &arg.sample_nodes {
            self.sorted_nodes.push(sn);
        }
        let mut total_neg = 0.0;
        for (idx, (n, span)) in internal.into_iter().enumerate() {
            self.sorted_nodes.push(n);
            self.node_deltas[num_samples + idx] = -span;
            total_neg -= span;
        }
        self.node_deltas[0] = -total_neg;
    }

    fn compute_old_grid(&mut self, arg: &Arg) {
        let n = self.sorted_nodes.len();
        self.expected_arg_length.resize(self.num_windows, 0.0);
        self.rates.resize(n, 0.0);
        self.accumulated_arg_length.resize(n, 0.0);

        let mut acc_rate = 0.0;
        for i in 0..n {
            acc_rate += self.node_deltas[i];
            self.rates[i] = acc_rate;
        }
        self.accumulated_arg_length[0] = 0.0;
        for i in 1..n {
            let dt = arg.node_time[self.sorted_nodes[i] as usize]
                - arg.node_time[self.sorted_nodes[i - 1] as usize];
            self.accumulated_arg_length[i] =
                self.accumulated_arg_length[i - 1] + self.rates[i - 1] * dt;
        }

        let total_len = *self.accumulated_arg_length.last().unwrap();
        let unit_arg_length = total_len / (self.num_windows as f64);
        self.old_grid.clear();
        self.old_grid.push(0.0);

        for i in 1..=self.num_windows {
            let partial = total_len * (i as f64) / (self.num_windows as f64);
            let mut new_index = self.accumulated_arg_length.partition_point(|&v| v <= partial);
            if new_index >= n {
                new_index = n - 1;
            }
            if new_index == 0 {
                new_index = 1;
            }
            let rate = self.rates[new_index - 1];
            let residue = (self.accumulated_arg_length[new_index] - partial).max(0.0);
            self.expected_arg_length[i - 1] = unit_arg_length;
            let t = if rate > 0.0 {
                arg.node_time[self.sorted_nodes[new_index] as usize] - residue / rate
            } else {
                arg.node_time[self.sorted_nodes[new_index] as usize]
            };
            self.old_grid.push(t);
        }
        let max_t = arg.node_time[*self.sorted_nodes.last().unwrap() as usize];
        *self.old_grid.last_mut().unwrap() = max_t.next_up();
    }

    fn add_mutation(&mut self, w: f64, lb: f64, ub: f64) {
        if ub.is_infinite() || ub <= lb {
            return;
        }
        let p = self.old_grid.partition_point(|&g| g <= lb);
        let mut index = p.saturating_sub(1);
        while index < self.num_windows && self.old_grid[index] < ub {
            let x = self.old_grid[index];
            let y = self.old_grid[index + 1];
            let l = ub.min(y) - lb.max(x);
            if l > 0.0 {
                self.observed_arg_length[index] += w * l / (ub - lb);
            }
            index += 1;
        }
    }

    fn map_mutations(&mut self, arg: &Arg) {
        self.observed_arg_length.clear();
        self.observed_arg_length.resize(self.num_windows, 0.0);
        for &s_idx in &arg.active_sites {
            let mpos = arg.site_pos[s_idx as usize];
            if mpos > 0.0 && mpos < arg.sequence_length {
                for &b in &arg.mutation_branches[s_idx as usize] {
                    self.add_mutation(
                        1.0,
                        arg.node_time[b.lower as usize],
                        arg.node_time[b.upper as usize],
                    );
                }
            }
        }
        let num_sites = arg.active_sites.len() as f64;
        let num_muts: f64 = self.observed_arg_length.iter().sum();
        if num_muts > 0.0 && num_sites > 0.0 {
            let r = num_sites / num_muts;
            for x in &mut self.observed_arg_length {
                *x *= r;
            }
        }
    }

    fn compute_new_grid(&mut self, theta: f64) {
        for x in &mut self.observed_arg_length {
            *x /= theta;
        }
        self.new_grid.clear();
        self.new_grid.push(0.0);
        self.scaling_factors.clear();
        let mut base_time = 0.0;
        for i in 1..self.old_grid.len() {
            let old_w = self.old_grid[i] - self.old_grid[i - 1];
            let sf = if self.expected_arg_length[i - 1] > 0.0 {
                (self.observed_arg_length[i - 1] / self.expected_arg_length[i - 1]).max(1e-6)
            } else {
                1.0
            };
            self.scaling_factors.push(sf);
            base_time += old_w * sf;
            self.new_grid.push(base_time);
        }
    }

    pub fn rescale(&mut self, arg: &mut Arg, theta: f64) {
        if arg.active_sites.is_empty() {
            return;
        }
        self.compute_deltas(arg);
        self.compute_old_grid(arg);
        self.map_mutations(arg);
        self.compute_new_grid(theta);

        let mut k = 0usize;
        for &nid in &self.sorted_nodes {
            let old_t = arg.node_time[nid as usize];
            while k + 1 < self.num_windows && old_t > self.old_grid[k + 1] {
                k += 1;
            }
            let new_t = self.scaling_factors[k] * (old_t - self.old_grid[k]) + self.new_grid[k];
            arg.node_time[nid as usize] = new_t;
        }
        for r in arg.recombinations.values_mut() {
            r.start_time = -1.0;
        }
        arg.adjust_recombinations();
    }
}
