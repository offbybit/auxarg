use crate::arg::{Arg, Branch, NodeId, ROOT_NODE};

/// Exact port of SINGER's `Polar_emission.{hpp,cpp}` (used in `approx_BSP`).
#[derive(Clone, Debug)]
pub struct PolarEmission {
    pub penalty: f64,
    pub ancestral_prob: f64,
}

#[allow(dead_code)]
impl PolarEmission {
    pub fn new(penalty: f64, ancestral_prob: f64) -> Self {
        Self {
            penalty,
            ancestral_prob,
        }
    }

    #[inline]
    pub fn null_prob_single(theta: f64) -> f64 {
        if theta.is_infinite() {
            return 1.0;
        }
        (-theta).exp()
    }

    #[inline]
    pub fn mut_prob_single(theta: f64, bin_size: f64, s: i32) -> f64 {
        if theta.is_infinite() {
            return 1.0;
        }
        let unit_theta = theta / bin_size;
        unit_theta.powi(s.abs())
    }

    #[inline]
    pub fn mut_prob_triple(
        &self,
        theta: f64,
        bin_size: f64,
        ll: f64,
        lu: f64,
        l0: f64,
        sl: i32,
        su: i32,
        s0: i32,
    ) -> f64 {
        let mut prob = 1.0;
        prob *= Self::mut_prob_single(ll * theta, bin_size, sl);
        prob *= Self::mut_prob_single(lu * theta, bin_size, su);
        prob *= Self::mut_prob_single(l0 * theta, bin_size, s0);
        if s0 >= 1 {
            prob *= self.penalty;
        }
        prob
    }

    #[inline]
    pub fn null_emit(
        &self,
        arg: &Arg,
        branch: Branch,
        time: f64,
        theta: f64,
        query_node: NodeId,
    ) -> f64 {
        let ll = time - arg.node_time[branch.lower as usize];
        let lu = arg.node_time[branch.upper as usize] - time;
        let l0 = time - arg.node_time[query_node as usize];
        if !lu.is_infinite() {
            Self::null_prob_single(theta * l0)
        } else {
            Self::null_prob_single(theta * (ll + l0))
        }
    }

    #[inline]
    pub fn mut_emit(
        &self,
        arg: &Arg,
        branch: Branch,
        time: f64,
        theta: f64,
        bin_size: f64,
        mut_sites: &[u32],
        query_node: NodeId,
    ) -> f64 {
        let mut emit_prob = 1.0;
        let mut old_prob = 1.0;
        let ll = time - arg.node_time[branch.lower as usize];
        let lu = arg.node_time[branch.upper as usize] - time;
        let l0 = time - arg.node_time[query_node as usize];
        let mut root_reward = 1.0;
        for &site_idx in mut_sites {
            if arg.is_missing(query_node, site_idx) {
                continue;
            }
            let missing_l = arg.is_missing(branch.lower, site_idx);
            let su = arg.get_state(branch.upper, site_idx) as i32;
            let sl = if missing_l {
                su
            } else {
                arg.get_state(branch.lower, site_idx) as i32
            };
            let s0 = arg.get_state(query_node, site_idx) as i32;
            let sm = if missing_l {
                su
            } else if sl + su + s0 >= 2 {
                1
            } else {
                0
            };
            if branch.upper == ROOT_NODE {
                if sm == 0 && sl == 1 {
                    root_reward = self.ancestral_prob / (1.0 - self.ancestral_prob);
                } else {
                    root_reward = 1.0;
                }
            } else {
                root_reward = 1.0;
            }
            let d0 = sl - sm;
            let d1 = sm - su;
            let d2 = s0 - sm;
            let d3 = sl - su;
            emit_prob *= self.mut_prob_triple(theta, bin_size, ll, lu, l0, d0, d1, d2);
            old_prob *= Self::mut_prob_single(theta * (ll + lu), bin_size, d3);
        }
        if !lu.is_infinite() {
            emit_prob *= Self::null_prob_single(theta * l0);
        } else {
            emit_prob *= Self::null_prob_single(theta * (l0 + ll));
        }
        emit_prob /= old_prob;
        emit_prob *= root_reward;
        emit_prob.max(1e-20)
    }
}

/// Exact port of SINGER's `Binary_emission.{hpp,cpp}` (used in `TSP`).
#[derive(Clone, Debug, Default)]
pub struct BinaryEmission;

impl BinaryEmission {
    #[inline]
    pub fn calculate_prob_single(theta: f64, bin_size: f64, s: i32) -> f64 {
        if theta.is_infinite() {
            return 1.0;
        }
        let unit_theta = theta / bin_size;
        (-theta).exp() * unit_theta.powi(s)
    }

    #[inline]
    pub fn calculate_prob_triple(
        theta: f64,
        bin_size: f64,
        ll: f64,
        lu: f64,
        l0: f64,
        sl: i32,
        su: i32,
        s0: i32,
    ) -> f64 {
        let mut prob = 1.0;
        prob *= Self::calculate_prob_single(ll * theta, bin_size, sl);
        if !lu.is_infinite() {
            prob *= Self::calculate_prob_single(lu * theta, bin_size, su);
        }
        prob *= Self::calculate_prob_single(l0 * theta, bin_size, s0);
        prob
    }

    #[inline]
    pub fn null_emit(
        arg: &Arg,
        branch: Branch,
        time: f64,
        theta: f64,
        query_node: NodeId,
    ) -> f64 {
        let ll = time - arg.node_time[branch.lower as usize];
        let lu = arg.node_time[branch.upper as usize] - time;
        let l0 = time - arg.node_time[query_node as usize];
        let emit_prob = Self::calculate_prob_triple(theta, 1.0, ll, lu, l0, 0, 0, 0);
        let old_prob = if !lu.is_infinite() {
            Self::calculate_prob_single(theta * (ll + lu), 1.0, 0)
        } else {
            1.0
        };
        emit_prob / old_prob
    }

    #[inline]
    pub fn emit(
        arg: &Arg,
        branch: Branch,
        time: f64,
        theta: f64,
        bin_size: f64,
        emissions: [i32; 4],
        query_node: NodeId,
    ) -> f64 {
        let ll = time - arg.node_time[branch.lower as usize];
        let lu = arg.node_time[branch.upper as usize] - time;
        let l0 = time - arg.node_time[query_node as usize];
        let emit_prob = Self::calculate_prob_triple(
            theta,
            bin_size,
            ll,
            lu,
            l0,
            emissions[0],
            emissions[1],
            emissions[2],
        );
        let old_prob = Self::calculate_prob_single(theta * (ll + lu), bin_size, emissions[3]);
        emit_prob / old_prob
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arg::Arg;
    use crate::vcf::VcfData;

    #[test]
    fn test_polar_and_binary_emissions() {
        let vcf = VcfData {
            n_haps: 2,
            site_pos: vec![100.0],
            site_carriers: vec![vec![0]],
            hap_sites: vec![vec![0], vec![]],
            site_missing: vec![Vec::new()],
            hap_missing: vec![Vec::new(); 2],
            removed_mutations: 0,
        };
        let mut arg = Arg::new(20000.0, 1000.0, &vcf);
        let n_up = arg.alloc_node(1.0);
        let b = Branch::new(1, n_up); // leaf 1 (state 1) -> n_up (state 0)
        let q = 2; // leaf 2 (state 0)
        let pe = PolarEmission::new(0.01, 0.5);
        let p_null = pe.null_emit(&arg, b, 0.5, 0.01, q);
        assert!((p_null - (-0.005_f64).exp()).abs() < 1e-12);

        let p_mut = pe.mut_emit(&arg, b, 0.5, 0.01, 10.0, &[0], q);
        assert!(p_mut > 0.0 && p_mut.is_finite());

        let b_null = BinaryEmission::null_emit(&arg, b, 0.5, 0.01, q);
        assert!((b_null - (-0.005_f64).exp()).abs() < 1e-12);
        let b_mut = BinaryEmission::emit(&arg, b, 0.5, 0.01, 10.0, [1, 0, 0, 1], q);
        assert!(b_mut > 0.0 && b_mut.is_finite());
    }
}
