use crate::vcf::VcfData;

/// Reusable scratch buffer for O(K) stamp deduplication in `BidirectionalPbwt::query_neighbors`.
/// Owned per-thread / per-Sampler so `&BidirectionalPbwt` is immutable and `Sync`.
#[derive(Clone, Debug)]
pub struct PbwtScratch {
    stamp: Vec<u32>,
    cur_stamp: u32,
}

impl PbwtScratch {
    pub fn new(n_haps: usize) -> Self {
        Self {
            stamp: vec![0; n_haps],
            cur_stamp: 0,
        }
    }
}

/// Exact Bidirectional PBWT (checkpointed every `STRIDE` sites) with O(K) query and stamp dedup.
#[allow(dead_code)]
pub struct BidirectionalPbwt {
    pub n_haps: usize,
    pub n_sites: usize,
    pub stride: usize,
    /// Forward PBWT checkpoints at site `k = c * stride`:
    /// `fwd_ppa[c]` is the prefix permutation array of length `n_haps`.
    /// `fwd_div[c]` is the divergence array (earliest start site of match with predecessor).
    /// `fwd_rank[c][h]` is the position of haplotype `h` in `fwd_ppa[c]`.
    pub fwd_ppa: Vec<Vec<u32>>,
    pub fwd_div: Vec<Vec<u32>>,
    pub fwd_rank: Vec<Vec<u32>>,
    /// Reverse PBWT checkpoints (built right-to-left) at site `k = c * stride`:
    pub rev_ppa: Vec<Vec<u32>>,
    pub rev_div: Vec<Vec<u32>>,
    pub rev_rank: Vec<Vec<u32>>,
}

#[allow(dead_code)]
impl BidirectionalPbwt {
    pub const DEFAULT_STRIDE: usize = 8;

    pub fn build(vcf: &VcfData, stride: usize) -> Self {
        let n_haps = vcf.n_haps;
        let n_sites = vcf.n_sites();
        let stride = stride.max(1);
        let n_ckpts = if n_sites == 0 {
            1
        } else {
            (n_sites - 1) / stride + 1
        };

        let mut is_one = vec![false; n_haps];

        // 1. Forward PBWT (left-to-right: k = 0..n_sites)
        let mut fwd_ppa = Vec::with_capacity(n_ckpts);
        let mut fwd_div = Vec::with_capacity(n_ckpts);
        let mut fwd_rank = Vec::with_capacity(n_ckpts);

        let mut ppa: Vec<u32> = (0..n_haps as u32).collect();
        let mut div: Vec<u32> = vec![0; n_haps];
        let mut a = Vec::with_capacity(n_haps);
        let mut b = Vec::with_capacity(n_haps);
        let mut d = Vec::with_capacity(n_haps);
        let mut e = Vec::with_capacity(n_haps);

        for k in 0..n_sites {
            for &h in &vcf.site_carriers[k] {
                is_one[h as usize] = true;
            }
            a.clear();
            b.clear();
            d.clear();
            e.clear();
            let mut p = (k + 1) as u32;
            let mut q = (k + 1) as u32;
            for i in 0..n_haps {
                let h = ppa[i];
                let dk = div[i];
                if dk > p {
                    p = dk;
                }
                if dk > q {
                    q = dk;
                }
                if !is_one[h as usize] {
                    a.push(h);
                    d.push(p);
                    p = 0;
                } else {
                    b.push(h);
                    e.push(q);
                    q = 0;
                }
            }
            ppa.clear();
            ppa.extend_from_slice(&a);
            ppa.extend_from_slice(&b);
            div.clear();
            div.extend_from_slice(&d);
            div.extend_from_slice(&e);

            for &h in &vcf.site_carriers[k] {
                is_one[h as usize] = false;
            }

            if k % stride == 0 {
                let mut rank = vec![0u32; n_haps];
                for (pos, &h) in ppa.iter().enumerate() {
                    rank[h as usize] = pos as u32;
                }
                fwd_ppa.push(ppa.clone());
                fwd_div.push(div.clone());
                fwd_rank.push(rank);
            }
        }
        if n_sites == 0 {
            let rank: Vec<u32> = (0..n_haps as u32).collect();
            fwd_ppa.push(ppa.clone());
            fwd_div.push(div.clone());
            fwd_rank.push(rank);
        }

        // 2. Reverse PBWT (right-to-left: k = n_sites-1 down to 0)
        // We index reverse steps by r = 0..n_sites where r corresponds to site k = n_sites - 1 - r.
        let mut rev_ppa = vec![Vec::new(); n_ckpts];
        let mut rev_div = vec![Vec::new(); n_ckpts];
        let mut rev_rank = vec![Vec::new(); n_ckpts];

        ppa = (0..n_haps as u32).collect();
        div = vec![0; n_haps];
        for r in 0..n_sites {
            let k = n_sites - 1 - r;
            for &h in &vcf.site_carriers[k] {
                is_one[h as usize] = true;
            }
            a.clear();
            b.clear();
            d.clear();
            e.clear();
            let mut p = (r + 1) as u32;
            let mut q = (r + 1) as u32;
            for i in 0..n_haps {
                let h = ppa[i];
                let dk = div[i];
                if dk > p {
                    p = dk;
                }
                if dk > q {
                    q = dk;
                }
                if !is_one[h as usize] {
                    a.push(h);
                    d.push(p);
                    p = 0;
                } else {
                    b.push(h);
                    e.push(q);
                    q = 0;
                }
            }
            ppa.clear();
            ppa.extend_from_slice(&a);
            ppa.extend_from_slice(&b);
            div.clear();
            div.extend_from_slice(&d);
            div.extend_from_slice(&e);

            for &h in &vcf.site_carriers[k] {
                is_one[h as usize] = false;
            }

            if k % stride == 0 {
                let c = k / stride;
                let mut rank = vec![0u32; n_haps];
                for (pos, &h) in ppa.iter().enumerate() {
                    rank[h as usize] = pos as u32;
                }
                rev_ppa[c] = ppa.clone();
                rev_div[c] = div.clone();
                rev_rank[c] = rank;
            }
        }
        if n_sites == 0 {
            let rank: Vec<u32> = (0..n_haps as u32).collect();
            rev_ppa[0] = ppa;
            rev_div[0] = div;
            rev_rank[0] = rank;
        }

        Self {
            n_haps,
            n_sites,
            stride,
            fwd_ppa,
            fwd_div,
            fwd_rank,
            rev_ppa,
            rev_div,
            rev_rank,
        }
    }

    /// Query up to `k_neighbors` closest haplotypes to `query_hap` around `site_idx`
    /// using both forward and reverse PBWT neighborhoods with O(K) stamp deduplication.
    /// Only returns haplotypes where `allowed[h]` is true (and `h != query_hap`).
    pub fn query_neighbors(
        &self,
        query_hap: u32,
        site_idx: usize,
        k_neighbors: usize,
        allowed: &[bool],
        scratch: &mut PbwtScratch,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        if self.n_haps <= 1 || k_neighbors == 0 {
            return;
        }
        let ckpt = (site_idx / self.stride).min(self.fwd_ppa.len() - 1);

        if scratch.stamp.len() < self.n_haps {
            scratch.stamp.resize(self.n_haps, 0);
        }
        scratch.cur_stamp = scratch.cur_stamp.wrapping_add(1);
        if scratch.cur_stamp == 0 {
            scratch.stamp.fill(0);
            scratch.cur_stamp = 1;
        }
        let st = scratch.cur_stamp;
        scratch.stamp[query_hap as usize] = st;

        let half_k = (k_neighbors + 1) / 2;
        // Scan forward PBWT around query_hap
        Self::scan_around(
            &self.fwd_ppa[ckpt],
            &self.fwd_div[ckpt],
            self.fwd_rank[ckpt][query_hap as usize] as usize,
            half_k,
            allowed,
            &mut scratch.stamp,
            st,
            out,
        );
        // Scan reverse PBWT around query_hap
        let rem = k_neighbors.saturating_sub(out.len());
        if rem > 0 {
            Self::scan_around(
                &self.rev_ppa[ckpt],
                &self.rev_div[ckpt],
                self.rev_rank[ckpt][query_hap as usize] as usize,
                rem,
                allowed,
                &mut scratch.stamp,
                st,
                out,
            );
        }
    }

    /// Expand outward from `rank` in a PBWT array, greedily picking the side with
    /// smaller divergence (longer match) first.
    #[allow(clippy::too_many_arguments)]
    fn scan_around(
        ppa: &[u32],
        div: &[u32],
        rank: usize,
        want: usize,
        allowed: &[bool],
        stamp: &mut [u32],
        st: u32,
        out: &mut Vec<u32>,
    ) {
        let n = ppa.len();
        let mut up = rank; // next candidate is up - 1
        let mut dn = rank + 1; // next candidate is dn
        let mut div_up = if rank > 0 { div[rank] } else { u32::MAX };
        let mut div_dn = if dn < n { div[dn] } else { u32::MAX };
        let mut added = 0;

        while added < want && (up > 0 || dn < n) {
            let pick_up = if up == 0 {
                false
            } else if dn >= n {
                true
            } else {
                div_up <= div_dn
            };
            if pick_up {
                up -= 1;
                let h = ppa[up] as usize;
                if allowed[h] && stamp[h] != st {
                    stamp[h] = st;
                    out.push(h as u32);
                    added += 1;
                }
                if up > 0 {
                    div_up = div_up.max(div[up]);
                } else {
                    div_up = u32::MAX;
                }
            } else {
                let h = ppa[dn] as usize;
                if allowed[h] && stamp[h] != st {
                    stamp[h] = st;
                    out.push(h as u32);
                    added += 1;
                }
                dn += 1;
                if dn < n {
                    div_dn = div_dn.max(div[dn]);
                } else {
                    div_dn = u32::MAX;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_pbwt_exact_divergence_and_query() {
        let mut rng = Rng::new(12345);
        let n_haps = 32;
        let n_sites = 40;
        let mut matrix = vec![vec![0u8; n_sites]; n_haps];
        // Make pairs of identical/near-identical haplotypes
        for h in 0..n_haps {
            for s in 0..n_sites {
                matrix[h][s] = if h % 2 == 1 && s >= 10 && s < 30 {
                    matrix[h - 1][s]
                } else if rng.uniform() < 0.3 {
                    1
                } else {
                    0
                };
            }
        }
        let mut site_pos = Vec::with_capacity(n_sites);
        let mut site_carriers = Vec::with_capacity(n_sites);
        let mut hap_sites = vec![Vec::new(); n_haps];
        for s in 0..n_sites {
            site_pos.push((s * 100) as f64);
            let mut c = Vec::new();
            for h in 0..n_haps {
                if matrix[h][s] == 1 {
                    c.push(h as u32);
                    hap_sites[h].push(s as u32);
                }
            }
            site_carriers.push(c);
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

        let pbwt = BidirectionalPbwt::build(&vcf, 8);
        let mut scratch = PbwtScratch::new(n_haps);
        // Verify forward divergence at checkpoint c = 3 (site 24) against brute-force suffix match
        let ckpt = 3;
        let k = ckpt * 8;
        let ppa = &pbwt.fwd_ppa[ckpt];
        let div = &pbwt.fwd_div[ckpt];
        for i in 1..n_haps {
            let h1 = ppa[i - 1] as usize;
            let h2 = ppa[i] as usize;
            let mut expected_div = 0u32;
            for s in (0..=k).rev() {
                if matrix[h1][s] != matrix[h2][s] {
                    expected_div = (s + 1) as u32;
                    break;
                }
            }
            assert_eq!(div[i], expected_div, "fwd div mismatch at i={}", i);
        }

        // Verify reverse divergence at checkpoint c = 2 (site 16)
        let ckpt_r = 2;
        let kr = ckpt_r * 8;
        let rppa = &pbwt.rev_ppa[ckpt_r];
        let rdiv = &pbwt.rev_div[ckpt_r];
        for i in 1..n_haps {
            let h1 = rppa[i - 1] as usize;
            let h2 = rppa[i] as usize;
            let mut expected_rdiv = 0u32;
            for s in kr..n_sites {
                if matrix[h1][s] != matrix[h2][s] {
                    let r_step = n_sites - 1 - s;
                    expected_rdiv = (r_step + 1) as u32;
                    break;
                }
            }
            assert_eq!(rdiv[i], expected_rdiv, "rev div mismatch at i={}", i);
        }

        // Verify O(K) query finds twin haplotype and has no duplicates
        let allowed = vec![true; n_haps];
        let mut out = Vec::new();
        pbwt.query_neighbors(1, 20, 6, &allowed, &mut scratch, &mut out);
        assert_eq!(out.len(), 6);
        assert!(out.contains(&0), "twin hap 0 should be in top-6 of hap 1");
        assert!(!out.contains(&1));
        let mut dedup = out.clone();
        dedup.sort_unstable();
        dedup.dedup();
        assert_eq!(dedup.len(), out.len());
    }
}
