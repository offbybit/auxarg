use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Parsed phased diploid VCF matching SINGER's `naive_read_vcf`, with missing-genotype tracking.
#[derive(Clone, Debug)]
pub struct VcfData {
    pub n_haps: usize,
    pub site_pos: Vec<f64>,           // positions relative to start_pos, strictly increasing
    pub site_carriers: Vec<Vec<u32>>, // for each site: sorted haplotype indices carrying allele 1
    pub hap_sites: Vec<Vec<u32>>,     // for each hap: sorted site indices where hap carries allele 1
    pub site_missing: Vec<Vec<u32>>,  // for each site: sorted haplotype indices with missing '.'
    pub hap_missing: Vec<Vec<u32>>,   // for each hap: sorted site indices where hap is missing '.'
    #[allow(dead_code)]
    pub removed_mutations: usize,
}

impl VcfData {
    pub fn load_diploid<P: AsRef<Path>>(
        path: P,
        start_pos: f64,
        end_pos: f64,
    ) -> Result<Self, String> {
        if path.as_ref().as_os_str() == "-" {
            let stdin = std::io::stdin();
            let reader = BufReader::with_capacity(1 << 20, stdin.lock());
            return Self::load_diploid_reader(reader, start_pos, end_pos);
        }
        let file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open VCF {:?}: {}", path.as_ref(), e))?;
        let reader = BufReader::with_capacity(1 << 20, file);
        Self::load_diploid_reader(reader, start_pos, end_pos)
    }

    pub fn load_diploid_reader<R: BufRead>(
        reader: R,
        start_pos: f64,
        end_pos: f64,
    ) -> Result<Self, String> {

        let mut n_haps: usize = 0;
        let mut raw_sites: Vec<(i64, bool, Vec<u32>, Vec<u32>)> = Vec::new();
        let mut removed_mutations: usize = 0;

        for line_res in reader.lines() {
            let line = line_res.map_err(|e| format!("IO error reading VCF: {}", e))?;
            if line.is_empty() {
                continue;
            }
            if line.starts_with("#CHROM") {
                let n_fields = line.split_whitespace().count();
                if n_fields < 10 {
                    return Err("VCF #CHROM header has fewer than 10 columns".into());
                }
                n_haps = 2 * (n_fields - 9);
                continue;
            }
            if line.starts_with('#') {
                continue;
            }

            let mut iter = line.split_whitespace();
            let _chrom = match iter.next() {
                Some(v) => v,
                None => continue,
            };
            let pos_str = match iter.next() {
                Some(v) => v,
                None => continue,
            };
            let pos: i64 = pos_str
                .parse()
                .map_err(|e| format!("Invalid POS '{}': {}", pos_str, e))?;
            let pos_f = pos as f64;
            if pos_f < start_pos {
                continue;
            }
            if pos_f > end_pos {
                break;
            }

            let _id = iter.next();
            let ref_a = iter.next().unwrap_or("");
            let alt_a = iter.next().unwrap_or("");
            let _qual = iter.next();
            let _filter = iter.next();
            let _info = iter.next();
            let _format = iter.next();

            let is_biallelic_snp = ref_a.len() == 1 && alt_a.len() == 1;
            if !is_biallelic_snp {
                // Still record pos so duplicate-pos check matches SINGER, or skip
                removed_mutations += 1;
                raw_sites.push((pos, false, Vec::new(), Vec::new()));
                continue;
            }

            let mut carriers: Vec<u32> = Vec::new();
            let mut missing: Vec<u32> = Vec::new();
            let mut ind_idx: usize = 0;
            for gt in iter {
                let gt_field = gt.split(':').next().unwrap_or("");
                let b = gt_field.as_bytes();
                if b.len() == 1 && b[0] == b'.' {
                    missing.push((2 * ind_idx) as u32);
                    missing.push((2 * ind_idx + 1) as u32);
                } else {
                    if !b.is_empty() {
                        if b[0] == b'1' {
                            carriers.push((2 * ind_idx) as u32);
                        } else if b[0] == b'.' {
                            missing.push((2 * ind_idx) as u32);
                        }
                    }
                    if b.len() >= 3 && (b[1] == b'|' || b[1] == b'/') {
                        if b[2] == b'1' {
                            carriers.push((2 * ind_idx + 1) as u32);
                        } else if b[2] == b'.' {
                            missing.push((2 * ind_idx + 1) as u32);
                        }
                    }
                }
                ind_idx += 1;
            }
            raw_sites.push((pos, true, carriers, missing));
        }

        // Filter duplicate positions (multi-allelic across consecutive lines) and monomorphic sites
        let mut site_pos = Vec::with_capacity(raw_sites.len());
        let mut site_carriers = Vec::with_capacity(raw_sites.len());
        let mut hap_sites = vec![Vec::<u32>::new(); n_haps];
        let mut site_missing = Vec::with_capacity(raw_sites.len());
        let mut hap_missing = vec![Vec::<u32>::new(); n_haps];

        let mut i = 0;
        while i < raw_sites.len() {
            let pos = raw_sites[i].0;
            let mut j = i + 1;
            while j < raw_sites.len() && raw_sites[j].0 == pos {
                j += 1;
            }
            if j > i + 1 {
                // Multi-allelic position: skip all lines at this position
                removed_mutations += 1;
                i = j;
                continue;
            }
            if raw_sites[i].1 {
                let c_len = raw_sites[i].2.len();
                let m_len = raw_sites[i].3.len();
                if c_len >= 1 && c_len + m_len < n_haps {
                    let s_idx = site_pos.len() as u32;
                    site_pos.push(pos as f64 - start_pos);
                    let carriers = std::mem::take(&mut raw_sites[i].2);
                    for &h in &carriers {
                        hap_sites[h as usize].push(s_idx);
                    }
                    site_carriers.push(carriers);
                    let missing = std::mem::take(&mut raw_sites[i].3);
                    for &h in &missing {
                        hap_missing[h as usize].push(s_idx);
                    }
                    site_missing.push(missing);
                }
            }
            i = j;
        }

        Ok(Self {
            n_haps,
            site_pos,
            site_carriers,
            hap_sites,
            site_missing,
            hap_missing,
            removed_mutations,
        })
    }

    pub fn n_sites(&self) -> usize {
        self.site_pos.len()
    }

    /// O(sites in window) slice of a loaded `VcfData` to `[win_start, win_end)`
    /// (coordinates relative to this `VcfData`'s origin), shifting `site_pos` by `-win_start`.
    pub fn slice_window(&self, win_start: f64, win_end: f64) -> VcfData {
        let lo = self.site_pos.partition_point(|&p| p < win_start);
        let hi = self.site_pos.partition_point(|&p| p < win_end);
        let m = hi.saturating_sub(lo);
        let mut site_pos = Vec::with_capacity(m);
        let mut site_carriers = Vec::with_capacity(m);
        let mut hap_sites = vec![Vec::<u32>::new(); self.n_haps];
        let mut site_missing = Vec::with_capacity(m);
        let mut hap_missing = vec![Vec::<u32>::new(); self.n_haps];

        for (new_idx, old_idx) in (lo..hi).enumerate() {
            site_pos.push(self.site_pos[old_idx] - win_start);
            let carriers = self.site_carriers[old_idx].clone();
            for &h in &carriers {
                hap_sites[h as usize].push(new_idx as u32);
            }
            site_carriers.push(carriers);
            let missing = if old_idx < self.site_missing.len() {
                self.site_missing[old_idx].clone()
            } else {
                Vec::new()
            };
            for &h in &missing {
                hap_missing[h as usize].push(new_idx as u32);
            }
            site_missing.push(missing);
        }

        VcfData {
            n_haps: self.n_haps,
            site_pos,
            site_carriers,
            hap_sites,
            site_missing,
            hap_missing,
            removed_mutations: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_load_diploid_reader_cursor_parity() {
        let vcf_text = "\
##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2
1\t50\t.\tA\tG\t.\tPASS\t.\tGT\t1|0\t0|0\t0|0
1\t100\t.\tA\tC\t.\tPASS\t.\tGT\t0|1\t1|0\t.|0
1\t200\t.\tG\tAT\t.\tPASS\t.\tGT\t1|0\t0|0\t0|0
1\t300\t.\tT\tC\t.\tPASS\t.\tGT\t0|0\t0|1\t1|1
1\t400\t.\tC\tG\t.\tPASS\t.\tGT\t1|0\t0|0\t0|0
1\t400\t.\tC\tT\t.\tPASS\t.\tGT\t0|1\t0|0\t0|0
1\t500\t.\tG\tA\t.\tPASS\t.\tGT\t1|1\t1|1\t.|1
1\t600\t.\tA\tT\t.\tPASS\t.\tGT\t0|0\t1|0\t0|0
";
        let from_cursor =
            VcfData::load_diploid_reader(Cursor::new(vcf_text.as_bytes()), 100.0, 550.0)
                .expect("cursor parse failed");

        let tmp_path = std::env::temp_dir().join("auxarg_test_vcf_stdin_parity.vcf");
        std::fs::write(&tmp_path, vcf_text).expect("write temp vcf");
        let from_file =
            VcfData::load_diploid(&tmp_path, 100.0, 550.0).expect("file parse failed");
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(from_cursor.n_haps, 6);
        assert_eq!(from_cursor.n_haps, from_file.n_haps);
        assert_eq!(from_cursor.site_pos, vec![0.0, 200.0]);
        assert_eq!(from_cursor.site_pos, from_file.site_pos);
        assert_eq!(from_cursor.site_carriers, from_file.site_carriers);
        assert_eq!(from_cursor.hap_sites, from_file.hap_sites);
        assert_eq!(from_cursor.site_missing, from_file.site_missing);
        assert_eq!(from_cursor.hap_missing, from_file.hap_missing);
        assert_eq!(from_cursor.removed_mutations, from_file.removed_mutations);
        assert_eq!(from_cursor.site_carriers[0], vec![1, 2]);
        assert_eq!(from_cursor.site_missing[0], vec![4]);
        assert_eq!(from_cursor.site_carriers[1], vec![3, 4, 5]);
    }
}
