use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::arg::{Arg, Branch, NodeId, Tree, NO_NODE, ROOT_NODE};

const KAS_MAGIC: [u8; 8] = [0x89, b'K', b'A', b'S', 0x0d, 0x0a, 0x1a, 0x0a];
const KAS_MAJOR: u16 = 1;
const KAS_MINOR: u16 = 0;

const DTYPE_INT8: u8 = 0;
const DTYPE_UINT8: u8 = 1;
const DTYPE_INT32: u8 = 4;
const DTYPE_UINT32: u8 = 5;
const DTYPE_FLOAT64: u8 = 9;

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct TskitSummary {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub num_sites: usize,
    pub num_mutations: usize,
    pub file_bytes: usize,
}

#[derive(Copy, Clone, Debug)]
struct EdgeRec {
    left: f64,
    right: f64,
    parent: i32,
    child: i32,
}

struct KasItem<'a> {
    key: &'a str,
    dtype: u8,
    array_len: u64,
    bytes: Vec<u8>,
}

impl<'a> KasItem<'a> {
    fn from_i8_bytes(key: &'a str, data: &[u8]) -> Self {
        Self {
            key,
            dtype: DTYPE_INT8,
            array_len: data.len() as u64,
            bytes: data.to_vec(),
        }
    }

    fn from_u8_slice(key: &'a str, data: &[u8]) -> Self {
        Self {
            key,
            dtype: DTYPE_UINT8,
            array_len: data.len() as u64,
            bytes: data.to_vec(),
        }
    }

    fn from_i32_slice(key: &'a str, data: &[i32]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            key,
            dtype: DTYPE_INT32,
            array_len: data.len() as u64,
            bytes,
        }
    }

    fn from_u32_slice(key: &'a str, data: &[u32]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            key,
            dtype: DTYPE_UINT32,
            array_len: data.len() as u64,
            bytes,
        }
    }

    fn from_f64_slice(key: &'a str, data: &[f64]) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            key,
            dtype: DTYPE_FLOAT64,
            array_len: data.len() as u64,
            bytes,
        }
    }
}

/// Deterministic RFC 4122 UUIDv4 ASCII string (36 bytes) derived from ARG summary stats.
fn make_uuid_v4(
    num_nodes: usize,
    num_edges: usize,
    num_sites: usize,
    num_mutations: usize,
    total_seq_len: f64,
) -> [u8; 36] {
    let mut s1 = 0x243f_6a88_85a3_08d3_u64
        ^ (num_nodes as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (num_edges as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mut s2 = 0x1319_8a2e_0370_7344_u64
        ^ (num_sites as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ (num_mutations as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ total_seq_len.to_bits();

    // SplitMix64 mixing
    let mix = |mut z: u64| -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    s1 = mix(s1);
    s2 = mix(s2);

    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&s1.to_le_bytes());
    b[8..16].copy_from_slice(&s2.to_le_bytes());
    // Set UUID version 4 and RFC 4122 variant 10xx
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 36];
    let mut oi = 0usize;
    for (i, &byte) in b.iter().enumerate() {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            out[oi] = b'-';
            oi += 1;
        }
        out[oi] = HEX[(byte >> 4) as usize];
        out[oi + 1] = HEX[(byte & 0x0f) as usize];
        oi += 2;
    }
    out
}

/// Serialize an `&Arg` directly to a spec-compliant `kastore` v1.0 / `tskit 1.0.4` `.trees` file.
pub fn write_tskit_trees<P: AsRef<Path>>(
    arg: &Arg,
    path: P,
    coord_offset: f64,
) -> Result<TskitSummary, String> {
    let total_seq_len = arg.sequence_length + coord_offset;

    // 1. Sweep recombinations to extract raw non-root edges: (left, right, arg_parent, arg_child)
    let mut active: HashMap<Branch, f64> = HashMap::new();
    let mut raw_edges: Vec<(f64, f64, NodeId, NodeId)> = Vec::new();

    for (&pos_key, r) in &arg.recombinations {
        let pos = pos_key.0;
        if pos >= arg.sequence_length {
            break;
        }
        for &b in &r.deleted_branches {
            if b.upper != ROOT_NODE && b.upper != NO_NODE {
                if let Some(left) = active.remove(&b) {
                    if pos > left {
                        raw_edges.push((left, pos, b.upper, b.lower));
                    }
                }
            }
        }
        for &b in &r.inserted_branches {
            if b.upper != ROOT_NODE && b.upper != NO_NODE {
                active.insert(b, pos);
            }
        }
    }
    for (b, left) in active {
        if arg.sequence_length > left {
            raw_edges.push((left, arg.sequence_length, b.upper, b.lower));
        }
    }

    // 2. Build compact Node Table
    let n_haps = arg.sample_nodes.len();
    let mut compact_map: HashMap<NodeId, i32> = HashMap::with_capacity(n_haps * 4 + 64);
    let mut nodes_flags: Vec<u32> = Vec::with_capacity(n_haps * 4 + 64);
    let mut nodes_time: Vec<f64> = Vec::with_capacity(n_haps * 4 + 64);

    for h in 0..n_haps {
        let arg_id = (h + 1) as NodeId;
        compact_map.insert(arg_id, h as i32);
        nodes_flags.push(1u32); // NODE_IS_SAMPLE
        nodes_time.push(0.0_f64);
    }

    let mut internal_nodes: Vec<NodeId> = Vec::new();
    for &(_, _, p, c) in &raw_edges {
        if (p as usize) > n_haps {
            internal_nodes.push(p);
        }
        if (c as usize) > n_haps {
            internal_nodes.push(c);
        }
    }
    internal_nodes.sort_unstable();
    internal_nodes.dedup();
    internal_nodes.sort_by(|&a, &b| {
        arg.node_time[a as usize]
            .total_cmp(&arg.node_time[b as usize])
            .then_with(|| a.cmp(&b))
    });

    for u in internal_nodes {
        let cid = nodes_time.len() as i32;
        compact_map.insert(u, cid);
        nodes_flags.push(0u32);
        nodes_time.push(arg.node_time[u as usize] * arg.ne);
    }

    // Convert raw edges to compact IDs + coord_offset
    let mut edges: Vec<EdgeRec> = Vec::with_capacity(raw_edges.len());
    for (left, right, p, c) in raw_edges {
        let cp = compact_map[&p];
        let cc = compact_map[&c];
        edges.push(EdgeRec {
            left: left + coord_offset,
            right: right + coord_offset,
            parent: cp,
            child: cc,
        });
    }

    // Guard strict time[parent] > time[child] invariant (iteratively until fixed point)
    let mut changed = true;
    while changed {
        changed = false;
        for e in &edges {
            let tp = nodes_time[e.parent as usize];
            let tc = nodes_time[e.child as usize];
            if tp <= tc {
                nodes_time[e.parent as usize] = tc.next_up();
                changed = true;
            }
        }
    }

    // 3. Merge contiguous edges with identical (parent, child)
    edges.sort_by(|a, b| {
        a.parent
            .cmp(&b.parent)
            .then_with(|| a.child.cmp(&b.child))
            .then_with(|| a.left.total_cmp(&b.left))
    });
    let mut merged: Vec<EdgeRec> = Vec::with_capacity(edges.len());
    for e in edges {
        if let Some(last) = merged.last_mut() {
            if last.parent == e.parent
                && last.child == e.child
                && (last.right - e.left).abs() < 1e-12
            {
                last.right = e.right;
                continue;
            }
        }
        merged.push(e);
    }

    // Canonical tskit edge order: (node_time[parent] ASC, parent ASC, child ASC, left ASC)
    merged.sort_by(|a, b| {
        nodes_time[a.parent as usize]
            .total_cmp(&nodes_time[b.parent as usize])
            .then_with(|| a.parent.cmp(&b.parent))
            .then_with(|| a.child.cmp(&b.child))
            .then_with(|| a.left.total_cmp(&b.left))
    });

    let num_edges = merged.len();
    let mut edge_insertion_order: Vec<i32> = (0..num_edges as i32).collect();
    edge_insertion_order.sort_by(|&a, &b| {
        let ea = &merged[a as usize];
        let eb = &merged[b as usize];
        ea.left
            .total_cmp(&eb.left)
            .then_with(|| nodes_time[ea.parent as usize].total_cmp(&nodes_time[eb.parent as usize]))
            .then_with(|| a.cmp(&b))
    });

    let mut edge_removal_order: Vec<i32> = (0..num_edges as i32).collect();
    edge_removal_order.sort_by(|&a, &b| {
        let ea = &merged[a as usize];
        let eb = &merged[b as usize];
        ea.right
            .total_cmp(&eb.right)
            .then_with(|| nodes_time[eb.parent as usize].total_cmp(&nodes_time[ea.parent as usize]))
            .then_with(|| a.cmp(&b))
    });

    let edges_left: Vec<f64> = merged.iter().map(|e| e.left).collect();
    let edges_right: Vec<f64> = merged.iter().map(|e| e.right).collect();
    let edges_parent: Vec<i32> = merged.iter().map(|e| e.parent).collect();
    let edges_child: Vec<i32> = merged.iter().map(|e| e.child).collect();

    // 4. Sweep Tree across recombinations to emit Sites & Mutations
    let recombs: Vec<(f64, &crate::arg::Recombination)> = arg
        .recombinations
        .iter()
        .filter(|(k, _)| k.0 < arg.sequence_length)
        .map(|(k, r)| (k.0, r))
        .collect();
    let mut tree = Tree::with_capacity(2 * n_haps + 4);
    let mut r_idx = 0usize;

    let mut sites_position: Vec<f64> = Vec::with_capacity(arg.active_sites.len());
    let mut mut_site: Vec<i32> = Vec::new();
    let mut mut_node: Vec<i32> = Vec::new();
    let mut mut_parent: Vec<i32> = Vec::new();
    let mut mut_time: Vec<f64> = Vec::new();
    let mut mut_derived_state: Vec<u8> = Vec::new();

    let mut site_emitted: HashMap<NodeId, (i32, u8)> = HashMap::new();
    let mut valid_mut_branches: Vec<(Branch, i32, f64)> = Vec::new();

    for &s_idx in &arg.active_sites {
        let spos = arg.site_pos[s_idx as usize];
        if spos < 0.0 || spos >= arg.sequence_length {
            continue;
        }
        let abs_pos = spos + coord_offset;
        if let Some(&prev_pos) = sites_position.last() {
            if abs_pos <= prev_pos {
                continue;
            }
        }

        while r_idx < recombs.len() && recombs[r_idx].0 <= spos {
            tree.forward_update(recombs[r_idx].1);
            r_idx += 1;
        }

        let site_id = sites_position.len() as i32;
        sites_position.push(abs_pos);

        valid_mut_branches.clear();
        for &b in &arg.mutation_branches[s_idx as usize] {
            if tree.parent(b.lower) == b.upper && compact_map.contains_key(&b.lower) {
                if !valid_mut_branches.iter().any(|&(eb, _, _)| eb == b) {
                    let c_lower = compact_map[&b.lower];
                    let mtime = if b.upper == ROOT_NODE {
                        nodes_time[c_lower as usize]
                    } else {
                        let tc = nodes_time[c_lower as usize];
                        let tp = nodes_time[compact_map[&b.upper] as usize];
                        let mid = 0.5 * (tc + tp);
                        if mid > tc && mid < tp {
                            mid
                        } else {
                            tc
                        }
                    };
                    valid_mut_branches.push((b, c_lower, mtime));
                }
            }
        }
        // Sort by mtime DESC (tie-break child node time DESC, then node ID ASC):
        // guarantees non-increasing mutation time within each site AND parent mutations
        // emitted strictly before descendant mutations (since mtime(anc) >= tc(anc) >= tp(desc) > mtime(desc)).
        valid_mut_branches.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| {
                    nodes_time[b.1 as usize].total_cmp(&nodes_time[a.1 as usize])
                })
                .then_with(|| a.1.cmp(&b.1))
        });

        site_emitted.clear();
        for &(b, c_lower, mtime) in &valid_mut_branches {
            let mut anc = b.upper;
            let mut parent_info: Option<(i32, u8)> = None;
            while anc != NO_NODE && anc != ROOT_NODE {
                if let Some(&info) = site_emitted.get(&anc) {
                    parent_info = Some(info);
                    break;
                }
                anc = tree.parent(anc);
            }
            let (p_mut, inherited_state) = parent_info.unwrap_or((-1i32, b'0'));
            let derived_state = if arg.get_state(b.lower, s_idx) == 1 {
                b'1'
            } else {
                b'0'
            };
            if derived_state == inherited_state {
                continue;
            }

            let mid_id = mut_node.len() as i32;
            mut_site.push(site_id);
            mut_node.push(c_lower);
            mut_parent.push(p_mut);
            mut_time.push(mtime);
            mut_derived_state.push(derived_state);
            site_emitted.insert(b.lower, (mid_id, derived_state));
        }
    }

    let num_nodes = nodes_time.len();
    let num_sites = sites_position.len();
    let num_mutations = mut_node.len();

    let zeros_e1 = vec![0u32; num_edges + 1];
    let zeros_m1 = vec![0u32; num_mutations + 1];
    let zeros_n1 = vec![0u32; num_nodes + 1];
    let zeros_s1 = vec![0u32; num_sites + 1];
    let zero_1 = [0u32; 1];
    let neg1_n = vec![-1i32; num_nodes];
    let mut_ds_off: Vec<u32> = (0..=(num_mutations as u32)).collect();
    let site_as: Vec<u8> = vec![b'0'; num_sites];
    let site_as_off: Vec<u32> = (0..=(num_sites as u32)).collect();
    let uuid = make_uuid_v4(
        num_nodes,
        num_edges,
        num_sites,
        num_mutations,
        total_seq_len,
    );

    // 5. Assemble exact 62 lexicographically sorted kastore items
    let items: Vec<KasItem> = vec![
        KasItem::from_i32_slice("edges/child", &edges_child),
        KasItem::from_f64_slice("edges/left", &edges_left),
        KasItem::from_u8_slice("edges/metadata", &[]),
        KasItem::from_u32_slice("edges/metadata_offset", &zeros_e1),
        KasItem::from_u8_slice("edges/metadata_schema", &[]),
        KasItem::from_i32_slice("edges/parent", &edges_parent),
        KasItem::from_f64_slice("edges/right", &edges_right),
        KasItem::from_i8_bytes("format/name", b"tskit.trees"),
        KasItem::from_u32_slice("format/version", &[12, 7]),
        KasItem::from_i32_slice("indexes/edge_insertion_order", &edge_insertion_order),
        KasItem::from_i32_slice("indexes/edge_removal_order", &edge_removal_order),
        KasItem::from_u32_slice("individuals/flags", &[]),
        KasItem::from_f64_slice("individuals/location", &[]),
        KasItem::from_u32_slice("individuals/location_offset", &zero_1),
        KasItem::from_u8_slice("individuals/metadata", &[]),
        KasItem::from_u32_slice("individuals/metadata_offset", &zero_1),
        KasItem::from_u8_slice("individuals/metadata_schema", &[]),
        KasItem::from_i32_slice("individuals/parents", &[]),
        KasItem::from_u32_slice("individuals/parents_offset", &zero_1),
        KasItem::from_i8_bytes("metadata", &[]),
        KasItem::from_i8_bytes("metadata_schema", &[]),
        KasItem::from_i32_slice("migrations/dest", &[]),
        KasItem::from_f64_slice("migrations/left", &[]),
        KasItem::from_u8_slice("migrations/metadata", &[]),
        KasItem::from_u32_slice("migrations/metadata_offset", &zero_1),
        KasItem::from_u8_slice("migrations/metadata_schema", &[]),
        KasItem::from_i32_slice("migrations/node", &[]),
        KasItem::from_f64_slice("migrations/right", &[]),
        KasItem::from_i32_slice("migrations/source", &[]),
        KasItem::from_f64_slice("migrations/time", &[]),
        KasItem::from_u8_slice("mutations/derived_state", &mut_derived_state),
        KasItem::from_u32_slice("mutations/derived_state_offset", &mut_ds_off),
        KasItem::from_u8_slice("mutations/metadata", &[]),
        KasItem::from_u32_slice("mutations/metadata_offset", &zeros_m1),
        KasItem::from_u8_slice("mutations/metadata_schema", &[]),
        KasItem::from_i32_slice("mutations/node", &mut_node),
        KasItem::from_i32_slice("mutations/parent", &mut_parent),
        KasItem::from_i32_slice("mutations/site", &mut_site),
        KasItem::from_f64_slice("mutations/time", &mut_time),
        KasItem::from_u32_slice("nodes/flags", &nodes_flags),
        KasItem::from_i32_slice("nodes/individual", &neg1_n),
        KasItem::from_u8_slice("nodes/metadata", &[]),
        KasItem::from_u32_slice("nodes/metadata_offset", &zeros_n1),
        KasItem::from_u8_slice("nodes/metadata_schema", &[]),
        KasItem::from_i32_slice("nodes/population", &neg1_n),
        KasItem::from_f64_slice("nodes/time", &nodes_time),
        KasItem::from_u8_slice("populations/metadata", &[]),
        KasItem::from_u32_slice("populations/metadata_offset", &zero_1),
        KasItem::from_u8_slice("populations/metadata_schema", &[]),
        KasItem::from_u8_slice("provenances/record", &[]),
        KasItem::from_u32_slice("provenances/record_offset", &zero_1),
        KasItem::from_u8_slice("provenances/timestamp", &[]),
        KasItem::from_u32_slice("provenances/timestamp_offset", &zero_1),
        KasItem::from_f64_slice("sequence_length", &[total_seq_len]),
        KasItem::from_u8_slice("sites/ancestral_state", &site_as),
        KasItem::from_u32_slice("sites/ancestral_state_offset", &site_as_off),
        KasItem::from_u8_slice("sites/metadata", &[]),
        KasItem::from_u32_slice("sites/metadata_offset", &zeros_s1),
        KasItem::from_u8_slice("sites/metadata_schema", &[]),
        KasItem::from_f64_slice("sites/position", &sites_position),
        KasItem::from_i8_bytes("time_units", b"generations"),
        KasItem::from_i8_bytes("uuid", &uuid),
    ];

    debug_assert_eq!(items.len(), 62);
    for w in items.windows(2) {
        debug_assert!(
            w[0].key < w[1].key,
            "kastore keys out of lexicographical order: {} >= {}",
            w[0].key,
            w[1].key
        );
    }

    // 6. Compute exact offsets and write binary kastore v1.0 file
    let num_items = items.len();
    let mut key_starts = Vec::with_capacity(num_items);
    let mut array_starts = Vec::with_capacity(num_items);

    let mut cursor: u64 = 64 + (num_items as u64) * 64;
    for item in &items {
        key_starts.push(cursor);
        cursor += item.key.len() as u64;
    }
    cursor = (cursor + 7) & !7;
    for item in &items {
        cursor = (cursor + 7) & !7;
        array_starts.push(cursor);
        cursor += item.bytes.len() as u64;
    }
    let file_size = cursor;

    let file = File::create(path.as_ref())
        .map_err(|e| format!("Failed to create tskit file {:?}: {}", path.as_ref(), e))?;
    let mut w = BufWriter::with_capacity(1 << 18, file);

    // Header (64 bytes)
    let mut header = [0u8; 64];
    header[0..8].copy_from_slice(&KAS_MAGIC);
    header[8..10].copy_from_slice(&KAS_MAJOR.to_le_bytes());
    header[10..12].copy_from_slice(&KAS_MINOR.to_le_bytes());
    header[12..16].copy_from_slice(&(num_items as u32).to_le_bytes());
    header[16..24].copy_from_slice(&file_size.to_le_bytes());
    w.write_all(&header)
        .map_err(|e| format!("Failed writing kastore header: {}", e))?;

    // Descriptors (62 * 64 bytes)
    for (i, item) in items.iter().enumerate() {
        let mut desc = [0u8; 64];
        desc[0] = item.dtype;
        desc[8..16].copy_from_slice(&key_starts[i].to_le_bytes());
        desc[16..24].copy_from_slice(&(item.key.len() as u64).to_le_bytes());
        desc[24..32].copy_from_slice(&array_starts[i].to_le_bytes());
        desc[32..40].copy_from_slice(&item.array_len.to_le_bytes());
        w.write_all(&desc)
            .map_err(|e| format!("Failed writing kastore descriptor {}: {}", i, e))?;
    }

    // Keys (packed contiguously)
    let mut written: u64 = 64 + (num_items as u64) * 64;
    for item in &items {
        w.write_all(item.key.as_bytes())
            .map_err(|e| format!("Failed writing kastore key {}: {}", item.key, e))?;
        written += item.key.len() as u64;
    }

    // Arrays (8-byte aligned before each array)
    let pad_zeros = [0u8; 8];
    for (i, item) in items.iter().enumerate() {
        let target = array_starts[i];
        if target > written {
            let pad = (target - written) as usize;
            w.write_all(&pad_zeros[..pad])
                .map_err(|e| format!("Failed writing alignment padding: {}", e))?;
            written = target;
        }
        if !item.bytes.is_empty() {
            w.write_all(&item.bytes)
                .map_err(|e| format!("Failed writing array {}: {}", item.key, e))?;
            written += item.bytes.len() as u64;
        }
    }
    w.flush()
        .map_err(|e| format!("Failed flushing tskit file: {}", e))?;
    debug_assert_eq!(written, file_size);

    Ok(TskitSummary {
        num_nodes,
        num_edges,
        num_sites,
        num_mutations,
        file_bytes: file_size as usize,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::pbwt::BidirectionalPbwt;
    use crate::rng::Rng;
    use crate::sampler::{Sampler, SamplerConfig};
    use crate::vcf::VcfData;

    #[test]
    fn test_tskit_kastore_binary_structure() {
        let n_haps = 12usize;
        let n_sites = 20usize;
        let seq_len = 20000.0;
        let mut rng = Rng::new(777);
        let mut site_pos = Vec::with_capacity(n_sites);
        let mut site_carriers = Vec::with_capacity(n_sites);
        let mut hap_sites = vec![Vec::new(); n_haps];
        for s in 0..n_sites {
            site_pos.push(((s + 1) as f64) * seq_len / ((n_sites + 1) as f64));
            let mut c = Vec::new();
            for h in 0..n_haps {
                if rng.uniform() < 0.3 {
                    c.push(h as u32);
                    hap_sites[h].push(s as u32);
                }
            }
            if c.is_empty() {
                c.push(0);
                hap_sites[0].push(s as u32);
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
        let cfg = SamplerConfig {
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
            coalesced: true,
            max_step_bp: 200.0,
            max_snps_per_step: 2,
            use_simd: true,
            leaf_sweep_frac: 0.25,
            leaf_moves_per_iter: 0,
            do_rescale: true,
            rate_map: None,
        };
        let pbwt = Arc::new(BidirectionalPbwt::build(&vcf, BidirectionalPbwt::DEFAULT_STRIDE));
        let mut sampler = Sampler::new(cfg, &vcf, pbwt);
        sampler.iterative_start();
        sampler.internal_sample(2, 2, None, None);

        let tmp_path = std::env::temp_dir().join("auxarg_test_tskit_kastore.trees");
        let summary = write_tskit_trees(&sampler.arg, &tmp_path, 0.0).expect("write_tskit_trees");
        let data = std::fs::read(&tmp_path).expect("read back .trees");
        let _ = std::fs::remove_file(&tmp_path);

        // 1. Header checks
        assert_eq!(&data[0..8], &KAS_MAGIC);
        let major = u16::from_le_bytes(data[8..10].try_into().unwrap());
        let minor = u16::from_le_bytes(data[10..12].try_into().unwrap());
        let num_items = u32::from_le_bytes(data[12..16].try_into().unwrap());
        let file_size = u64::from_le_bytes(data[16..24].try_into().unwrap());
        assert_eq!((major, minor), (1, 0));
        assert_eq!(num_items, 62);
        assert_eq!(file_size as usize, data.len());
        assert_eq!(summary.file_bytes, data.len());

        // 2. Descriptor & key checks
        let mut keys: Vec<String> = Vec::with_capacity(62);
        let mut items_map: HashMap<String, (u8, usize, usize)> = HashMap::new();
        for i in 0..62 {
            let off = 64 + i * 64;
            let dtype = data[off];
            let kstart = u64::from_le_bytes(data[off + 8..off + 16].try_into().unwrap()) as usize;
            let klen = u64::from_le_bytes(data[off + 16..off + 24].try_into().unwrap()) as usize;
            let astart = u64::from_le_bytes(data[off + 24..off + 32].try_into().unwrap()) as usize;
            let alen = u64::from_le_bytes(data[off + 32..off + 40].try_into().unwrap()) as usize;
            assert_eq!(astart % 8, 0, "array_start not 8-byte aligned for item {}", i);
            let key = String::from_utf8(data[kstart..kstart + klen].to_vec()).unwrap();
            keys.push(key.clone());
            items_map.insert(key, (dtype, astart, alen));
        }
        for w in keys.windows(2) {
            assert!(w[0] < w[1], "keys not strictly sorted: {} >= {}", w[0], w[1]);
        }

        // 3. Edge & node invariants
        let read_i32s = |key: &str| -> Vec<i32> {
            let &(_, astart, alen) = items_map.get(key).unwrap();
            (0..alen)
                .map(|j| {
                    let p = astart + j * 4;
                    i32::from_le_bytes(data[p..p + 4].try_into().unwrap())
                })
                .collect()
        };
        let read_f64s = |key: &str| -> Vec<f64> {
            let &(_, astart, alen) = items_map.get(key).unwrap();
            (0..alen)
                .map(|j| {
                    let p = astart + j * 8;
                    f64::from_le_bytes(data[p..p + 8].try_into().unwrap())
                })
                .collect()
        };

        let n_time = read_f64s("nodes/time");
        let e_parent = read_i32s("edges/parent");
        let e_child = read_i32s("edges/child");
        let e_left = read_f64s("edges/left");
        let e_ins = read_i32s("indexes/edge_insertion_order");
        let e_rem = read_i32s("indexes/edge_removal_order");
        let m_site = read_i32s("mutations/site");
        let m_time = read_f64s("mutations/time");

        assert_eq!(e_parent.len(), summary.num_edges);
        assert_eq!(e_ins.len(), summary.num_edges);
        assert_eq!(e_rem.len(), summary.num_edges);
        assert!(summary.num_edges > 0);
        assert_eq!(summary.num_sites, n_sites);

        for i in 1..m_site.len() {
            assert!(m_site[i] >= m_site[i - 1], "mutations/site not non-decreasing");
            if m_site[i] == m_site[i - 1] {
                assert!(
                    m_time[i] <= m_time[i - 1],
                    "mutations/time not non-increasing within site {}",
                    m_site[i]
                );
            }
        }

        for i in 0..summary.num_edges {
            assert!(
                n_time[e_parent[i] as usize] > n_time[e_child[i] as usize],
                "parent time <= child time at edge {}",
                i
            );
            if i > 0 {
                let ord = n_time[e_parent[i - 1] as usize]
                    .total_cmp(&n_time[e_parent[i] as usize])
                    .then_with(|| e_parent[i - 1].cmp(&e_parent[i]))
                    .then_with(|| e_child[i - 1].cmp(&e_child[i]))
                    .then_with(|| e_left[i - 1].total_cmp(&e_left[i]));
                assert!(
                    ord != std::cmp::Ordering::Greater,
                    "edges not in canonical order at {}",
                    i
                );
            }
        }
    }
}
