use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::rate_map::RateMap;
use crate::rng::Rng;
use crate::vcf::VcfData;

pub type NodeId = u32;
pub const ROOT_NODE: NodeId = 0;
pub const NO_NODE: NodeId = u32::MAX;
const TOMBSTONE: NodeId = u32::MAX - 1;

/// Totally ordered wrapper for non-NaN f64 keys in BTreeMap/BTreeSet.
#[derive(Copy, Clone, Debug, Default)]
pub struct OrdF64(pub f64);

impl PartialEq for OrdF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Branch {
    pub lower: NodeId,
    pub upper: NodeId,
}

impl Branch {
    pub const NONE: Branch = Branch {
        lower: NO_NODE,
        upper: NO_NODE,
    };

    #[inline]
    pub fn new(lower: NodeId, upper: NodeId) -> Self {
        Self { lower, upper }
    }

    #[inline]
    pub fn is_none(&self) -> bool {
        self.lower == NO_NODE && self.upper == NO_NODE
    }

    #[inline]
    pub fn is_some(&self) -> bool {
        self.lower != NO_NODE && self.upper != NO_NODE
    }
}

/// Compact L1-cache-resident flat open-addressing Tree storing `(parent, ch0, ch1)` per active node.
#[derive(Clone, Debug)]
struct TreeSlot {
    key: NodeId,
    parent: NodeId,
    ch0: NodeId,
    ch1: NodeId,
}

impl TreeSlot {
    const EMPTY: TreeSlot = TreeSlot {
        key: NO_NODE,
        parent: NO_NODE,
        ch0: NO_NODE,
        ch1: NO_NODE,
    };
}

#[derive(Clone, Debug)]
pub struct Tree {
    slots: Vec<TreeSlot>,
    mask: usize,
    occupied: usize, // includes tombstones for rehash trigger
    n_branches: usize,
}

impl Default for Tree {
    fn default() -> Self {
        Self::with_capacity(64)
    }
}

impl Tree {
    pub fn with_capacity(cap: usize) -> Self {
        let size = (cap * 2).next_power_of_two().max(64);
        Self {
            slots: vec![TreeSlot::EMPTY; size],
            mask: size - 1,
            occupied: 0,
            n_branches: 0,
        }
    }

    #[inline]
    fn hash_node(k: NodeId) -> usize {
        (k.wrapping_mul(0x9e3779b1)) as usize
    }

    fn rehash(&mut self, new_size: usize) {
        let new_size = new_size.next_power_of_two().max(64);
        let new_mask = new_size - 1;
        let mut new_slots = vec![TreeSlot::EMPTY; new_size];
        let mut new_occ = 0;
        for s in &self.slots {
            if s.key != NO_NODE
                && s.key != TOMBSTONE
                && (s.parent != NO_NODE || s.ch0 != NO_NODE || s.ch1 != NO_NODE)
            {
                let mut idx = Self::hash_node(s.key) & new_mask;
                while new_slots[idx].key != NO_NODE {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = s.clone();
                new_occ += 1;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.occupied = new_occ;
    }

    #[inline]
    fn find_slot(&self, k: NodeId) -> Option<usize> {
        let mut idx = Self::hash_node(k) & self.mask;
        loop {
            let sk = self.slots[idx].key;
            if sk == k {
                return Some(idx);
            }
            if sk == NO_NODE {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn find_or_insert_slot(&mut self, k: NodeId) -> usize {
        if self.occupied * 10 >= self.slots.len() * 6 {
            let target = if self.n_branches * 4 > self.slots.len() {
                self.slots.len() * 2
            } else {
                self.slots.len()
            };
            self.rehash(target);
        }
        let mut idx = Self::hash_node(k) & self.mask;
        let mut first_tomb: Option<usize> = None;
        loop {
            let sk = self.slots[idx].key;
            if sk == k {
                return idx;
            }
            if sk == NO_NODE {
                let dst = first_tomb.unwrap_or(idx);
                if first_tomb.is_none() {
                    self.occupied += 1;
                }
                self.slots[dst] = TreeSlot {
                    key: k,
                    parent: NO_NODE,
                    ch0: NO_NODE,
                    ch1: NO_NODE,
                };
                return dst;
            }
            if sk == TOMBSTONE && first_tomb.is_none() {
                first_tomb = Some(idx);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn parent(&self, n: NodeId) -> NodeId {
        match self.find_slot(n) {
            Some(i) => self.slots[i].parent,
            None => NO_NODE,
        }
    }

    #[inline]
    pub fn insert_branch(&mut self, b: Branch) {
        debug_assert!(b.is_some());
        let li = self.find_or_insert_slot(b.lower);
        if self.slots[li].parent == NO_NODE {
            self.n_branches += 1;
        }
        self.slots[li].parent = b.upper;

        let ui = self.find_or_insert_slot(b.upper);
        let u = &mut self.slots[ui];
        if u.ch0 == b.lower || u.ch1 == b.lower {
            return;
        }
        if u.ch0 == NO_NODE {
            u.ch0 = b.lower;
        } else if u.ch1 == NO_NODE {
            u.ch1 = b.lower;
        } else {
            panic!(
                "Tree::insert_branch: node {} already has two children ({}, {}), inserting {}",
                b.upper, u.ch0, u.ch1, b.lower
            );
        }
    }

    #[inline]
    pub fn delete_branch(&mut self, b: Branch) {
        debug_assert!(b.is_some());
        if let Some(li) = self.find_slot(b.lower) {
            if self.slots[li].parent != NO_NODE {
                self.slots[li].parent = NO_NODE;
                self.n_branches -= 1;
            }
            if self.slots[li].ch0 == NO_NODE && self.slots[li].ch1 == NO_NODE {
                self.slots[li].key = TOMBSTONE;
            }
        }
        if let Some(ui) = self.find_slot(b.upper) {
            let u = &mut self.slots[ui];
            if u.ch0 == b.lower {
                u.ch0 = u.ch1;
                u.ch1 = NO_NODE;
            } else if u.ch1 == b.lower {
                u.ch1 = NO_NODE;
            }
            if u.parent == NO_NODE && u.ch0 == NO_NODE && u.ch1 == NO_NODE {
                u.key = TOMBSTONE;
            }
        }
    }

    #[inline]
    pub fn forward_update(&mut self, r: &Recombination) {
        for &b in &r.deleted_branches {
            self.delete_branch(b);
        }
        for &b in &r.inserted_branches {
            self.insert_branch(b);
        }
    }

    #[inline]
    pub fn backward_update(&mut self, r: &Recombination) {
        for &b in &r.inserted_branches {
            self.delete_branch(b);
        }
        for &b in &r.deleted_branches {
            self.insert_branch(b);
        }
    }

    #[inline]
    pub fn find_sibling(&self, n: NodeId) -> NodeId {
        let p = self.parent(n);
        debug_assert!(p != NO_NODE);
        let pi = self.find_slot(p).expect("parent slot missing");
        let s = &self.slots[pi];
        if s.ch0 != n {
            s.ch0
        } else {
            s.ch1
        }
    }

    #[inline]
    pub fn find_joining_branch(&self, removed_branch: Branch) -> Branch {
        if removed_branch.is_none() {
            return Branch::NONE;
        }
        let p = self.parent(removed_branch.upper);
        let c = self.find_sibling(removed_branch.lower);
        Branch::new(c, p)
    }

    pub fn remove(&mut self, b: Branch, cut_node: NodeId) {
        debug_assert!(b.upper != ROOT_NODE);
        let joining_branch = self.find_joining_branch(b);
        let sibling = self.find_sibling(b.lower);
        let parent = self.parent(b.upper);
        let sibling_branch = Branch::new(sibling, b.upper);
        let parent_branch = Branch::new(b.upper, parent);
        let cut_branch = Branch::new(b.lower, cut_node);
        self.delete_branch(b);
        self.delete_branch(sibling_branch);
        self.delete_branch(parent_branch);
        self.insert_branch(joining_branch);
        self.insert_branch(cut_branch);
    }

    pub fn add(&mut self, added_branch: Branch, joining_branch: Branch, cut_node: NodeId) {
        let lower_branch = Branch::new(joining_branch.lower, added_branch.upper);
        let upper_branch = Branch::new(added_branch.upper, joining_branch.upper);
        self.delete_branch(joining_branch);
        self.insert_branch(lower_branch);
        self.insert_branch(upper_branch);
        self.insert_branch(added_branch);
        if cut_node != NO_NODE {
            let cut_branch = Branch::new(added_branch.lower, cut_node);
            self.delete_branch(cut_branch);
        }
    }

    #[inline]
    pub fn local_root(&self) -> NodeId {
        let ri = self.find_slot(ROOT_NODE).expect("ROOT_NODE missing in tree");
        let r = self.slots[ri].ch0;
        debug_assert!(r != NO_NODE);
        r
    }

    #[inline]
    pub fn iter_branches(&self) -> impl Iterator<Item = Branch> + '_ {
        self.slots.iter().filter_map(|s| {
            if s.key != NO_NODE && s.key != TOMBSTONE && s.parent != NO_NODE {
                Some(Branch::new(s.key, s.parent))
            } else {
                None
            }
        })
    }

    #[inline]
    pub fn count_valid_branches(&self, cut_time: f64, node_time: &[f64]) -> usize {
        self.iter_branches()
            .filter(|b| node_time[b.upper as usize] > cut_time)
            .count()
    }

    /// Collect all leaf node IDs (1..=n_haps) in the subtree rooted at `root`.
    pub fn collect_leaves_below(&self, root: NodeId, n_haps: usize, out: &mut Vec<NodeId>) {
        out.clear();
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            if u >= 1 && (u as usize) <= n_haps {
                out.push(u);
                continue;
            }
            if let Some(idx) = self.find_slot(u) {
                let s = &self.slots[idx];
                if s.ch0 != NO_NODE {
                    stack.push(s.ch0);
                }
                if s.ch1 != NO_NODE {
                    stack.push(s.ch1);
                }
            }
        }
    }

    pub fn sample_cut_point(&self, node_time: &[f64], rng: &mut Rng) -> (Branch, f64) {
        let root_time = node_time[self.local_root() as usize];
        let cut_time = rng.uniform() * root_time;
        let mut candidates = Vec::new();
        for b in self.iter_branches() {
            if node_time[b.upper as usize] > cut_time && node_time[b.lower as usize] <= cut_time {
                candidates.push(b);
            }
        }
        // Sort deterministically by (lower_time, lower) for reproducibility
        candidates.sort_by(|a, b| {
            node_time[a.lower as usize]
                .total_cmp(&node_time[b.lower as usize])
                .then_with(|| a.lower.cmp(&b.lower))
        });
        let idx = ((candidates.len() as f64) * rng.uniform()).floor() as usize;
        let idx = idx.min(candidates.len() - 1);
        (candidates[idx], cut_time)
    }

    #[allow(dead_code)]
    pub fn length(&self, node_time: &[f64]) -> f64 {
        let mut l = 0.0;
        for b in self.iter_branches() {
            if b.upper != ROOT_NODE {
                l += node_time[b.upper as usize] - node_time[b.lower as usize];
            }
        }
        l
    }

    /// Compute LCA time of two leaves/nodes in coalescent units.
    pub fn lca_time(&self, mut n1: NodeId, mut n2: NodeId, node_time: &[f64]) -> f64 {
        // Walk up alternating the younger node (since parent time > child time)
        while n1 != n2 {
            let t1 = node_time[n1 as usize];
            let t2 = node_time[n2 as usize];
            if t1 < t2 {
                n1 = self.parent(n1);
            } else if t2 < t1 {
                n2 = self.parent(n2);
            } else {
                n1 = self.parent(n1);
                n2 = self.parent(n2);
            }
        }
        node_time[n1 as usize]
    }
}

/// Exact port of SINGER's `Recombination.{hpp,cpp}`.
#[derive(Clone, Debug)]
pub struct Recombination {
    pub pos: f64,
    pub source_branch: Branch,
    pub target_branch: Branch,
    pub source_sister_branch: Branch,
    pub source_parent_branch: Branch,
    pub recombined_branch: Branch,
    pub merging_branch: Branch,
    pub lower_transfer_branch: Branch,
    pub upper_transfer_branch: Branch,
    pub start_time: f64,
    pub deleted_node: NodeId,
    pub inserted_node: NodeId,
    pub deleted_branches: Vec<Branch>,
    pub inserted_branches: Vec<Branch>,
}

impl Default for Recombination {
    fn default() -> Self {
        Self {
            pos: 0.0,
            source_branch: Branch::NONE,
            target_branch: Branch::NONE,
            source_sister_branch: Branch::NONE,
            source_parent_branch: Branch::NONE,
            recombined_branch: Branch::NONE,
            merging_branch: Branch::NONE,
            lower_transfer_branch: Branch::NONE,
            upper_transfer_branch: Branch::NONE,
            start_time: -1.0,
            deleted_node: NO_NODE,
            inserted_node: NO_NODE,
            deleted_branches: Vec::new(),
            inserted_branches: Vec::new(),
        }
    }
}

impl Recombination {
    pub fn from_branches(db: Vec<Branch>, ib: Vec<Branch>) -> Self {
        let mut r = Self {
            deleted_branches: db,
            inserted_branches: ib,
            ..Default::default()
        };
        r.simplify_branches();
        r.find_nodes();
        r
    }

    #[inline]
    pub fn affect(&self, b: Branch) -> bool {
        self.deleted_branches.contains(&b)
    }

    #[inline]
    pub fn create(&self, b: Branch) -> bool {
        self.inserted_branches.contains(&b)
    }

    #[inline]
    fn add_deleted_branch(&mut self, b: Branch) {
        if b.is_some() && !self.deleted_branches.contains(&b) {
            self.deleted_branches.push(b);
        }
    }

    #[inline]
    fn add_inserted_branch(&mut self, b: Branch) {
        if b.is_some() && !self.inserted_branches.contains(&b) {
            self.inserted_branches.push(b);
        }
    }

    pub fn simplify_branches(&mut self) {
        let mut i = 0;
        while i < self.deleted_branches.len() {
            let b = self.deleted_branches[i];
            if let Some(j) = self.inserted_branches.iter().position(|&x| x == b) {
                self.inserted_branches.swap_remove(j);
                self.deleted_branches.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    pub fn find_nodes(&mut self) {
        self.deleted_node = NO_NODE;
        self.inserted_node = NO_NODE;
        for b in &self.deleted_branches {
            let u = b.upper;
            if !self.inserted_branches.iter().any(|ib| ib.upper == u) {
                self.deleted_node = u;
            }
        }
        for b in &self.inserted_branches {
            let u = b.upper;
            if !self.deleted_branches.iter().any(|db| db.upper == u) {
                self.inserted_node = u;
            }
        }
    }

    pub fn find_target_branch(&mut self, node_time: &[f64]) {
        if self.inserted_node == NO_NODE {
            self.target_branch = Branch::NONE;
            return;
        }
        let itime = node_time[self.inserted_node as usize];
        for &b in &self.deleted_branches {
            if node_time[b.lower as usize] > itime
                || node_time[b.upper as usize] < itime
                || b == self.source_branch
            {
                continue;
            }
            let lb = Branch::new(b.lower, self.inserted_node);
            let ub = Branch::new(self.inserted_node, b.upper);
            if self.create(lb) && self.create(ub) {
                self.target_branch = b;
                return;
            }
        }
        for &b in &self.deleted_branches {
            if node_time[b.lower as usize] > itime
                || node_time[b.upper as usize] < itime
                || b == self.source_branch
            {
                continue;
            }
            let lb = Branch::new(b.lower, self.inserted_node);
            let ub = Branch::new(self.inserted_node, b.upper);
            if self.create(lb) || self.create(ub) {
                self.target_branch = b;
                return;
            }
        }
        self.target_branch = Branch::NONE;
    }

    pub fn find_recomb_info(&mut self) {
        if self.pos == 0.0 || self.pos.is_infinite() {
            return;
        }
        let mut l = NO_NODE;
        let mut u = NO_NODE;
        for &b in &self.deleted_branches {
            if b == self.source_branch {
                continue;
            }
            if b.upper == self.deleted_node {
                if b == self.target_branch {
                    l = self.inserted_node;
                } else {
                    l = b.lower;
                }
            } else if b.lower == self.deleted_node {
                if b == self.target_branch {
                    u = self.inserted_node;
                } else {
                    u = b.upper;
                }
            }
        }
        self.merging_branch = Branch::new(l, u);
        self.recombined_branch = Branch::new(self.source_branch.lower, self.inserted_node);
        self.source_sister_branch = self.search_upper_node(self.deleted_node);
        self.source_parent_branch = self.search_lower_node(self.deleted_node);

        let cand_lower = Branch::new(self.target_branch.lower, self.inserted_node);
        if self.create(cand_lower) {
            self.lower_transfer_branch = cand_lower;
        } else {
            self.lower_transfer_branch = self.merging_branch;
        }
        let cand_upper = Branch::new(self.inserted_node, self.target_branch.upper);
        if self.create(cand_upper) {
            self.upper_transfer_branch = cand_upper;
        } else {
            self.upper_transfer_branch = self.merging_branch;
        }
    }

    pub fn search_upper_node(&self, n: NodeId) -> Branch {
        let mut branch = Branch::NONE;
        for &b in &self.deleted_branches {
            if b != self.source_branch && b.upper == n {
                branch = b;
            }
        }
        branch
    }

    pub fn search_lower_node(&self, n: NodeId) -> Branch {
        let mut branch = Branch::NONE;
        for &b in &self.deleted_branches {
            if b.lower == n {
                branch = b;
            }
        }
        branch
    }

    pub fn trace_forward(&self, t: f64, curr_branch: Branch, node_time: &[f64]) -> Branch {
        if self.pos == 0.0 || self.pos.is_infinite() {
            return Branch::NONE;
        }
        if !self.affect(curr_branch) {
            return curr_branch;
        }
        if curr_branch == self.source_branch {
            if t >= self.start_time {
                Branch::NONE
            } else {
                self.recombined_branch
            }
        } else if curr_branch == self.target_branch {
            if t > node_time[self.inserted_node as usize] {
                self.upper_transfer_branch
            } else {
                self.lower_transfer_branch
            }
        } else {
            self.merging_branch
        }
    }

    pub fn trace_backward(&self, t: f64, curr_branch: Branch, node_time: &[f64]) -> Branch {
        if self.deleted_branches.is_empty() {
            return Branch::NONE;
        }
        if !self.create(curr_branch) {
            return curr_branch;
        }
        if curr_branch == self.recombined_branch {
            if t >= self.start_time {
                Branch::NONE
            } else {
                self.source_branch
            }
        } else if curr_branch != self.merging_branch {
            self.target_branch
        } else if t > node_time[self.deleted_node as usize] {
            self.search_lower_node(self.deleted_node)
        } else {
            self.search_upper_node(self.deleted_node)
        }
    }

    pub fn break_front(
        &mut self,
        next_removed_branch: Branch,
        next_split_branch: Branch,
        cut_node: NodeId,
    ) {
        self.add_deleted_branch(next_removed_branch);
        self.add_deleted_branch(Branch::new(
            next_split_branch.lower,
            next_removed_branch.upper,
        ));
        self.add_deleted_branch(Branch::new(
            next_removed_branch.upper,
            next_split_branch.upper,
        ));
        self.add_inserted_branch(next_split_branch);
        self.add_inserted_branch(Branch::new(next_removed_branch.lower, cut_node));
        self.simplify_branches();
    }

    pub fn break_end(
        &mut self,
        prev_removed_branch: Branch,
        prev_split_branch: Branch,
        cut_node: NodeId,
    ) {
        self.add_inserted_branch(prev_removed_branch);
        self.add_inserted_branch(Branch::new(
            prev_split_branch.lower,
            prev_removed_branch.upper,
        ));
        self.add_inserted_branch(Branch::new(
            prev_removed_branch.upper,
            prev_split_branch.upper,
        ));
        self.add_deleted_branch(prev_split_branch);
        self.add_deleted_branch(Branch::new(prev_removed_branch.lower, cut_node));
        self.simplify_branches();
    }

    pub fn remove(
        &mut self,
        prev_removed_branch: Branch,
        next_removed_branch: Branch,
        prev_split_branch: Branch,
        next_split_branch: Branch,
        cut_node: NodeId,
        node_time: &[f64],
    ) {
        if self.deleted_branches.is_empty() && self.inserted_branches.is_empty() {
            return;
        }
        if prev_removed_branch == next_removed_branch && prev_split_branch == next_split_branch {
            return;
        }
        if prev_removed_branch.is_none() {
            self.break_front(next_removed_branch, next_split_branch, cut_node);
            return;
        } else if next_removed_branch.is_none() {
            self.break_end(prev_removed_branch, prev_split_branch, cut_node);
            return;
        }
        self.add_deleted_branch(prev_split_branch);
        self.add_deleted_branch(next_removed_branch);
        self.add_deleted_branch(Branch::new(
            next_split_branch.lower,
            next_removed_branch.upper,
        ));
        self.add_deleted_branch(Branch::new(
            next_removed_branch.upper,
            next_split_branch.upper,
        ));
        self.add_inserted_branch(next_split_branch);
        self.add_inserted_branch(prev_removed_branch);
        self.add_inserted_branch(Branch::new(
            prev_split_branch.lower,
            prev_removed_branch.upper,
        ));
        self.add_inserted_branch(Branch::new(
            prev_removed_branch.upper,
            prev_split_branch.upper,
        ));
        self.add_deleted_branch(Branch::new(prev_removed_branch.lower, cut_node));
        self.add_inserted_branch(Branch::new(next_removed_branch.lower, cut_node));
        self.simplify_branches();
        if self.source_branch == Branch::new(prev_split_branch.lower, prev_removed_branch.upper)
            || self.source_branch == Branch::new(prev_removed_branch.upper, prev_split_branch.upper)
        {
            self.source_branch = prev_split_branch;
        }
        self.find_nodes();
        self.find_target_branch(node_time);
        if !self.deleted_branches.is_empty() {
            self.find_recomb_info();
        }
        debug_assert!(self.deleted_branches.is_empty() || self.affect(self.source_branch));
    }

    pub fn add(
        &mut self,
        prev_added_branch: Branch,
        next_added_branch: Branch,
        prev_joining_branch: Branch,
        next_joining_branch: Branch,
        cut_node: NodeId,
        node_time: &[f64],
    ) {
        if prev_added_branch == next_added_branch && prev_joining_branch == next_joining_branch {
            return;
        }
        if next_added_branch.is_some() {
            self.add_inserted_branch(next_added_branch);
            self.add_inserted_branch(Branch::new(
                next_joining_branch.lower,
                next_added_branch.upper,
            ));
            self.add_inserted_branch(Branch::new(
                next_added_branch.upper,
                next_joining_branch.upper,
            ));
            self.add_deleted_branch(next_joining_branch);
            if cut_node != NO_NODE {
                self.add_deleted_branch(Branch::new(next_added_branch.lower, cut_node));
            }
        }
        if prev_added_branch.is_some() {
            self.add_deleted_branch(prev_added_branch);
            self.add_deleted_branch(Branch::new(
                prev_joining_branch.lower,
                prev_added_branch.upper,
            ));
            self.add_deleted_branch(Branch::new(
                prev_added_branch.upper,
                prev_joining_branch.upper,
            ));
            self.add_inserted_branch(prev_joining_branch);
            if cut_node != NO_NODE {
                self.add_inserted_branch(Branch::new(prev_added_branch.lower, cut_node));
            }
        }
        self.simplify_branches();
        if self.pos == 0.0 {
            return;
        }
        debug_assert_eq!(self.deleted_branches.len(), self.inserted_branches.len());
        if self.deleted_branches.is_empty() {
            return;
        }
        self.find_nodes();
        if prev_joining_branch == self.source_branch {
            if prev_added_branch.upper == next_added_branch.upper {
                self.source_branch = Branch::new(prev_added_branch.upper, self.source_branch.upper);
            } else {
                self.source_branch = Branch::new(self.source_branch.lower, prev_added_branch.upper);
            }
        } else {
            self.source_branch = self.search_lower_node(self.source_branch.lower);
        }
        self.find_target_branch(node_time);
        self.find_recomb_info();
        debug_assert!(self.start_time <= node_time[self.inserted_node as usize]);
        debug_assert!(self.merging_branch.is_some());
        debug_assert!(self.affect(self.source_branch));
        debug_assert!(self.deleted_branches.len() == 3 || self.deleted_branches.len() == 4);
    }
}

/// Exact port of `RSP_smc::choose_time`, `approx_sample_recombination`, and `adjust`.
fn rsp_choose_time(lb: f64, ub: f64) -> f64 {
    debug_assert!(!ub.is_infinite());
    if ub - lb < 0.01 {
        return 0.5 * (lb + ub);
    }
    let l = lb.exp();
    let u = ub.exp();
    let m = 0.5 * (l + u);
    let mt = m.ln();
    if mt.is_nan() || mt < lb || mt > ub {
        0.5 * (lb + ub)
    } else {
        mt
    }
}

fn rsp_approx_sample_recombination(r: &mut Recombination, cut_time: f64, node_time: &mut [f64]) {
    if r.pos == 0.0 || r.start_time > 0.0 || r.deleted_branches.is_empty() {
        return;
    }
    let ins_time = node_time[r.inserted_node as usize];
    let mut source_candidates = Vec::new();
    for &b in &r.deleted_branches {
        if b.upper == r.deleted_node && node_time[b.lower as usize] < ins_time {
            let cand_recomb = Branch::new(b.lower, r.inserted_node);
            if r.create(cand_recomb) {
                source_candidates.push(b);
            }
        }
    }
    if source_candidates.len() == 1 {
        r.source_branch = source_candidates[0];
        let lb1 = cut_time.max(node_time[r.source_branch.lower as usize]);
        let ub1 = node_time[r.source_branch.upper as usize].min(ins_time);
        r.start_time = rsp_choose_time(lb1, ub1);
    } else if source_candidates.len() == 2 {
        let lb1 = cut_time.max(node_time[source_candidates[0].lower as usize]);
        let lb2 = cut_time.max(node_time[source_candidates[1].lower as usize]);
        let ub1 = node_time[source_candidates[0].upper as usize].min(ins_time);
        let ub2 = node_time[source_candidates[1].upper as usize].min(ins_time);
        let q = (ub1 - lb1) / (ub1 + ub2 - lb1 - lb2);
        if 0.5 <= q {
            r.source_branch = source_candidates[0];
            r.start_time = rsp_choose_time(lb1, ub1);
        } else {
            r.source_branch = source_candidates[1];
            r.start_time = rsp_choose_time(lb2, ub2);
        }
    } else {
        panic!(
            "RSP_smc: unexpected {} source candidates at pos {} (del_node={} t={}, ins_node={} t={}, del={:?}, ins={:?})",
            source_candidates.len(),
            r.pos,
            r.deleted_node,
            if r.deleted_node != NO_NODE {
                node_time[r.deleted_node as usize]
            } else {
                -1.0
            },
            r.inserted_node,
            if r.inserted_node != NO_NODE {
                node_time[r.inserted_node as usize]
            } else {
                -1.0
            },
            r.deleted_branches,
            r.inserted_branches,
        );
    }
    if node_time[r.deleted_node as usize] == node_time[r.inserted_node as usize] {
        node_time[r.inserted_node as usize] = node_time[r.inserted_node as usize].next_up();
    }
    r.find_target_branch(node_time);
    r.find_recomb_info();
    let ub = node_time[r.deleted_node as usize].min(node_time[r.inserted_node as usize]);
    if r.start_time >= ub {
        r.start_time = ub.next_down();
    }
    debug_assert!(r.target_branch.is_some());
    debug_assert!(r.merging_branch.is_some());
    debug_assert!(r.start_time >= cut_time);
    debug_assert!(r.start_time <= ub);
}

fn rsp_adjust(r: &mut Recombination, cut_time: f64, node_time: &[f64]) {
    if r.pos == 0.0 || r.start_time > 0.0 || r.deleted_branches.is_empty() {
        return;
    }
    let lb = cut_time.max(node_time[r.source_branch.lower as usize]);
    let ub = node_time[r.deleted_node as usize].min(node_time[r.inserted_node as usize]);
    r.start_time = rsp_choose_time(lb, ub);
    if r.start_time >= ub || r.start_time <= lb {
        r.start_time = 0.5 * (lb + ub);
    }
    debug_assert!(r.start_time <= ub);
}

/// Pure-Rust flat-array ARG matching SINGER v0.1.9-beta.
pub struct Arg {
    #[allow(dead_code)]
    pub ne: f64, // 2 * diploid_Ne
    pub sequence_length: f64,
    pub bin_size: f64,
    pub bin_num: usize,
    pub coordinates: Vec<f64>,
    pub rhos: Vec<f64>,
    pub thetas: Vec<f64>,

    /// Arena of nodes:
    /// index 0 = ROOT_NODE (time = +inf),
    /// indices 1..=n_haps = sample leaf nodes (time = 0.0),
    /// indices > n_haps = internal / cut nodes.
    pub node_time: Vec<f64>,
    pub node_muts: Vec<Vec<u32>>,    // sorted site indices where node state == 1
    pub node_missing: Vec<Vec<u32>>, // sorted site indices where leaf node is missing '.'

    /// Site coordinates (from VCF, relative to start_pos, strictly increasing).
    pub site_pos: Vec<f64>,
    /// Active site indices currently present in the ARG (sorted).
    pub active_sites: Vec<u32>,
    /// Mapped mutation branches per site index (indexed by site_idx).
    pub mutation_branches: Vec<Vec<Branch>>,
    /// Nodes carrying derived allele 1 at each site (transpose of `node_muts` for O(1) stamp lookup).
    pub site_nodes: Vec<Vec<NodeId>>,

    pub sample_nodes: Vec<NodeId>,
    pub recombinations: BTreeMap<OrdF64, Recombination>,

    pub cut_node: NodeId,
    pub cut_time: f64,
    pub cut_pos: f64,
    pub start: f64,
    pub end: f64,

    pub joining_branches: BTreeMap<OrdF64, Branch>,
    pub removed_branches: BTreeMap<OrdF64, Branch>,

    pub cut_tree: Tree,
    pub start_tree: Tree,
    pub end_tree: Tree,
}

impl Arg {
    pub fn new(ne: f64, sequence_length: f64, vcf: &VcfData) -> Self {
        let n_haps = vcf.n_haps;
        let n_sites = vcf.n_sites();
        let mut node_time = Vec::with_capacity(n_haps * 4 + 1024);
        let mut node_muts = Vec::with_capacity(n_haps * 4 + 1024);
        let mut node_missing = Vec::with_capacity(n_haps * 4 + 1024);
        // Node 0: ROOT_NODE
        node_time.push(f64::INFINITY);
        node_muts.push(Vec::new());
        node_missing.push(Vec::new());
        // Nodes 1..=n_haps: leaf haplotypes
        for h in 0..n_haps {
            node_time.push(0.0);
            node_muts.push(vcf.hap_sites[h].clone());
            node_missing.push(if h < vcf.hap_missing.len() {
                vcf.hap_missing[h].clone()
            } else {
                Vec::new()
            });
        }

        let mut recombinations = BTreeMap::new();
        let r0 = Recombination {
            pos: 0.0,
            ..Default::default()
        };
        recombinations.insert(OrdF64(0.0), r0);
        let r_end = Recombination {
            pos: f64::INFINITY,
            ..Default::default()
        };
        recombinations.insert(OrdF64(f64::INFINITY), r_end);

        let mut site_nodes: Vec<Vec<NodeId>> = Vec::with_capacity(n_sites);
        for carriers in &vcf.site_carriers {
            let mut v = Vec::with_capacity(carriers.len() + 4);
            for &h in carriers {
                v.push((h + 1) as NodeId);
            }
            site_nodes.push(v);
        }

        Self {
            ne,
            sequence_length,
            bin_size: 0.0,
            bin_num: 0,
            coordinates: Vec::new(),
            rhos: Vec::new(),
            thetas: Vec::new(),
            node_time,
            node_muts,
            node_missing,
            site_pos: vcf.site_pos.clone(),
            active_sites: Vec::new(),
            mutation_branches: vec![Vec::new(); n_sites],
            site_nodes,
            sample_nodes: Vec::new(),
            recombinations,
            cut_node: NO_NODE,
            cut_time: 0.0,
            cut_pos: 0.0,
            start: 0.0,
            end: sequence_length,
            joining_branches: BTreeMap::new(),
            removed_branches: BTreeMap::new(),
            cut_tree: Tree::with_capacity(2 * n_haps + 4),
            start_tree: Tree::with_capacity(2 * n_haps + 4),
            end_tree: Tree::with_capacity(2 * n_haps + 4),
        }
    }

    #[inline]
    pub fn alloc_node(&mut self, time: f64) -> NodeId {
        let id = self.node_time.len() as NodeId;
        self.node_time.push(time);
        self.node_muts.push(Vec::new());
        self.node_missing.push(Vec::new());
        id
    }

    #[inline]
    pub fn is_missing(&self, node: NodeId, site_idx: u32) -> bool {
        if node == ROOT_NODE || node == NO_NODE {
            return false;
        }
        let v = &self.node_missing[node as usize];
        if v.is_empty() {
            return false;
        }
        v.binary_search(&site_idx).is_ok()
    }

    #[inline]
    pub fn get_state(&self, node: NodeId, site_idx: u32) -> u8 {
        if node == ROOT_NODE || node == NO_NODE {
            return 0;
        }
        let v = &self.node_muts[node as usize];
        if v.binary_search(&site_idx).is_ok() {
            1
        } else {
            0
        }
    }

    #[inline]
    pub fn write_state(&mut self, node: NodeId, site_idx: u32, val: u8) {
        if node == ROOT_NODE || node == NO_NODE {
            return;
        }
        let v = &mut self.node_muts[node as usize];
        if val == 1 {
            if v.last().map_or(true, |&last| last < site_idx) {
                v.push(site_idx);
                self.site_nodes[site_idx as usize].push(node);
            } else if let Err(pos) = v.binary_search(&site_idx) {
                v.insert(pos, site_idx);
                self.site_nodes[site_idx as usize].push(node);
            }
        } else if let Ok(pos) = v.binary_search(&site_idx) {
            v.remove(pos);
            let sn = &mut self.site_nodes[site_idx as usize];
            if let Some(p) = sn.iter().position(|&x| x == node) {
                sn.swap_remove(p);
            }
        }
    }

    pub fn discretize(&mut self, s: f64) {
        self.bin_size = s;
        self.coordinates.clear();
        let mut curr_pos = 0.0;
        while curr_pos < self.sequence_length {
            self.coordinates.push(curr_pos);
            let next_recomb = self
                .recombinations
                .range((
                    std::ops::Bound::Excluded(OrdF64(curr_pos)),
                    std::ops::Bound::Unbounded,
                ))
                .next()
                .map(|(k, _)| k.0)
                .unwrap_or(f64::INFINITY);
            if next_recomb < curr_pos + s {
                curr_pos = next_recomb;
            } else {
                curr_pos = (curr_pos + s).min(self.sequence_length);
            }
        }
        self.coordinates.push(self.sequence_length);
        self.bin_num = self.coordinates.len() - 1;
    }

    #[inline]
    pub fn get_index(&self, x: f64) -> usize {
        let p = self.coordinates.partition_point(|&c| c <= x);
        p.saturating_sub(1)
    }

    #[allow(dead_code)]
    pub fn compute_rhos_thetas(&mut self, recomb_rate: f64, mut_rate: f64) {
        self.rhos.clear();
        self.thetas.clear();
        self.rhos.reserve(self.bin_num);
        self.thetas.reserve(self.bin_num);
        for i in 0..self.bin_num {
            let dx = self.coordinates[i + 1] - self.coordinates[i];
            self.rhos.push(recomb_rate * dx);
            self.thetas.push(mut_rate * dx);
        }
    }

    pub fn compute_rhos_thetas_with_map(&mut self, rate_map: &RateMap, ne: f64, mut_rate: f64) {
        self.rhos.clear();
        self.thetas.clear();
        self.rhos.reserve(self.bin_num);
        self.thetas.reserve(self.bin_num);
        for i in 0..self.bin_num {
            let x0 = self.coordinates[i];
            let x1 = self.coordinates[i + 1];
            let dx = x1 - x0;
            self.rhos.push(rate_map.integrated_rho(x0, x1, ne));
            self.thetas.push(mut_rate * dx);
        }
    }

    pub fn build_singleton_arg(&mut self, leaf: NodeId) {
        self.add_sample(leaf);
        let branch = Branch::new(leaf, ROOT_NODE);
        let mut r = Recombination::from_branches(Vec::new(), vec![branch]);
        r.pos = 0.0;
        self.recombinations.insert(OrdF64(0.0), r);
        for &site_idx in &self.active_sites {
            self.mutation_branches[site_idx as usize] = vec![branch];
        }
    }

    pub fn add_sample(&mut self, leaf: NodeId) {
        self.sample_nodes.push(leaf);
        // Merge leaf's mutation sites into active_sites (keeping sorted & deduped)
        if !self.node_muts[leaf as usize].is_empty() {
            let mut merged =
                Vec::with_capacity(self.active_sites.len() + self.node_muts[leaf as usize].len());
            let a = &self.active_sites;
            let b = &self.node_muts[leaf as usize];
            let (mut i, mut j) = (0, 0);
            while i < a.len() && j < b.len() {
                match a[i].cmp(&b[j]) {
                    Ordering::Less => {
                        merged.push(a[i]);
                        i += 1;
                    }
                    Ordering::Greater => {
                        merged.push(b[j]);
                        j += 1;
                    }
                    Ordering::Equal => {
                        merged.push(a[i]);
                        i += 1;
                        j += 1;
                    }
                }
            }
            merged.extend_from_slice(&a[i..]);
            merged.extend_from_slice(&b[j..]);
            self.active_sites = merged;
        }
        self.removed_branches.clear();
        self.removed_branches
            .insert(OrdF64(0.0), Branch::new(leaf, ROOT_NODE));
        self.removed_branches
            .insert(OrdF64(self.sequence_length), Branch::NONE);
        self.start_tree = self.get_tree_at(0.0);
        self.cut_pos = 0.0;
        self.start = 0.0;
        self.end = self.sequence_length;
    }

    pub fn get_tree_at(&self, x: f64) -> Tree {
        let mut tree = Tree::with_capacity(2 * self.sample_nodes.len().max(4) + 4);
        for (&pos, r) in self.recombinations.iter() {
            if pos.0 > x {
                break;
            }
            tree.forward_update(r);
        }
        tree
    }

    #[inline]
    pub fn get_query_node_at(&self, x: f64) -> NodeId {
        self.removed_branches
            .range(..=OrdF64(x))
            .next_back()
            .map(|(_, b)| b.lower)
            .unwrap_or(NO_NODE)
    }

    pub fn sample_internal_cut(&mut self, rng: &mut Rng) -> (f64, Branch, f64) {
        if self.end >= self.sequence_length - 0.1 {
            self.cut_pos = 0.0;
            self.cut_tree = self.get_tree_at(0.0);
        } else {
            self.cut_tree = std::mem::take(&mut self.end_tree);
            self.cut_pos = self.end;
        }
        let (mut b, mut t) = self.cut_tree.sample_cut_point(&self.node_time, rng);
        while t == self.node_time[b.lower as usize] || t == self.node_time[b.upper as usize] {
            let res = self.cut_tree.sample_cut_point(&self.node_time, rng);
            b = res.0;
            t = res.1;
        }
        (self.cut_pos, b, t)
    }

    pub fn remove(&mut self, cut_point: (f64, Branch, f64)) {
        let (pos, center_branch, t) = cut_point;
        self.cut_time = t;
        self.cut_node = self.alloc_node(t);
        let cut_node = self.cut_node;
        let mut forward_tree = self.cut_tree.clone();
        let mut backward_tree = self.cut_tree.clone();

        // Collect keys > pos for forward pass
        let fwd_keys: Vec<OrdF64> = self
            .recombinations
            .range((std::ops::Bound::Excluded(OrdF64(pos)), std::ops::Bound::Unbounded))
            .map(|(&k, _)| k)
            .collect();

        let mut prev_removed = center_branch;
        let mut next_removed = center_branch;
        let mut fi = 0;
        while next_removed.is_some() {
            let rkey = fwd_keys[fi];
            fi += 1;
            let prev_joining = forward_tree.find_joining_branch(prev_removed);
            {
                let r = self.recombinations.get(&rkey).unwrap();
                forward_tree.forward_update(r);
                next_removed = r.trace_forward(t, prev_removed, &self.node_time);
                if next_removed.upper == ROOT_NODE {
                    next_removed = Branch::NONE;
                }
            }
            let next_joining = forward_tree.find_joining_branch(next_removed);
            let r = self.recombinations.get_mut(&rkey).unwrap();
            r.remove(
                prev_removed,
                next_removed,
                prev_joining,
                next_joining,
                cut_node,
                &self.node_time,
            );
            let clamp_pos = OrdF64(r.pos.min(self.sequence_length));
            self.removed_branches.insert(clamp_pos, next_removed);
            self.joining_branches.insert(clamp_pos, next_joining);
            prev_removed = next_removed;
        }

        // Collect keys <= pos in reverse for backward pass
        let bwd_keys: Vec<OrdF64> = self
            .recombinations
            .range(..=OrdF64(pos))
            .rev()
            .map(|(&k, _)| k)
            .collect();

        next_removed = center_branch;
        prev_removed = center_branch;
        let mut bi = 0;
        while prev_removed.is_some() {
            let rkey = bwd_keys[bi];
            bi += 1;
            let next_joining = backward_tree.find_joining_branch(next_removed);
            self.removed_branches.insert(rkey, prev_removed);
            self.joining_branches.insert(rkey, next_joining);
            {
                let r = self.recombinations.get(&rkey).unwrap();
                backward_tree.backward_update(r);
                prev_removed = r.trace_backward(t, next_removed, &self.node_time);
                if prev_removed.upper == ROOT_NODE {
                    prev_removed = Branch::NONE;
                }
                if prev_removed.is_none() {
                    backward_tree.forward_update(r);
                }
            }
            let prev_joining = backward_tree.find_joining_branch(prev_removed);
            let r = self.recombinations.get_mut(&rkey).unwrap();
            r.remove(
                prev_removed,
                next_removed,
                prev_joining,
                next_joining,
                cut_node,
                &self.node_time,
            );
            next_removed = prev_removed;
        }

        self.start = self.removed_branches.keys().next().unwrap().0;
        self.end = self.removed_branches.keys().next_back().unwrap().0;
        self.remove_empty_recombinations();
        self.remap_mutations();
        self.cut_tree.remove(center_branch, cut_node);
        let first_removed = *self.removed_branches.values().next().unwrap();
        backward_tree.remove(first_removed, cut_node);
        self.start_tree = backward_tree;
        self.end_tree = forward_tree;
    }

    pub fn add(
        &mut self,
        new_joining_branches: &BTreeMap<OrdF64, Branch>,
        added_branches: &BTreeMap<OrdF64, Branch>,
    ) {
        let joins: Vec<(OrdF64, Branch)> =
            new_joining_branches.iter().map(|(&k, &v)| (k, v)).collect();
        let adds: Vec<(OrdF64, Branch)> = added_branches.iter().map(|(&k, &v)| (k, v)).collect();

        let mut ji = 0usize;
        let mut ai = 0usize;
        let mut prev_joining = Branch::NONE;
        let mut next_joining = Branch::NONE;
        let mut prev_added = Branch::NONE;
        let mut next_added;
        let cut_node = self.cut_node;

        while ai < adds.len() && adds[ai].0 .0 < self.sequence_length {
            let add_pos = adds[ai].0;
            debug_assert!(ji >= joins.len() || add_pos <= joins[ji].0);
            if ji < joins.len() && joins[ji].0 == add_pos {
                next_joining = joins[ji].1;
                ji += 1;
            }
            next_added = adds[ai].1;
            ai += 1;

            if let Some(r) = self.recombinations.get_mut(&add_pos) {
                r.add(
                    prev_added,
                    next_added,
                    prev_joining,
                    next_joining,
                    cut_node,
                    &self.node_time,
                );
            } else {
                self.new_recombination(
                    add_pos.0,
                    prev_added,
                    prev_joining,
                    next_added,
                    next_joining,
                );
            }
            prev_joining = next_joining;
            prev_added = next_added;
        }

        self.remove_empty_recombinations();
        self.impute(new_joining_branches, added_branches);
        let first_add = *added_branches.values().next().unwrap();
        let first_join = *new_joining_branches.values().next().unwrap();
        self.start_tree.add(first_add, first_join, cut_node);
    }

    fn new_recombination(
        &mut self,
        pos: f64,
        prev_added: Branch,
        prev_joining: Branch,
        next_added: Branch,
        next_joining: Branch,
    ) {
        let mut db = Vec::with_capacity(4);
        let mut ib = Vec::with_capacity(4);
        for b in [
            prev_added,
            Branch::new(prev_joining.lower, prev_added.upper),
            Branch::new(prev_added.upper, prev_joining.upper),
            next_joining,
        ] {
            if b.is_some() && !db.contains(&b) {
                db.push(b);
            }
        }
        for b in [
            next_added,
            Branch::new(next_joining.lower, next_added.upper),
            Branch::new(next_added.upper, next_joining.upper),
            prev_joining,
        ] {
            if b.is_some() && !ib.contains(&b) {
                ib.push(b);
            }
        }
        let mut r = Recombination::from_branches(db, ib);
        r.pos = pos;
        self.recombinations.insert(OrdF64(pos), r);
    }

    fn remove_empty_recombinations(&mut self) {
        let to_remove: Vec<OrdF64> = self
            .recombinations
            .range(OrdF64(self.start)..=OrdF64(self.end))
            .filter_map(|(&k, r)| {
                if r.deleted_branches.is_empty()
                    && r.inserted_branches.is_empty()
                    && r.pos < self.sequence_length
                {
                    Some(k)
                } else {
                    None
                }
            })
            .collect();
        for k in to_remove {
            self.recombinations.remove(&k);
        }
    }

    pub fn approx_sample_recombinations(&mut self) {
        let cut_time = self.cut_time;
        let seq_len = self.sequence_length;
        for (&pos, r) in self.recombinations.iter_mut() {
            if pos.0 > 0.0 && pos.0 < seq_len {
                rsp_approx_sample_recombination(r, cut_time, &mut self.node_time);
            }
        }
    }

    pub fn adjust_recombinations(&mut self) {
        let seq_len = self.sequence_length;
        for (&pos, r) in self.recombinations.iter_mut() {
            if pos.0 > 0.0 && pos.0 < seq_len {
                rsp_adjust(r, 0.0, &self.node_time);
            }
        }
    }

    pub fn impute(
        &mut self,
        new_joining_branches: &BTreeMap<OrdF64, Branch>,
        added_branches: &BTreeMap<OrdF64, Branch>,
    ) {
        let start = added_branches.keys().next().unwrap().0;
        let end = added_branches.keys().next_back().unwrap().0;
        let joins: Vec<(f64, Branch)> = new_joining_branches
            .iter()
            .map(|(k, &v)| (k.0, v))
            .collect();
        let adds: Vec<(f64, Branch)> = added_branches.iter().map(|(k, &v)| (k.0, v)).collect();

        // Find first active site with site_pos >= start
        let mut mi = self
            .active_sites
            .partition_point(|&s| self.site_pos[s as usize] < start);
        let mut ji = 0usize;
        let mut ai = 0usize;
        let mut joining_branch = Branch::NONE;
        while ai < adds.len() && adds[ai].0 < end {
            let added_branch = adds[ai].1;
            if ji < joins.len() && joins[ji].0 == adds[ai].0 {
                joining_branch = joins[ji].1;
                ji += 1;
            }
            ai += 1;
            let next_pos = adds[ai].0;
            while mi < self.active_sites.len() {
                let s_idx = self.active_sites[mi];
                if self.site_pos[s_idx as usize] >= next_pos {
                    break;
                }
                self.map_mutation(s_idx, joining_branch, added_branch);
                mi += 1;
            }
        }
    }

    pub(crate) fn map_mutation(
        &mut self,
        site_idx: u32,
        joining_branch: Branch,
        added_branch: Branch,
    ) {
        let missing_l = self.is_missing(joining_branch.lower, site_idx);
        let missing0 = self.is_missing(added_branch.lower, site_idx);
        let su = self.get_state(joining_branch.upper, site_idx);
        let sl = if missing_l {
            su
        } else {
            self.get_state(joining_branch.lower, site_idx)
        };
        let s0 = if missing0 {
            sl
        } else {
            self.get_state(added_branch.lower, site_idx)
        };
        let sm = if missing_l {
            su
        } else if missing0 {
            sl
        } else if (sl + su + s0) > 1 {
            1
        } else {
            0
        };
        self.write_state(added_branch.upper, site_idx, sm);

        let mb = &mut self.mutation_branches[site_idx as usize];
        if let Some(p) = mb.iter().position(|&b| b == joining_branch) {
            mb.swap_remove(p);
        }
        if !missing_l && sm != sl {
            let nb = Branch::new(joining_branch.lower, added_branch.upper);
            if !mb.contains(&nb) {
                mb.push(nb);
            }
        }
        if sm != su {
            let nb = Branch::new(added_branch.upper, joining_branch.upper);
            if !mb.contains(&nb) {
                mb.push(nb);
            }
        }
        if !missing0 && sm != s0 && !mb.contains(&added_branch) {
            mb.push(added_branch);
        }
    }

    fn remap_mutations(&mut self) {
        if self.joining_branches.is_empty() {
            return;
        }
        let x = self.joining_branches.keys().next().unwrap().0;
        let y = self.joining_branches.keys().next_back().unwrap().0;
        let joins: Vec<(f64, Branch)> = self
            .joining_branches
            .iter()
            .map(|(k, &v)| (k.0, v))
            .collect();
        let rems: Vec<(f64, Branch)> = self
            .removed_branches
            .iter()
            .map(|(k, &v)| (k.0, v))
            .collect();

        let mut mi = self
            .active_sites
            .partition_point(|&s| self.site_pos[s as usize] < x);
        let mut ji = 0usize;
        let mut ri = 0usize;
        let mut joining_branch = Branch::NONE;
        let mut removed_branch = Branch::NONE;

        while mi < self.active_sites.len() {
            let s_idx = self.active_sites[mi];
            let mpos = self.site_pos[s_idx as usize];
            if mpos >= y {
                break;
            }
            while ji < joins.len() && joins[ji].0 <= mpos {
                joining_branch = joins[ji].1;
                ji += 1;
            }
            while ri < rems.len() && rems[ri].0 <= mpos {
                removed_branch = rems[ri].1;
                ri += 1;
            }
            let joining_node = removed_branch.upper;
            let lower_branch = Branch::new(joining_branch.lower, joining_node);
            let upper_branch = Branch::new(joining_node, joining_branch.upper);
            let missing_l = self.is_missing(lower_branch.lower, s_idx);
            let sl = self.get_state(lower_branch.lower, s_idx);
            let su = self.get_state(upper_branch.upper, s_idx);

            let mb = &mut self.mutation_branches[s_idx as usize];
            mb.retain(|&b| b != removed_branch && b != lower_branch && b != upper_branch);
            if !missing_l && sl != su && !mb.contains(&joining_branch) {
                mb.push(joining_branch);
            }
            mi += 1;
        }
    }

    pub fn clear_remove_info(&mut self) {
        self.removed_branches.clear();
        self.joining_branches.clear();
        self.cut_node = NO_NODE;
    }

    pub fn get_check_points(&self) -> BTreeSet<OrdF64> {
        let start_pos = self.removed_branches.keys().next().unwrap().0;
        let end_pos = self.removed_branches.keys().next_back().unwrap().0;
        let mut deleted_nodes: HashMap<NodeId, f64> = HashMap::new();
        let mut node_span: Vec<(NodeId, f64, f64)> = Vec::new();
        for (&pos, r) in self
            .recombinations
            .range(OrdF64(start_pos)..=OrdF64(end_pos))
        {
            if r.deleted_node != NO_NODE {
                deleted_nodes.insert(r.deleted_node, pos.0);
            }
            let ins = r.inserted_node;
            if ins != NO_NODE && ins != ROOT_NODE {
                if let Some(x) = deleted_nodes.remove(&ins) {
                    node_span.push((ins, x, pos.0));
                }
            }
        }
        let mut check_points = BTreeSet::new();
        for (_n, x, y) in node_span {
            if !self.check_disjoint_nodes(x, y) {
                check_points.insert(OrdF64(y));
            }
        }
        check_points
    }

    fn check_disjoint_nodes(&self, x: f64, y: f64) -> bool {
        let mut iter = self.recombinations.range(OrdF64(x)..);
        let (_, first_r) = match iter.next() {
            Some(v) => v,
            None => return false,
        };
        let t = self.node_time[first_r.deleted_node as usize];
        let mut b = first_r.merging_branch;
        // Trace forward starting at x (first_r doesn't affect its own merging_branch)
        b = first_r.trace_forward(t, b, &self.node_time);
        if b.is_none() {
            return false;
        }
        for (&pos, r) in iter {
            if pos.0 < y {
                b = r.trace_forward(t, b, &self.node_time);
                if b.is_none() {
                    return false;
                }
            } else {
                return b == r.target_branch;
            }
        }
        false
    }

    pub fn num_recombinations(&self) -> usize {
        self.recombinations.len().saturating_sub(2)
    }

    pub fn num_active_nodes(&self) -> usize {
        let mut set = std::collections::HashSet::new();
        for &s in &self.sample_nodes {
            set.insert(s);
        }
        for (&pos, r) in &self.recombinations {
            if pos.0 < self.sequence_length {
                for &b in &r.inserted_branches {
                    if b.upper != ROOT_NODE && b.upper != NO_NODE {
                        set.insert(b.upper);
                    }
                }
            }
        }
        set.len()
    }

    /// Compute pairwise TMRCA (in coalescent units) at all `eval_pos` for all `pairs`.
    /// Returns a flat Vec of length `eval_pos.len() * pairs.len()`.
    pub fn compute_pairwise_tmrca(&self, eval_pos: &[f64], pairs: &[(usize, usize)]) -> Vec<f64> {
        let mut out = Vec::with_capacity(eval_pos.len() * pairs.len());
        let mut tree = Tree::with_capacity(2 * self.sample_nodes.len() + 4);
        let mut r_iter = self.recombinations.iter().peekable();
        for &pos in eval_pos {
            while let Some(&(&rpos, r)) = r_iter.peek() {
                if rpos.0 <= pos {
                    tree.forward_update(r);
                    r_iter.next();
                } else {
                    break;
                }
            }
            for &(h1, h2) in pairs {
                // Leaf NodeId for hap h is (h + 1) as NodeId
                let n1 = (h1 + 1) as NodeId;
                let n2 = (h2 + 1) as NodeId;
                out.push(tree.lca_time(n1, n2, &self.node_time));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arg_remove_add_roundtrip() {
        let vcf = VcfData {
            n_haps: 3,
            site_pos: vec![100.0, 500.0],
            site_carriers: vec![vec![0, 1], vec![2]],
            hap_sites: vec![vec![0], vec![0], vec![1]],
            site_missing: vec![Vec::new(); 2],
            hap_missing: vec![Vec::new(); 3],
            removed_mutations: 0,
        };
        let mut arg = Arg::new(20000.0, 1000.0, &vcf);
        arg.discretize(50.0);
        arg.compute_rhos_thetas(2.4e-4, 2.4e-4);
        arg.build_singleton_arg(1);

        // Manually add leaf 2 joining (1, ROOT) at time 0.5
        arg.add_sample(2);
        let n12 = arg.alloc_node(0.5);
        let mut jb = BTreeMap::new();
        jb.insert(OrdF64(0.0), Branch::new(1, ROOT_NODE));
        jb.insert(OrdF64(1000.0), Branch::new(1, ROOT_NODE));
        let mut ab = BTreeMap::new();
        ab.insert(OrdF64(0.0), Branch::new(2, n12));
        ab.insert(OrdF64(1000.0), Branch::NONE);
        arg.add(&jb, &ab);
        arg.approx_sample_recombinations();
        arg.clear_remove_info();

        // Add leaf 3 joining (n12, ROOT) at time 1.2
        arg.add_sample(3);
        let n123 = arg.alloc_node(1.2);
        let mut jb2 = BTreeMap::new();
        jb2.insert(OrdF64(0.0), Branch::new(n12, ROOT_NODE));
        jb2.insert(OrdF64(1000.0), Branch::new(n12, ROOT_NODE));
        let mut ab2 = BTreeMap::new();
        ab2.insert(OrdF64(0.0), Branch::new(3, n123));
        ab2.insert(OrdF64(1000.0), Branch::NONE);
        arg.add(&jb2, &ab2);
        arg.approx_sample_recombinations();
        arg.clear_remove_info();

        let t_before = arg.get_tree_at(500.0);
        assert!((t_before.lca_time(1, 2, &arg.node_time) - 0.5).abs() < 1e-12);
        assert!((t_before.lca_time(1, 3, &arg.node_time) - 1.2).abs() < 1e-12);

        // Remove branch (2, n12) at cut_time = 0.2 and re-add the exact same branch
        arg.cut_pos = 0.0;
        arg.cut_tree = arg.get_tree_at(0.0);
        arg.remove((0.0, Branch::new(2, n12), 0.2));
        let old_j = arg.joining_branches.clone();
        let old_r = arg.removed_branches.clone();
        arg.add(&old_j, &old_r);
        arg.approx_sample_recombinations();
        arg.clear_remove_info();

        let t_after = arg.get_tree_at(500.0);
        assert!((t_after.lca_time(1, 2, &arg.node_time) - 0.5).abs() < 1e-12);
        assert!((t_after.lca_time(1, 3, &arg.node_time) - 1.2).abs() < 1e-12);
    }
}
