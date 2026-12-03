//! Iterative Cooper-Harvey-Kennedy immediate post-dominator tree and Euler
//! interval queries for CFG region analysis.

use crate::structure::{LaneExit, Structured};

pub(super) fn exit_successors(st: &Structured) -> Option<Vec<Vec<usize>>> {
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); st.exits.len()];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    Some(succ)
}

/// Post-dominator tree over [`exit_successors`] built via the iterative
/// Cooper-Harvey-Kennedy immediate post-dominator algorithm and Euler intervals
/// for `O(1)` post-dominance queries (`post_dominates(cand, node)`).
pub(super) struct PostDom {
    n: usize,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl PostDom {
    pub(super) fn new(succ: &[Vec<usize>]) -> Self {
        let n = succ.len();
        let root = n;
        let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (b, edges) in succ.iter().enumerate() {
            if edges.is_empty() {
                rev[root].push(b);
            } else {
                for &t in edges {
                    rev[t].push(b);
                }
            }
        }

        // Iterative postorder DFS on the reverse CFG starting from virtual `root`.
        let mut seen = vec![false; n + 1];
        let mut postorder = Vec::with_capacity(n + 1);
        let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
        seen[root] = true;
        while let Some((v, next_edge)) = stack.last_mut() {
            let v = *v;
            if *next_edge < rev[v].len() {
                let c = rev[v][*next_edge];
                *next_edge += 1;
                if !seen[c] {
                    seen[c] = true;
                    stack.push((c, 0));
                }
            } else {
                postorder.push(v);
                stack.pop();
            }
        }

        // Reverse-CFG RPO (virtual `root` is at index 0 with highest `post_num`).
        let mut post_num = vec![usize::MAX; n + 1];
        for (idx, &v) in postorder.iter().enumerate() {
            post_num[v] = idx;
        }
        let mut ipdom = vec![usize::MAX; n + 1];
        ipdom[root] = root;

        let intersect = |ipdom: &[usize], post_num: &[usize], mut a: usize, mut b: usize| -> usize {
            while a != b {
                while post_num[a] < post_num[b] {
                    a = ipdom[a];
                }
                while post_num[b] < post_num[a] {
                    b = ipdom[b];
                }
            }
            a
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in postorder[..postorder.len().saturating_sub(1)].iter().rev() {
                let new_ipdom = if succ[b].is_empty() {
                    root
                } else {
                    let mut chosen = usize::MAX;
                    for &s in &succ[b] {
                        if ipdom[s] != usize::MAX {
                            chosen = if chosen == usize::MAX {
                                s
                            } else {
                                intersect(&ipdom, &post_num, s, chosen)
                            };
                        }
                    }
                    chosen
                };
                if new_ipdom != usize::MAX && ipdom[b] != new_ipdom {
                    ipdom[b] = new_ipdom;
                    changed = true;
                }
            }
        }

        // Build post-dominator tree children and assign Euler entry/exit times.
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (b, &p) in ipdom.iter().enumerate().take(n) {
            if p != usize::MAX {
                children[p].push(b);
            }
        }
        let mut tin = vec![u32::MAX; n + 1];
        let mut tout = vec![0u32; n + 1];
        let mut timer = 0u32;
        let mut tree_stack: Vec<(usize, usize)> = vec![(root, 0)];
        tin[root] = 0;
        while let Some((v, next_child)) = tree_stack.last_mut() {
            let v = *v;
            if *next_child < children[v].len() {
                let c = children[v][*next_child];
                *next_child += 1;
                timer += 1;
                tin[c] = timer;
                tree_stack.push((c, 0));
            } else {
                tout[v] = timer;
                tree_stack.pop();
            }
        }

        Self { n, tin, tout }
    }

    /// True when `cand` post-dominates `node` (matching the bitset behavior where
    /// blocks with no path to any exit treat all blocks as post-dominators).
    pub(super) fn post_dominates(&self, cand: usize, node: usize) -> bool {
        debug_assert!(cand < self.n && node < self.n);
        if self.tin[node] == u32::MAX {
            return true;
        }
        if self.tin[cand] == u32::MAX {
            return false;
        }
        self.tin[cand] <= self.tin[node] && self.tout[node] <= self.tout[cand]
    }
}

pub(super) struct RegionWalker<'a> {
    succ: &'a [Vec<usize>],
    pdom: &'a PostDom,
    seen: Vec<u32>,
    stamp: u32,
    stack: Vec<usize>,
}

impl<'a> RegionWalker<'a> {
    pub(super) fn new(succ: &'a [Vec<usize>], pdom: &'a PostDom) -> Self {
        Self {
            seen: vec![0; succ.len()],
            succ,
            pdom,
            stamp: 0,
            stack: Vec::new(),
        }
    }

    pub(super) fn visit(&mut self, d: usize, loops: bool, mut f: impl FnMut(usize)) {
        self.stamp += 1;
        let stamp = self.stamp;
        self.stack.clear();
        self.stack.extend(self.succ[d].iter().copied());
        while let Some(b) = self.stack.pop() {
            if self.seen[b] == stamp || (self.pdom.post_dominates(b, d) && !(loops && b == d)) {
                continue;
            }
            self.seen[b] = stamp;
            f(b);
            self.stack.extend(self.succ[b].iter().copied());
        }
    }
}
