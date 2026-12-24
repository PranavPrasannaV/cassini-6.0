//! The MARS-T search tree in Rust: PUCT selection with virtual loss over a whole batch of
//! leaves per call, exact rules (python-chess semantics, including two-fold repetition back to
//! the last irreversible move), and negamax backup. The network work stays in Python: each
//! batch is `select` (leaves out) -> one GPU evaluation -> `expand` (priors, Q, values in).
//!
//! Values are for the side to move at a node, in [-1, 1]. An edge stores the value for the
//! mover at its parent, so backup flips the sign once per ply, as in puct_gm.py.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use shakmaty::{Chess, EnPassantMode, Position, Square};
use std::collections::{HashMap, HashSet, VecDeque};

/// Rust-resident NN evaluation cache keyed by (35-byte board_key, 1-byte rep), storing
/// raw (priors, value) from the evaluator. FIFO eviction at 0.9 * cap mirrors puct_rs.py.
#[pyclass]
pub struct NnCache {
    cap: usize,
    entries: HashMap<[u8; 36], (Vec<f32>, f32)>,
    order: VecDeque<[u8; 36]>,
}

impl NnCache {
    fn insert_one(&mut self, k: [u8; 36], pr: Vec<f32>, val: f32) {
        if !self.entries.contains_key(&k) {
            self.order.push_back(k);
        }
        self.entries.insert(k, (pr, val));
    }

    fn trim(&mut self) {
        if self.cap == 0 || self.entries.len() <= self.cap {
            return;
        }
        let target = ((self.cap as f64) * 0.9) as usize;
        while self.entries.len() > target {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            } else {
                break;
            }
        }
    }
}

#[pymethods]
impl NnCache {
    #[new]
    fn new(cap: usize) -> Self {
        NnCache {
            cap,
            entries: HashMap::with_capacity(cap.min(65536)),
            order: VecDeque::with_capacity(cap.min(65536)),
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn put_one(&mut self, key35: &[u8], rep: u8, pr_b: &[u8], val: f32) -> PyResult<()> {
        if key35.len() != 35 || pr_b.len() % 4 != 0 {
            return Err(PyValueError::new_err("put_one: bad key35 or pr_b length"));
        }
        let mut k = [0u8; 36];
        k[..35].copy_from_slice(key35);
        k[35] = rep;
        let pr: Vec<f32> = pr_b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        self.insert_one(k, pr, val);
        self.trim();
        Ok(())
    }

    fn get_one<'py>(&self, py: Python<'py>, key35: &[u8], rep: u8) -> PyResult<Option<(Bound<'py, PyBytes>, f32)>> {
        if key35.len() != 35 {
            return Err(PyValueError::new_err("get_one: key35 must be 35 bytes"));
        }
        let mut k = [0u8; 36];
        k[..35].copy_from_slice(key35);
        k[35] = rep;
        if let Some((pr, val)) = self.entries.get(&k) {
            let mut b = Vec::with_capacity(pr.len() * 4);
            for &x in pr {
                b.extend_from_slice(&x.to_le_bytes());
            }
            Ok(Some((PyBytes::new(py, &b), *val)))
        } else {
            Ok(None)
        }
    }
}

use shakmaty_syzygy::Wdl;

use crate::{
    board_key, decode, hash, move_code, parse,
    prover::{ProofJob, ProverPool},
    tac_scout::{ScoutJob, TacScoutPool},
    tb,
};

const NONE: u32 = u32::MAX;
const T_NONE: u8 = 0;
const T_DRAW: u8 = 1;
const T_MATED: u8 = 2;
// exact Syzygy results inside the tree (set_tb), for the side to move; cursed wins and blessed
// losses are draws under the 50-move rule
const T_TBWIN: u8 = 3;
const T_TBLOSS: u8 = 4;
const T_TBDRAW: u8 = 5;

// Proven minimax bounds (set_proven / MCTS-Solver / StickyEndgames), node side-to-move POV.
// Only path-independent terminals (mate, stalemate, insufficient material, Syzygy TB) propagate.
const B_NONE: u8 = 0;
const B_WIN: u8 = 1;
const B_LOSS: u8 = 2;
const B_DRAW: u8 = 3;

/// Exact value of a terminal node for its side to move.
fn term_value(t: u8) -> f32 {
    match t {
        T_MATED | T_TBLOSS => -1.0,
        T_TBWIN => 1.0,
        _ => 0.0,
    }
}

struct Node {
    pos: Chess,
    hash: u64,
    key: [u8; 35],
    since_irrev: u32, // consecutive reversible plies ending here (python-chess repetition window)
    parent: u32,
    edge_in: u32,     // the parent's edge that leads here
    depth: u16,
    ply: u16,         // world-model steps since this node's anchor
    slot: i32,        // world-model state slot (-1 = none)
    anchor: bool,
    expanded: bool,
    pending: bool,    // selected in the current batch, awaiting expansion
    terminal: u8,
    rep: bool,        // a T_DRAW set by the repetition rule (re-checked at reroot when rep_rule > 0)
    value: f32,       // leaf value after expansion
    vcount: f32,      // backups that carried this node's own value (its first visit, batch
                      // duplicates, terminal revisits): what recompute() needs to rebuild sums
    zcount: f32,      // backups through this leaf that carried 0 (never expected; kept exact)
    qcount: f32,      // D2 (set_defer): first visits backed up with the parent's Q head value of the move, unevaluated
    qsum: f32,        // their total value, for the side to move here (recompute / sums rebuild them exactly)
    rescored: bool,   // a world-model node re-evaluated by the evaluator (reanchor)
    nsum: f32,
    edge_start: u32,
    edge_len: u32,
    legal: Vec<u16>,  // filled at selection, turned into edges at expansion
    check: bool,
    // grounding: a world-model node's value carries corr = -beta[gk] x gd, where gd
    // is the world-model error measured at its nearest re-anchored ancestor on the same chain
    // and gk the plies down to it (0 = none); value - corr is the world model's own value
    corr: f32,
    gd: f32,
    gk: u16,
    uw: f32,          // V10 U1 (set_uw / set_leaf_uw): this node's own backup weight (1 = off)
    bound: u8,        // V11 MCTS-Solver: exact path-independent bound (B_NONE/WIN/LOSS/DRAW, node POV)
    proven_ply: u16,  // plies to proven terminal (shortest win / longest loss delay)
    // V11 MCGS (Layered DAG, opt-in set_mcgs): shared node aggregate stats (side-to-move POV) & extra parents
    n_tot: f32,
    w_tot: f32,
    ws_tot: f32,
    parents: Vec<u32>,
}

struct Edge {
    code: u16,
    prior: f32,
    q0: f32,
    n: f32,
    w: f32,
    ws: f32,          // weight sum of its backups: n unless set_weights (weighted Q = w / ws)
    w2: f32,          // weighted sum of squared backed-up values (root LCB); no virtual terms
    child: u32,
    // V11 MCGS: in-flight virtual loss on this edge (0 between batches) & path-rep flag
    vl_n: f32,
    vl_w: f32,
    path_rep: bool,
}

struct Sel {
    path: Vec<(u32, u32, f32)>, // (parent node, edge, the virtual value the selection put on the
                                // edge: -1 as a loss, or the edge's mean under vmean)
    leaf: u32,
    kind: u8,              // 0 evaluate, 1 duplicate in batch, 2 terminal, 3 Q-only (defer), 4 MCGS path-rep draw, 5 MCGS TT-hit Q
}

#[pyclass]
pub struct Tree {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    root_hist: Vec<u64>,
    root_hist_keys: Vec<[u8; 35]>, // board keys matching root_hist (oldest first), for leaf_hist()
    batch: Vec<Sel>,
    // selections whose leaf waits for a deferred evaluator call (their virtual loss stays on
    // the path until resolve() backs them up with the leaf's value)
    deferred: Vec<Sel>,
    vloss: f32,
    // grounding: beta[k] = share of a world-model node's error that reappears k plies down its
    // chain (measured with wm_diag.py chain); empty = off
    ground: Vec<f32>,
    // both opt-in: backup weights by plies from the anchor (set_weights; empty = every backup
    // weighs 1), and virtual mean (set_vmean): an in-flight selection carries the edge's current
    // mean instead of a loss, so Q holds and only the exploration term moves
    wtab: Vec<f32>,
    vmean: bool,
    // probe Syzygy WDL at new nodes with at most tb_pieces pieces, no castling rights and the
    // 50-move counter just reset (Stockfish's and Lc0's in-search rule): a hit is a terminal with
    // its exact value. 0 = off; tb_hits counts probed nodes
    tb_pieces: u8,
    tb_hits: u64,
    // which repetitions are draws (see repeated); 0 = python-chess two-fold. rep_undrawn counts
    // repetition draws reroot turned back into plain leaves
    rep_rule: u8,
    rep_undrawn: u64,
    // both opt-in: Lc0's cpuct growth (set_cpuct_growth; cg_factor 0 = constant cpuct) and its
    // collision rule (set_collide; 0 = default: a selection that reached a leaf another selection
    // of its batch evaluates is backed up with that leaf's value); collisions counts the
    // selections withdrawn so far
    cg_base: f32,
    cg_factor: f32,
    collide: u8,
    collisions: u64,
    // draw contempt (set_contempt; 0 = off): a draw terminal is worth -contempt to the root side
    // (even depth) and +contempt to the other side (odd depth), instead of 0
    contempt: f32,
    // Lc0's first-play value (set_fpu_lc0; < 0 = off): an unvisited move's Q is computed at selection as
    // the node's live Q minus fpu_lc0 x sqrt(the policy share of its visited moves), not the edge's q0
    fpu_lc0: f32,
    // defender-pessimistic selection (set_pess; 0 = off, V10 A2): at the root side's nodes (even depth) a visited
    // move's Q becomes (1 - pess) q + pess (-m), m = the opponent's best visited reply Q at the child
    pess: f32,
    // V10 U1 (2026-11-16; off = false, bit for bit): each node's value is backed up with its own weight uw
    // (set_leaf_uw before its expansion), through the weighted path set_weights uses (Q = w / ws, visits unweighted)
    uw_on: bool,
    // D2 deferred child evaluation (set_defer; delta < 0 = off, V10 Track D, 2026-11-11): a never-visited child at
    // depth >= defer_depth whose move is quiet (no capture, no promotion, not giving check) and whose Q head value is
    // more than delta below the best Q head value at its parent gets its first visit backed up at once with that
    // value, with no evaluation; its second visit evaluates it. Those selections do not count toward select(n)'s n,
    // at most defer_cap x n of them a call (so each GPU batch stays full). qonly counts them.
    defer_delta: f32,
    defer_depth: u16,
    defer_cap: f32,
    qonly: u64,
    // 50-move damping (set_r50; 0 = off, 2026-11-11, Stockfish's v -= v x rule50 / K): at expansion a node's value is
    // multiplied by max(0, 1 - h / K), h = its plies since the last capture or pawn move, and each move's Q head value
    // by the same factor at the child's h (0 after a capture or pawn move, else h + 1). Static shuffling then drifts
    // toward a draw for both sides: the side ahead is pushed to make progress, the side behind to keep the position
    r50_k: f32,
    // V11 MCTS-Solver (set_proven; false = off, bit-identical): propagate path-independent exact bounds
    proven_on: bool,
    // V11 Layered-DAG MCGS (set_mcgs; false = off, bit-identical): transposition sharing keyed on (hash, depth, halfmoves)
    mcgs_on: bool,
    mcgs_hits: u64,
    mcgs_qhits: u64,
    tt: HashMap<(u64, u16, u8), u32>,
    // V11 fast Rust-cached synchronous path (opt-in select_cached / expand_cached)
    cached_batch: Vec<(u32, [u8; 36])>,
    miss_batch: Vec<(u32, [u8; 36])>,
    // V12 System 1A/1B opt-in async df-pn prover & TacScout tracking (empty when off = bit-identical)
    prover_queued: HashSet<u32>,
    scout_queued: HashSet<u32>,
    scout_boosted: HashSet<(u32, u16)>,
}

fn step_irrev(p: &Chess, c: &Chess) -> bool {
    c.halfmoves() == 0
        || p.ep_square(EnPassantMode::Legal).is_some()
        || p.castles().castling_rights() != c.castles().castling_rights()
}

fn new_node(pos: Chess, parent: u32, depth: u16, since_irrev: u32) -> Node {
    let h = hash(&pos);
    let key = board_key(&pos);
    let check = pos.is_check();
    Node {
        pos, hash: h, key, since_irrev, parent, edge_in: NONE, depth, ply: 0, slot: -1, anchor: false,
        expanded: false, pending: false, terminal: T_NONE, rep: false, value: 0.0, vcount: 0.0, zcount: 0.0, qcount: 0.0, qsum: 0.0, rescored: false, nsum: 0.0,
        edge_start: 0, edge_len: 0, legal: Vec::new(), check,
        corr: 0.0, gd: 0.0, gk: 0, uw: 1.0, bound: B_NONE, proven_ply: 0,
        n_tot: 0.0, w_tot: 0.0, ws_tot: 0.0, parents: Vec::new(),
    }
}

impl Tree {
    /// Is the position of node `id` a repetition draw? rep_rule 0: any earlier occurrence since
    /// the last irreversible move, in the tree or in the game before the root (python-chess
    /// is_repetition(2)). Rules 1 and 2 score it the way Stockfish and Lc0 do in search: an
    /// earlier occurrence inside the tree is a draw (either side can repeat it), but occurrences
    /// in the game history count only as a third occurrence (two earlier ones).
    /// 1 = Lc0's TwoFoldDraws (the root counts as inside the tree); 2 = Stockfish (only nodes
    /// strictly after the root; the root counts as game history).
    fn repeated(&self, id: u32) -> bool {
        let h = self.nodes[id as usize].hash;
        let mut k = self.nodes[id as usize].since_irrev;
        let mut cur = self.nodes[id as usize].parent;
        let mut seen = 0usize;                  // earlier occurrences counted as game history
        while k > 0 {
            if cur == NONE {
                // beyond the root: the game history before the root, newest last
                let back = k as usize;
                let n = self.root_hist.len();
                let past = &self.root_hist[n.saturating_sub(back)..];
                if self.rep_rule == 0 {
                    return past.contains(&h);
                }
                seen += past.iter().filter(|&&x| x == h).count();
                return seen >= 2;
            }
            if self.nodes[cur as usize].hash == h {
                if self.rep_rule != 2 || cur != 0 {
                    return true;
                }
                seen += 1;                      // rule 2: the root is game history
            }
            cur = self.nodes[cur as usize].parent;
            k -= 1;
        }
        seen >= 2
    }

    /// A repetition draw that is no longer one (reroot) becomes a plain unvisited leaf.
    /// Removes its visits, weight sums, and (when contempt != 0) backed-up draw values above it.
    fn undraw(&mut self, id: u32) {
        let vc = self.nodes[id as usize].vcount;
        let c = vc + self.nodes[id as usize].zcount;
        let wt = self.wt(id);                    // before the terminal flag goes: wt() reads it
        let dws = c * wt;
        let v = self.tv(&self.nodes[id as usize]);
        // backup() flipped sign once per ply starting at parent edge: parent received -(vc * wt * v)
        let mut dw = if vc > 0.0 && v != 0.0 { -(vc as f64) * (wt as f64) * (v as f64) } else { 0.0 };
        let dw2 = if vc > 0.0 && v != 0.0 { vc * wt * v * v } else { 0.0 };
        let mut cur = id;
        while self.nodes[cur as usize].edge_in != NONE {
            let e = self.nodes[cur as usize].edge_in as usize;
            self.edges[e].n -= c;
            self.edges[e].ws -= dws;
            if dw != 0.0 {
                self.edges[e].w = (self.edges[e].w as f64 - dw) as f32;
                self.edges[e].w2 = (self.edges[e].w2 - dw2).max(0.0);
                dw = -dw;
            }
            cur = self.nodes[cur as usize].parent;
            self.nodes[cur as usize].nsum -= c;
        }
        let n = &mut self.nodes[id as usize];
        n.terminal = T_NONE;
        n.rep = false;
        n.vcount = 0.0;
        n.zcount = 0.0;
        self.rep_undrawn += 1;
    }

    /// Exact path-specific repetition check for Layered-DAG MCGS along the active selection path.
    fn repeated_along_path(&self, path: &[(u32, u32, f32)], h: u64, since_irrev: u32) -> bool {
        let mut k = since_irrev;
        let mut seen = 0usize;
        for &(nid, _, _) in path.iter().rev() {
            if k == 0 {
                return seen >= 2;
            }
            if self.nodes[nid as usize].hash == h {
                if self.rep_rule != 2 || nid != 0 {
                    return true;
                }
                seen += 1;
            }
            k -= 1;
        }
        if k > 0 {
            let back = k as usize;
            let n = self.root_hist.len();
            let past = &self.root_hist[n.saturating_sub(back)..];
            if self.rep_rule == 0 {
                return past.contains(&h);
            }
            seen += past.iter().filter(|&&x| x == h).count();
        }
        seen >= 2
    }

    /// Propagate path-independent exact bounds (MCTS-Solver / StickyEndgames) upward from `start`.
    /// Supports both trees and multi-parent Layered-DAG MCGS (guaranteed acyclic since depth strictly decreases).
    fn propagate_bound(&mut self, start: u32) {
        let mut stack = vec![start];
        while let Some(cur) = stack.pop() {
            if cur == NONE {
                continue;
            }
            let (es, el, expanded, old_b, old_p, par) = {
                let n = &self.nodes[cur as usize];
                (n.edge_start, n.edge_len, n.expanded, n.bound, n.proven_ply, n.parent)
            };
            if !expanded || el == 0 {
                continue;
            }
            let mut min_loss_ply = u16::MAX;
            let mut all_proven = true;
            let mut any_draw = false;
            let mut max_win_ply = 0u16;
            let mut max_draw_ply = 0u16;
            for e in es..es + el {
                let c = self.edges[e as usize].child;
                if c == NONE {
                    all_proven = false;
                    continue;
                }
                let cn = &self.nodes[c as usize];
                match cn.bound {
                    B_LOSS => {
                        if cn.proven_ply < min_loss_ply {
                            min_loss_ply = cn.proven_ply;
                        }
                    }
                    B_WIN => {
                        if cn.proven_ply > max_win_ply {
                            max_win_ply = cn.proven_ply;
                        }
                    }
                    B_DRAW => {
                        any_draw = true;
                        if cn.proven_ply > max_draw_ply {
                            max_draw_ply = cn.proven_ply;
                        }
                    }
                    _ => {
                        all_proven = false;
                    }
                }
            }
            let (nb, np) = if min_loss_ply < u16::MAX {
                (B_WIN, min_loss_ply.saturating_add(1))
            } else if all_proven && !any_draw {
                (B_LOSS, max_win_ply.saturating_add(1))
            } else if all_proven && any_draw {
                (B_DRAW, max_draw_ply.saturating_add(1))
            } else {
                (B_NONE, 0)
            };
            if nb == old_b && np == old_p {
                continue;
            }
            let n = &mut self.nodes[cur as usize];
            n.bound = nb;
            n.proven_ply = np;
            if par != NONE {
                stack.push(par);
            }
            if !n.parents.is_empty() {
                let extras = n.parents.clone();
                for ep in extras {
                    if ep != NONE && ep != par {
                        stack.push(ep);
                    }
                }
            }
        }
    }

    fn child(&mut self, parent: u32, edge: u32, code: u16) -> u32 {
        let p = &self.nodes[parent as usize];
        let mut pos = p.pos.clone();
        let m = decode(&pos, code).expect("tree edge holds a legal move");
        let had_ep = pos.ep_square(EnPassantMode::Legal).is_some();
        let rights = pos.castles().castling_rights();
        let zeroing = m.is_zeroing();
        pos.play_unchecked(&m);
        let irrev = zeroing || had_ep || pos.castles().castling_rights() != rights;
        let since = if irrev { 0 } else { p.since_irrev + 1 };
        let depth = p.depth + 1;
        if self.mcgs_on {
            let h = hash(&pos);
            let hm = pos.halfmoves().min(255) as u8;
            if let Some(&existing) = self.tt.get(&(h, depth, hm)) {
                self.mcgs_hits += 1;
                let en = &mut self.nodes[existing as usize];
                if en.parent != parent && !en.parents.contains(&parent) {
                    en.parents.push(parent);
                }
                let has_b = en.bound != B_NONE;
                if self.proven_on && has_b {
                    self.edges[edge as usize].child = existing;
                    self.propagate_bound(parent);
                }
                return existing;
            }
        }
        let mut node = new_node(pos, parent, depth, since);
        node.edge_in = edge;
        let legal = node.pos.legal_moves();
        if legal.is_empty() {
            if node.check {
                node.terminal = T_MATED;
                node.bound = B_LOSS;
            } else {
                node.terminal = T_DRAW;
                node.bound = B_DRAW;
            }
        } else if node.pos.is_insufficient_material() {
            node.terminal = T_DRAW;
            node.bound = B_DRAW;
        } else if node.pos.halfmoves() >= 100 {
            node.terminal = T_DRAW;
        }
        if node.terminal == T_NONE {
            node.terminal = self.tb_probe(&node.pos);
            match node.terminal {
                T_TBWIN => node.bound = B_WIN,
                T_TBLOSS => node.bound = B_LOSS,
                T_TBDRAW => node.bound = B_DRAW,
                _ => {}
            }
        }
        let has_bound = node.bound != B_NONE;
        let h = node.hash;
        let hm = node.pos.halfmoves().min(255) as u8;
        let id = self.nodes.len() as u32;
        self.nodes.push(node);
        if !self.mcgs_on && self.nodes[id as usize].terminal == T_NONE && self.repeated(id) {
            self.nodes[id as usize].terminal = T_DRAW;
            self.nodes[id as usize].rep = true;
        }
        if self.mcgs_on && self.nodes[id as usize].terminal == T_NONE {
            self.tt.insert((h, depth, hm), id);
        }
        if self.proven_on && has_bound {
            self.edges[edge as usize].child = id;
            self.propagate_bound(parent);
        }
        id
    }

    /// The exact tablebase result of a position, or T_NONE (off, too many pieces, castling
    /// rights, the 50-move counter not at 0, or a table missing). A position whose counter is
    /// 0 was just reached by a capture or pawn move, so it cannot be a repetition either.
    fn tb_probe(&mut self, pos: &Chess) -> u8 {
        if self.tb_pieces == 0 || pos.halfmoves() != 0 || pos.castles().castling_rights().any()
            || pos.board().occupied().count() > self.tb_pieces as usize {
            return T_NONE;
        }
        match tb().map(|t| t.probe_wdl_after_zeroing(pos)) {
            Some(Ok(w)) => {
                self.tb_hits += 1;
                match w {
                    Wdl::Win => T_TBWIN,
                    Wdl::Loss => T_TBLOSS,
                    _ => T_TBDRAW,
                }
            }
            _ => T_NONE,
        }
    }

    /// Lc0's first-play value at node (set_fpu_lc0): the node's live Q for its side to move minus
    /// fpu_lc0 x sqrt(the priors of its visited moves).
    fn fpu_q(&self, node: u32) -> f32 {
        let n = &self.nodes[node as usize];
        let (mut vp, mut sw, mut sn) = (0f32, 0f32, 0f32);
        for e in n.edge_start..n.edge_start + n.edge_len {
            let ed = &self.edges[e as usize];
            if ed.child != NONE {
                let c = &self.nodes[ed.child as usize];
                if c.vcount > 0.0 || c.zcount > 0.0 || c.nsum > 0.0 || c.qcount > 0.0 {
                    vp += ed.prior;
                }
            }
            sw += ed.w;
            sn += if self.wtd() { ed.ws } else { ed.n };
        }
        let q = if n.edge_in != NONE {
            let ed = &self.edges[n.edge_in as usize];
            let den = if self.wtd() { ed.ws } else { ed.n };
            if den > 0.0 { -ed.w / den } else { n.value }
        } else if sn > 0.0 {
            sw / sn
        } else {
            n.value
        };
        q - self.fpu_lc0 * vp.sqrt()
    }

    fn best_edge(&self, node: u32, cpuct: f32) -> u32 {
        let n = &self.nodes[node as usize];
        let sq = n.nsum.max(1.0).sqrt();
        // Lc0's cpuct growth with the node's visits (factor 0: the constant, bit for bit)
        let c = if self.cg_factor > 0.0 { cpuct + self.cg_factor * ((n.nsum + self.cg_base) / self.cg_base).ln() } else { cpuct };
        // Lc0's first-play value, once per node (off: the edges' q0, bit for bit)
        let fq = if self.fpu_lc0 >= 0.0 { Some(self.fpu_q(node)) } else { None };
        let mut best = n.edge_start;
        let mut best_s = f32::NEG_INFINITY;
        // set_pess (off: the edges' Q, bit for bit)
        let pz = self.pess > 0.0 && n.depth % 2 == 0;
        let draw_val = if self.contempt != 0.0 {
            if n.depth % 2 == 0 { -self.contempt } else { self.contempt }
        } else {
            0.0
        };
        for e in n.edge_start..n.edge_start + n.edge_len {
            let ed = &self.edges[e as usize];
            let s = if self.proven_on && ed.child != NONE {
                let cn = &self.nodes[ed.child as usize];
                match cn.bound {
                    B_LOSS => 100.0 - 1e-4 * (cn.proven_ply as f32),
                    B_WIN => -100.0 + 1e-4 * (cn.proven_ply as f32),
                    B_DRAW => draw_val,
                    _ => {
                        let den = if self.wtd() { ed.ws } else { ed.n };
                        let mut q = if self.mcgs_on && !ed.path_rep && ed.n > 0.0 && cn.expanded && cn.ws_tot > 0.0 {
                            (-cn.w_tot + ed.vl_w) / (cn.ws_tot + ed.vl_n)
                        } else if den > 0.0 {
                            ed.w / den
                        } else {
                            fq.unwrap_or(ed.q0)
                        };
                        if pz && den > 0.0 {
                            if let Some(m) = self.best_reply(ed.child) {
                                q = (1.0 - self.pess) * q + self.pess * (-m);
                            }
                        }
                        q + c * ed.prior * sq / (1.0 + ed.n)
                    }
                }
            } else {
                let den = if self.wtd() { ed.ws } else { ed.n };
                let mut q = if self.mcgs_on && ed.child != NONE && !ed.path_rep && ed.n > 0.0 {
                    let cn = &self.nodes[ed.child as usize];
                    if cn.expanded && cn.ws_tot > 0.0 {
                        (-cn.w_tot + ed.vl_w) / (cn.ws_tot + ed.vl_n)
                    } else if den > 0.0 {
                        ed.w / den
                    } else {
                        fq.unwrap_or(ed.q0)
                    }
                } else if den > 0.0 {
                    ed.w / den
                } else {
                    fq.unwrap_or(ed.q0)
                };
                if pz && den > 0.0 {
                    if let Some(m) = self.best_reply(ed.child) {
                        q = (1.0 - self.pess) * q + self.pess * (-m);
                    }
                }
                q + c * ed.prior * sq / (1.0 + ed.n)
            };
            if s > best_s {
                best_s = s;
                best = e;
            }
        }
        best
    }

    /// set_pess: the opponent's best mean Q among a child's visited replies (None: no child, terminal, unexpanded
    /// or no reply visited).
    fn best_reply(&self, c: u32) -> Option<f32> {
        if c == NONE {
            return None;
        }
        let cn = &self.nodes[c as usize];
        if !cn.expanded || cn.terminal != T_NONE {
            return None;
        }
        let mut m = f32::NEG_INFINITY;
        for e in cn.edge_start..cn.edge_start + cn.edge_len {
            let ed = &self.edges[e as usize];
            let den = if self.wtd() { ed.ws } else { ed.n };
            if ed.n >= 1.0 && den > 0.0 {
                let q = ed.w / den;
                if q > m {
                    m = q;
                }
            }
        }
        if m > f32::NEG_INFINITY { Some(m) } else { None }
    }

    /// set_r50: the damping factor of a position's own value and of each move's Q head value (at the child's 50-move
    /// count: 0 after a pawn move or a capture, else h + 1).
    fn r50_factors(&self, pos: &Chess, codes: &[u16]) -> (f32, Vec<f32>) {
        let h = pos.halfmoves() as f32;
        let theirs = pos.board().by_color(!pos.turn());
        let pawns = pos.board().pawns();
        let k = self.r50_k;
        let f = |x: f32| (1.0 - x / k).max(0.0);
        let fq = codes.iter().map(|&code| {
            let from = Square::new((code & 63) as u32);
            let to = Square::new(((code >> 6) & 63) as u32);
            // zeroing: a pawn move (en passant included) or a capture (Chess960 castling names our own rook)
            if pawns.contains(from) || theirs.contains(to) { 1.0 } else { f(h + 1.0) }
        }).collect();
        (f(h), fq)
    }

    /// set_defer: may the child behind edge e of node be visited first without an evaluation? Its move is quiet (no
    /// capture or promotion; check is tested on the child by the caller) and its Q head value is more than defer_delta
    /// below the best one at node.
    fn defer_ok(&self, node: u32, e: u32) -> bool {
        let n = &self.nodes[node as usize];
        let ed = &self.edges[e as usize];
        let mut qb = f32::NEG_INFINITY;
        for k in n.edge_start..n.edge_start + n.edge_len {
            qb = qb.max(self.edges[k as usize].q0);
        }
        if !(ed.q0 < qb - self.defer_delta) {
            return false;
        }
        match decode(&n.pos, ed.code) {
            Some(m) => !(m.is_capture() || m.is_promotion()),
            None => false,
        }
    }

    /// Backup weight of a node's value: 1 without set_weights; else wtab[0] for anchors and
    /// terminal nodes, wtab[min(ply, last)] for a world-model node ply steps from its anchor.
    fn wt(&self, id: u32) -> f32 {
        let n = &self.nodes[id as usize];
        let u = if self.uw_on { n.uw } else { 1.0 };
        if self.wtab.is_empty() {
            return u;
        }
        u * (if n.anchor || n.terminal != T_NONE { self.wtab[0] } else { self.wtab[(n.ply as usize).min(self.wtab.len() - 1)] })
    }

    /// Backups carry weights (set_weights or set_uw): Q = w / ws instead of w / n.
    fn wtd(&self) -> bool {
        !self.wtab.is_empty() || self.uw_on
    }
}

#[pymethods]
impl Tree {
    /// fen: the root position; hist: FENs of earlier positions since the last irreversible
    /// move (oldest first), for repetition detection.
    #[new]
    #[pyo3(signature = (fen, hist=None))]
    fn new(fen: &str, hist: Option<Vec<String>>) -> PyResult<Self> {
        let pos = parse(fen)?;
        let mut root_hist = Vec::new();
        let mut root_hist_keys = Vec::new();
        for f in hist.unwrap_or_default() {
            let hp = parse(&f)?;
            root_hist.push(hash(&hp));
            root_hist_keys.push(board_key(&hp));
        }
        let mut root = new_node(pos, NONE, 0, root_hist.len() as u32);
        root.legal = root.pos.legal_moves().iter().map(move_code).collect();
        root.anchor = true;
        Ok(Tree { nodes: vec![root], edges: Vec::new(), root_hist, root_hist_keys, batch: Vec::new(), deferred: Vec::new(), vloss: 1.0,
                  ground: Vec::new(), wtab: Vec::new(), vmean: false, uw_on: false, tb_pieces: 0, tb_hits: 0,
                  rep_rule: 0, rep_undrawn: 0, cg_base: 1.0, cg_factor: 0.0, collide: 0, collisions: 0,
                  contempt: 0.0, fpu_lc0: -1.0, pess: 0.0, defer_delta: -1.0, defer_depth: 2, defer_cap: 1.0, qonly: 0, r50_k: 0.0,
                  proven_on: false, mcgs_on: false, mcgs_hits: 0, mcgs_qhits: 0, tt: HashMap::new(),
                  cached_batch: Vec::new(), miss_batch: Vec::new(),
                  prover_queued: HashSet::new(),
                  scout_queued: HashSet::new(),
                  scout_boosted: HashSet::new() })
    }

    /// Probe the tables syzygy_open opened at every new node with at most max_pieces pieces
    /// (capped at what the tables cover; 0 = off). Nodes already in the tree keep their status,
    /// so call it before the first select (and again on a reused tree). -> the cap in force.
    fn set_tb(&mut self, max_pieces: u8) -> PyResult<u8> {
        if max_pieces > 0 && tb().is_none() {
            return Err(PyValueError::new_err("set_tb: call gmcore.syzygy_open first"));
        }
        self.tb_pieces = tb().map_or(0, |t| max_pieces.min(t.max_pieces().min(255) as u8));
        Ok(self.tb_pieces)
    }

    /// Nodes resolved by a tablebase probe in this tree (reroot keeps the count).
    fn tb_hits(&self) -> u64 {
        self.tb_hits
    }

    /// The repetition rule (see repeated): 0 = python-chess, 1 = Lc0's, 2 = Stockfish's. Set it
    /// on a fresh tree before the first select; a reused tree keeps its rule (setting the same
    /// one again is a no-op). -> the rule in force.
    fn set_rep_rule(&mut self, rule: u8) -> PyResult<u8> {
        if rule > 2 {
            return Err(PyValueError::new_err("set_rep_rule: 0, 1 or 2"));
        }
        if rule != self.rep_rule && self.nodes.len() > 1 {
            return Err(PyValueError::new_err("set_rep_rule: before the first select only"));
        }
        self.rep_rule = rule;
        Ok(rule)
    }

    /// (repetition draws in the tree now, repetition draws reroot has turned back into
    /// plain leaves so far). For tests and diagnostics.
    fn rep_stats(&self) -> (u64, u64) {
        (self.nodes.iter().filter(|n| n.rep && n.terminal == T_DRAW).count() as u64, self.rep_undrawn)
    }

    /// Draw contempt c in value units (-1..1 scale): a draw terminal (stalemate, repetition, the 50-move
    /// rule, dead position, a tablebase draw) is worth -c to the root side and +c to the other side.
    /// 0 = off (the default). Set it before the first select; a reused tree keeps it. -> c
    fn set_contempt(&mut self, c: f32) -> PyResult<f32> {
        if !(c.is_finite() && c.abs() <= 0.5) {
            return Err(PyValueError::new_err("set_contempt: finite, |c| <= 0.5"));
        }
        if c != self.contempt && self.nodes.len() > 1 {
            return Err(PyValueError::new_err("set_contempt: before the first select only"));
        }
        self.contempt = c;
        Ok(c)
    }

    /// V11 Layered-DAG MCGS: share transposition nodes keyed on (zobrist_hash, depth, halfmoves).
    /// Strictly acyclic (depth increases +1 per edge), exact 50-move clock, path-specific repetitions.
    fn set_mcgs(&mut self, on: bool) -> PyResult<bool> {
        if on != self.mcgs_on && self.nodes.len() > 1 {
            return Err(PyValueError::new_err("set_mcgs: before the first select only"));
        }
        self.mcgs_on = on;
        Ok(on)
    }

    /// V11 MCGS diagnostics: (transposition edge hits, zero-GPU-eval instant Q backups, TT size).
    fn mcgs_stats(&self) -> (u64, u64, usize) {
        (self.mcgs_hits, self.mcgs_qhits, self.tt.len())
    }

    /// V11: update draw contempt in-place on a reused tree and rebuild edge sums without dropping the tree.
    fn set_contempt_live(&mut self, c: f32) -> PyResult<f32> {
        if !(c.is_finite() && c.abs() <= 0.5) {
            return Err(PyValueError::new_err("set_contempt_live: finite, |c| <= 0.5"));
        }
        if !self.batch.is_empty() || !self.deferred.is_empty() {
            return Err(PyValueError::new_err("set_contempt_live between batches only, nothing deferred"));
        }
        if c != self.contempt {
            self.contempt = c;
            if self.nodes.len() > 1 {
                if self.mcgs_on {
                    self.recompute_dag();
                } else {
                    self.recompute(Vec::new())?;
                }
            }
        }
        Ok(c)
    }

    /// V11 MCTS-Solver / StickyEndgames: propagate path-independent exact bounds (mate, stalemate,
    /// insufficient material, Syzygy TB) upward and use them in selection / root_bounds.
    fn set_proven(&mut self, on: bool) -> PyResult<bool> {
        if !self.batch.is_empty() || !self.deferred.is_empty() {
            return Err(PyValueError::new_err("set_proven between batches only, nothing deferred"));
        }
        self.proven_on = on;
        if on {
            for id in (0..self.nodes.len() as u32).rev() {
                if self.nodes[id as usize].expanded {
                    self.propagate_bound(id);
                }
            }
        }
        Ok(on)
    }

    /// V11: proven bounds (B_NONE=0, B_WIN=1, B_LOSS=2, B_DRAW=3 from child POV) and proven_ply
    /// of each root edge's child, in root_stats order. (Child B_LOSS => root edge is a proven WIN!)
    fn root_bounds(&self) -> (Vec<u8>, Vec<u16>) {
        let r = &self.nodes[0];
        let es = &self.edges[r.edge_start as usize..(r.edge_start + r.edge_len) as usize];
        let mut bs = Vec::with_capacity(es.len());
        let mut ps = Vec::with_capacity(es.len());
        for e in es {
            if e.child == NONE {
                bs.push(B_NONE);
                ps.push(0);
            } else {
                let cn = &self.nodes[e.child as usize];
                bs.push(cn.bound);
                ps.push(cn.proven_ply);
            }
        }
        (bs, ps)
    }

    /// V12 System 1A: True if root has any child with bound == B_LOSS (exact proven WIN for root side).
    fn root_has_proven_win(&self) -> bool {
        if !self.proven_on {
            return false;
        }
        let r = &self.nodes[0];
        if r.bound == B_WIN {
            return true;
        }
        for e in r.edge_start..r.edge_start + r.edge_len {
            let c = self.edges[e as usize].child;
            if c != NONE && self.nodes[c as usize].bound == B_LOSS {
                return true;
            }
        }
        false
    }

    /// V12 System 1A: Drain completed exact df-pn proofs from `prover` into this tree (updating
    /// `bound` + `proven_ply` + propagating upward via `propagate_bound`), then queue up to
    /// `max_targets` unproved high-priority nodes (root, top root children, hot PV nodes).
    /// Returns (applied_proofs, submitted_jobs, root_has_proven_win).
    #[pyo3(signature = (prover, max_targets=6))]
    fn sync_prover(&mut self, prover: &ProverPool, max_targets: usize) -> PyResult<(usize, usize, bool)> {
        if !self.proven_on {
            return Ok((0, 0, false));
        }
        let cur_gen = prover.current_gen();
        let results = prover.drain_results();
        let mut applied = 0usize;
        for res in results {
            if res.gen != cur_gen || !res.proven_win {
                continue;
            }
            let nid = res.node_id;
            if (nid as usize) >= self.nodes.len() {
                continue;
            }
            if self.nodes[nid as usize].hash != res.hash {
                continue;
            }
            if self.nodes[nid as usize].bound == B_WIN && self.nodes[nid as usize].proven_ply <= res.proven_ply {
                continue;
            }
            let (expanded, es, el, par) = {
                let n = &mut self.nodes[nid as usize];
                n.bound = B_WIN;
                n.proven_ply = res.proven_ply;
                (n.expanded, n.edge_start, n.edge_len, n.parent)
            };
            // If prover identified the winning first move at an expanded node (especially root),
            // materialize/mark that child as B_LOSS so root_bounds() and best_edge() pick it immediately!
            if res.best_move != 0 && expanded {
                if let Some(e) = (es..es + el).find(|&e| self.edges[e as usize].code == res.best_move) {
                    let mut cid = self.edges[e as usize].child;
                    if cid == NONE {
                        cid = self.child(nid, e, res.best_move);
                        self.edges[e as usize].child = cid;
                    }
                    let child_ply = res.proven_ply.saturating_sub(1);
                    let cn = &mut self.nodes[cid as usize];
                    if cn.bound == B_NONE || (cn.bound == B_LOSS && child_ply < cn.proven_ply) {
                        cn.bound = B_LOSS;
                        cn.proven_ply = child_ply;
                    }
                }
            }
            if par != NONE {
                self.propagate_bound(par);
            }
            applied += 1;
        }

        let mut submitted = 0usize;
        let max_q = prover.num_workers().saturating_mul(2).max(2);
        if max_targets > 0 && prover.pending_len() < max_q && !self.root_has_proven_win() {
            let mut cands: Vec<u32> = Vec::with_capacity(max_targets + 4);
            // Priority 1: root (proves forced mate / Syzygy win for us)
            if self.nodes[0].bound == B_NONE
                && self.nodes[0].terminal == T_NONE
                && !self.prover_queued.contains(&0)
            {
                cands.push(0);
            }
            // Priority 2: top 6 most-visited root children (proves opponent forced mate after our candidate move!)
            if cands.len() < max_targets {
                let r = &self.nodes[0];
                let mut rkids: Vec<(f32, u32)> = Vec::new();
                for e in r.edge_start..r.edge_start + r.edge_len {
                    let ed = &self.edges[e as usize];
                    if ed.child != NONE && ed.n >= 4.0 {
                        let c = ed.child;
                        let cn = &self.nodes[c as usize];
                        if cn.bound == B_NONE && cn.terminal == T_NONE && !self.prover_queued.contains(&c) {
                            rkids.push((ed.n, c));
                        }
                    }
                }
                rkids.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                for (_, c) in rkids.into_iter().take(6) {
                    if cands.len() >= max_targets {
                        break;
                    }
                    cands.push(c);
                }
            }
            // Priority 3: hot PV interior nodes (depth 2..=6, n >= 32)
            if cands.len() < max_targets {
                let mut cur = 0u32;
                for _depth in 0..6 {
                    let nd = &self.nodes[cur as usize];
                    if !nd.expanded || nd.edge_len == 0 {
                        break;
                    }
                    let mut best_e = NONE;
                    let mut best_n = -1.0f32;
                    for e in nd.edge_start..nd.edge_start + nd.edge_len {
                        let ed = &self.edges[e as usize];
                        if ed.child != NONE && ed.n > best_n {
                            best_n = ed.n;
                            best_e = e;
                        }
                    }
                    if best_e == NONE || best_n < 32.0 {
                        break;
                    }
                    let nxt = self.edges[best_e as usize].child;
                    let nn = &self.nodes[nxt as usize];
                    if nn.depth >= 2
                        && nn.bound == B_NONE
                        && nn.terminal == T_NONE
                        && !self.prover_queued.contains(&nxt)
                        && !cands.contains(&nxt)
                    {
                        cands.push(nxt);
                        if cands.len() >= max_targets {
                            break;
                        }
                    }
                    cur = nxt;
                }
            }
            for nid in cands {
                if prover.pending_len() >= max_q {
                    break;
                }
                let hist = self.node_rep_hist(nid);
                let nd = &self.nodes[nid as usize];
                prover.submit(ProofJob {
                    gen: cur_gen,
                    node_id: nid,
                    hash: nd.hash,
                    pos: nd.pos.clone(),
                    hist,
                    stage1_nodes: 0,
                    stage2_nodes: 0,
                });
                self.prover_queued.insert(nid);
                submitted += 1;
            }
        }
        Ok((applied, submitted, self.root_has_proven_win()))
    }

    /// V12 System 1B: Lift a single edge's prior at an expanded node `nid` to at least `target_prior`
    /// and renormalize sibling priors to sum to 1.0 (never touches n/w/ws/w2, so sums_error stays 0).
    fn boost_edge_prior(&mut self, nid: u32, mv_code: u16, target_prior: f32) -> bool {
        if self.scout_boosted.contains(&(nid, mv_code)) {
            return false;
        }
        let (expanded, es, el) = {
            let n = &self.nodes[nid as usize];
            (n.expanded, n.edge_start as usize, n.edge_len as usize)
        };
        if !expanded || el <= 1 {
            return false;
        }
        let Some(pos) = (es..es + el).find(|&e| self.edges[e].code == mv_code) else {
            return false;
        };
        let old_p = self.edges[pos].prior;
        if old_p >= target_prior {
            self.scout_boosted.insert((nid, mv_code));
            return false;
        }
        let rest_sum: f32 = (es..es + el)
            .filter(|&e| e != pos)
            .map(|e| self.edges[e].prior)
            .sum();
        let new_p = target_prior.clamp(0.05, 0.60);
        let scale = if rest_sum > 1e-9 { (1.0 - new_p) / rest_sum } else { 0.0 };
        for e in es..es + el {
            if e == pos {
                self.edges[e].prior = new_p;
            } else {
                self.edges[e].prior *= scale;
            }
        }
        self.scout_boosted.insert((nid, mv_code));
        true
    }

    /// V12 System 1B: Drain completed TacScout alerts (prior-boost refutation injections) into this
    /// tree, then queue root + top unqueued root children for async tactical scouting.
    /// Returns (applied_boosts, submitted_jobs).
    #[pyo3(signature = (scout, max_targets=6))]
    fn sync_scout(&mut self, scout: &TacScoutPool, max_targets: usize) -> PyResult<(usize, usize)> {
        let cur_gen = scout.current_gen();
        let alerts = scout.drain_alerts();
        let mut applied = 0usize;
        for al in alerts {
            if al.gen != cur_gen {
                continue;
            }
            let nid = al.node_id;
            if (nid as usize) >= self.nodes.len() || self.nodes[nid as usize].hash != al.hash {
                continue;
            }
            if self.boost_edge_prior(nid, al.move_code, al.boost_prior) {
                applied += 1;
            }
            // Optional 2nd-ply follow-up prior boost if child is already expanded
            if al.pv1 != 0 && self.nodes[nid as usize].expanded {
                let (es, el) = (self.nodes[nid as usize].edge_start, self.nodes[nid as usize].edge_len);
                if let Some(e) = (es..es + el).find(|&e| self.edges[e as usize].code == al.move_code) {
                    let cid = self.edges[e as usize].child;
                    if cid != NONE && self.nodes[cid as usize].expanded {
                        self.boost_edge_prior(cid, al.pv1, (al.boost_prior * 0.75).max(0.20));
                    }
                }
            }
        }

        let mut submitted = 0usize;
        let max_q = scout.num_workers().saturating_mul(2).max(2);
        if max_targets > 0 && scout.pending_len() < max_q {
            let mut cands: Vec<(u32, f32)> = Vec::with_capacity(max_targets + 2);
            // Priority 1: root (find hidden tactical blows WE missed!)
            if self.nodes[0].bound == B_NONE
                && self.nodes[0].terminal == T_NONE
                && !self.scout_queued.contains(&0)
            {
                let r = &self.nodes[0];
                let (mut sn, mut sw) = (0.0f32, 0.0f32);
                for e in r.edge_start..r.edge_start + r.edge_len {
                    let ed = &self.edges[e as usize];
                    sn += ed.n;
                    sw += ed.w;
                }
                let rq = if sn > 0.0 { sw / sn } else { r.value };
                cands.push((0, rq));
            }
            // Priority 2: top 6 visited root children (find hidden OPPONENT tactical refutations!)
            if cands.len() < max_targets {
                let r = &self.nodes[0];
                let mut rkids: Vec<(f32, u32, f32)> = Vec::new();
                for e in r.edge_start..r.edge_start + r.edge_len {
                    let ed = &self.edges[e as usize];
                    if ed.child != NONE && ed.n >= 8.0 {
                        let c = ed.child;
                        let cn = &self.nodes[c as usize];
                        if cn.bound == B_NONE && cn.terminal == T_NONE && !self.scout_queued.contains(&c) {
                            let den = if self.wtd() { ed.ws } else { ed.n };
                            // Child side-to-move POV Q = -parent edge Q!
                            let child_q = if den > 0.0 { -ed.w / den } else { cn.value };
                            rkids.push((ed.n, c, child_q));
                        }
                    }
                }
                rkids.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                for (_, c, cq) in rkids.into_iter().take(6) {
                    if cands.len() >= max_targets {
                        break;
                    }
                    cands.push((c, cq));
                }
            }
            for (nid, pq) in cands {
                if scout.pending_len() >= max_q {
                    break;
                }
                let hist = self.node_rep_hist(nid);
                let nd = &self.nodes[nid as usize];
                scout.submit(ScoutJob {
                    gen: cur_gen,
                    node_id: nid,
                    hash: nd.hash,
                    pos: nd.pos.clone(),
                    hist,
                    puct_q: pq,
                });
                self.scout_queued.insert(nid);
                submitted += 1;
            }
        }
        Ok((applied, submitted))
    }

    /// V11: for each node id, return (hist_keys: len(ids)*k*35 bytes oldest-from-current [t=0..k-1],
    /// rep_counts: len(ids) u8 clamped to 2). Zero-padded before game start.
    fn leaf_hist<'py>(&self, py: Python<'py>, ids: Vec<u32>, k: usize) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        if k == 0 || k > 32 {
            return Err(PyValueError::new_err("leaf_hist: 1 <= k <= 32"));
        }
        let mut out = vec![0u8; ids.len() * k * 35];
        let mut reps = Vec::with_capacity(ids.len());
        let hlen = self.root_hist_keys.len();
        for (i, &id) in ids.iter().enumerate() {
            let nd = self.nodes.get(id as usize).ok_or_else(|| PyValueError::new_err("leaf_hist: no such node"))?;
            let base = i * k * 35;
            // walk parents for t = 0..k-1, then root_hist_keys backwards
            let mut cur = id;
            let mut t = 0usize;
            while t < k && cur != NONE {
                let off = base + t * 35;
                out[off..off + 35].copy_from_slice(&self.nodes[cur as usize].key);
                cur = self.nodes[cur as usize].parent;
                t += 1;
            }
            let mut hi = hlen;
            while t < k && hi > 0 {
                hi -= 1;
                let off = base + t * 35;
                out[off..off + 35].copy_from_slice(&self.root_hist_keys[hi]);
                t += 1;
            }
            // repetition count within since_irrev plies
            let h = nd.hash;
            let mut rem = nd.since_irrev;
            let mut p = nd.parent;
            let mut cnt = 0u8;
            while rem > 0 {
                if p == NONE {
                    let back = rem as usize;
                    let n = self.root_hist.len();
                    for &x in &self.root_hist[n.saturating_sub(back)..] {
                        if x == h {
                            cnt = cnt.saturating_add(1);
                        }
                    }
                    break;
                }
                if self.nodes[p as usize].hash == h {
                    cnt = cnt.saturating_add(1);
                }
                p = self.nodes[p as usize].parent;
                rem -= 1;
            }
            reps.push(cnt.min(2));
        }
        Ok((PyBytes::new(py, &out), PyBytes::new(py, &reps)))
    }

    /// Lc0's cpuct growth, cpuct + factor x ln((N + base) / base) with N the node's visits (Lc0:
    /// base 38739, factor 3.894); factor 0 = off, constant cpuct. Any time (a reused tree keeps
    /// it). -> (base, factor)
    fn set_cpuct_growth(&mut self, base: f32, factor: f32) -> PyResult<(f32, f32)> {
        if !(base > 0.0 && base.is_finite() && factor >= 0.0 && factor.is_finite()) {
            return Err(PyValueError::new_err("set_cpuct_growth: base > 0 and factor >= 0, finite"));
        }
        self.cg_base = base;
        self.cg_factor = factor;
        Ok((base, factor))
    }

    /// 1 = Lc0's collision rule: a selection that reached a leaf another selection of the same
    /// batch evaluates is withdrawn at expand() (its virtual loss comes off its path, nothing is
    /// backed up); 0 = default (backed up with that leaf's value). Selections waiting on a
    /// deferred leaf are unaffected. Between batches only. -> the mode
    fn set_collide(&mut self, mode: u8) -> PyResult<u8> {
        if mode > 1 {
            return Err(PyValueError::new_err("set_collide: 0 or 1"));
        }
        if !self.batch.is_empty() {
            return Err(PyValueError::new_err("set_collide between batches only"));
        }
        self.collide = mode;
        Ok(mode)
    }

    /// Lc0's FPU reduction (FpuStrategy "reduction", also at the root): an unvisited move's Q = the node's
    /// live Q for its side to move - value x sqrt(sum of the priors of its visited moves), computed at each
    /// selection, instead of the edge's q0. A move counts as visited once a backup reached it. The node's live
    /// Q is -(its parent edge's mean); the root's is the mean over its edges (its own value with no visits
    /// yet). Lc0: 0.33. Meant with set_vmean (Lc0's in-flight visits leave Q alone): under virtual loss the live
    /// Q also carries the in-flight losses on the path. < 0 = off (the default). Between batches only (a reused
    /// tree keeps it). -> the value
    fn set_fpu_lc0(&mut self, value: f32) -> PyResult<f32> {
        if !value.is_finite() {
            return Err(PyValueError::new_err("set_fpu_lc0: finite"));
        }
        if !self.batch.is_empty() {
            return Err(PyValueError::new_err("set_fpu_lc0 between batches only"));
        }
        self.fpu_lc0 = if value >= 0.0 { value } else { -1.0 };
        Ok(self.fpu_lc0)
    }

    /// Defender-pessimistic selection (V10 A2): at the nodes where the root's side is to move (even depth below the
    /// current root), a visited move's Q in the selection formula becomes (1 - pess) q + pess (-m), m = the
    /// highest mean Q, for the opponent, among the child's visited replies (none visited, or the child terminal or
    /// unexpanded: q as is). The statistics are unchanged; only selection reads it. 0 = off (the default);
    /// 0 <= pess <= 1; between batches only (a reused tree keeps it). -> the value
    fn set_pess(&mut self, value: f32) -> PyResult<f32> {
        if !(value.is_finite() && (0.0..=1.0).contains(&value)) {
            return Err(PyValueError::new_err("set_pess: 0 <= value <= 1"));
        }
        if !self.batch.is_empty() {
            return Err(PyValueError::new_err("set_pess between batches only"));
        }
        self.pess = value;
        Ok(value)
    }

    /// D2 deferred child evaluation (see the struct): delta < 0 turns it off. min_depth >= 1 (2 = the root's children
    /// always evaluate), 0 <= cap <= 16. Not with set_weights or set_ground (their sums assume every backup carries
    /// the node's own value).
    #[pyo3(signature = (delta, min_depth=2, cap=1.0))]
    fn set_defer(&mut self, delta: f32, min_depth: u16, cap: f32) -> PyResult<(f32, u16, f32)> {
        if !delta.is_finite() || delta > 2.0 || !cap.is_finite() || !(0.0..=16.0).contains(&cap) || min_depth < 1 {
            return Err(PyValueError::new_err("set_defer: finite delta <= 2, 0 <= cap <= 16, min_depth >= 1"));
        }
        if !self.batch.is_empty() {
            return Err(PyValueError::new_err("set_defer between batches only"));
        }
        if delta >= 0.0 && (self.wtd() || !self.ground.is_empty()) {
            return Err(PyValueError::new_err("set_defer: not with set_weights / set_ground"));
        }
        self.defer_delta = delta;
        self.defer_depth = min_depth;
        self.defer_cap = cap;
        Ok((delta, min_depth, cap))
    }

    /// 50-move damping (see the struct): k = 0 turns it off, else 50 <= k <= 1000. Before the first select only (a
    /// reused tree keeps its value: setting the same one again is a no-op); not with set_ground.
    fn set_r50(&mut self, k: f32) -> PyResult<f32> {
        if !(k == 0.0 || (k.is_finite() && (50.0..=1000.0).contains(&k))) {
            return Err(PyValueError::new_err("set_r50: 0 or 50 <= k <= 1000"));
        }
        if k != self.r50_k && self.nodes.len() > 1 {
            return Err(PyValueError::new_err("set_r50: before the first select only"));
        }
        if k > 0.0 && !self.ground.is_empty() {
            return Err(PyValueError::new_err("set_r50: not with set_ground"));
        }
        let was = self.r50_k;
        self.r50_k = k;
        // a fresh tree whose root was expanded before this call: damp the root as fill() would have
        if was == 0.0 && k > 0.0 && self.nodes.len() == 1 && self.nodes[0].expanded {
            let (es, el) = (self.nodes[0].edge_start as usize, self.nodes[0].edge_len as usize);
            let codes: Vec<u16> = self.edges[es..es + el].iter().map(|e| e.code).collect();
            let (fnode, fq) = self.r50_factors(&self.nodes[0].pos, &codes);
            for (j, e) in self.edges[es..es + el].iter_mut().enumerate() {
                e.q0 *= fq[j];
            }
            self.nodes[0].value *= fnode;
        }
        Ok(k)
    }

    /// Selections backed up without an evaluation by set_defer so far (reroot keeps the count).
    fn qonly_count(&self) -> u64 {
        self.qonly
    }

    /// Selections withdrawn as collisions so far (reroot keeps the count).
    fn collisions(&self) -> u64 {
        self.collisions
    }

    fn __len__(&self) -> usize {
        self.nodes.len()
    }

    /// Legal move codes at the root (order = order of the priors expand_root expects).
    fn root_legal(&self) -> Vec<u16> {
        self.nodes[0].legal.clone()
    }

    fn root_key<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.nodes[0].key)
    }

    fn expand_root(&mut self, prior: Vec<f32>, q0: Vec<f32>, slot: i32) -> PyResult<()> {
        self.fill(0, &prior, &q0, slot, 0.0)
    }

    /// Select up to n leaves (virtual loss spreads them). Returns, for the leaves that need a
    /// network evaluation: ids (u32), anchor flags (u8), parent slots (i32), plies (u16), board
    /// keys and parent keys (35 bytes each), in-check flags (u8), legal codes (u16, flat) and
    /// counts (u16). Terminal and duplicate leaves are resolved inside the tree at expand().
    /// max_ply: a leaf whose world-model state would be more than max_ply steps from its
    /// anchor becomes an anchor itself (world-model error grows with those steps).
    /// hot_min / hot_frac: a leaf whose parent has at least max(hot_min, hot_frac x root visits)
    /// visits becomes an anchor: the evaluator scores the region the search leans on hardest,
    /// the world model the rest (both infinite = off).
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    #[pyo3(signature = (n, cpuct, vloss, anchor_depth, max_ply=u16::MAX, hot_min=f32::INFINITY, hot_frac=f32::INFINITY))]
    fn select<'py>(&mut self, py: Python<'py>, n: usize, cpuct: f32, vloss: f32, anchor_depth: u16, max_ply: u16,
                   hot_min: f32, hot_frac: f32)
        -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>,
                     Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>,
                     Bound<'py, PyBytes>)> {
        if !self.nodes[0].expanded {
            return Err(PyValueError::new_err("expand_root first"));
        }
        self.vloss = vloss;
        let (mut ids, mut anc, mut pslot, mut ply) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut keys, mut pkeys, mut chk, mut codes, mut counts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        // set_defer: Q-only selections do not count toward n (off: exactly n selections, bit for bit)
        let defer_on = self.defer_delta >= 0.0;
        let qmax = if defer_on { (self.defer_cap * n as f32).floor() as usize } else { 0 };
        let qhit_max = if self.mcgs_on { 2 * n } else { 0 };
        let (mut made, mut qmade, mut qhit_made) = (0usize, 0usize, 0usize);
        while made < n {
            let hot = hot_min.max(hot_frac * self.nodes[0].nsum);
            let mut node = 0u32;
            let mut path = Vec::new();
            let mut path_since = self.nodes[0].since_irrev;
            let mut qsel = false;
            loop {
                let e = self.best_edge(node, cpuct);
                // vmean on a still unvisited move carries its first-play value (Lc0's, when set)
                let fq = if self.vmean && self.fpu_lc0 >= 0.0 { self.fpu_q(node) } else { 0.0 };
                let wtd = self.wtd();
                let (qv, first_touch) = {
                    let ed = &mut self.edges[e as usize];
                    let ft = ed.n == 0.0;
                    let qv = if self.vmean {
                        let den = if wtd { ed.ws } else { ed.n };
                        if self.mcgs_on && ed.child != NONE && !ed.path_rep && ed.n > 0.0 {
                            let cn = &self.nodes[ed.child as usize];
                            if cn.expanded && cn.ws_tot > 0.0 {
                                (-cn.w_tot + ed.vl_w) / (cn.ws_tot + ed.vl_n)
                            } else if den > 0.0 { ed.w / den } else if self.fpu_lc0 >= 0.0 { fq } else { ed.q0 }
                        } else if den > 0.0 { ed.w / den } else if self.fpu_lc0 >= 0.0 { fq } else { ed.q0 }
                    } else {
                        -1.0
                    };
                    let dvw = if self.vmean { vloss * qv } else { -vloss };
                    ed.n += vloss;
                    ed.w += dvw;
                    ed.ws += vloss;
                    ed.vl_n += vloss;
                    ed.vl_w += dvw;
                    (qv, ft)
                };
                self.nodes[node as usize].nsum += vloss;
                path.push((node, e, qv));
                let mut c = self.edges[e as usize].child;
                if c == NONE {
                    let code = self.edges[e as usize].code;
                    c = self.child(node, e, code);
                    self.edges[e as usize].child = c;
                }
                if self.mcgs_on {
                    path_since = if step_irrev(&self.nodes[node as usize].pos, &self.nodes[c as usize].pos) {
                        0
                    } else {
                        path_since + 1
                    };
                    let cn = &self.nodes[c as usize];
                    if cn.terminal == T_NONE && self.repeated_along_path(&path, cn.hash, path_since) {
                        self.edges[e as usize].path_rep = true;
                        self.batch.push(Sel { path, leaf: c, kind: 4 });
                        break;
                    }
                    if first_touch && cn.expanded && cn.terminal == T_NONE && cn.ws_tot > 0.0 && qhit_made < qhit_max {
                        let sel = Sel { path, leaf: c, kind: 5 };
                        self.backup(std::slice::from_ref(&sel));
                        self.mcgs_qhits += 1;
                        qhit_made += 1;
                        qsel = true;
                        break;
                    }
                }
                let cn = &self.nodes[c as usize];
                if cn.terminal != T_NONE {
                    self.batch.push(Sel { path, leaf: c, kind: 2 });
                    break;
                }
                if !cn.expanded && defer_on && qmade < qmax && !cn.pending && cn.qcount == 0.0 && cn.vcount == 0.0
                    && cn.zcount == 0.0 && cn.depth >= self.defer_depth && !cn.check && self.defer_ok(node, e) {
                    // D2: the first visit carries the parent's Q head value of the move, backed up now
                    let sel = Sel { path, leaf: c, kind: 3 };
                    self.backup(std::slice::from_ref(&sel));
                    self.qonly += 1;
                    qmade += 1;
                    qsel = true;
                    break;
                }
                let cn = &self.nodes[c as usize];
                if !cn.expanded {
                    if cn.pending {
                        self.batch.push(Sel { path, leaf: c, kind: 1 });
                        break;
                    }
                    let parent = &self.nodes[node as usize];
                    let is_anchor = cn.depth <= anchor_depth || parent.slot < 0
                        || parent.ply >= max_ply || parent.nsum >= hot;
                    let pk = parent.key;
                    let ps = parent.slot;
                    let pp = parent.ply;
                    let legal: Vec<u16> = self.nodes[c as usize].pos.legal_moves().iter().map(move_code).collect();
                    let cn = &mut self.nodes[c as usize];
                    cn.pending = true;
                    cn.anchor = is_anchor;
                    cn.ply = if is_anchor { 0 } else { pp + 1 };
                    ids.extend_from_slice(&c.to_le_bytes());
                    anc.push(is_anchor as u8);
                    pslot.extend_from_slice(&ps.to_le_bytes());
                    ply.extend_from_slice(&cn.ply.to_le_bytes());
                    keys.extend_from_slice(&cn.key);
                    pkeys.extend_from_slice(&pk);
                    chk.push(cn.check as u8);
                    counts.extend_from_slice(&(legal.len() as u16).to_le_bytes());
                    for x in &legal {
                        codes.extend_from_slice(&x.to_le_bytes());
                    }
                    cn.legal = legal;
                    self.batch.push(Sel { path, leaf: c, kind: 0 });
                    break;
                }
                node = c;
            }
            if !qsel {
                made += 1;
            }
        }
        Ok((PyBytes::new(py, &ids), PyBytes::new(py, &anc), PyBytes::new(py, &pslot),
            PyBytes::new(py, &ply), PyBytes::new(py, &keys), PyBytes::new(py, &pkeys),
            PyBytes::new(py, &chk), PyBytes::new(py, &codes), PyBytes::new(py, &counts)))
    }

    /// Fast synchronous selection through Rust NnCache: selects until either `target_misses`
    /// unique cache misses or `max_leaves` total selections are reached. Cache hits and
    /// intra-batch duplicates stay in Rust and are expanded in `expand_cached` without ever
    /// crossing into Python. Returns (miss_keys, miss_reps, miss_codes, miss_counts, miss_hist,
    /// made, n_leaves, n_hits).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn select_cached<'py>(
        &mut self, py: Python<'py>,
        cache: &NnCache,
        target_misses: usize,
        max_leaves: usize,
        cpuct: f32,
        vloss: f32,
        hist_k: usize,
        extra_hist: &[u8],
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        usize,
        usize,
        usize,
    )> {
        if !self.nodes[0].expanded {
            return Err(PyValueError::new_err("expand_root first"));
        }
        if !self.cached_batch.is_empty() || !self.miss_batch.is_empty() || !self.batch.is_empty() {
            return Err(PyValueError::new_err("select_cached: previous batch not expanded"));
        }
        if extra_hist.len() % 35 != 0 {
            return Err(PyValueError::new_err("select_cached: extra_hist length must be multiple of 35"));
        }
        self.vloss = vloss;
        let cap_m = target_misses.min(max_leaves);
        let mut miss_keys = Vec::with_capacity(cap_m * 35);
        let mut miss_reps = Vec::with_capacity(cap_m);
        let mut miss_codes = Vec::with_capacity(cap_m * 40 * 2);
        let mut miss_counts = Vec::with_capacity(cap_m * 2);
        let mut miss_hist = if hist_k > 1 {
            Vec::with_capacity(cap_m * (hist_k - 1) * 35)
        } else {
            Vec::new()
        };
        let mut miss_seen: HashSet<[u8; 36]> = HashSet::with_capacity(cap_m * 2);
        let mut made = 0usize;
        let mut n_leaves = 0usize;
        let mut n_hits = 0usize;
        let mut n_misses = 0usize;
        let qhit_max = if self.mcgs_on { 2 * max_leaves } else { 0 };
        let mut qhit_made = 0usize;

        while made < max_leaves && n_misses < target_misses {
            let mut node = 0u32;
            let mut path = Vec::new();
            let mut path_since = self.nodes[0].since_irrev;
            let mut qsel = false;
            loop {
                let e = self.best_edge(node, cpuct);
                let fq = if self.vmean && self.fpu_lc0 >= 0.0 { self.fpu_q(node) } else { 0.0 };
                let wtd = self.wtd();
                let (qv, first_touch) = {
                    let ed = &mut self.edges[e as usize];
                    let ft = ed.n == 0.0;
                    let qv = if self.vmean {
                        let den = if wtd { ed.ws } else { ed.n };
                        if self.mcgs_on && ed.child != NONE && !ed.path_rep && ed.n > 0.0 {
                            let cn = &self.nodes[ed.child as usize];
                            if cn.expanded && cn.ws_tot > 0.0 {
                                (-cn.w_tot + ed.vl_w) / (cn.ws_tot + ed.vl_n)
                            } else if den > 0.0 { ed.w / den } else if self.fpu_lc0 >= 0.0 { fq } else { ed.q0 }
                        } else if den > 0.0 { ed.w / den } else if self.fpu_lc0 >= 0.0 { fq } else { ed.q0 }
                    } else {
                        -1.0
                    };
                    let dvw = if self.vmean { vloss * qv } else { -vloss };
                    ed.n += vloss;
                    ed.w += dvw;
                    ed.ws += vloss;
                    ed.vl_n += vloss;
                    ed.vl_w += dvw;
                    (qv, ft)
                };
                self.nodes[node as usize].nsum += vloss;
                path.push((node, e, qv));
                let mut c = self.edges[e as usize].child;
                if c == NONE {
                    let code = self.edges[e as usize].code;
                    c = self.child(node, e, code);
                    self.edges[e as usize].child = c;
                }
                if self.mcgs_on {
                    path_since = if step_irrev(&self.nodes[node as usize].pos, &self.nodes[c as usize].pos) {
                        0
                    } else {
                        path_since + 1
                    };
                    let cn = &self.nodes[c as usize];
                    if cn.terminal == T_NONE && self.repeated_along_path(&path, cn.hash, path_since) {
                        self.edges[e as usize].path_rep = true;
                        self.batch.push(Sel { path, leaf: c, kind: 4 });
                        break;
                    }
                    if first_touch && cn.expanded && cn.terminal == T_NONE && cn.ws_tot > 0.0 && qhit_made < qhit_max {
                        let sel = Sel { path, leaf: c, kind: 5 };
                        self.backup(std::slice::from_ref(&sel));
                        self.mcgs_qhits += 1;
                        qhit_made += 1;
                        qsel = true;
                        break;
                    }
                }
                let cn = &self.nodes[c as usize];
                if cn.terminal != T_NONE {
                    self.batch.push(Sel { path, leaf: c, kind: 2 });
                    break;
                }
                if !cn.expanded {
                    if cn.pending {
                        self.batch.push(Sel { path, leaf: c, kind: 1 });
                        break;
                    }
                    let rep = self.leaf_rep(c);
                    let mut k36 = [0u8; 36];
                    k36[..35].copy_from_slice(&self.nodes[c as usize].key);
                    k36[35] = rep;
                    let legal: Vec<u16> = self.nodes[c as usize].pos.legal_moves().iter().map(move_code).collect();
                    let cn = &mut self.nodes[c as usize];
                    cn.pending = true;
                    cn.anchor = true;
                    cn.ply = 0;
                    n_leaves += 1;
                    if cache.entries.contains_key(&k36) || miss_seen.contains(&k36) {
                        cn.legal = legal;
                        self.cached_batch.push((c, k36));
                        n_hits += 1;
                    } else {
                        miss_seen.insert(k36);
                        miss_keys.extend_from_slice(&cn.key);
                        miss_reps.push(rep);
                        miss_counts.extend_from_slice(&(legal.len() as u16).to_le_bytes());
                        for &x in &legal {
                            miss_codes.extend_from_slice(&x.to_le_bytes());
                        }
                        cn.legal = legal;
                        if hist_k > 1 {
                            self.write_leaf_hist(c, hist_k, extra_hist, &mut miss_hist);
                        }
                        self.miss_batch.push((c, k36));
                        n_misses += 1;
                    }
                    self.batch.push(Sel { path, leaf: c, kind: 0 });
                    break;
                }
                node = c;
            }
            if !qsel {
                made += 1;
            }
        }
        Ok((
            PyBytes::new(py, &miss_keys),
            PyBytes::new(py, &miss_reps),
            PyBytes::new(py, &miss_codes),
            PyBytes::new(py, &miss_counts),
            PyBytes::new(py, &miss_hist),
            PyBytes::new(py, &[]),
            made,
            n_leaves,
            n_hits,
        ))
    }

    /// Expand the pending leaves from the last `select_cached` call: inserts GPU miss outputs
    /// into `cache`, shapes opponent priors (`popp`) and FPU `q0 = val - fpu` directly in Rust,
    /// expands both misses and cached hits, trims `cache`, and backs up the batch.
    fn expand_cached(
        &mut self,
        cache: &mut NnCache,
        miss_priors_b: &[u8],
        miss_vals_b: &[u8],
        root_black: bool,
        popp: f32,
        fpu: f32,
    ) -> PyResult<()> {
        if miss_priors_b.len() % 4 != 0 || miss_vals_b.len() % 4 != 0 {
            return Err(PyValueError::new_err("expand_cached: byte buffers must be 4-byte aligned"));
        }
        let n_miss = self.miss_batch.len();
        if miss_vals_b.len() != n_miss * 4 {
            return Err(PyValueError::new_err("expand_cached: miss_vals length mismatch"));
        }
        let miss_batch = std::mem::take(&mut self.miss_batch);
        let cached_batch = std::mem::take(&mut self.cached_batch);
        let mut pr_off = 0usize;
        let mut pr_buf: Vec<f32> = Vec::with_capacity(64);
        for (idx, (id, k36)) in miss_batch.into_iter().enumerate() {
            let n_leg = self.nodes[id as usize].legal.len();
            let byte_end = (pr_off + n_leg) * 4;
            if byte_end > miss_priors_b.len() {
                return Err(PyValueError::new_err("expand_cached: miss_priors shorter than legal moves"));
            }
            let slice_b = &miss_priors_b[pr_off * 4..byte_end];
            let mut raw_pr = Vec::with_capacity(n_leg);
            for c in slice_b.chunks_exact(4) {
                raw_pr.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            let vb = &miss_vals_b[idx * 4..(idx + 1) * 4];
            let val = f32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]);
            let opp = ((k36[32] & 1) != 0) != root_black;
            self.fill_fpu(id, &raw_pr, val, fpu, opp, popp, &mut pr_buf)?;
            cache.insert_one(k36, raw_pr, val);
            pr_off += n_leg;
        }
        for (id, k36) in cached_batch {
            let (raw_pr, val) = cache
                .entries
                .get(&k36)
                .ok_or_else(|| PyValueError::new_err("expand_cached: missing cached key"))?;
            let opp = ((k36[32] & 1) != 0) != root_black;
            self.fill_fpu(id, raw_pr, *val, fpu, opp, popp, &mut pr_buf)?;
        }
        cache.trim();
        let batch = std::mem::take(&mut self.batch);
        let mut now = Vec::with_capacity(batch.len());
        let mut gone = Vec::new();
        for s in batch {
            if s.kind == 1 && self.collide == 1 {
                gone.push(s);
            } else {
                now.push(s);
            }
        }
        if !gone.is_empty() {
            self.withdraw(&gone);
            self.collisions += gone.len() as u64;
        }
        self.backup(&now);
        Ok(())
    }

    /// Fill the evaluated leaves of the last select() (priors and Q values flat, in the leaf
    /// and legal-move order select returned) and back up every path of the batch.
    /// defer: leaves of this batch left for a later resolve(); they and every selection of the
    /// batch that reached a still-unexpanded pending leaf keep their virtual loss and are backed
    /// up by resolve() with the leaf's value (exactly what an immediate evaluation would have
    /// backed up). Empty = nothing deferred.
    #[pyo3(signature = (ids, prior, q0, slots, values, defer=Vec::new()))]
    fn expand(&mut self, ids: Vec<u32>, prior: Vec<f32>, q0: Vec<f32>, slots: Vec<i32>, values: Vec<f32>,
              defer: Vec<u32>) -> PyResult<()> {
        for &id in &defer {
            let n = self.nodes.get(id as usize).ok_or_else(|| PyValueError::new_err("defer: no such node"))?;
            if !n.pending || n.expanded {
                return Err(PyValueError::new_err("defer: node is not a pending leaf"));
            }
        }
        let mut off = 0usize;
        for (k, &id) in ids.iter().enumerate() {
            let n = self.nodes[id as usize].legal.len();
            if off + n > prior.len() || off + n > q0.len() {
                return Err(PyValueError::new_err("priors / Q shorter than the legal moves"));
            }
            self.fill(id, &prior[off..off + n], &q0[off..off + n], slots[k], values[k])?;
            off += n;
        }
        let batch = std::mem::take(&mut self.batch);
        let mut now = Vec::with_capacity(batch.len());
        let mut gone = Vec::new();
        for s in batch {
            let leaf = &self.nodes[s.leaf as usize];
            if s.kind != 2 && s.kind != 4 && !leaf.expanded && leaf.pending {
                self.deferred.push(s);
            } else if s.kind == 1 && self.collide == 1 {
                gone.push(s);              // a collision, withdrawn (Lc0)
            } else {
                now.push(s);
            }
        }
        if !gone.is_empty() {
            self.withdraw(&gone);
            self.collisions += gone.len() as u64;
        }
        self.backup(&now);
        Ok(())
    }

    /// Fill deferred leaves (priors and Q flat in their legal-move order, as select returned
    /// them) and back up every deferred selection that reached them. -> selections backed up.
    fn resolve(&mut self, ids: Vec<u32>, prior: Vec<f32>, q0: Vec<f32>, slots: Vec<i32>, values: Vec<f32>) -> PyResult<usize> {
        let mut off = 0usize;
        for (k, &id) in ids.iter().enumerate() {
            let nd = self.nodes.get(id as usize).ok_or_else(|| PyValueError::new_err("resolve: no such node"))?;
            if !nd.pending || nd.expanded {
                return Err(PyValueError::new_err("resolve: node is not a deferred leaf"));
            }
            let n = nd.legal.len();
            if off + n > prior.len() || off + n > q0.len() {
                return Err(PyValueError::new_err("priors / Q shorter than the legal moves"));
            }
            self.fill(id, &prior[off..off + n], &q0[off..off + n], slots[k], values[k])?;
            off += n;
        }
        let all = std::mem::take(&mut self.deferred);
        let (now, keep): (Vec<Sel>, Vec<Sel>) = all.into_iter().partition(|s| self.nodes[s.leaf as usize].expanded);
        self.deferred = keep;
        let k = now.len();
        self.backup(&now);
        Ok(k)
    }

    /// Withdraw every deferred selection: its virtual loss comes off its path and its leaf is
    /// an ordinary unexpanded child again, so the tree is exactly as if those selections had
    /// never been made (a search that must stop before their evaluations land). -> count.
    fn cancel_deferred(&mut self) -> usize {
        let vl = self.vloss;
        let all = std::mem::take(&mut self.deferred);
        for s in &all {
            for &(node, e, qv) in &s.path {
                let ed = &mut self.edges[e as usize];
                let dvw = if self.vmean { vl * qv } else { -vl };
                ed.n -= vl;
                ed.w -= dvw;
                ed.ws -= vl;
                ed.vl_n -= vl;
                ed.vl_w -= dvw;
                self.nodes[node as usize].nsum -= vl;
            }
            let leaf = &mut self.nodes[s.leaf as usize];
            if !leaf.expanded {
                leaf.pending = false;
            }
        }
        all.len()
    }

    /// Selections waiting for deferred leaves, and those leaves (distinct ids).
    fn deferred_info(&self) -> (usize, Vec<u32>) {
        let mut ids: Vec<u32> = self.deferred.iter().map(|s| s.leaf).collect();
        ids.sort_unstable();
        ids.dedup();
        (self.deferred.len(), ids)
    }

    /// Root edges: (move codes, visit counts, value sums).
    fn root_stats(&self) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
        let r = &self.nodes[0];
        let es = &self.edges[r.edge_start as usize..(r.edge_start + r.edge_len) as usize];
        let wtd = self.wtd();
        let ws = es.iter().map(|e| {
            if self.mcgs_on && e.child != NONE && !e.path_rep && e.n > 0.0 {
                let cn = &self.nodes[e.child as usize];
                if cn.expanded && cn.ws_tot > 0.0 {
                    let den = if wtd { e.ws } else { e.n };
                    return (-cn.w_tot / cn.ws_tot) * den;
                }
            }
            e.w
        }).collect();
        (es.iter().map(|e| e.code).collect(), es.iter().map(|e| e.n).collect(), ws)
    }

    /// Root edges' weight sums (= visits unless set_weights) and weighted sums of squared
    /// backed-up values, in root_stats order: the weighted Q and its spread (LCB move choice).
    fn root_stats_w(&self) -> (Vec<f32>, Vec<f32>) {
        let r = &self.nodes[0];
        let es = &self.edges[r.edge_start as usize..(r.edge_start + r.edge_len) as usize];
        (es.iter().map(|e| e.ws).collect(), es.iter().map(|e| e.w2).collect())
    }

    /// Backup weights by plies from the anchor (see wt); every entry > 0; empty = off. Sums
    /// already in the tree are rebuilt in the new weights.
    fn set_weights(&mut self, tab: Vec<f32>) -> PyResult<()> {
        if tab.iter().any(|w| !(*w > 0.0) || !w.is_finite()) {
            return Err(PyValueError::new_err("set_weights: every weight must be finite and > 0"));
        }
        if !self.batch.is_empty() || !self.deferred.is_empty() {
            return Err(PyValueError::new_err("set_weights between batches only, nothing deferred"));
        }
        if self.defer_delta >= 0.0 {
            return Err(PyValueError::new_err("set_weights: not with set_defer"));
        }
        self.wtab = tab;
        self.recompute(Vec::new())
    }

    /// V10 U1: per-node backup weights on / off (see uw_on); sums already in the tree are rebuilt.
    fn set_uw(&mut self, on: bool) -> PyResult<()> {
        if !self.batch.is_empty() || !self.deferred.is_empty() {
            return Err(PyValueError::new_err("set_uw between batches only, nothing deferred"));
        }
        if on && self.defer_delta >= 0.0 {
            return Err(PyValueError::new_err("set_uw: not with set_defer"));
        }
        if on == self.uw_on {
            return Ok(());                      // unchanged (a reused tree): no rebuild
        }
        self.uw_on = on;
        self.recompute(Vec::new())
    }

    /// V10 U1: the backup weight of each listed node, set before its value is first backed up (a pending leaf of
    /// this batch, or any node no backup has carried yet); every weight finite and > 0.
    fn set_leaf_uw(&mut self, ids: Vec<u32>, w: Vec<f32>) -> PyResult<()> {
        if ids.len() != w.len() {
            return Err(PyValueError::new_err("set_leaf_uw: ids and weights differ in length"));
        }
        for (&id, &x) in ids.iter().zip(w.iter()) {
            if !(x > 0.0) || !x.is_finite() {
                return Err(PyValueError::new_err("set_leaf_uw: every weight must be finite and > 0"));
            }
            let n = self.nodes.get(id as usize).ok_or_else(|| PyValueError::new_err("set_leaf_uw: no such node"))?;
            if n.vcount != 0.0 || n.zcount != 0.0 || n.qcount != 0.0 {
                return Err(PyValueError::new_err("set_leaf_uw: the node's value is already backed up"));
            }
        }
        for (&id, &x) in ids.iter().zip(w.iter()) {
            self.nodes[id as usize].uw = x;
        }
        Ok(())
    }

    /// Virtual mean for the selections of every later batch (see Tree.vmean); off = virtual loss.
    fn set_vmean(&mut self, on: bool) -> PyResult<()> {
        if !self.batch.is_empty() || !self.deferred.is_empty() {
            return Err(PyValueError::new_err("set_vmean between batches only, nothing deferred"));
        }
        self.vmean = on;
        Ok(())
    }

    /// The k most visited expanded, non-terminal nodes (anchors included, flagged): board keys
    /// (35 bytes each), the node's own leaf value (side to move), visits, anchor flags, depths.
    /// For measuring how wrong the values the search leans on hardest are.
    #[allow(clippy::type_complexity)]
    fn heavy_nodes<'py>(&self, py: Python<'py>, k: usize)
        -> (Bound<'py, PyBytes>, Vec<f32>, Vec<f32>, Vec<bool>, Vec<u16>) {
        let mut ids: Vec<(f32, u32)> = self.nodes.iter().enumerate().skip(1)
            .filter(|(_, n)| n.expanded && n.terminal == T_NONE && n.edge_in != NONE)
            .map(|(i, n)| (self.edges[n.edge_in as usize].n, i as u32))
            .collect();
        ids.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        ids.truncate(k);
        let mut keys = Vec::with_capacity(ids.len() * 35);
        let (mut vals, mut vis, mut anc, mut dep) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &(v, i) in &ids {
            let n = &self.nodes[i as usize];
            keys.extend_from_slice(&n.key);
            vals.push(n.value); vis.push(v); anc.push(n.anchor); dep.push(n.depth);
        }
        (PyBytes::new(py, &keys), vals, vis, anc, dep)
    }

    /// The most visited line from the root (move codes), for the UCI principal variation.
    fn pv(&self, max_len: usize) -> Vec<u16> {
        let mut out = Vec::new();
        let mut node = 0u32;
        while out.len() < max_len {
            let n = &self.nodes[node as usize];
            if !n.expanded || n.edge_len == 0 {
                break;
            }
            let mut best = n.edge_start;
            for e in n.edge_start..n.edge_start + n.edge_len {
                if self.edges[e as usize].n > self.edges[best as usize].n {
                    best = e;
                }
            }
            out.push(self.edges[best as usize].code);
            node = self.edges[best as usize].child;
            if node == NONE {
                break;
            }
        }
        out
    }

    /// Rebuild every edge's visits and value sum, and every node's visit total, from the
    /// nodes' own values and backup counts. With bias empty this reproduces the incremental
    /// sums (up to float rounding); otherwise each world-model node's value (not anchors, not
    /// terminals) is corrected by bias[min(ply, len - 1)] (its measured over-estimate) first.
    /// Only between batches (no leaf pending).
    #[pyo3(signature = (bias=Vec::new()))]
    fn recompute(&mut self, bias: Vec<f32>) -> PyResult<()> {
        if !self.batch.is_empty() || !self.deferred.is_empty() {
            return Err(PyValueError::new_err("recompute between batches only, nothing deferred"));
        }
        if self.mcgs_on && bias.is_empty() {
            self.recompute_dag();
            return Ok(());
        }
        let (s, n, ws) = self.sums(&bias);
        for id in 1..self.nodes.len() {
            let e = self.nodes[id].edge_in;
            if e != NONE {
                self.edges[e as usize].w = (-s[id]) as f32;
                self.edges[e as usize].n = n[id] as f32;
                self.edges[e as usize].ws = ws[id] as f32;
            }
        }
        for id in 0..self.nodes.len() {
            let nd = &self.nodes[id];
            let own = (nd.vcount + nd.zcount + nd.qcount) as f64;
            self.nodes[id].nsum = (n[id] - own) as f32;
        }
        Ok(())
    }

    /// Largest |incremental - recomputed| over edge value sums and visits (no bias): 0 up to
    /// rounding when the backup bookkeeping is exact. For tests.
    fn sums_error(&self) -> (f64, f64) {
        let (s, n, ws) = self.sums(&[]);
        let (mut dw, mut dn) = (0f64, 0f64);
        for id in 1..self.nodes.len() {
            let e = self.nodes[id].edge_in;
            if e != NONE {
                dw = dw.max((self.edges[e as usize].w as f64 + s[id]).abs());
                dn = dn.max((self.edges[e as usize].n as f64 - n[id]).abs())
                       .max((self.edges[e as usize].ws as f64 - ws[id]).abs());
            }
        }
        (dw, dn)
    }

    /// World-model nodes (expanded, not terminal, not anchors) to re-evaluate: with max_depth
    /// set, every one at depth <= max_depth; otherwise the k most visited with at least
    /// min_visits visits. Returns (ids u32, keys 35 bytes each, in-check u8, legal codes u16
    /// flat in each node's edge order, counts u16, plies u16).
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (k, min_visits=0.0, max_depth=None))]
    fn wm_nodes<'py>(&self, py: Python<'py>, k: usize, min_visits: f32, max_depth: Option<u16>)
        -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>,
            Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        // the root (no parent edge) only by depth: after reroot it may be a world-model node
        let mut cand: Vec<(f32, u32)> = self.nodes.iter().enumerate()
            .filter(|(_, n)| n.expanded && n.terminal == T_NONE && !n.anchor)
            .filter(|(_, n)| n.edge_in != NONE || max_depth.is_some())
            .filter(|(_, n)| match max_depth { Some(d) => n.depth <= d, None => true })
            .map(|(i, n)| (if n.edge_in == NONE { n.nsum } else { self.edges[n.edge_in as usize].n }, i as u32))
            .filter(|(v, _)| max_depth.is_some() || *v >= min_visits)
            .collect();
        if max_depth.is_none() {
            cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            cand.truncate(k);
        }
        let ids: Vec<u32> = cand.iter().map(|&(_, i)| i).collect();
        self.pack_nodes(py, &ids)
    }

    /// Re-evaluate world-model nodes with the evaluator (priors and Q flat in wm_nodes' edge
    /// order, a new state slot, the new leaf value): each becomes an anchor (its future
    /// children start a fresh world-model chain). Edge visits are kept. apply=false: sums are
    /// kept too, call recompute() after; apply=true: the change of each node's own
    /// value is put into the sums above it at once, exactly (shift_value), with no rebuild, so
    /// it is safe while selections are deferred. Returns the old values.
    #[pyo3(signature = (ids, prior, q0, slots, values, apply=false, ground=false))]
    fn reanchor(&mut self, ids: Vec<u32>, prior: Vec<f32>, q0: Vec<f32>, slots: Vec<i32>, values: Vec<f32>,
                apply: bool, ground: bool) -> PyResult<Vec<f32>> {
        let mut off = 0usize;
        let mut old = Vec::with_capacity(ids.len());
        for (k, &id) in ids.iter().enumerate() {
            let (es, el) = {
                let n = &self.nodes[id as usize];
                if !n.expanded || n.terminal != T_NONE {
                    return Err(PyValueError::new_err("reanchor: node not expanded"));
                }
                (n.edge_start as usize, n.edge_len as usize)
            };
            if off + el > prior.len() || off + el > q0.len() {
                return Err(PyValueError::new_err("reanchor: priors / Q shorter than the edges"));
            }
            for j in 0..el {
                self.edges[es + j].prior = prior[off + j];
                self.edges[es + j].q0 = q0[off + j];
            }
            off += el;
            let prev = self.nodes[id as usize].value;
            if apply {
                self.shift_value(id, values[k] - prev);
            }
            if ground && apply && !self.nodes[id as usize].anchor {
                // the world model's own error here (its value without any chain correction)
                let raw = prev - self.nodes[id as usize].corr;
                self.ground_subtree(id, raw - values[k]);
            }
            let n = &mut self.nodes[id as usize];
            old.push(prev);
            n.value = values[k];
            n.corr = 0.0; n.gd = 0.0; n.gk = 0;
            n.slot = slots[k];
            n.ply = 0;
            n.anchor = true;
            n.rescored = true;
        }
        Ok(old)
    }

    /// Keep the subtree reached from the root by `codes` (the moves played since the last
    /// search) as the new tree. hist: as in Tree(), for the new root. Returns None if that
    /// position was never expanded, else the old state slots of the kept nodes in their new
    /// order (slot i of the new tree = old slot out[i], ascending): the caller compacts its pool.
    fn reroot(&mut self, codes: Vec<u16>, hist: Vec<String>) -> PyResult<Option<Vec<i32>>> {
        if !self.batch.is_empty() || !self.deferred.is_empty() || !self.cached_batch.is_empty() || !self.miss_batch.is_empty() {
            return Err(PyValueError::new_err("reroot between batches only, nothing deferred"));
        }
        // with contempt the kept statistics favour the old root's side: an odd number of moves
        // would hand them to the other side, so build a fresh tree instead
        if self.contempt != 0.0 && codes.len() % 2 == 1 {
            return Ok(None);
        }
        let mut r = 0u32;
        for &c in &codes {
            let n = &self.nodes[r as usize];
            if !n.expanded {
                return Ok(None);
            }
            let e = (n.edge_start..n.edge_start + n.edge_len).find(|&e| self.edges[e as usize].code == c);
            match e {
                Some(e) if self.edges[e as usize].child != NONE => r = self.edges[e as usize].child,
                _ => return Ok(None),
            }
        }
        if !self.nodes[r as usize].expanded || self.nodes[r as usize].terminal != T_NONE {
            return Ok(None);
        }
        let mut root_hist = Vec::new();
        let mut root_hist_keys = Vec::new();
        for f in &hist {
            let hp = parse(f)?;
            root_hist.push(hash(&hp));
            root_hist_keys.push(board_key(&hp));
        }
        // the subgraph reachable from r (deduplicated BFS for Layered-DAG MCGS)
        let mut seen = vec![false; self.nodes.len()];
        seen[r as usize] = true;
        let mut keep = vec![r];
        let mut i = 0;
        while i < keep.len() {
            let n = &self.nodes[keep[i] as usize];
            for e in n.edge_start..n.edge_start + n.edge_len {
                let c = self.edges[e as usize].child;
                if c != NONE && !seen[c as usize] {
                    seen[c as usize] = true;
                    keep.push(c);
                }
            }
            i += 1;
        }
        if self.mcgs_on {
            // Layered DAG: sort by (depth, id) so new root r (depth d0) is GUARANTEED index 0
            // even when a transposed descendant c under r was originally created with id < r!
            keep.sort_unstable_by_key(|&id| (self.nodes[id as usize].depth, id));
        } else {
            keep.sort_unstable();
        }
        assert_eq!(keep[0], r, "reroot: new root must be at index 0");
        let mut map = vec![NONE; self.nodes.len()];
        for (j, &id) in keep.iter().enumerate() {
            map[id as usize] = j as u32;
        }
        let d0 = self.nodes[r as usize].depth;
        let mut old_slots = Vec::new();
        let mut nodes = Vec::with_capacity(keep.len());
        let mut edges = Vec::new();
        let mut old_nodes: Vec<Option<Node>> = std::mem::take(&mut self.nodes).into_iter().map(Some).collect();
        for &id in &keep {
            let mut n = old_nodes[id as usize].take().expect("each node kept once");
            let es = edges.len() as u32;
            let mut cleared_rep = false;
            for e in n.edge_start..n.edge_start + n.edge_len {
                let ed = &self.edges[e as usize];
                if self.mcgs_on && ed.path_rep {
                    cleared_rep = true;
                    edges.push(Edge { code: ed.code, prior: ed.prior, q0: ed.q0, n: 0.0, w: 0.0, ws: 0.0, w2: 0.0,
                                      child: if ed.child == NONE { NONE } else { map[ed.child as usize] },
                                      vl_n: 0.0, vl_w: 0.0, path_rep: false });
                } else {
                    edges.push(Edge { code: ed.code, prior: ed.prior, q0: ed.q0, n: ed.n, w: ed.w, ws: ed.ws, w2: ed.w2,
                                      child: if ed.child == NONE { NONE } else { map[ed.child as usize] },
                                      vl_n: 0.0, vl_w: 0.0, path_rep: false });
                }
            }
            if cleared_rep {
                n.nsum = edges[es as usize..es as usize + n.edge_len as usize].iter().map(|e| e.n).sum();
            }
            n.edge_start = es;
            n.depth -= d0;
            n.parents.clear();
            if id == r {
                n.parent = NONE;
                n.edge_in = NONE;
                n.since_irrev = root_hist.len() as u32;    // as Tree::new sets it
            } else {
                n.parent = if n.parent != NONE { map[n.parent as usize] } else { NONE };
                n.edge_in = NONE;
            }
            nodes.push(n);
        }
        // new state slots in increasing order of the old ones (old_slots sorted, so out[i] >= i):
        // the caller can then compact its pool in place, front to back, in chunks
        let mut with_slot: Vec<usize> = (0..nodes.len()).filter(|&j| nodes[j].slot >= 0).collect();
        with_slot.sort_by_key(|&j| nodes[j].slot);
        for (i, &j) in with_slot.iter().enumerate() {
            old_slots.push(nodes[j].slot);
            nodes[j].slot = i as i32;
        }
        // edge_in & DAG parents: rebuild from kept edges (ascending depth order -> p < c always)
        for p in 0..nodes.len() {
            let (es, el) = (nodes[p].edge_start, nodes[p].edge_len);
            for e in es..es + el {
                let c = edges[e as usize].child;
                if c != NONE {
                    let irrev = if self.mcgs_on && c != 0 {
                        step_irrev(&nodes[p].pos, &nodes[c as usize].pos)
                    } else {
                        false
                    };
                    let psince = nodes[p].since_irrev;
                    let cn = &mut nodes[c as usize];
                    if cn.parent == NONE && c != 0 {
                        cn.parent = p as u32;
                    }
                    if cn.edge_in == NONE || cn.parent == p as u32 {
                        cn.edge_in = e;
                    }
                    if self.mcgs_on && c != 0 && cn.parent == p as u32 {
                        cn.since_irrev = if irrev { 0 } else { psince + 1 };
                    }
                    if self.mcgs_on && cn.parent != p as u32 && !cn.parents.contains(&(p as u32)) {
                        cn.parents.push(p as u32);
                    }
                }
            }
        }
        self.tt.clear();
        if self.mcgs_on {
            for (j, nd) in nodes.iter().enumerate() {
                if j > 0 && nd.terminal == T_NONE && !nd.rep {
                    let hm = nd.pos.halfmoves().min(255) as u8;
                    self.tt.insert((nd.hash, nd.depth, hm), j as u32);
                }
            }
        }
        self.nodes = nodes;
        self.edges = edges;
        self.root_hist = root_hist;
        self.root_hist_keys = root_hist_keys;
        self.prover_queued.clear();
        self.scout_queued.clear();
        self.scout_boosted.clear();
        // a repetition draw whose earlier occurrence was inside the tree may now lie at or
        // before the new root, where (rule 2 at the root, both rules before it) it needs a third
        // occurrence. Never the reverse: the history only gains positions that were in the tree
        if self.rep_rule > 0 && !self.mcgs_on {
            for id in 1..self.nodes.len() as u32 {
                if self.nodes[id as usize].rep && !self.repeated(id) {
                    self.undraw(id);
                }
            }
        }
        Ok(Some(old_slots))
    }

    /// The world-model nodes (expanded, not terminal, not anchors) on the lines the move choice
    /// rests on, for re-evaluation: for each of the k_root most visited root moves, the
    /// most-visited line below it, and the most-visited line below each of the `replies` most
    /// visited replies to it, each at most max_len plies from the root. Same format as
    /// wm_nodes; each node once.
    #[allow(clippy::type_complexity)]
    fn line_nodes<'py>(&self, py: Python<'py>, k_root: usize, replies: usize, max_len: u16)
        -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>,
            Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        let mut want: Vec<u32> = Vec::new();
        for c in self.top_children(0, k_root) {
            want.extend(self.pv_from(c, max_len));
            for r in self.top_children(c, replies) {
                want.extend(self.pv_from(r, max_len));
            }
        }
        let mut seen = std::collections::HashSet::new();
        want.retain(|&i| {
            let n = &self.nodes[i as usize];
            n.expanded && n.terminal == T_NONE && !n.anchor && seen.insert(i)
        });
        self.pack_nodes(py, &want)
    }

    /// 35-byte board keys of the given nodes, concatenated. For diagnostics and data.
    fn node_keys<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
        let mut out = Vec::with_capacity(ids.len() * 35);
        for &i in &ids {
            let n = self.nodes.get(i as usize).ok_or_else(|| PyValueError::new_err("no such node"))?;
            out.extend_from_slice(&n.key);
        }
        Ok(PyBytes::new(py, &out))
    }

    /// Per node (id order): parent id (u32::MAX for the root), the move code of its parent
    /// edge (0 for the root), expanded and terminal flags. With node_table, the whole tree.
    fn links(&self) -> (Vec<u32>, Vec<u16>, Vec<bool>, Vec<u8>) {
        let mut p = Vec::with_capacity(self.nodes.len());
        let mut c = Vec::with_capacity(self.nodes.len());
        let mut x = Vec::with_capacity(self.nodes.len());
        let mut t = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            p.push(n.parent);
            c.push(if n.edge_in == NONE { 0 } else { self.edges[n.edge_in as usize].code });
            x.push(n.expanded);
            t.push(n.terminal);
        }
        (p, c, x, t)
    }

    /// FEN of a node's position.
    fn node_fen(&self, id: u32) -> PyResult<String> {
        let n = self.nodes.get(id as usize).ok_or_else(|| PyValueError::new_err("no such node"))?;
        Ok(shakmaty::fen::Fen::from_position(n.pos.clone(), EnPassantMode::Legal).to_string())
    }

    /// Per node (id order): (depth, ply, anchor, visits through its parent edge, own value).
    /// For tests and diagnostics.
    fn node_table(&self) -> (Vec<u16>, Vec<u16>, Vec<bool>, Vec<f32>, Vec<f32>) {
        let mut d = Vec::new(); let mut p = Vec::new(); let mut a = Vec::new();
        let mut v = Vec::new(); let mut x = Vec::new();
        for n in &self.nodes {
            d.push(n.depth); p.push(n.ply); a.push(n.anchor);
            v.push(if n.edge_in == NONE { n.nsum } else { self.edges[n.edge_in as usize].n });
            x.push(n.value);
        }
        (d, p, a, v, x)
    }

    /// Every node's parent edge, in id (= creation) order: visits, value sum (the parent mover's
    /// view: the node's own Q is -w/n), weighted sum of squared backed-up values, the edge's Q
    /// estimate q0 and prior; the root: (nsum, 0, 0, 0, 1). With node_table / links / node_keys,
    /// enough to dump the whole tree. Read only.
    #[allow(clippy::type_complexity)]
    fn edge_table(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let k = self.nodes.len();
        let (mut n, mut w, mut w2, mut q0, mut p) =
            (Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k));
        for nd in &self.nodes {
            if nd.edge_in == NONE {
                n.push(nd.nsum); w.push(0.0); w2.push(0.0); q0.push(0.0); p.push(1.0);
            } else {
                let e = &self.edges[nd.edge_in as usize];
                n.push(e.n); w.push(e.w); w2.push(e.w2); q0.push(e.q0); p.push(e.prior);
            }
        }
        (n, w, w2, q0, p)
    }

    fn root_fen(&self) -> String {
        shakmaty::fen::Fen::from_position(self.nodes[0].pos.clone(), EnPassantMode::Legal).to_string()
    }

    /// Grounding table: beta[k] for k plies below a re-anchored node (beta[0] unused; k past
    /// the end uses the last entry). Empty turns grounding off.
    fn set_ground(&mut self, beta: Vec<f32>) {
        self.ground = beta;
    }

    /// Per node (id order): world-model chain correction (corr, k plies from the re-anchored
    /// ancestor it came from; 0 = none). For tests and diagnostics.
    fn node_ground(&self) -> (Vec<f32>, Vec<u16>) {
        (self.nodes.iter().map(|n| n.corr).collect(), self.nodes.iter().map(|n| n.gk).collect())
    }

    /// Per node (id order): visits and value sum of its parent edge, in the parent mover's
    /// view (the node's own Q is -w/n); the root: (nsum, 0). For diagnostics.
    fn node_edge_sums(&self) -> (Vec<f32>, Vec<f32>) {
        let mut n = Vec::with_capacity(self.nodes.len());
        let mut w = Vec::with_capacity(self.nodes.len());
        for nd in &self.nodes {
            if nd.edge_in == NONE {
                n.push(nd.nsum); w.push(0.0);
            } else {
                let e = &self.edges[nd.edge_in as usize];
                n.push(e.n); w.push(e.w);
            }
        }
        (n, w)
    }

    /// V10 A3 (puct_rs --cascade): the expanded, non-terminal nodes at depth <= max_depth or with >= min_visits visits
    /// through their parent edge, the root always, in id order, packed as wm_nodes (ids, keys, in-check, edge codes,
    /// counts, plies). A walk from the root that never enters a child below both bounds (a node has no more visits than
    /// its parent edge), so it costs the nodes found, not the tree. Read only; between batches.
    #[allow(clippy::type_complexity)]
    fn casc_nodes<'py>(&self, py: Python<'py>, min_visits: f32, max_depth: u16)
        -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>,
            Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        let mut out: Vec<u32> = Vec::new();
        let mut stack: Vec<u32> = if self.nodes.is_empty() { Vec::new() } else { vec![0] };
        while let Some(id) = stack.pop() {
            let n = &self.nodes[id as usize];
            if !n.expanded || n.terminal != T_NONE {
                continue;
            }
            out.push(id);
            for e in n.edge_start..n.edge_start + n.edge_len {
                let ed = &self.edges[e as usize];
                if ed.child != NONE && (n.depth + 1 <= max_depth || ed.n >= min_visits) {
                    stack.push(ed.child);
                }
            }
        }
        out.sort_unstable();
        self.pack_nodes(py, &out)
    }

    /// An expanded node's edges: (move codes, priors, Q estimates q0, visits, value sums).
    /// For diagnostics.
    fn node_edges(&self, id: u32) -> PyResult<(Vec<u16>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let nd = self.nodes.get(id as usize).ok_or_else(|| PyValueError::new_err("no such node"))?;
        let (s, l) = (nd.edge_start as usize, nd.edge_len as usize);
        let es = if nd.expanded { &self.edges[s..s + l] } else { &self.edges[0..0] };
        Ok((es.iter().map(|e| e.code).collect(), es.iter().map(|e| e.prior).collect(),
            es.iter().map(|e| e.q0).collect(), es.iter().map(|e| e.n).collect(),
            es.iter().map(|e| e.w).collect()))
    }
}

impl Tree {
    /// Expanded nodes -> (ids u32, keys 35 bytes each, in-check u8, edge codes u16 flat in
    /// each node's edge order, counts u16, plies u16), the format _reanchor reads.
    #[allow(clippy::type_complexity)]
    fn pack_nodes<'py>(&self, py: Python<'py>, sel: &[u32])
        -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>,
            Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        let (mut ids, mut keys, mut chk, mut codes, mut counts, mut ply) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &i in sel {
            let n = &self.nodes[i as usize];
            ids.extend_from_slice(&i.to_le_bytes());
            keys.extend_from_slice(&n.key);
            chk.push(n.check as u8);
            for e in n.edge_start..n.edge_start + n.edge_len {
                codes.extend_from_slice(&self.edges[e as usize].code.to_le_bytes());
            }
            counts.extend_from_slice(&(n.edge_len as u16).to_le_bytes());
            ply.extend_from_slice(&n.ply.to_le_bytes());
        }
        (PyBytes::new(py, &ids), PyBytes::new(py, &keys), PyBytes::new(py, &chk),
         PyBytes::new(py, &codes), PyBytes::new(py, &counts), PyBytes::new(py, &ply))
    }

    /// The k most visited children (that exist) of an expanded node, most visited first.
    fn top_children(&self, id: u32, k: usize) -> Vec<u32> {
        let n = &self.nodes[id as usize];
        if !n.expanded {
            return Vec::new();
        }
        let mut es: Vec<(f32, u32)> = (n.edge_start..n.edge_start + n.edge_len)
            .filter(|&e| self.edges[e as usize].child != NONE && self.edges[e as usize].n > 0.0)
            .map(|e| (self.edges[e as usize].n, self.edges[e as usize].child))
            .collect();
        es.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        es.into_iter().take(k).map(|(_, c)| c).collect()
    }

    /// The node and its most-visited descendants, down to depth max_len (tree depth).
    fn pv_from(&self, id: u32, max_len: u16) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = id;
        loop {
            let n = &self.nodes[cur as usize];
            if n.depth > max_len {
                break;
            }
            out.push(cur);
            match self.top_children(cur, 1).first() {
                Some(&c) => cur = c,
                None => break,
            }
        }
        out
    }

    /// Take the selections' virtual loss off their paths, nothing backed up (as cancel_deferred
    /// does for deferred ones; these leaves are expanded already).
    fn withdraw(&mut self, sels: &[Sel]) {
        let vl = self.vloss;
        for s in sels {
            for &(node, e, qv) in &s.path {
                let ed = &mut self.edges[e as usize];
                let dvw = if self.vmean { vl * qv } else { -vl };
                ed.n -= vl;
                ed.w -= dvw;
                ed.ws -= vl;
                ed.vl_n -= vl;
                ed.vl_w -= dvw;
                self.nodes[node as usize].nsum -= vl;
            }
        }
    }

    /// Negamax backup of finished selections (virtual loss removed): a terminal leaf backs up
    /// its exact value, an expanded leaf its own value, anything else 0 (counted in zcount).
    fn backup(&mut self, sels: &[Sel]) {
        let vl = self.vloss;
        let (weighted, vmean, mcgs) = (self.wtd(), self.vmean, self.mcgs_on);
        for s in sels {
            let mut v;
            let wt = self.wt(s.leaf);
            if s.kind == 3 {
                // set_defer: the parent's Q head value of the move (the mover's side) is the leaf's value negated
                v = -self.edges[s.path.last().expect("a Q-only selection has a path").1 as usize].q0;
                let nd = &mut self.nodes[s.leaf as usize];
                nd.qcount += 1.0;
                nd.qsum += v;
                if mcgs {
                    nd.n_tot += 1.0;
                    nd.ws_tot += wt;
                    nd.w_tot += wt * v;
                }
            } else if s.kind == 4 {
                // MCGS path-specific repetition draw (shared node is not mutated)
                let d = self.nodes[s.leaf as usize].depth;
                v = if self.contempt != 0.0 {
                    if d % 2 == 0 { -self.contempt } else { self.contempt }
                } else {
                    0.0
                };
            } else if s.kind == 5 {
                // MCGS zero-GPU-eval instant TT-hit backup: import shared child's current refined Q
                let leaf = &self.nodes[s.leaf as usize];
                v = if leaf.ws_tot > 0.0 { leaf.w_tot / leaf.ws_tot } else { leaf.value };
            } else {
                let leaf = &self.nodes[s.leaf as usize];
                v = match s.kind {
                    2 => self.tv(leaf),
                    _ => if leaf.expanded { leaf.value } else { 0.0 },
                };
                if s.kind == 2 || leaf.expanded {
                    let nd = &mut self.nodes[s.leaf as usize];
                    nd.vcount += 1.0;
                    if mcgs {
                        nd.n_tot += 1.0;
                        nd.ws_tot += wt;
                        nd.w_tot += wt * v;
                    }
                } else {
                    self.nodes[s.leaf as usize].zcount += 1.0;      // backed up 0, not its value
                }
            }
            for &(node, e, qv) in s.path.iter().rev() {
                v = -v;
                let ed = &mut self.edges[e as usize];
                let dvw = if vmean { vl * qv } else { -vl };
                ed.n += 1.0 - vl;
                ed.vl_n -= vl;
                ed.vl_w -= dvw;
                if weighted || vmean {
                    // the selection's virtual term comes off (vl at -1, or vl at the mean qv)
                    // and the value goes in with the leaf's weight
                    let undo = if vmean { -vl * qv } else { vl };
                    ed.w += wt * v + undo;
                    ed.ws += wt - vl;
                } else {
                    ed.w += v + vl;
                    ed.ws += 1.0 - vl;
                }
                ed.w2 += wt * v * v;
                let pn = &mut self.nodes[node as usize];
                pn.nsum += 1.0 - vl;
                if mcgs {
                    pn.n_tot += 1.0;
                    pn.ws_tot += wt;
                    pn.w_tot += wt * v;
                }
            }
        }
    }

    /// Bottom-up topological value rebuild for Layered-DAG MCGS (e.g. after set_contempt_live).
    fn recompute_dag(&mut self) {
        let mut order: Vec<usize> = (0..self.nodes.len()).collect();
        order.sort_by(|&a, &b| self.nodes[b].depth.cmp(&self.nodes[a].depth));
        let weighted = self.wtd();
        for id in order {
            let (term, val, vcnt, es, el, expanded, depth) = {
                let nd = &self.nodes[id];
                (nd.terminal, nd.value, nd.vcount, nd.edge_start, nd.edge_len, nd.expanded, nd.depth)
            };
            if term != T_NONE {
                let tv = self.tv(&self.nodes[id]);
                let nd = &mut self.nodes[id];
                nd.w_tot = nd.ws_tot * tv;
                continue;
            }
            let own_w = if weighted { vcnt * self.wt(id as u32) } else { vcnt };
            let mut sum_w = (own_w as f64) * (val as f64);
            let mut sum_ws = own_w as f64;
            if expanded {
                for e in es..es + el {
                    let ed = &self.edges[e as usize];
                    let ews = if weighted { ed.ws } else { ed.n };
                    if ews <= 0.0 || ed.child == NONE {
                        continue;
                    }
                    let q_edge = if ed.path_rep {
                        if self.contempt != 0.0 {
                            if depth % 2 == 0 { -self.contempt } else { self.contempt }
                        } else {
                            0.0
                        }
                    } else {
                        let cn = &self.nodes[ed.child as usize];
                        if cn.ws_tot > 0.0 { -cn.w_tot / cn.ws_tot } else { -cn.value }
                    };
                    self.edges[e as usize].w = (ews as f64 * q_edge as f64) as f32;
                    sum_w += (ews as f64) * (q_edge as f64);
                    sum_ws += ews as f64;
                }
            }
            if sum_ws > 0.0 {
                let nd = &mut self.nodes[id];
                nd.w_tot = (sum_w / sum_ws * nd.ws_tot as f64) as f32;
            }
        }
    }

    /// A node's own value moved by delta: correct the sums of every edge above it exactly.
    /// The node's value entered the sums vcount times (backups that carried it), on its
    /// parent edge with the parent mover's sign, and alternating sign further up.
    fn shift_value(&mut self, id: u32, delta: f32) {
        let mut d = -(self.nodes[id as usize].vcount as f64) * delta as f64;
        if self.wtd() {
            d *= self.wt(id) as f64;
        }
        if d == 0.0 {
            return;
        }
        let mut cur = id;
        while self.nodes[cur as usize].edge_in != NONE {
            let e = self.nodes[cur as usize].edge_in as usize;
            self.edges[e].w = (self.edges[e].w as f64 + d) as f32;
            d = -d;
            cur = self.nodes[cur as usize].parent;
        }
    }

    /// A terminal node's exact value for its side to move, with draw contempt (set_contempt).
    fn tv(&self, nd: &Node) -> f32 {
        if self.contempt != 0.0 && (nd.terminal == T_DRAW || nd.terminal == T_TBDRAW) {
            if nd.depth % 2 == 0 { -self.contempt } else { self.contempt }
        } else {
            term_value(nd.terminal)
        }
    }

    /// Post-order sums: s[id] = total value (side to move at id) of all backups through id,
    /// n[id] = their number, ws[id] = their total weight (= n[id] without set_weights).
    fn sums(&self, bias: &[f32]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let m = self.nodes.len();
        let mut s = vec![0f64; m];
        let mut n = vec![0f64; m];
        let mut ws = vec![0f64; m];
        let weighted = self.wtd();
        for id in (0..m).rev() {
            let nd = &self.nodes[id];
            let v = if nd.terminal != T_NONE {
                self.tv(nd) as f64
            } else if nd.anchor || bias.is_empty() {
                nd.value as f64
            } else {
                (nd.value - bias[(nd.ply as usize).min(bias.len() - 1)]).clamp(-1.0, 1.0) as f64
            };
            let wt = if weighted { self.wt(id as u32) as f64 } else { 1.0 };
            s[id] += if weighted { nd.vcount as f64 * wt * v } else { nd.vcount as f64 * v };
            n[id] += (nd.vcount + nd.zcount) as f64;
            ws[id] += if weighted { (nd.vcount + nd.zcount) as f64 * wt } else { (nd.vcount + nd.zcount) as f64 };
            if nd.qcount > 0.0 {                // set_defer (never with weights): Q-only backups
                s[id] += nd.qsum as f64;
                n[id] += nd.qcount as f64;
                ws[id] += nd.qcount as f64;
            }
            if nd.parent != NONE {
                let p = nd.parent as usize;
                s[p] -= s[id];
                n[p] += n[id];
                ws[p] += ws[id];
            }
        }
        (s, n, ws)
    }
    fn fill(&mut self, id: u32, prior: &[f32], q0: &[f32], slot: i32, value: f32) -> PyResult<()> {
        let legal = std::mem::take(&mut self.nodes[id as usize].legal);
        if prior.len() != legal.len() || q0.len() != legal.len() {
            return Err(PyValueError::new_err("one prior and one Q per legal move"));
        }
        let start = self.edges.len() as u32;
        // set_r50: damping factors (off: the evaluator's values, bit for bit)
        let (fnode, fq): (f32, Vec<f32>) = if self.r50_k > 0.0 {
            self.r50_factors(&self.nodes[id as usize].pos, &legal)
        } else {
            (1.0, Vec::new())
        };
        for (i, &code) in legal.iter().enumerate() {
            let q = if fq.is_empty() { q0[i] } else { q0[i] * fq[i] };
            self.edges.push(Edge { code, prior: prior[i], q0: q, n: 0.0, w: 0.0, ws: 0.0, w2: 0.0, child: NONE,
                                   vl_n: 0.0, vl_w: 0.0, path_rep: false });
        }
        // grounding: a world-model child of a corrected chain node continues its chain
        let p = self.nodes[id as usize].parent;
        let (pgk, pgd) = if p != NONE && !self.nodes[p as usize].anchor { (self.nodes[p as usize].gk, self.nodes[p as usize].gd) } else { (0, 0.0) };
        let gb = if pgk > 0 && !self.ground.is_empty() { self.ground[((pgk + 1) as usize).min(self.ground.len() - 1)] } else { 0.0 };
        let n = &mut self.nodes[id as usize];
        n.edge_start = start;
        n.edge_len = legal.len() as u32;
        n.expanded = true;
        n.pending = false;
        n.slot = slot;
        n.value = if fnode != 1.0 { value * fnode } else { value };
        n.legal = legal;
        // a world-model step always returns a state slot: a node selected for one that comes
        // back without a slot was evaluated by the evaluator instead (state pool full), so it is
        // an anchor (no bias correction, never re-scored)
        if !n.anchor && slot < 0 {
            n.anchor = true;
            n.ply = 0;
        }
        n.corr = 0.0; n.gd = 0.0; n.gk = 0;
        if !n.anchor && pgk > 0 && gb != 0.0 {
            n.gk = pgk.saturating_add(1);
            n.gd = pgd;
            n.corr = -gb * pgd;
            n.value += n.corr;
            // its edges' Q estimates (first-play values) are in the same frame: same correction
            let c = n.corr;
            for e in &mut self.edges[start as usize..] {
                e.q0 += c;
            }
        }
        Ok(())
    }

    /// Hashes of ancestor positions since the last irreversible move before `id` (excluding `id` itself),
    /// for exact repetition detection inside async df-pn proofs.
    fn node_rep_hist(&self, id: u32) -> Vec<u64> {
        let nd = &self.nodes[id as usize];
        let mut rem = nd.since_irrev;
        let mut out = Vec::with_capacity((rem as usize).min(64));
        let mut p = nd.parent;
        while rem > 0 {
            if p == NONE {
                let back = rem as usize;
                let n = self.root_hist.len();
                out.extend_from_slice(&self.root_hist[n.saturating_sub(back)..]);
                break;
            }
            out.push(self.nodes[p as usize].hash);
            p = self.nodes[p as usize].parent;
            rem -= 1;
        }
        out
    }

    fn leaf_rep(&self, id: u32) -> u8 {
        let nd = &self.nodes[id as usize];
        let h = nd.hash;
        let mut rem = nd.since_irrev;
        let mut p = nd.parent;
        let mut cnt = 0u8;
        while rem > 0 {
            if p == NONE {
                let back = rem as usize;
                let n = self.root_hist.len();
                for &x in &self.root_hist[n.saturating_sub(back)..] {
                    if x == h {
                        cnt = cnt.saturating_add(1);
                    }
                }
                break;
            }
            if self.nodes[p as usize].hash == h {
                cnt = cnt.saturating_add(1);
            }
            p = self.nodes[p as usize].parent;
            rem -= 1;
        }
        cnt.min(2)
    }

    fn write_leaf_hist(&self, id: u32, hist_k: usize, extra_hist: &[u8], out: &mut Vec<u8>) {
        let k1 = hist_k - 1;
        let base = out.len();
        out.resize(base + k1 * 35, 0u8);
        let mut cur = self.nodes[id as usize].parent;
        let mut t = 0usize;
        while t < k1 && cur != NONE {
            let off = base + t * 35;
            out[off..off + 35].copy_from_slice(&self.nodes[cur as usize].key);
            cur = self.nodes[cur as usize].parent;
            t += 1;
        }
        let mut hi = self.root_hist_keys.len();
        while t < k1 && hi > 0 {
            hi -= 1;
            let off = base + t * 35;
            out[off..off + 35].copy_from_slice(&self.root_hist_keys[hi]);
            t += 1;
        }
        let extra_n = extra_hist.len() / 35;
        let mut ei = 0usize;
        while t < k1 && ei < extra_n {
            let off = base + t * 35;
            out[off..off + 35].copy_from_slice(&extra_hist[ei * 35..(ei + 1) * 35]);
            ei += 1;
            t += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_fpu(
        &mut self,
        id: u32,
        raw_pr: &[f32],
        value: f32,
        fpu: f32,
        opp: bool,
        popp: f32,
        pr_buf: &mut Vec<f32>,
    ) -> PyResult<()> {
        let legal = std::mem::take(&mut self.nodes[id as usize].legal);
        if raw_pr.len() != legal.len() {
            self.nodes[id as usize].legal = legal;
            return Err(PyValueError::new_err("fill_fpu: prior length != legal moves"));
        }
        let pr_slice: &[f32] = if opp && popp != 1.0 {
            let inv = 1.0f64 / (popp as f64);
            let mut tmp64: [f64; 256] = [0.0; 256];
            let n_l = raw_pr.len();
            let mut sum = 0.0f64;
            for i in 0..n_l {
                let t = (raw_pr[i].max(0.0) as f64).powf(inv);
                tmp64[i] = t;
                sum += t;
            }
            let denom = sum.max(1e-30);
            pr_buf.clear();
            for i in 0..n_l {
                pr_buf.push((tmp64[i] / denom) as f32);
            }
            pr_buf.as_slice()
        } else {
            raw_pr
        };
        let q0_val = ((value as f64) - (fpu as f64)) as f32;
        let start = self.edges.len() as u32;
        let (fnode, fq): (f32, Vec<f32>) = if self.r50_k > 0.0 {
            self.r50_factors(&self.nodes[id as usize].pos, &legal)
        } else {
            (1.0, Vec::new())
        };
        for (i, &code) in legal.iter().enumerate() {
            let q = if fq.is_empty() { q0_val } else { q0_val * fq[i] };
            self.edges.push(Edge {
                code,
                prior: pr_slice[i],
                q0: q,
                n: 0.0,
                w: 0.0,
                ws: 0.0,
                w2: 0.0,
                child: NONE,
                vl_n: 0.0,
                vl_w: 0.0,
                path_rep: false,
            });
        }
        let n = &mut self.nodes[id as usize];
        n.edge_start = start;
        n.edge_len = legal.len() as u32;
        n.expanded = true;
        n.pending = false;
        n.slot = -1;
        n.value = if fnode != 1.0 { value * fnode } else { value };
        n.legal = legal;
        n.anchor = true;
        n.ply = 0;
        n.corr = 0.0;
        n.gd = 0.0;
        n.gk = 0;
        Ok(())
    }

    /// Grounding: the world model's error at node `x` is delta; every world-model node below it
    /// on the same chain (stopping at anchors, which start chains of their own) gets the
    /// correction -beta[k] x delta at k plies down, replacing any it had, applied exactly to the
    /// sums above it (shift_value). Unexpanded and terminal nodes are skipped.
    fn ground_subtree(&mut self, x: u32, delta: f32) {
        if self.ground.is_empty() {
            return;
        }
        let mut stack: Vec<(u32, u16)> = Vec::new();
        let push_children = |t: &Tree, id: u32, k: u16, st: &mut Vec<(u32, u16)>| {
            let nd = &t.nodes[id as usize];
            if nd.expanded {
                for e in nd.edge_start..nd.edge_start + nd.edge_len {
                    let c = t.edges[e as usize].child;
                    if c != NONE {
                        st.push((c, k));
                    }
                }
            }
        };
        push_children(self, x, 1, &mut stack);
        while let Some((c, k)) = stack.pop() {
            let (ok, old) = {
                let nd = &self.nodes[c as usize];
                (nd.expanded && !nd.anchor && nd.terminal == T_NONE, nd.corr)
            };
            if !ok {
                continue;
            }
            let b = self.ground[(k as usize).min(self.ground.len() - 1)];
            let new = -b * delta;
            let d = new - old;
            if d != 0.0 {
                self.shift_value(c, d);
            }
            let nd = &mut self.nodes[c as usize];
            nd.value += d;
            nd.corr = new;
            nd.gd = delta;
            nd.gk = k;
            let (es, el) = (nd.edge_start as usize, nd.edge_len as usize);
            for e in &mut self.edges[es..es + el] {
                e.q0 += d;
            }
            push_children(self, c, k.saturating_add(1), &mut stack);
        }
    }
}
