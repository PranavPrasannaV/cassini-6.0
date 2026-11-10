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
use shakmaty::{Chess, EnPassantMode, Position};

use shakmaty_syzygy::Wdl;

use crate::{board_key, decode, hash, move_code, parse, tb};

const NONE: u32 = u32::MAX;
const T_NONE: u8 = 0;
const T_DRAW: u8 = 1;
const T_MATED: u8 = 2;
// exact Syzygy results inside the tree (set_tb), for the side to move; cursed wins and blessed
// losses are draws under the 50-move rule
const T_TBWIN: u8 = 3;
const T_TBLOSS: u8 = 4;
const T_TBDRAW: u8 = 5;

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
}

struct Sel {
    path: Vec<(u32, u32, f32)>, // (parent node, edge, the virtual value the selection put on the
                                // edge: -1 as a loss, or the edge's mean under vmean)
    leaf: u32,
    kind: u8,              // 0 evaluate, 1 duplicate of a leaf in this batch, 2 terminal
}

#[pyclass]
pub struct Tree {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    root_hist: Vec<u64>,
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
}

fn new_node(pos: Chess, parent: u32, depth: u16, since_irrev: u32) -> Node {
    let h = hash(&pos);
    let key = board_key(&pos);
    let check = pos.is_check();
    Node {
        pos, hash: h, key, since_irrev, parent, edge_in: NONE, depth, ply: 0, slot: -1, anchor: false,
        expanded: false, pending: false, terminal: T_NONE, rep: false, value: 0.0, vcount: 0.0, zcount: 0.0, rescored: false, nsum: 0.0,
        edge_start: 0, edge_len: 0, legal: Vec::new(), check,
        corr: 0.0, gd: 0.0, gk: 0,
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
    /// Each of its backups carried 0, so only the visit counts and weight sums above it change.
    fn undraw(&mut self, id: u32) {
        let c = self.nodes[id as usize].vcount + self.nodes[id as usize].zcount;
        let dws = c * self.wt(id);              // before the terminal flag goes: wt() reads it
        let mut cur = id;
        while self.nodes[cur as usize].edge_in != NONE {
            let e = self.nodes[cur as usize].edge_in as usize;
            self.edges[e].n -= c;
            self.edges[e].ws -= dws;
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
        let mut node = new_node(pos, parent, depth, since);
        node.edge_in = edge;
        let legal = node.pos.legal_moves();
        if legal.is_empty() {
            node.terminal = if node.check { T_MATED } else { T_DRAW };
        } else if node.pos.is_insufficient_material() || node.pos.halfmoves() >= 100 {
            node.terminal = T_DRAW;
        }
        if node.terminal == T_NONE {
            node.terminal = self.tb_probe(&node.pos);
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(node);
        if self.nodes[id as usize].terminal == T_NONE && self.repeated(id) {
            self.nodes[id as usize].terminal = T_DRAW;
            self.nodes[id as usize].rep = true;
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
                if c.vcount > 0.0 || c.zcount > 0.0 || c.nsum > 0.0 {
                    vp += ed.prior;
                }
            }
            sw += ed.w;
            sn += if self.wtab.is_empty() { ed.n } else { ed.ws };
        }
        let q = if n.edge_in != NONE {
            let ed = &self.edges[n.edge_in as usize];
            let den = if self.wtab.is_empty() { ed.n } else { ed.ws };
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
        for e in n.edge_start..n.edge_start + n.edge_len {
            let ed = &self.edges[e as usize];
            let den = if self.wtab.is_empty() { ed.n } else { ed.ws };
            let mut q = if den > 0.0 { ed.w / den } else { fq.unwrap_or(ed.q0) };
            if pz && den > 0.0 {
                if let Some(m) = self.best_reply(ed.child) {
                    q = (1.0 - self.pess) * q + self.pess * (-m);
                }
            }
            let s = q + c * ed.prior * sq / (1.0 + ed.n);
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
            let den = if self.wtab.is_empty() { ed.n } else { ed.ws };
            if ed.n >= 1.0 && den > 0.0 {
                let q = ed.w / den;
                if q > m {
                    m = q;
                }
            }
        }
        if m > f32::NEG_INFINITY { Some(m) } else { None }
    }

    /// Backup weight of a node's value: 1 without set_weights; else wtab[0] for anchors and
    /// terminal nodes, wtab[min(ply, last)] for a world-model node ply steps from its anchor.
    fn wt(&self, id: u32) -> f32 {
        if self.wtab.is_empty() {
            return 1.0;
        }
        let n = &self.nodes[id as usize];
        if n.anchor || n.terminal != T_NONE { self.wtab[0] } else { self.wtab[(n.ply as usize).min(self.wtab.len() - 1)] }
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
        for f in hist.unwrap_or_default() {
            root_hist.push(hash(&parse(&f)?));
        }
        let mut root = new_node(pos, NONE, 0, root_hist.len() as u32);
        root.legal = root.pos.legal_moves().iter().map(move_code).collect();
        root.anchor = true;
        Ok(Tree { nodes: vec![root], edges: Vec::new(), root_hist, batch: Vec::new(), deferred: Vec::new(), vloss: 1.0,
                  ground: Vec::new(), wtab: Vec::new(), vmean: false, tb_pieces: 0, tb_hits: 0,
                  rep_rule: 0, rep_undrawn: 0, cg_base: 1.0, cg_factor: 0.0, collide: 0, collisions: 0,
                  contempt: 0.0, fpu_lc0: -1.0, pess: 0.0 })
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
        for _ in 0..n {
            let hot = hot_min.max(hot_frac * self.nodes[0].nsum);
            let mut node = 0u32;
            let mut path = Vec::new();
            loop {
                let e = self.best_edge(node, cpuct);
                // vmean on a still unvisited move carries its first-play value (Lc0's, when set)
                let fq = if self.vmean && self.fpu_lc0 >= 0.0 { self.fpu_q(node) } else { 0.0 };
                let qv = {
                    let ed = &mut self.edges[e as usize];
                    let qv = if self.vmean {
                        let den = if self.wtab.is_empty() { ed.n } else { ed.ws };
                        if den > 0.0 { ed.w / den } else if self.fpu_lc0 >= 0.0 { fq } else { ed.q0 }
                    } else {
                        -1.0
                    };
                    ed.n += vloss;
                    if self.vmean { ed.w += vloss * qv; } else { ed.w -= vloss; }
                    ed.ws += vloss;
                    qv
                };
                self.nodes[node as usize].nsum += vloss;
                path.push((node, e, qv));
                let mut c = self.edges[e as usize].child;
                if c == NONE {
                    let code = self.edges[e as usize].code;
                    c = self.child(node, e, code);
                    self.edges[e as usize].child = c;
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
        }
        Ok((PyBytes::new(py, &ids), PyBytes::new(py, &anc), PyBytes::new(py, &pslot),
            PyBytes::new(py, &ply), PyBytes::new(py, &keys), PyBytes::new(py, &pkeys),
            PyBytes::new(py, &chk), PyBytes::new(py, &codes), PyBytes::new(py, &counts)))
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
            if s.kind != 2 && !leaf.expanded && leaf.pending {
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
                ed.n -= vl;
                if self.vmean { ed.w -= vl * qv; } else { ed.w += vl; }
                ed.ws -= vl;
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
        (es.iter().map(|e| e.code).collect(), es.iter().map(|e| e.n).collect(), es.iter().map(|e| e.w).collect())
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
        self.wtab = tab;
        self.recompute(Vec::new())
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
            let own = (nd.vcount + nd.zcount) as f64;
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
        if !self.batch.is_empty() || !self.deferred.is_empty() {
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
        for f in &hist {
            root_hist.push(hash(&parse(f)?));
        }
        // the subtree, parents before children (child ids are always larger than their parent's)
        let mut keep = vec![r];
        let mut i = 0;
        while i < keep.len() {
            let n = &self.nodes[keep[i] as usize];
            for e in n.edge_start..n.edge_start + n.edge_len {
                let c = self.edges[e as usize].child;
                if c != NONE {
                    keep.push(c);
                }
            }
            i += 1;
        }
        keep.sort_unstable();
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
            for e in n.edge_start..n.edge_start + n.edge_len {
                let ed = &self.edges[e as usize];
                edges.push(Edge { code: ed.code, prior: ed.prior, q0: ed.q0, n: ed.n, w: ed.w, ws: ed.ws, w2: ed.w2,
                                  child: if ed.child == NONE { NONE } else { map[ed.child as usize] } });
            }
            n.edge_start = es;
            n.depth -= d0;
            if id == r {
                n.parent = NONE;
                n.edge_in = NONE;
                n.since_irrev = root_hist.len() as u32;    // as Tree::new sets it
            } else {
                n.parent = map[n.parent as usize];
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
        // edge_in: each kept child's edge in its (kept) parent's new edge block
        for p in 0..nodes.len() {
            let (es, el) = (nodes[p].edge_start, nodes[p].edge_len);
            for e in es..es + el {
                let c = edges[e as usize].child;
                if c != NONE {
                    nodes[c as usize].edge_in = e;
                }
            }
        }
        self.nodes = nodes;
        self.edges = edges;
        self.root_hist = root_hist;
        // a repetition draw whose earlier occurrence was inside the tree may now lie at or
        // before the new root, where (rule 2 at the root, both rules before it) it needs a third
        // occurrence. Never the reverse: the history only gains positions that were in the tree
        if self.rep_rule > 0 {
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
                ed.n -= vl;
                if self.vmean { ed.w -= vl * qv; } else { ed.w += vl; }
                ed.ws -= vl;
                self.nodes[node as usize].nsum -= vl;
            }
        }
    }

    /// Negamax backup of finished selections (virtual loss removed): a terminal leaf backs up
    /// its exact value, an expanded leaf its own value, anything else 0 (counted in zcount).
    fn backup(&mut self, sels: &[Sel]) {
        let vl = self.vloss;
        let (weighted, vmean) = (!self.wtab.is_empty(), self.vmean);
        for s in sels {
            let leaf = &self.nodes[s.leaf as usize];
            let mut v = match s.kind {
                2 => self.tv(leaf),
                _ => if leaf.expanded { leaf.value } else { 0.0 },
            };
            if s.kind == 2 || leaf.expanded {
                self.nodes[s.leaf as usize].vcount += 1.0;
            } else {
                self.nodes[s.leaf as usize].zcount += 1.0;      // backed up 0, not its value
            }
            let wt = self.wt(s.leaf);
            for &(node, e, qv) in s.path.iter().rev() {
                v = -v;
                let ed = &mut self.edges[e as usize];
                ed.n += 1.0 - vl;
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
                self.nodes[node as usize].nsum += 1.0 - vl;
            }
        }
    }

    /// A node's own value moved by delta: correct the sums of every edge above it exactly.
    /// The node's value entered the sums vcount times (backups that carried it), on its
    /// parent edge with the parent mover's sign, and alternating sign further up.
    fn shift_value(&mut self, id: u32, delta: f32) {
        let mut d = -(self.nodes[id as usize].vcount as f64) * delta as f64;
        if !self.wtab.is_empty() {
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
        let weighted = !self.wtab.is_empty();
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
        for (i, &code) in legal.iter().enumerate() {
            self.edges.push(Edge { code, prior: prior[i], q0: q0[i], n: 0.0, w: 0.0, ws: 0.0, w2: 0.0, child: NONE });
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
        n.value = value;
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
