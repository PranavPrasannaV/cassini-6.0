//! V12 System 1A: Custom multi-threaded async df-pn (Depth-First Proof-Number Search)
//! exact prover for forced checkmates and 5-man Syzygy tablebase wins.
//!
//! Design invariants:
//! - 100% custom Rust (built directly on shakmaty + shakmaty_syzygy already in gmcore).
//! - Runs asynchronously on dedicated CPU worker threads while the GPU evaluates PUCT batches.
//! - Every proven win is TT-free verified (`verify_win`) before being emitted, eliminating
//!   Graph-History Interaction (GHI) false proofs on repetitions or 50-move boundaries.
//! - Generation-stamped cancellation (`AtomicU64`) aborts stale jobs within ~0.1 ms on reroot
//!   or move completion, keeping CPU usage at 0% between moves (desktop RTX 4080 friendly).

use pyo3::prelude::*;
use shakmaty::{Chess, Color, Move, Position, Role, Square};
use shakmaty_syzygy::Wdl;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::{hash, move_code, tb};

const INF: u32 = 1_000_000_000;
const TT_CAP: usize = 262_144;
const MAX_VERIFY_DEPTH: usize = 48;
const MAX_DFPN_DEPTH: usize = 40;

#[derive(Clone, Copy)]
struct TtEntry {
    phi: u32,
    delta: u32,
    best_move: u16,
}

pub(crate) struct ProofJob {
    pub gen: u64,
    pub node_id: u32,
    pub hash: u64,
    pub pos: Chess,
    pub hist: Vec<u64>,
    pub stage1_nodes: u32,
    pub stage2_nodes: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct ProofResult {
    pub gen: u64,
    pub node_id: u32,
    pub hash: u64,
    pub proven_win: bool,
    pub proven_ply: u16,
    pub best_move: u16,
}

struct ProverStats {
    submitted: AtomicU64,
    completed: AtomicU64,
    proven_wins: AtomicU64,
    nodes_total: AtomicU64,
    verify_rejects: AtomicU64,
}

struct Shared {
    gen: AtomicU64,
    shutdown: AtomicBool,
    tb_pieces: u8,
    queue: Mutex<VecDeque<ProofJob>>,
    cv: Condvar,
    results: Mutex<Vec<ProofResult>>,
    stats: ProverStats,
}

#[pyclass]
pub struct ProverPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    stage1_nodes: u32,
    stage2_nodes: u32,
}

impl ProverPool {
    pub(crate) fn current_gen(&self) -> u64 {
        self.shared.gen.load(Ordering::Acquire)
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.shared.queue.lock().unwrap().len()
    }

    pub(crate) fn num_workers(&self) -> usize {
        self.workers.len()
    }

    pub(crate) fn submit(&self, mut job: ProofJob) {
        job.stage1_nodes = self.stage1_nodes;
        job.stage2_nodes = self.stage2_nodes;
        self.shared.stats.submitted.fetch_add(1, Ordering::Relaxed);
        let mut q = self.shared.queue.lock().unwrap();
        q.push_back(job);
        self.shared.cv.notify_one();
    }

    pub(crate) fn drain_results(&self) -> Vec<ProofResult> {
        let mut r = self.shared.results.lock().unwrap();
        std::mem::take(&mut *r)
    }
}

impl Drop for ProverPool {
    fn drop(&mut self) {
        self.shared.gen.fetch_add(1, Ordering::Release);
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut q = self.shared.queue.lock().unwrap();
            q.clear();
            self.shared.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[pymethods]
impl ProverPool {
    #[new]
    #[pyo3(signature = (threads=4, tb_pieces=5, stage1_nodes=40000, stage2_nodes=250000))]
    fn new(threads: usize, tb_pieces: u8, stage1_nodes: u32, stage2_nodes: u32) -> Self {
        let n = threads.clamp(1, 16);
        let shared = Arc::new(Shared {
            gen: AtomicU64::new(1),
            shutdown: AtomicBool::new(false),
            tb_pieces,
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            results: Mutex::new(Vec::new()),
            stats: ProverStats {
                submitted: AtomicU64::new(0),
                completed: AtomicU64::new(0),
                proven_wins: AtomicU64::new(0),
                nodes_total: AtomicU64::new(0),
                verify_rejects: AtomicU64::new(0),
            },
        });
        let mut workers = Vec::with_capacity(n);
        for _ in 0..n {
            let sh = Arc::clone(&shared);
            workers.push(thread::spawn(move || worker_loop(sh)));
        }
        ProverPool {
            shared,
            workers,
            stage1_nodes,
            stage2_nodes,
        }
    }

    /// Abort any in-flight jobs and clear pending queue/results (called at move end or reroot).
    fn cancel(&self) -> u64 {
        let g = self.shared.gen.fetch_add(1, Ordering::AcqRel) + 1;
        {
            let mut q = self.shared.queue.lock().unwrap();
            q.clear();
        }
        {
            let mut r = self.shared.results.lock().unwrap();
            r.clear();
        }
        g
    }

    /// Return (submitted, completed, proven_wins, nodes_total, verify_rejects).
    fn stats(&self) -> (u64, u64, u64, u64, u64) {
        let s = &self.shared.stats;
        (
            s.submitted.load(Ordering::Relaxed),
            s.completed.load(Ordering::Relaxed),
            s.proven_wins.load(Ordering::Relaxed),
            s.nodes_total.load(Ordering::Relaxed),
            s.verify_rejects.load(Ordering::Relaxed),
        )
    }

    /// Synchronous single-position proof helper for unit tests and benchmarking.
    /// Returns (proven_win, proven_ply, best_move_code, nodes_searched).
    #[pyo3(signature = (fen, hist=None, stage1_nodes=40000, stage2_nodes=250000))]
    fn prove_fen(
        &self,
        py: Python<'_>,
        fen: &str,
        hist: Option<Vec<String>>,
        stage1_nodes: u32,
        stage2_nodes: u32,
    ) -> PyResult<(bool, u16, u16, u64)> {
        let pos = crate::parse(fen)?;
        let mut h = Vec::new();
        if let Some(hs) = hist {
            for hf in hs {
                h.push(hash(&crate::parse(&hf)?));
            }
        }
        let tb_p = self.shared.tb_pieces;
        let gen = AtomicU64::new(0);
        let res = py.allow_threads(|| {
            let mut solver = DfpnSolver::new(tb_p, &gen, 0);
            let out = solver.solve(&pos, &h, stage1_nodes, stage2_nodes);
            (out, solver.nodes)
        });
        match res.0 {
            Some((ply, mv)) => Ok((true, ply, mv, res.1)),
            None => Ok((false, 0, 0, res.1)),
        }
    }
}

fn worker_loop(shared: Arc<Shared>) {
    loop {
        let job = {
            let mut q = shared.queue.lock().unwrap();
            while q.is_empty() && !shared.shutdown.load(Ordering::Acquire) {
                q = shared.cv.wait(q).unwrap();
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            q.pop_front()
        };
        let Some(job) = job else { continue };
        if shared.gen.load(Ordering::Acquire) != job.gen {
            continue;
        }
        let mut solver = DfpnSolver::new(shared.tb_pieces, &shared.gen, job.gen);
        let proven = solver.solve(&job.pos, &job.hist, job.stage1_nodes, job.stage2_nodes);
        shared.stats.nodes_total.fetch_add(solver.nodes, Ordering::Relaxed);
        shared.stats.verify_rejects.fetch_add(solver.verify_rejects, Ordering::Relaxed);
        if shared.gen.load(Ordering::Acquire) != job.gen {
            continue;
        }
        shared.stats.completed.fetch_add(1, Ordering::Relaxed);
        if let Some((ply, mv)) = proven {
            shared.stats.proven_wins.fetch_add(1, Ordering::Relaxed);
            let mut r = shared.results.lock().unwrap();
            if shared.gen.load(Ordering::Acquire) == job.gen {
                r.push(ProofResult {
                    gen: job.gen,
                    node_id: job.node_id,
                    hash: job.hash,
                    proven_win: true,
                    proven_ply: ply,
                    best_move: mv,
                });
            }
        }
    }
}

#[inline]
fn role_val(r: Role) -> i32 {
    match r {
        Role::Pawn => 1,
        Role::Knight => 3,
        Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

#[inline]
fn chebyshev(a: Square, b: Square) -> i32 {
    let df = (a.file() as i32 - b.file() as i32).abs();
    let dr = (a.rank() as i32 - b.rank() as i32).abs();
    df.max(dr)
}

#[inline]
fn sat_add(a: u32, b: u32) -> u32 {
    a.saturating_add(b).min(INF)
}

struct DfpnSolver<'a> {
    tb_pieces: u8,
    gen_ref: &'a AtomicU64,
    my_gen: u64,
    nodes: u64,
    limit: u64,
    aborted: bool,
    verify_rejects: u64,
    tt: HashMap<u64, TtEntry>,
}

impl<'a> DfpnSolver<'a> {
    fn new(tb_pieces: u8, gen_ref: &'a AtomicU64, my_gen: u64) -> Self {
        DfpnSolver {
            tb_pieces,
            gen_ref,
            my_gen,
            nodes: 0,
            limit: 0,
            aborted: false,
            verify_rejects: 0,
            tt: HashMap::with_capacity(8192),
        }
    }

    #[inline]
    fn check_abort(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.nodes >= self.limit
            || ((self.nodes & 255) == 0 && self.gen_ref.load(Ordering::Relaxed) != self.my_gen)
        {
            self.aborted = true;
            return true;
        }
        false
    }

    #[inline]
    fn tb_probe(&self, pos: &Chess) -> Option<Wdl> {
        if self.tb_pieces == 0
            || pos.halfmoves() != 0
            || pos.castles().castling_rights().any()
            || pos.board().occupied().count() > self.tb_pieces as usize
        {
            return None;
        }
        tb().and_then(|t| t.probe_wdl_after_zeroing(pos).ok())
    }

    /// Evaluate terminal state for `pos` with respect to `attacker` (the root side to move).
    /// Returns:
    /// - `Some(true)`  => PROVEN WIN for `attacker` (checkmate of defender or Syzygy Win for attacker)
    /// - `Some(false)` => DISPROVEN for `attacker` (draw, repetition, 50-move, checkmate of attacker, or Syzygy Loss/Draw)
    /// - `None`        => Non-terminal
    fn terminal_for_attacker(&self, pos: &Chess, attacker: Color, path: &[u64], h: u64, has_legal: bool) -> Option<bool> {
        if !has_legal {
            if pos.is_check() {
                return Some(pos.turn() != attacker);
            }
            return Some(false); // stalemate = draw = disproof for attacker
        }
        if pos.is_insufficient_material() || pos.halfmoves() >= 100 {
            return Some(false);
        }
        if path.contains(&h) {
            return Some(false); // repetition = draw = disproof for attacker
        }
        if let Some(wdl) = self.tb_probe(pos) {
            let att_to_move = pos.turn() == attacker;
            let win = match wdl {
                Wdl::Win => att_to_move,
                Wdl::Loss => !att_to_move,
                _ => false, // Draw, CursedWin, BlessedLoss -> not a forced win under 50-move
            };
            return Some(win);
        }
        None
    }

    /// Run Stage 1 (forcing-only OR moves: checks, promotions, captures) then Stage 2 (full legal df-pn).
    /// Returns `Some((proven_ply, best_first_move_code))` ONLY after TT-free exact verification passes.
    fn solve(
        &mut self,
        root: &Chess,
        root_hist: &[u64],
        stage1_nodes: u32,
        stage2_nodes: u32,
    ) -> Option<(u16, u16)> {
        let attacker = root.turn();
        let root_h = hash(root);
        let root_legal = root.legal_moves();
        if root_legal.is_empty() {
            return None;
        }
        // Quick 1-ply win check (mate in 1 or immediate Syzygy win)
        for m in &root_legal {
            let mut nxt = root.clone();
            nxt.play_unchecked(m);
            let nleg = nxt.legal_moves();
            if nleg.is_empty() && nxt.is_check() {
                return Some((1, move_code(m)));
            }
            if let Some(Wdl::Loss) = self.tb_probe(&nxt) {
                return Some((1, move_code(m)));
            }
        }

        // Stage 1: Forcing-move df-pn (checks + promotions + high-value captures at OR nodes, ALL replies at AND nodes)
        if stage1_nodes > 0 {
            self.tt.clear();
            self.aborted = false;
            self.limit = self.nodes + stage1_nodes as u64;
            let mut path = root_hist.to_vec();
            let (phi, _) = self.mid(root, root_h, INF, INF, attacker, &mut path, 0, true);
            if phi == 0 {
                let mut vpath = root_hist.to_vec();
                if let Some((ply, mv)) = self.verify_win(root, root_h, attacker, &mut vpath, 0) {
                    return Some((ply, mv));
                }
                self.verify_rejects += 1;
            }
            if self.gen_ref.load(Ordering::Relaxed) != self.my_gen {
                return None;
            }
        }

        // Stage 2: Full-legal df-pn (catches quiet killer moves like Rd7! and zugzwang)
        if stage2_nodes > 0 {
            self.tt.clear();
            self.aborted = false;
            self.limit = self.nodes + stage2_nodes as u64;
            let mut path = root_hist.to_vec();
            let (phi, _) = self.mid(root, root_h, INF, INF, attacker, &mut path, 0, false);
            if phi == 0 {
                let mut vpath = root_hist.to_vec();
                if let Some((ply, mv)) = self.verify_win(root, root_h, attacker, &mut vpath, 0) {
                    return Some((ply, mv));
                }
                self.verify_rejects += 1;
            }
        }
        None
    }

    /// Generate and order candidate moves from already-generated legal moves.
    /// `forcing_or`: when true at OR nodes, restrict to checks, promotions, and captures (100% sound subset!).
    fn gen_children(
        &self,
        pos: &Chess,
        legal: shakmaty::MoveList,
        is_or: bool,
        forcing_or: bool,
    ) -> Vec<(Move, Chess, u64, u16, i32)> {
        if legal.is_empty() {
            return Vec::new();
        }
        let opp_king = pos.board().king_of(!pos.turn());
        let mut out = Vec::with_capacity(legal.len());
        for m in legal {
            let is_cap = m.is_capture();
            let is_prom = m.promotion().is_some();
            let mut nxt = pos.clone();
            nxt.play_unchecked(&m);
            let gives_check = nxt.is_check();
            if is_or && forcing_or && !gives_check && !is_prom && !is_cap {
                continue;
            }
            let mut score = 0i32;
            if gives_check {
                score += 1000;
            }
            if let Some(pr) = m.promotion() {
                score += 600 + role_val(pr) * 20;
            }
            if let Some(cap) = m.capture() {
                score += 200 + role_val(cap) * 30 - role_val(m.role()) * 3;
            }
            if let Some(ok) = opp_king {
                score -= chebyshev(m.to(), ok) * 4;
            }
            let ch = hash(&nxt);
            let code = move_code(&m);
            out.push((m, nxt, ch, code, score));
        }
        out.sort_unstable_by(|a, b| b.4.cmp(&a.4));
        out
    }

    #[inline]
    fn tt_get(&self, h: u64, is_or: bool) -> (u32, u32) {
        let key = h ^ if is_or { 0 } else { 0x9e37_79b9_7f4a_7c15 };
        if let Some(e) = self.tt.get(&key) {
            (e.phi, e.delta)
        } else {
            (1, 1)
        }
    }

    #[inline]
    fn tt_put(&mut self, h: u64, is_or: bool, phi: u32, delta: u32, best_move: u16) {
        if self.tt.len() >= TT_CAP {
            self.tt.clear();
        }
        let key = h ^ if is_or { 0 } else { 0x9e37_79b9_7f4a_7c15 };
        self.tt.insert(key, TtEntry { phi, delta, best_move });
    }

    /// Standard df-pn MID recursion.
    /// Always returns `(phi, delta)` in the CURRENT node's frame:
    /// - At OR node (attacker to move): `phi = pn`, `delta = dn` (proven win iff `phi == 0`).
    /// - At AND node (defender to move): `phi = dn`, `delta = pn` (proven win for attacker iff `delta == 0`).
    #[allow(clippy::too_many_arguments)]
    fn mid(
        &mut self,
        pos: &Chess,
        h: u64,
        th_phi: u32,
        th_delta: u32,
        attacker: Color,
        path: &mut Vec<u64>,
        depth: usize,
        forcing_or: bool,
    ) -> (u32, u32) {
        self.nodes += 1;
        let is_or = pos.turn() == attacker;

        // 1. TT check
        let (tphi, tdelta) = self.tt_get(h, is_or);
        if tphi >= th_phi || tdelta >= th_delta {
            return (tphi, tdelta);
        }

        // 2. Depth & terminal check
        let legal_all = pos.legal_moves();
        if let Some(att_wins) = self.terminal_for_attacker(pos, attacker, path, h, !legal_all.is_empty()) {
            let (p, d) = if is_or {
                if att_wins { (0, INF) } else { (INF, 0) }
            } else if att_wins {
                (INF, 0)
            } else {
                (0, INF)
            };
            self.tt_put(h, is_or, p, d, 0);
            return (p, d);
        }
        if depth >= MAX_DFPN_DEPTH {
            // Treat depth cutoff as unproven/disproven leaf so we never loop infinitely
            let (p, d) = if is_or { (INF, 0) } else { (0, INF) };
            return (p, d);
        }
        if self.check_abort() {
            return (tphi, tdelta);
        }

        // 3. Generate children (reusing legal_all!)
        let children = self.gen_children(pos, legal_all, is_or, forcing_or);
        if children.is_empty() {
            // Restricted OR node had no forcing moves -> cannot prove via Stage 1
            let (p, d) = if is_or { (INF, 0) } else { (0, INF) };
            self.tt_put(h, is_or, p, d, 0);
            return (p, d);
        }

        // Fast 1-ply terminal short-circuit before entering df-pn loop
        let child_is_or = !is_or;
        path.push(h);
        for (_, nxt, ch, code, _) in &children {
            let nleg = nxt.legal_moves();
            if let Some(att_wins) = self.terminal_for_attacker(nxt, attacker, path, *ch, !nleg.is_empty()) {
                let (cp, cd) = if child_is_or {
                    if att_wins { (0, INF) } else { (INF, 0) }
                } else if att_wins {
                    (INF, 0)
                } else {
                    (0, INF)
                };
                self.tt_put(*ch, child_is_or, cp, cd, 0);
                // If child has delta == 0, parent's phi = min(child.delta) = 0 immediately!
                if cd == 0 {
                    path.pop();
                    self.tt_put(h, is_or, 0, INF, *code);
                    return (0, INF);
                }
            }
        }

        let mut best_mv: u16 = 0;
        loop {
            if self.check_abort() {
                path.pop();
                return (1, 1);
            }

            // Compute min_delta (= parent phi) and sum_phi (= parent delta), plus best & second-best child
            let mut delta_n: u32 = 0;
            let mut best_idx: usize = 0;
            let mut min_delta: u32 = INF;
            let mut second_delta: u32 = INF;
            let mut best_c_phi: u32 = 1;

            for (i, (_, _, ch, _, _)) in children.iter().enumerate() {
                let (cp, cd) = if path.contains(ch) {
                    // Repetition on path = draw = disproof for attacker
                    if child_is_or { (INF, 0) } else { (0, INF) }
                } else {
                    self.tt_get(*ch, child_is_or)
                };
                if cd < min_delta {
                    second_delta = min_delta;
                    min_delta = cd;
                    best_idx = i;
                    best_c_phi = cp;
                } else if cd < second_delta {
                    second_delta = cd;
                }
                delta_n = sat_add(delta_n, cp);
            }
            let phi_n = min_delta;

            if phi_n == 0 {
                best_mv = children[best_idx].3;
            }
            if phi_n >= th_phi || delta_n >= th_delta {
                path.pop();
                self.tt_put(h, is_or, phi_n, delta_n, best_mv);
                return (phi_n, delta_n);
            }

            // Compute child thresholds (Nagai df-pn with 1+eps stability margin on delta)
            let c_th_phi = sat_add(th_delta.saturating_sub(delta_n), best_c_phi);
            let margin = if second_delta < INF {
                sat_add(second_delta, 1 + (second_delta >> 3))
            } else {
                INF
            };
            let c_th_delta = th_phi.min(margin);

            let (_, ref nxt, ch, _, _) = children[best_idx];
            self.mid(nxt, ch, c_th_phi, c_th_delta, attacker, path, depth + 1, forcing_or);
        }
    }

    /// 100% sound TT-free verification of an attacker WIN proof.
    /// At OR nodes: tries the TT's recorded `best_move` (plus 1-ply terminal wins) and verifies that move wins.
    /// At AND nodes: verifies EVERY legal defender reply still loses!
    /// Returns `Some((minimax_plies, winning_move_code))`.
    fn verify_win(
        &self,
        pos: &Chess,
        h: u64,
        attacker: Color,
        path: &mut Vec<u64>,
        depth: usize,
    ) -> Option<(u16, u16)> {
        let is_or = pos.turn() == attacker;
        let legal = pos.legal_moves();
        if let Some(att_wins) = self.terminal_for_attacker(pos, attacker, path, h, !legal.is_empty()) {
            return if att_wins { Some((0, 0)) } else { None };
        }
        if depth >= MAX_VERIFY_DEPTH {
            return None;
        }
        path.push(h);
        if is_or {
            // Candidate moves: TT best_move first, then any child marked delta == 0 in TT
            let key = h;
            let tt_mv = self.tt.get(&key).map(|e| e.best_move).unwrap_or(0);
            let mut cands: Vec<(Move, Chess, u64, u16)> = Vec::new();
            for m in legal {
                let code = move_code(&m);
                let mut nxt = pos.clone();
                nxt.play_unchecked(&m);
                let ch = hash(&nxt);
                if code == tt_mv {
                    cands.insert(0, (m, nxt, ch, code));
                } else {
                    // Also allow immediate terminal wins or TT-proven children as backup
                    let nleg = nxt.legal_moves();
                    if self.terminal_for_attacker(&nxt, attacker, path, ch, !nleg.is_empty()) == Some(true)
                        || self.tt_get(ch, false).1 == 0
                    {
                        cands.push((m, nxt, ch, code));
                    }
                }
            }
            for (_, nxt, ch, code) in cands {
                if let Some((sub_ply, _)) = self.verify_win(&nxt, ch, attacker, path, depth + 1) {
                    path.pop();
                    return Some((sub_ply.saturating_add(1), code));
                }
            }
            path.pop();
            None
        } else {
            // AND node: EVERY legal reply must verify as an attacker win!
            let mut max_ply = 0u16;
            for m in legal {
                let mut nxt = pos.clone();
                nxt.play_unchecked(&m);
                let ch = hash(&nxt);
                let Some((sub_ply, _)) = self.verify_win(&nxt, ch, attacker, path, depth + 1) else {
                    path.pop();
                    return None;
                };
                if sub_ply > max_ply {
                    max_ply = sub_ply;
                }
            }
            path.pop();
            Some((max_ply.saturating_add(1), 0))
        }
    }
}
