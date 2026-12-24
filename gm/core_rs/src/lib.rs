//! gmcore: the batched chess rules core for MARS rollouts, plus the search tree (`tree`).
//!
//! A `Lines` object holds N independent positions (one per rollout line) and handles all of them
//! in one parallel call: legal move generation, making moves, board keys in the exact 35-byte
//! format of gm/data/chessbench_map.board_key, and end-of-game checks with python-chess's semantics
//! (checkmate, stalemate, insufficient material, the 50-move rule, and two-fold repetition
//! counted back to the last irreversible move, as chess.Board.is_repetition(2) does).
//!
//! Move codes are gm's: from | to << 6 | promo << 12, promo 0 none, 1 n, 2 b, 3 r, 4 q, real
//! (not canonical) squares, castling as the king's two-square move (UCI standard).
//! Chess960 is opt-in (set_chess960(True)): FENs parse with Chess960 castling and a castling
//! move's code is king | rook << 6 | 5 << 12 (the king's square and its rook's, promo 5 =
//! castling), so every legal move keeps a distinct code.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Move, Piece, Position, Role, Square};
use shakmaty_syzygy::Tablebase;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

mod prover;
mod tac_scout;
mod tree;

/// Syzygy tables for in-tree probes, opened once per process by syzygy_open; a Tree probes
/// them only after Tree.set_tb.
static TB: OnceLock<(String, Tablebase<Chess>)> = OnceLock::new();

fn tb() -> Option<&'static Tablebase<Chess>> {
    TB.get().map(|(_, t)| t)
}

/// Chess960 mode (set_chess960): one switch for the whole process, read by parse / move_code /
/// decode; flip it only between searches (a tree built in one mode is not valid in the other).
static C960: AtomicBool = AtomicBool::new(false);

fn c960() -> bool {
    C960.load(Ordering::Relaxed)
}

const F_CHECK: u8 = 1;
const F_TERM: u8 = 2;
const F_MATE: u8 = 4;

#[derive(Clone)]
struct Line {
    pos: Chess,
    hist: Vec<u64>, // hashes of the positions since the last irreversible move, current excluded
}

fn hash(p: &Chess) -> u64 {
    let z: Zobrist64 = p.zobrist_hash(EnPassantMode::Legal);
    z.0
}

fn piece_code(p: Piece) -> u8 {
    let r = match p.role {
        Role::Pawn => 1,
        Role::Knight => 2,
        Role::Bishop => 3,
        Role::Rook => 4,
        Role::Queen => 5,
        Role::King => 6,
    };
    if p.color == Color::White { r } else { r + 6 }
}

fn board_key(p: &Chess) -> [u8; 35] {
    let mut nib = [0u8; 64];
    for (sq, pc) in p.board().clone().into_iter() {
        nib[sq as usize] = piece_code(pc);
    }
    let mut out = [0u8; 35];
    for i in 0..32 {
        out[i] = nib[2 * i] | (nib[2 * i + 1] << 4);
    }
    let c = p.castles();
    let cast = (c.has(Color::White, shakmaty::CastlingSide::KingSide) as u8)
        | (c.has(Color::White, shakmaty::CastlingSide::QueenSide) as u8) << 1
        | (c.has(Color::Black, shakmaty::CastlingSide::KingSide) as u8) << 2
        | (c.has(Color::Black, shakmaty::CastlingSide::QueenSide) as u8) << 3;
    out[32] = (p.turn() == Color::Black) as u8 | (cast << 1);
    out[33] = p.ep_square(EnPassantMode::Legal).map(|s| s.file() as u8 + 1).unwrap_or(0);
    out[34] = p.halfmoves().min(255) as u8;
    out
}

fn move_code(m: &Move) -> u16 {
    if let Move::Castle { king, rook } = m {
        if c960() {
            return (*king as u16) | ((*rook as u16) << 6) | (5 << 12);
        }
    }
    match m.to_uci(CastlingMode::Standard) {
        UciMove::Normal { from, to, promotion } => {
            let pr = match promotion {
                None => 0,
                Some(Role::Knight) => 1,
                Some(Role::Bishop) => 2,
                Some(Role::Rook) => 3,
                Some(_) => 4,
            };
            (from as u16) | ((to as u16) << 6) | (pr << 12)
        }
        _ => 0,
    }
}

fn decode(p: &Chess, code: u16) -> Option<Move> {
    if c960() {
        // the legal move with this code (castling codes name the rook, not a king destination)
        return p.legal_moves().into_iter().find(|m| move_code(m) == code);
    }
    let from = Square::new((code & 63) as u32);
    let to = Square::new(((code >> 6) & 63) as u32);
    let promotion = match code >> 12 {
        0 => None,
        1 => Some(Role::Knight),
        2 => Some(Role::Bishop),
        3 => Some(Role::Rook),
        _ => Some(Role::Queen),
    };
    UciMove::Normal { from, to, promotion }.to_move(p).ok()
}

/// One line's observation: board key, legal move codes, status flags.
fn observe(l: &Line) -> ([u8; 35], Vec<u16>, u8) {
    let p = &l.pos;
    let legal = p.legal_moves();
    let mut f = if p.is_check() { F_CHECK } else { 0 };
    if legal.is_empty() {
        f |= F_TERM | if f & F_CHECK != 0 { F_MATE } else { 0 };
    } else if p.is_insufficient_material() || p.halfmoves() >= 100 || l.hist.contains(&hash(p)) {
        f |= F_TERM;
    }
    (board_key(p), legal.iter().map(move_code).collect(), f)
}

fn play(l: &mut Line, code: u16) -> bool {
    let m = match decode(&l.pos, code) {
        Some(m) => m,
        None => return false,
    };
    // python-chess is_irreversible: zeroing, castling rights change, or an en passant right lost
    let had_ep = l.pos.ep_square(EnPassantMode::Legal).is_some();
    let rights = l.pos.castles().castling_rights();
    let before = hash(&l.pos);
    let zeroing = m.is_zeroing();
    l.pos.play_unchecked(&m);
    if zeroing || had_ep || l.pos.castles().castling_rights() != rights {
        l.hist.clear();
    } else {
        l.hist.push(before);
    }
    true
}

fn parse(fen: &str) -> PyResult<Chess> {
    let f: Fen = fen.parse().map_err(|e| PyValueError::new_err(format!("bad fen {fen}: {e}")))?;
    f.into_position(if c960() { CastlingMode::Chess960 } else { CastlingMode::Standard })
        .map_err(|e| PyValueError::new_err(format!("bad position {fen}: {e}")))
}

#[pyclass]
#[derive(Clone)]
struct Lines {
    lines: Vec<Line>,
}

#[pymethods]
impl Lines {
    /// fens: one start position per line; hist: per line, the FENs of the earlier positions
    /// since the last irreversible move (oldest first), for repetition detection.
    #[new]
    #[pyo3(signature = (fens, hist=None))]
    fn new(fens: Vec<String>, hist: Option<Vec<Vec<String>>>) -> PyResult<Self> {
        let mut lines = Vec::with_capacity(fens.len());
        for (i, f) in fens.iter().enumerate() {
            let pos = parse(f)?;
            let mut h = Vec::new();
            if let Some(hs) = &hist {
                for hf in &hs[i] {
                    h.push(hash(&parse(hf)?));
                }
            }
            lines.push(Line { pos, hist: h });
        }
        Ok(Lines { lines })
    }

    fn __len__(&self) -> usize {
        self.lines.len()
    }

    /// A new Lines holding copies of rows idx (rows may repeat: one start, many rollouts).
    fn select(&self, idx: Vec<usize>) -> PyResult<Lines> {
        let mut out = Vec::with_capacity(idx.len());
        for i in idx {
            out.push(self.lines.get(i).ok_or_else(|| PyValueError::new_err("row out of range"))?.clone());
        }
        Ok(Lines { lines: out })
    }

    /// Play one move (gm code) in every line. Raises if a code is illegal in its line.
    fn push(&mut self, py: Python<'_>, codes: Vec<u16>) -> PyResult<()> {
        if codes.len() != self.lines.len() {
            return Err(PyValueError::new_err("one code per line"));
        }
        let ok = py.allow_threads(|| {
            self.lines.par_iter_mut().zip(codes.par_iter()).map(|(l, &c)| play(l, c)).all(|x| x)
        });
        if ok { Ok(()) } else { Err(PyValueError::new_err("illegal move code")) }
    }

    /// Everything the search needs about the current positions, in one parallel pass:
    /// (keys N*35 bytes, legal codes as u16 little-endian bytes, legal counts as u16 bytes,
    /// status flags N bytes: 1 check, 2 terminal, 4 mated).
    fn observe<'py>(&self, py: Python<'py>)
        -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        let obs: Vec<([u8; 35], Vec<u16>, u8)> =
            py.allow_threads(|| self.lines.par_iter().map(observe).collect());
        let mut keys = Vec::with_capacity(obs.len() * 35);
        let mut codes = Vec::new();
        let mut counts = Vec::with_capacity(obs.len() * 2);
        let mut flags = Vec::with_capacity(obs.len());
        for (k, c, f) in &obs {
            keys.extend_from_slice(k);
            for x in c {
                codes.extend_from_slice(&x.to_le_bytes());
            }
            counts.extend_from_slice(&(c.len() as u16).to_le_bytes());
            flags.push(*f);
        }
        (PyBytes::new(py, &keys), PyBytes::new(py, &codes), PyBytes::new(py, &counts),
         PyBytes::new(py, &flags))
    }

    fn fens(&self) -> Vec<String> {
        self.lines
            .iter()
            .map(|l| Fen::from_position(l.pos.clone(), EnPassantMode::Legal).to_string())
            .collect()
    }
}

/// perft(fen, depth): leaf count, for checking move generation against python-chess.
#[pyfunction]
fn perft(fen: &str, depth: u32) -> PyResult<u64> {
    Ok(shakmaty::perft(&parse(fen)?, depth))
}

/// syzygy_open(path): open the Syzygy tables in a directory for in-tree probes (Tree.set_tb).
/// Once per process: a second call returns the tables already open if the path is the same,
/// and raises otherwise. -> (WDL + DTZ files added, largest piece count covered).
#[pyfunction]
fn syzygy_open(path: &str) -> PyResult<(usize, usize)> {
    if let Some((p, t)) = TB.get() {
        if p != path {
            return Err(PyValueError::new_err(format!("syzygy tables already open from {p}")));
        }
        return Ok((0, t.max_pieces()));
    }
    let mut t = Tablebase::new();
    let n = t.add_directory(path).map_err(|e| PyValueError::new_err(format!("syzygy {path}: {e}")))?;
    let mp = t.max_pieces();
    let _ = TB.set((path.to_string(), t));
    Ok((n, mp))
}

/// syzygy_wdl(fen): the tables' WDL for the side to move (-2 loss, -1 blessed loss, 0 draw,
/// 1 cursed win, 2 win) as an in-tree probe sees it (the 50-move counter taken as just reset),
/// or None when the tables cannot answer. For tests.
#[pyfunction]
fn syzygy_wdl(fen: &str) -> PyResult<Option<i8>> {
    let p = parse(fen)?;
    Ok(tb().and_then(|t| t.probe_wdl_after_zeroing(&p).ok()).map(|w| w as i8))
}

/// set_chess960(on): Chess960 castling for every position parsed and every move coded from now
/// on (False, the default, = standard chess). Only between searches.
#[pyfunction]
fn set_chess960(on: bool) {
    C960.store(on, Ordering::Relaxed);
}

/// chess960(): whether Chess960 mode is on.
#[pyfunction]
fn chess960() -> bool {
    c960()
}

#[pymodule]
fn gmcore(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Lines>()?;
    m.add_class::<tree::Tree>()?;
    m.add_class::<tree::NnCache>()?;
    m.add_class::<prover::ProverPool>()?;
    m.add_class::<tac_scout::TacScoutPool>()?;
    m.add_function(wrap_pyfunction!(perft, m)?)?;
    m.add_function(wrap_pyfunction!(syzygy_open, m)?)?;
    m.add_function(wrap_pyfunction!(syzygy_wdl, m)?)?;
    m.add_function(wrap_pyfunction!(set_chess960, m)?)?;
    m.add_function(wrap_pyfunction!(chess960, m)?)?;
    Ok(())
}
