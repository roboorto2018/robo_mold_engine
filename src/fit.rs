//! Fit to the surface: a surface with four sides mapped onto a square (u along its width, v along its length, both 0 to
//! 1), so the footprint of the object can be stretched from border to border.
//!
//! The border is the outer loop of the lines with one triangle only. Its four corners are the points where the surface
//! itself turns (either way): pi minus the angles of the triangles around the point (measured on the surface, so a curved panel or a
//! vault counts as a flat sheet does). A round or finely divided border turns a little at every point and has no
//! corner there. The inner points are placed with mean value weights (Floater), the points of a side along it by their
//! real distance: the square is never folded over. The map is made once for a surface; the rotation of the object only
//! chooses which side is the first one of its width.

use crate::{add, bary2, dot, len, mul, sub, unit, Surface, V3};
use std::collections::HashMap;

/// a turn of the border at one point (degrees) above this is surely a corner
const CORNER_DEG: f64 = 35.0;
/// with fewer than four of those, the four sharpest turns count if each is above this and clearly above the next one
const CORNER_LOW_DEG: f64 = 12.0;
const SWEEPS: usize = 30_000;

pub struct Fit {
    /// (u, v) of every point of the surface on the square, the first side of the border along u at v = 0
    pub uv: Vec<[f64; 2]>,
    /// the four sides from corner to corner, counter-clockwise seen from the front of the surface (points of the surface)
    pub sides: Vec<Vec<u32>>,
    long: [f64; 4],
    cell: usize,
    cells: Vec<Vec<u32>>,
}

/// The outer border of the surface: the points of the longest loop of lines with one triangle only, in the turn of the
/// triangles (counter-clockwise seen from the front of the surface).
fn border(s: &Surface) -> Option<Vec<u32>> {
    let mut lines: HashMap<(u32, u32), i32> = HashMap::new();
    for t in &s.t {
        for k in 0..3 { *lines.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1; }
    }
    let mut next: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in lines.keys() {
        if a != b && !lines.contains_key(&(b, a)) { next.entry(a).or_default().push(b); }
    }
    let mut starts: Vec<u32> = next.keys().copied().collect();
    starts.sort_unstable();
    for list in next.values_mut() { list.sort_unstable(); }
    let mut best: Option<(f64, Vec<u32>)> = None;
    for start in starts {
        let mut lp = vec![start];
        let mut at = start;
        let closed = loop {
            let Some(b) = next.get_mut(&at).and_then(|l| l.pop()) else { break false };
            if b == start { break true; }
            lp.push(b);
            at = b;
        };
        if !closed || lp.len() < 3 { continue; }
        let long: f64 = (0..lp.len()).map(|i| len(sub(s.v[lp[(i + 1) % lp.len()] as usize], s.v[lp[i] as usize]))).sum();
        if best.as_ref().map_or(true, |b| long > b.0) { best = Some((long, lp)); }
    }
    best.map(|b| b.1)
}

/// The angle of triangle `t` at its point `i`.
fn angle_at(s: &Surface, t: usize, i: u32) -> f64 {
    let c = s.t[t];
    let Some(k) = (0..3).find(|&k| c[k] == i) else { return 0.0 };
    let o = s.v[i as usize];
    let a = unit(sub(s.v[c[(k + 1) % 3] as usize], o));
    let b = unit(sub(s.v[c[(k + 2) % 3] as usize], o));
    dot(a, b).clamp(-1.0, 1.0).acos()
}

/// The places in the border loop of its four corners, or the number of corners found.
fn corners(s: &Surface, lp: &[u32]) -> Result<[usize; 4], usize> {
    let mut turns: Vec<(f64, usize)> = (0..lp.len()).map(|i| {
        let around: f64 = s.vt[lp[i] as usize].iter().map(|&t| angle_at(s, t as usize, lp[i])).sum();
        // a corner turning inwards counts too
        ((std::f64::consts::PI - around).to_degrees().abs(), i)
    }).collect();
    turns.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let sure = turns.iter().filter(|t| t.0 > CORNER_DEG).count();
    let weak = sure < 4 && turns.len() >= 4 && turns[3].0 > CORNER_LOW_DEG && turns.get(4).map_or(true, |t| t.0 < turns[3].0 * 0.6);
    if sure != 4 && !weak { return Err(sure); }
    let mut four = [turns[0].1, turns[1].1, turns[2].1, turns[3].1];
    four.sort_unstable();
    Ok(four)
}

/// Mean value weights of the neighbours of every inner point (positive: every point lands inside its neighbours).
fn weights(s: &Surface, i: usize) -> Vec<(u32, f64)> {
    let mut w: HashMap<u32, f64> = HashMap::new();
    let o = s.v[i];
    for &t in &s.vt[i] {
        let c = s.t[t as usize];
        let Some(k) = (0..3).find(|&k| c[k] as usize == i) else { continue };
        let (a, b) = (c[(k + 1) % 3], c[(k + 2) % 3]);
        let (da, db) = (sub(s.v[a as usize], o), sub(s.v[b as usize], o));
        let angle = dot(unit(da), unit(db)).clamp(-1.0, 1.0).acos();
        let half = (angle / 2.0).tan().min(1.0e3);
        *w.entry(a).or_insert(0.0) += half / len(da).max(1e-12);
        *w.entry(b).or_insert(0.0) += half / len(db).max(1e-12);
    }
    let mut out: Vec<(u32, f64)> = w.into_iter().filter(|x| x.1.is_finite() && x.1 > 0.0).collect();
    out.sort_unstable_by_key(|x| x.0);
    let total: f64 = out.iter().map(|x| x.1).sum();
    if total > 0.0 { for x in out.iter_mut() { x.1 /= total; } }
    out
}

impl Fit {
    /// The surface mapped onto the square; "fit:closed" for a surface with no border, "fit:corners n" for one without
    /// four sides.
    pub fn new(s: &Surface) -> Result<Fit, String> {
        let lp = border(s).ok_or("fit:closed")?;
        let c = corners(s, &lp).map_err(|n| format!("fit:corners {}", n))?;
        let n = lp.len();
        let mut sides: Vec<Vec<u32>> = Vec::with_capacity(4);
        let mut long = [0.0; 4];
        let mut uv = vec![[f64::NAN; 2]; s.v.len()];
        for t in &s.t { for &i in t { uv[i as usize] = [0.5, 0.5]; } }
        let mut fixed = vec![false; s.v.len()];
        for k in 0..4 {
            // the side from a corner to the next, with the distance of every point along it
            let mut points = vec![lp[c[k]]];
            let mut along = vec![0.0];
            let mut i = c[k];
            while i != c[(k + 1) % 4] {
                let j = (i + 1) % n;
                along.push(along.last().unwrap() + len(sub(s.v[lp[j] as usize], s.v[lp[i] as usize])));
                points.push(lp[j]);
                i = j;
            }
            let total: f64 = *along.last().unwrap();
            if !(total > 1e-9) { return Err("fit:corners 0".into()); }
            for (p, d) in points.iter().zip(&along) {
                let f = d / total;
                uv[*p as usize] = match k { 0 => [f, 0.0], 1 => [1.0, f], 2 => [1.0 - f, 1.0], _ => [0.0, 1.0 - f] };
                fixed[*p as usize] = true;
            }
            long[k] = total;
            sides.push(points);
        }
        relax(s, &sides, &fixed, &mut uv);
        // a grid of the triangles on the square
        let cell = (((s.t.len() / 2) as f64).sqrt() as usize).clamp(1, 512);
        let mut cells = vec![Vec::new(); cell * cell];
        let at = |x: f64| ((x * cell as f64).floor().max(0.0) as usize).min(cell - 1);
        for (k, t) in s.t.iter().enumerate() {
            let q = t.map(|i| uv[i as usize]);
            if !(cross2(q) > 0.0) { continue; } // folded or flat on the square
            let x = [q[0][0].min(q[1][0]).min(q[2][0]), q[0][0].max(q[1][0]).max(q[2][0])];
            let y = [q[0][1].min(q[1][1]).min(q[2][1]), q[0][1].max(q[1][1]).max(q[2][1])];
            for j in at(y[0])..=at(y[1]) {
                for i in at(x[0])..=at(x[1]) { cells[j * cell + i].push(k as u32); }
            }
        }
        Ok(Fit { uv, sides, long, cell, cells })
    }

    /// The point of the surface near the middle of its four corners.
    pub fn middle(&self, s: &Surface) -> V3 {
        self.sides.iter().fold([0.0; 3], |m, side| add(m, mul(s.v[side[0] as usize], 0.25)))
    }

    /// The side the width of the object runs along: the one whose direction (with the facing one) is nearest to `want`.
    pub fn first(&self, s: &Surface, want: V3) -> usize {
        let chord = |k: usize| sub(s.v[*self.sides[k].last().unwrap() as usize], s.v[self.sides[k][0] as usize]);
        let score = |k: usize| dot(unit(sub(chord(k), chord((k + 2) % 4))), want);
        (0..4).max_by(|&a, &b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0)
    }

    /// The width and the length of the surface with that first side: the mean length of two facing sides.
    pub fn size(&self, first: usize) -> [f64; 2] {
        let l = |k: usize| self.long[(first + k) % 4];
        [(l(0) + l(2)) / 2.0, (l(1) + l(3)) / 2.0]
    }

    /// The triangle of the surface and (u, v) in it for a point of the square. Outside the square (or over a hole): the
    /// triangle nearest to it, with (u, v) carried on beyond the triangle.
    pub fn locate(&self, s: &Surface, p: [f64; 2]) -> Option<(usize, f64, f64)> {
        let c = self.cell as i64;
        let inside = [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)];
        let at = |x: f64| ((x * c as f64).floor() as i64).clamp(0, c - 1);
        let (ci, cj) = (at(inside[0]), at(inside[1]));
        let mut best: Option<(usize, f64)> = None;
        let mut found_at: Option<i64> = None;
        for r in 0..c {
            for j in (cj - r).max(0)..=(cj + r).min(c - 1) {
                for i in (ci - r).max(0)..=(ci + r).min(c - 1) {
                    if (i - ci).abs() != r && (j - cj).abs() != r { continue; } // the ring only
                    for &k in &self.cells[(j * c + i) as usize] {
                        let d = self.gap(s, k as usize, inside);
                        if best.map_or(true, |b| d < b.1) { best = Some((k as usize, d)); }
                    }
                }
            }
            if best.map_or(false, |b| b.1 < 1e-20) { break; }
            if best.is_some() {
                let since = *found_at.get_or_insert(r);
                if r > since { break; }
            }
        }
        let k = best?.0;
        let q = s.t[k].map(|n| self.uv[n as usize]);
        bary2(p, q[0], q[1], q[2]).map(|(u, w)| (k, u, w))
    }

    /// How far (squared, on the square) a point is from triangle `k`; 0 inside it.
    fn gap(&self, s: &Surface, k: usize, p: [f64; 2]) -> f64 {
        let q = s.t[k].map(|n| self.uv[n as usize]);
        let Some((u, w)) = bary2(p, q[0], q[1], q[2]) else { return f64::INFINITY };
        if u >= -1e-9 && w >= -1e-9 && u + w <= 1.0 + 1e-9 { return 0.0; }
        let f = |i: usize| [q[i][0], q[i][1], 0.0];
        let (cu, cw) = crate::closest_on_triangle([p[0], p[1], 0.0], f(0), f(1), f(2));
        let x = q[0][0] * (1.0 - cu - cw) + q[1][0] * cu + q[2][0] * cw - p[0];
        let y = q[0][1] * (1.0 - cu - cw) + q[1][1] * cu + q[2][1] * cw - p[1];
        x * x + y * y
    }
}

/// A point of the square as turned for the side `first` (its width along that side) in the square of the map.
pub fn to_map(first: usize, p: [f64; 2]) -> [f64; 2] {
    match first { 1 => [1.0 - p[1], p[0]], 2 => [1.0 - p[0], 1.0 - p[1]], 3 => [p[1], 1.0 - p[0]], _ => p }
}

/// The other way round.
pub fn from_map(first: usize, m: [f64; 2]) -> [f64; 2] {
    match first { 1 => [m[1], 1.0 - m[0]], 2 => [1.0 - m[0], 1.0 - m[1]], 3 => [1.0 - m[1], m[0]], _ => m }
}

/// The inner points (those around a hole too) moved until each is the weighted middle of its neighbours.
fn relax(s: &Surface, sides: &[Vec<u32>], fixed: &[bool], uv: &mut [[f64; 2]]) {
    let free: Vec<(usize, Vec<(u32, f64)>)> = (0..s.v.len()).filter(|&i| !fixed[i] && !s.vt[i].is_empty()).map(|i| (i, weights(s, i))).collect();
    if free.is_empty() { return; }
    // a first guess from the distances to the four sides saves most of the sweeps
    let thin: Vec<Vec<V3>> = sides.iter().map(|side| side.iter().step_by((side.len() / 64).max(1)).map(|&q| s.v[q as usize]).collect()).collect();
    for (i, _) in &free {
        let p = s.v[*i];
        let near = |k: usize| thin[k].iter().map(|&q| len(sub(q, p))).fold(f64::INFINITY, f64::min);
        let (b, r, t, l) = (near(0), near(1), near(2), near(3));
        uv[*i] = [l / (l + r).max(1e-12), b / (b + t).max(1e-12)];
    }
    // over-relaxation; plain again if the sweeps stop getting better
    let mut omega = (2.0 / (1.0 + (std::f64::consts::PI / (free.len() as f64).sqrt().max(2.0)).sin())).min(1.9);
    let mut mark = f64::INFINITY;
    for sweep in 0..SWEEPS {
        let mut moved = 0.0f64;
        for (i, w) in &free {
            if w.is_empty() { continue; }
            let (mut a, mut b) = (0.0, 0.0);
            for &(q, k) in w { a += uv[q as usize][0] * k; b += uv[q as usize][1] * k; }
            let old = uv[*i];
            let new = [(old[0] + (a - old[0]) * omega).clamp(0.0, 1.0), (old[1] + (b - old[1]) * omega).clamp(0.0, 1.0)];
            moved = moved.max((new[0] - old[0]).abs()).max((new[1] - old[1]).abs());
            uv[*i] = new;
        }
        if moved < 1e-9 { break; }
        if sweep % 200 == 199 {
            if moved > mark * 0.9 { omega = 1.0 + (omega - 1.0) * 0.5; }
            mark = moved;
        }
    }
}

fn cross2(q: [[f64; 2]; 3]) -> f64 { (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]) }
