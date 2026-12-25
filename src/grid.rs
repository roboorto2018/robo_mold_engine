//! The quad grid: the object cut by a grid of planes (x, y and z, one step apart), so every face of the object is
//! divided into squares (on a face that is not along the axes: into the pieces the planes make); the pieces of one face
//! in one square are joined again and every square is written as two triangles with a diagonal (flag bit 3 + k).
//!
//! The planes cut every face along the same lines, so two faces that share a line are cut at the same points: the grid
//! has no cracks, and a closed object stays closed. Everything is done on the points before they are laid (local).

use std::collections::HashMap;

use crate::{add, cross, dot, len, mul, sub, unit, Object, Tri, V3};

#[derive(Clone, Copy, PartialEq)]
enum Tag {
    /// a line of the object: hard or not; inner = a line inside one face (its triangulation), not a real line
    Orig { hard: bool, inner: bool },
    /// a line of the grid (on a plane)
    Cut,
}

#[derive(Clone, Copy)]
struct Corner { id: u32, tag: Tag }

struct Build {
    v: Vec<V3>,
    keys: HashMap<(u32, u32, u64), u32>,
    /// a point the grid made on a line inside a face: it lies in the middle of a side of a square and goes
    droppable: Vec<bool>,
}

impl Build {
    fn cut_point(&mut self, a: u32, b: u32, plane: u64, axis: usize, value: f64) -> u32 {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        if let Some(&i) = self.keys.get(&(lo, hi, plane)) { return i; }
        let (p, q) = (self.v[lo as usize], self.v[hi as usize]);
        let d = q[axis] - p[axis];
        let t = if d.abs() < 1e-300 { 0.5 } else { ((value - p[axis]) / d).clamp(0.0, 1.0) };
        let mut m = add(p, mul(sub(q, p), t));
        m[axis] = value;
        self.v.push(m);
        self.droppable.push(false);
        let i = (self.v.len() - 1) as u32;
        self.keys.insert((lo, hi, plane), i);
        i
    }
}

/// A convex piece cut by the plane coord[axis] = value: the parts on each side (a side may be missing).
fn split(b: &mut Build, poly: &[Corner], axis: usize, value: f64, plane: u64, eps: f64) -> (Vec<Corner>, Vec<Corner>) {
    let side: Vec<i8> = poly.iter().map(|c| {
        let d = b.v[c.id as usize][axis] - value;
        if d > eps { 1 } else if d < -eps { -1 } else { 0 }
    }).collect();
    if !side.contains(&1) { return (poly.to_vec(), Vec::new()); }
    if !side.contains(&-1) { return (Vec::new(), poly.to_vec()); }
    let (mut neg, mut pos) = (Vec::new(), Vec::new());
    let n = poly.len();
    for i in 0..n {
        let (c, nx) = (poly[i], poly[(i + 1) % n]);
        let (s, sn) = (side[i], side[(i + 1) % n]);
        // the corner itself, with the tag of the side that starts at it; a corner on the plane goes to both parts, and
        // the side that starts there goes on along the plane (Cut) in the part the next corner is not in
        match s {
            1 => pos.push(c),
            -1 => neg.push(c),
            _ => {
                let along = Corner { id: c.id, tag: Tag::Cut };
                if sn > 0 { pos.push(c); neg.push(along); } else if sn < 0 { neg.push(c); pos.push(along); } else { pos.push(c); neg.push(c); }
            }
        }
        if s * sn < 0 {
            let m = b.cut_point(c.id, nx.id, plane, axis, value);
            if let Tag::Orig { inner: true, .. } = c.tag { b.droppable[m as usize] = true; }
            let goes_on = Corner { id: m, tag: c.tag };
            let along = Corner { id: m, tag: Tag::Cut };
            if s > 0 { pos.push(along); neg.push(goes_on); } else { neg.push(along); pos.push(goes_on); }
        }
    }
    (clean(neg), clean(pos))
}

/// Corners that repeat one after the other are one; fewer than 3 corners is no piece.
fn clean(mut p: Vec<Corner>) -> Vec<Corner> {
    let mut out: Vec<Corner> = Vec::with_capacity(p.len());
    for c in p.drain(..) {
        if out.last().map_or(false, |l| l.id == c.id) { continue; }
        out.push(c);
    }
    while out.len() > 1 && out[0].id == out[out.len() - 1].id { out.pop(); }
    if out.len() < 3 { Vec::new() } else { out }
}

/// +obj+ cut into a grid of squares +step+ long. +faces+: for every triangle of the object the face it comes from.
pub fn grid(obj: &Object, faces: &[u32], step: f64) -> (Vec<V3>, Vec<Tri>) {
    let nt = obj.t.len();
    // the lines of the object: hard (from the flags) and inner (both triangles of the same face)
    let mut owners: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (k, (tri, _, _)) in obj.t.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (tri[e], tri[(e + 1) % 3]);
            owners.entry(if a < b { (a, b) } else { (b, a) }).or_default().push(k);
        }
    }
    let face_of = |k: usize| faces.get(k).copied().unwrap_or(k as u32);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &obj.v { for a in 0..3 { lo[a] = lo[a].min(p[a]); hi[a] = hi[a].max(p[a]); } }
    // no more than a few million squares: a step too small for the object is made longer
    let mut step = step.max(1e-9);
    let size: f64 = (0..3).map(|a| (hi[a] - lo[a]).max(0.0)).sum();
    let area: f64 = obj.t.iter().map(|(t, _, _)| len(cross(sub(obj.v[t[1] as usize], obj.v[t[0] as usize]), sub(obj.v[t[2] as usize], obj.v[t[0] as usize]))) * 0.5).sum();
    if area / (step * step) > 3.0e6 { step = (area / 3.0e6).sqrt(); }
    let _ = size;
    let origin: V3 = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let eps = step * 0.02;
    let mut b = Build { v: obj.v.clone(), keys: HashMap::new(), droppable: vec![false; obj.v.len()] };

    // every triangle cut by the planes; the pieces of one face in one square together
    let mut cells: HashMap<(u32, i64, i64, i64), Vec<(Vec<Corner>, usize)>> = HashMap::new();
    let mut order: Vec<(u32, i64, i64, i64)> = Vec::new();
    for (k, (tri, flags, _)) in obj.t.iter().enumerate() {
        let face = face_of(k);
        let start: Vec<Corner> = (0..3).map(|e| {
            let (a, bb) = (tri[e], tri[(e + 1) % 3]);
            let key = if a < bb { (a, bb) } else { (bb, a) };
            let own = &owners[&key];
            let inner = own.len() == 2 && own.iter().all(|&o| face_of(o) == face);
            Corner { id: a, tag: Tag::Orig { hard: flags >> e & 1 == 1, inner } }
        }).collect();
        let mut pieces = vec![start];
        for axis in 0..3 {
            let mut next = Vec::new();
            for piece in pieces {
                let (mn, mx) = piece.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), c| {
                    let x = b.v[c.id as usize][axis];
                    (mn.min(x), mx.max(x))
                });
                let first = ((mn - origin[axis]) / step).ceil() as i64;
                let last = ((mx - origin[axis]) / step).floor() as i64;
                let mut rest = piece;
                for m in first..=last {
                    if rest.is_empty() { break; }
                    let value = origin[axis] + m as f64 * step;
                    let plane = ((axis as u64) << 40) | ((m + (1 << 38)) as u64);
                    let (neg, pos) = split(&mut b, &rest, axis, value, plane, eps);
                    if !neg.is_empty() { next.push(neg); }
                    rest = pos;
                }
                if !rest.is_empty() { next.push(rest); }
            }
            pieces = next;
        }
        for piece in pieces {
            let n = piece.len() as f64;
            let c = piece.iter().fold([0.0; 3], |s, q| add(s, b.v[q.id as usize]));
            let c = mul(c, 1.0 / n);
            let cell = |a: usize| ((c[a] - origin[a]) / step).floor() as i64;
            let key = (face, cell(0), cell(1), cell(2));
            let list = cells.entry(key).or_default();
            if list.is_empty() { order.push(key); }
            list.push((piece, k));
        }
    }

    // the outline of every square first: a point goes only when every outline that has it lets it go
    let mut loops: Vec<(Vec<Corner>, V3, u32, u32)> = Vec::new();
    for key in order {
        let list = &cells[&key];
        let (_, from) = list[0];
        let (mid, normal) = {
            let (tri, _, mid) = obj.t[from];
            (mid, unit(cross(sub(b.v[tri[1] as usize], b.v[tri[0] as usize]), sub(b.v[tri[2] as usize], b.v[tri[0] as usize]))))
        };
        match join(list) {
            Some(lp) => loops.push((lp, normal, mid, from as u32)),
            None => {
                for (piece, k) in list {
                    // written as they are: none of their points can go
                    for c in piece { b.droppable[c.id as usize] = false; }
                    loops.push((piece.clone(), normal, obj.t[*k].2, *k as u32));
                }
            }
        }
    }
    keep_corners(&mut b, &loops);
    let mut out: Vec<Tri> = Vec::with_capacity(nt * 4);
    for (lp, normal, mid, from) in loops {
        let lp: Vec<Corner> = lp.into_iter().filter(|c| !b.droppable[c.id as usize]).collect();
        write(&b, &lp, normal, mid, from, &mut out);
    }
    (b.v, out)
}

/// The pieces of one square joined into one outline (the sides two pieces share go), or None when they do not make
/// one simple outline (a hole inside the square, pieces touching at a corner only).
fn join(list: &[(Vec<Corner>, usize)]) -> Option<Vec<Corner>> {
    if list.len() == 1 { return Some(list[0].0.clone()); }
    let mut sides: HashMap<(u32, u32), Tag> = HashMap::new();
    for (piece, _) in list {
        let n = piece.len();
        for i in 0..n {
            let (a, b) = (piece[i].id, piece[(i + 1) % n].id);
            if sides.remove(&(b, a)).is_none() { sides.insert((a, b), piece[i].tag); }
        }
    }
    let mut next: HashMap<u32, (u32, Tag)> = HashMap::new();
    for (&(a, b), &t) in &sides {
        if next.insert(a, (b, t)).is_some() { return None; }
    }
    let &start = next.keys().min()?; // the same outline every time
    let mut lp = Vec::new();
    let mut at = start;
    loop {
        let (to, tag) = *next.get(&at)?;
        lp.push(Corner { id: at, tag });
        at = to;
        if at == start { break; }
        if lp.len() > next.len() { return None; }
    }
    if lp.len() != next.len() { return None; }
    Some(lp)
}

/// A point the grid made on a line inside a face, in the middle of a side of a square (in a straight line with the
/// corners before and after it), goes. It stays when in any outline it is a corner, or when an outline would be left
/// with less than three points: gone from one square and kept by its neighbour, the object would open there.
fn keep_corners(b: &mut Build, loops: &[(Vec<Corner>, V3, u32, u32)]) {
    loop {
        let mut changed = false;
        for (lp, _, _, _) in loops {
            // the outline without the points that go
            let left: Vec<u32> = lp.iter().map(|c| c.id).filter(|&i| !b.droppable[i as usize]).collect();
            let n = lp.len();
            for i in 0..n {
                let id = lp[i].id as usize;
                if !b.droppable[id] { continue; }
                // the nearest points that stay, before and after
                let stays = |step: usize| (1..n).map(|d| lp[(i + d * step) % n].id as usize).find(|&q| !b.droppable[q]);
                let straight = left.len() >= 3 && match (stays(n - 1), stays(1)) {
                    (Some(a), Some(c)) => {
                        let (d1, d2) = (sub(b.v[id], b.v[a]), sub(b.v[c], b.v[id]));
                        len(cross(d1, d2)) <= 1e-6 * len(d1) * len(d2) && dot(d1, d2) > 0.0
                    }
                    _ => false,
                };
                if !straight { b.droppable[id] = false; changed = true; }
            }
        }
        if !changed { break; }
    }
}

/// One outline as triangles: four corners make a quad (two triangles, the shorter diagonal), more are cut by ears. The
/// lines inside the outline are diagonals (flag bit 3 + k); its sides keep hard (bit k) when they are hard lines.
fn write(b: &Build, lp: &[Corner], normal: V3, mid: u32, from: u32, out: &mut Vec<Tri>) {
    let n = lp.len();
    if n < 3 { return; }
    let hard = |c: &Corner| matches!(c.tag, Tag::Orig { hard: true, .. });
    // 2D on the plane of the face
    let mut u = sub([1.0, 0.0, 0.0], mul(normal, normal[0]));
    if len(u) < 0.3 { u = sub([0.0, 1.0, 0.0], mul(normal, normal[1])); }
    let u = unit(u);
    let w = cross(normal, u);
    let p2: Vec<[f64; 2]> = lp.iter().map(|c| { let p = b.v[c.id as usize]; [dot(p, u), dot(p, w)] }).collect();
    // corner i, corner j are next to each other on the outline: the side between them and whether it is hard
    let side = |i: usize, j: usize| -> Option<bool> {
        if (i + 1) % n == j { Some(hard(&lp[i])) } else if (j + 1) % n == i { Some(hard(&lp[j])) } else { None }
    };
    let push = |i: usize, j: usize, k: usize, out: &mut Vec<Tri>| {
        let mut f = 0u8;
        for (e, (x, y)) in [(i, j), (j, k), (k, i)].into_iter().enumerate() {
            match side(x, y) {
                Some(true) => f |= 1 << e,
                Some(false) => {}
                None => f |= 1 << (3 + e),
            }
        }
        out.push(([lp[i].id, lp[j].id, lp[k].id], f, mid, from));
    };
    if n == 3 { push(0, 1, 2, out); return; }
    let cross2 = |a: [f64; 2], o: [f64; 2], c: [f64; 2]| (a[0] - o[0]) * (c[1] - o[1]) - (a[1] - o[1]) * (c[0] - o[0]);
    if n == 4 {
        let d02 = len(sub(b.v[lp[0].id as usize], b.v[lp[2].id as usize]));
        let d13 = len(sub(b.v[lp[1].id as usize], b.v[lp[3].id as usize]));
        let ok02 = cross2(p2[1], p2[0], p2[2]) * cross2(p2[3], p2[0], p2[2]) < 0.0;
        let ok13 = cross2(p2[0], p2[1], p2[3]) * cross2(p2[2], p2[1], p2[3]) < 0.0;
        if ok02 && (d02 <= d13 || !ok13) { push(0, 1, 2, out); push(0, 2, 3, out); return; }
        if ok13 { push(1, 2, 3, out); push(1, 3, 0, out); return; }
    }
    // ears (the outline turns as the face: counterclockwise seen from its front)
    let mut idx: Vec<usize> = (0..n).collect();
    let area: f64 = (0..n).map(|i| cross2(p2[i], [0.0, 0.0], p2[(i + 1) % n])).sum();
    let ccw = area >= 0.0;
    let mut guard = 0;
    while idx.len() > 3 && guard < n * n {
        guard += 1;
        let m = idx.len();
        let mut cut = None;
        for e in 0..m {
            let (i, j, k) = (idx[(e + m - 1) % m], idx[e], idx[(e + 1) % m]);
            let turn = cross2(p2[j], p2[i], p2[k]);
            let convex = if ccw { turn > 0.0 } else { turn < 0.0 };
            if !convex { continue; }
            let inside = idx.iter().any(|&q| {
                if q == i || q == j || q == k { return false; }
                let (a, bb, c) = (p2[i], p2[j], p2[k]);
                let s1 = cross2(bb, a, p2[q]);
                let s2 = cross2(c, bb, p2[q]);
                let s3 = cross2(a, c, p2[q]);
                (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0)
            });
            if !inside { cut = Some(e); break; }
        }
        let e = cut.unwrap_or(0);
        let (i, j, k) = (idx[(e + m - 1) % m], idx[e], idx[(e + 1) % m]);
        push(i, j, k, out);
        idx.remove(e);
    }
    if idx.len() == 3 { push(idx[0], idx[1], idx[2], out); }
}

/// The diagonals of the quad grid made right for the quad tools (QuadFace Tools, SubD): a quad is two triangles that
/// share ONE diagonal, and no triangle has two. The outlines with more than four corners (cut into several triangles)
/// and the triangles turned or closed up for a solid can leave triangles with two or three diagonals: here every
/// triangle gets at most one. First the squares that are already right; then the triangles left are paired across the
/// soft lines of their face, those with the fewest partners first (a convex pair before a concave one). A triangle with
/// no partner stays a plain triangle. Only the diagonal bits change: no point, triangle or hard line is touched.
pub fn pair_quads(v: &[V3], t: &mut [Tri]) {
    let key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    let mut lines: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
    for (i, x) in t.iter().enumerate() {
        for e in 0..3 { lines.entry(key(x.0[e], x.0[(e + 1) % 3])).or_default().push((i, e)); }
    }
    // the lines two triangles of one face share, not hard on either side: (triangle, side, other, other side)
    let mut all: Vec<(usize, usize, usize, usize)> = lines.values().filter(|l| l.len() == 2).filter_map(|l| {
        let ((i, e), (j, f)) = (l[0], l[1]);
        if i == j || t[i].2 != t[j].2 || t[i].1 >> e & 1 == 1 || t[j].1 >> f & 1 == 1 { return None; }
        Some(if i < j { (i, e, j, f) } else { (j, f, i, e) })
    }).collect();
    all.sort_unstable(); // the same result every time
    let marked = |i: usize, e: usize| t[i].1 >> (3 + e) & 1 == 1;
    let count: Vec<u32> = t.iter().map(|x| (x.1 >> 3 & 7).count_ones()).collect();
    let convex = |&(i, e, j, f): &(usize, usize, usize, usize)| -> bool {
        let (a, b) = (v[t[i].0[e] as usize], v[t[i].0[(e + 1) % 3] as usize]);
        let (c, d) = (v[t[i].0[(e + 2) % 3] as usize], v[t[j].0[(f + 2) % 3] as usize]);
        // the two ends of the diagonal on opposite sides of the other diagonal
        let n = cross(sub(d, c), cross(sub(b, a), sub(c, a)));
        dot(sub(a, c), n) * dot(sub(b, c), n) < 0.0
    };
    let mut used = vec![false; t.len()];
    let mut taken: Vec<(usize, usize, usize, usize)> = Vec::new();
    for &(i, e, j, f) in &all {
        if marked(i, e) && marked(j, f) && count[i] == 1 && count[j] == 1 && !used[i] && !used[j] {
            used[i] = true;
            used[j] = true;
            taken.push((i, e, j, f));
        }
    }
    loop {
        let free: Vec<(usize, usize, usize, usize)> = all.iter().copied().filter(|x| !used[x.0] && !used[x.2]).collect();
        if free.is_empty() { break; }
        let mut partners = vec![0u32; t.len()];
        for x in &free { partners[x.0] += 1; partners[x.2] += 1; }
        let mut best: Vec<((bool, u32, bool), (usize, usize, usize, usize))> = free.iter().map(|x| {
            ((!convex(x), partners[x.0].min(partners[x.2]), !(marked(x.0, x.1) || marked(x.2, x.3))), *x)
        }).collect();
        best.sort_unstable();
        // one pass takes every pair still free, best first; the numbers of partners are then counted again
        let least = best[0].0;
        for (rank, x) in best {
            if rank != least || used[x.0] || used[x.2] { continue; }
            used[x.0] = true;
            used[x.2] = true;
            taken.push(x);
        }
    }
    for x in t.iter_mut() { x.1 &= 7; }
    for (i, e, j, f) in taken {
        t[i].1 |= 1 << (3 + e);
        t[j].1 |= 1 << (3 + f);
    }
}
