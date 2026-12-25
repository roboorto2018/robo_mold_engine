//! A bent object that must stay a solid: SketchUp joins points closer than its tolerance and refuses faces thinner than
//! it, and either one opens a closed object (or makes a line with more than two faces). Here, before the triangles go
//! to SketchUp, every line shorter than +min+ is closed up (its two points become one, only when that keeps every line
//! with two faces and turns no face over) and every triangle thinner than +min+ is turned (its long side swapped for the
//! other diagonal) or closed up. Lines are only moved along the mesh, never joined across it, so a closed object stays
//! closed. The hard lines and the quad diagonals follow their points.

use std::collections::{HashMap, HashSet};

use crate::{cross, dot, len, mul, add, sub, Tri, V3};

/// twice the area under which a triangle has none (square inches)
const FLAT: f64 = 1e-9;
/// the height under which SketchUp cannot make a triangle (its tolerance is 0.001 inch), with some room
const THIN: f64 = 0.0013;

fn key(a: u32, b: u32) -> (u32, u32) { if a < b { (a, b) } else { (b, a) } }

struct Mesh<'a> {
    p: &'a mut Vec<V3>,
    local: &'a mut Vec<V3>,
    tris: Vec<[u32; 3]>,
    alive: Vec<bool>,
    vt: Vec<Vec<usize>>,
    hard: HashSet<(u32, u32)>,
    diag: HashSet<(u32, u32)>,
    /// the face and the source triangle of every triangle: they give its material and the place of its texture
    from: Vec<(u32, u32)>,
}

impl<'a> Mesh<'a> {
    fn normal2(&self, t: [u32; 3]) -> V3 {
        let (a, b, c) = (self.p[t[0] as usize], self.p[t[1] as usize], self.p[t[2] as usize]);
        cross(sub(b, a), sub(c, a))
    }

    fn around(&self, v: u32) -> Vec<usize> {
        let mut out: Vec<usize> = self.vt[v as usize].iter().copied().filter(|&t| self.alive[t] && self.tris[t].contains(&v)).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    fn neighbours(&self, v: u32) -> HashSet<u32> {
        let mut s = HashSet::new();
        for t in self.around(v) { for &w in &self.tris[t] { if w != v { s.insert(w); } } }
        s
    }

    /// The smallest height of a triangle (twice its area over its longest side).
    fn height(&self, t: [u32; 3]) -> f64 {
        let (a, b, c) = (self.p[t[0] as usize], self.p[t[1] as usize], self.p[t[2] as usize]);
        let l = len(sub(b, a)).max(len(sub(c, b))).max(len(sub(a, c)));
        if l <= 0.0 { 0.0 } else { len(cross(sub(b, a), sub(c, a))) / l }
    }

    /// The points u and v become one, in their middle, when every line keeps two faces and no face turns over.
    fn collapse(&mut self, u: u32, v: u32) -> bool {
        let shared: Vec<usize> = self.around(u).into_iter().filter(|&t| self.tris[t].contains(&v)).collect();
        if shared.len() != 2 { return false; }
        let opposite: HashSet<u32> = shared.iter().map(|&t| *self.tris[t].iter().find(|&&w| w != u && w != v).unwrap()).collect();
        let common: HashSet<u32> = self.neighbours(u).intersection(&self.neighbours(v)).copied().collect();
        if common != opposite || opposite.len() != 2 { return false; }
        // a hard corner stays where it is; else the middle
        let hu = self.hard.iter().filter(|e| e.0 == u || e.1 == u).count();
        let hv = self.hard.iter().filter(|e| e.0 == v || e.1 == v).count();
        let (pu, pv) = (self.p[u as usize], self.p[v as usize]);
        let m = if hu > hv { pu } else if hv > hu { pv } else { mul(add(pu, pv), 0.5) };
        let (lu, lv) = (self.local[u as usize], self.local[v as usize]);
        let lm = if hu > hv { lu } else if hv > hu { lv } else { mul(add(lu, lv), 0.5) };
        // no face turned over, none left too thin
        let moved: Vec<usize> = self.around(u).into_iter().chain(self.around(v)).filter(|t| !shared.contains(t)).collect();
        for &t in &moved {
            let before = self.normal2(self.tris[t]);
            let after_tri = self.tris[t].map(|w| if w == u || w == v { u } else { w });
            let keep = self.p[u as usize];
            self.p[u as usize] = m;
            let after = self.normal2(after_tri);
            self.p[u as usize] = keep;
            // (a triangle with no area already has no side to turn over: it does not stop the others)
            if len(before) >= FLAT && (dot(before, after) <= 0.0 || len(after) < FLAT) { return false; }
        }
        self.p[u as usize] = m;
        self.local[u as usize] = lm;
        for &t in &shared { self.alive[t] = false; }
        for t in self.around(v) {
            for w in self.tris[t].iter_mut() { if *w == v { *w = u; } }
            self.vt[u as usize].push(t);
        }
        // the lines of v become lines of u (a line made twice keeps hard / diagonal when either one was)
        let hv_lines: Vec<(u32, u32)> = self.hard.iter().filter(|e| e.0 == v || e.1 == v).copied().collect();
        for e in hv_lines { self.hard.remove(&e); let w = if e.0 == v { e.1 } else { e.0 }; if w != u { self.hard.insert(key(u, w)); } }
        let dv_lines: Vec<(u32, u32)> = self.diag.iter().filter(|e| e.0 == v || e.1 == v).copied().collect();
        for e in dv_lines { self.diag.remove(&e); let w = if e.0 == v { e.1 } else { e.0 }; if w != u { self.diag.insert(key(u, w)); } }
        self.hard.remove(&key(u, u));
        true
    }

    /// The long side a-b of triangle t swapped for the other diagonal of the two triangles on it. Only for a triangle
    /// thinner than the smallest size: its third point lies on a-b, so a hard line a-b goes on through that point.
    /// The two triangles on the side a-b: t, going a -> b, with the third point c, and o with the third point d.
    fn pair(&self, t: usize, a: u32, b: u32) -> Option<(usize, u32, u32, u32, u32)> {
        let other: Vec<usize> = self.around(a).into_iter().filter(|&o| o != t && self.tris[o].contains(&b)).collect();
        if other.len() != 1 { return None; }
        let o = other[0];
        let c = *self.tris[t].iter().find(|&&w| w != a && w != b).unwrap();
        let d = *self.tris[o].iter().find(|&&w| w != a && w != b).unwrap();
        if c == d || self.neighbours(c).contains(&d) { return None; }
        let tt = self.tris[t];
        let i = tt.iter().position(|&w| w == a).unwrap();
        let (a, b) = if tt[(i + 1) % 3] == b { (a, b) } else { (b, a) };
        Some((o, a, b, c, d))
    }

    /// The side a-b swapped for c-d. A hard line a-b (only swapped when c lies on it) goes on through c. t is the thin
    /// triangle (c about on a-b): both new triangles lie where o was, also the one in the place of t, so it takes the
    /// face and the source of o (else, across a line between two faces, it got the material and texture of the wrong one).
    fn swap(&mut self, t: usize, o: usize, a: u32, b: u32, c: u32, d: u32) {
        self.from[t] = self.from[o];
        let was_diag = self.diag.remove(&key(a, b));
        self.tris[t] = [a, d, c];
        self.tris[o] = [d, b, c];
        self.vt[d as usize].push(t);
        self.vt[c as usize].push(o);
        if was_diag { self.diag.insert(key(c, d)); }
        if self.hard.remove(&key(a, b)) {
            self.hard.insert(key(a, c));
            self.hard.insert(key(c, b));
        }
    }

    /// The long side a-b of a thin triangle t swapped for the other diagonal of the two triangles on it, when no face
    /// turns over and the thinner of the two gets less thin.
    fn turn(&mut self, t: usize, a: u32, b: u32, min: f64) -> bool {
        let Some((o, a, b, c, d)) = self.pair(t, a, b) else { return false; };
        // a hard line only when the third point lies on it
        if self.hard.contains(&key(a, b)) && self.height(self.tris[t]) >= min { return false; }
        let (n1, n2) = ([a, d, c], [d, b, c]);
        let before = add(self.normal2(self.tris[t]), self.normal2(self.tris[o]));
        if dot(self.normal2(n1), before) <= 0.0 || dot(self.normal2(n2), before) <= 0.0 { return false; }
        let old = self.height(self.tris[t]).min(self.height(self.tris[o]));
        if self.height(n1).min(self.height(n2)) <= old { return false; }
        self.swap(t, o, a, b, c, d);
        true
    }

    /// How much the triangles +list+ lack of the height SketchUp needs, all together.
    fn lack(&self, list: &[usize]) -> f64 {
        list.iter().map(|&u| (THIN - self.height(self.tris[u])).max(0.0)).sum()
    }

    /// A triangle thinner than SketchUp can make that no turn or joining could take away: its third point is pushed off
    /// the long side (about a thousandth of an inch), on the side of the triangle itself or, with no area at all, away
    /// from the triangle across that side. Only when the triangles round the point lack less height afterwards and none
    /// of the others turns over.
    fn lift(&mut self, t: usize) -> bool {
        let tri = self.tris[t];
        if self.height(tri) >= THIN * 0.8 { return false; }
        let side = |m: &Mesh, k: usize| len(sub(m.p[tri[(k + 1) % 3] as usize], m.p[tri[k] as usize]));
        let mut k = 0;
        for j in 1..3 { if side(self, j) > side(self, k) { k = j; } }
        let (a, b, c) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
        let (pa, ab) = (self.p[a as usize], sub(self.p[b as usize], self.p[a as usize]));
        if len(ab) <= 0.0 { return false; }
        let off = |q: V3| {
            let w = sub(q, pa);
            sub(w, mul(ab, dot(w, ab) / dot(ab, ab)))
        };
        let own = off(self.p[c as usize]);
        let mut ways: Vec<V3> = Vec::new();
        if len(own) > 1e-7 { ways.push(mul(own, 1.0 / len(own))); }
        for o in self.around(a) {
            if o == t || !self.tris[o].contains(&b) { continue; }
            let d = *self.tris[o].iter().find(|&&w| w != a && w != b).unwrap();
            let w = off(self.p[d as usize]);
            if len(w) > 1e-7 { ways.push(mul(w, -1.0 / len(w))); }
        }
        // the third point first; when it cannot go, an end of the long side the other way (twice as far: that side
        // turns about its other end)
        let foot = sub(self.p[c as usize], own);
        for (v, sign) in [(c, 1.0), (a, -2.0), (b, -2.0)] {
            let list = self.around(v);
            let before = self.lack(&list);
            let normals: Vec<V3> = list.iter().map(|&u| self.normal2(self.tris[u])).collect();
            let heights: Vec<f64> = list.iter().map(|&u| self.height(self.tris[u])).collect();
            let keep = self.p[v as usize];
            for &way in &ways {
                self.p[v as usize] = if v == c { add(foot, mul(way, THIN)) } else { add(keep, mul(way, sign * THIN)) };
                let turned = list.iter().enumerate().any(|(i, &u)| heights[i] >= THIN && dot(normals[i], self.normal2(self.tris[u])) <= 0.0);
                if !turned && self.lack(&list) < before - 1e-7 { return true; }
                self.p[v as usize] = keep;
            }
        }
        false
    }

    /// A triangle with no area (three points on one line: SketchUp cannot make it, and the solid stays open there): the
    /// triangle on its long side is cut at the third point. When that one has no area either, only towards a shorter
    /// side, so the steps always end.
    fn unflat(&mut self, t: usize) -> bool {
        let tri = self.tris[t];
        if len(self.normal2(tri)) >= FLAT { return false; }
        let side = |m: &Mesh, x: u32, y: u32| len(sub(m.p[x as usize], m.p[y as usize]));
        let mut k = 0;
        for j in 1..3 { if side(self, tri[j], tri[(j + 1) % 3]) > side(self, tri[k], tri[(k + 1) % 3]) { k = j; } }
        let Some((o, a, b, c, d)) = self.pair(t, tri[k], tri[(k + 1) % 3]) else { return false; };
        if len(self.normal2(self.tris[o])) < FLAT && side(self, c, d) >= side(self, a, b) - 1e-9 { return false; }
        self.swap(t, o, a, b, c, d);
        true
    }
}

/// +p+ the laid points, +local+ the same before being laid, +t+ the triangles: cleaned in place for SketchUp.
pub fn clean(p: &mut Vec<V3>, local: &mut Vec<V3>, t: &mut Vec<Tri>, min: f64) {
    let mut hard = HashSet::new();
    let mut diag = HashSet::new();
    let mut vt = vec![Vec::new(); p.len()];
    for (i, (tri, f, _, _)) in t.iter().enumerate() {
        for k in 0..3 {
            let e = key(tri[k], tri[(k + 1) % 3]);
            if f >> k & 1 == 1 { hard.insert(e); }
            if f >> (3 + k) & 1 == 1 { diag.insert(e); }
            vt[tri[k] as usize].push(i);
        }
    }
    let tris: Vec<[u32; 3]> = t.iter().map(|x| x.0).collect();
    let n = tris.len();
    let from = t.iter().map(|x| (x.2, x.3)).collect();
    let mut m = Mesh { p, local, tris, alive: vec![true; n], vt, hard, diag, from };
    for _pass in 0..30 {
        let mut changed = false;
        for ti in 0..n {
            if !m.alive[ti] { continue; }
            let tri = m.tris[ti];
            let sides: Vec<(f64, u32, u32)> = (0..3).map(|k| {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                (len(sub(m.p[a as usize], m.p[b as usize])), a, b)
            }).collect();
            let short = sides.iter().copied().fold(sides[0], |x, y| if y.0 < x.0 { y } else { x });
            let long = sides.iter().copied().fold(sides[0], |x, y| if y.0 > x.0 { y } else { x });
            if short.0 < min {
                if m.collapse(short.1, short.2) { changed = true; continue; }
            }
            if m.height(tri) < min {
                if m.turn(ti, long.1, long.2, min) { changed = true; continue; }
                if m.collapse(short.1, short.2) { changed = true; continue; }
            }
        }
        if !changed { break; }
    }
    // last: no triangle without area may stay
    for _pass in 0..200 {
        let mut changed = false;
        for ti in 0..n {
            if m.alive[ti] && m.unflat(ti) { changed = true; }
        }
        if !changed { break; }
    }
    // what is still thinner than SketchUp can make
    for _pass in 0..20 {
        let mut changed = false;
        for ti in 0..n {
            if m.alive[ti] && m.lift(ti) { changed = true; }
        }
        if !changed { break; }
    }
    let Mesh { tris, alive, hard, diag, from, .. } = m;
    let mut out = Vec::with_capacity(n);
    let mut seen: HashMap<[u32; 3], ()> = HashMap::new();
    for (i, tri) in tris.iter().enumerate() {
        if !alive[i] || tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] { continue; }
        let mut s = *tri;
        s.sort_unstable();
        if seen.insert(s, ()).is_some() { continue; }
        let mut f = 0u8;
        for k in 0..3 {
            let e = key(tri[k], tri[(k + 1) % 3]);
            if hard.contains(&e) { f |= 1 << k; }
            if diag.contains(&e) { f |= 1 << (3 + k); }
        }
        out.push((*tri, f, from[i].0, from[i].1));
    }
    *t = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thin triangle of one face turned with its neighbour of another face: both new triangles lie on the neighbour,
    /// so both take its face (material) and its source triangle (texture).
    #[test]
    fn a_turned_thin_triangle_takes_the_face_of_its_neighbour() {
        let mut p: Vec<V3> = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 0.001, 0.0], [5.0, 0.0, -5.0]];
        let mut local = p.clone();
        let mut t: Vec<Tri> = vec![([0, 1, 2], 0, 1, 1), ([1, 0, 3], 0, 2, 2)];
        clean(&mut p, &mut local, &mut t, 0.004);
        assert_eq!(t.len(), 2);
        assert!(t.iter().all(|x| x.2 == 2 && x.3 == 2), "{t:?}");
    }

    /// A thin triangle that the turning and joining steps leave gets the height
    /// SketchUp needs, and the closed object (a flat tetrahedron here) stays closed.
    #[test]
    fn a_triangle_too_thin_for_sketchup_is_pushed_open() {
        let mut p: Vec<V3> = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 0.0002, 0.0], [5.0, 3.0, 4.0]];
        let mut local = p.clone();
        let mut t: Vec<Tri> = vec![([0, 2, 1], 0, 0, 0), ([0, 1, 3], 0, 1, 1), ([1, 2, 3], 0, 2, 2), ([2, 0, 3], 0, 3, 3)];
        // min 0: no joining and no turning, only the last step
        clean(&mut p, &mut local, &mut t, 0.0);
        assert_eq!(t.len(), 4);
        for x in &t {
            let (a, b, c) = (p[x.0[0] as usize], p[x.0[1] as usize], p[x.0[2] as usize]);
            let long = len(sub(b, a)).max(len(sub(c, b))).max(len(sub(a, c)));
            assert!(len(cross(sub(b, a), sub(c, a))) / long > 0.001, "{p:?}");
        }
    }
}
