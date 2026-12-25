//! robo mold engine, protocol 7.
//!
//! Stays open while the robo mold tool works and answers on stdin / stdout, so the live preview costs a few
//! milliseconds per mouse move instead of a program start. Every request is `[cmd u8][len u32][payload]`, every answer
//! `[status u8 (0 ok, 1 error)][len u32][payload]`, little-endian.
//!
//!   V            -> protocol u32
//!   S surface    nv u32, nv * 3 f64, nt u32, nt * 3 u32 (triangles turned as their faces)
//!   P proxy      n u32, n * 3 f64 (the simplified object, pairs of points = lines, in its local coordinates)
//!   O object     nv u32, nv * 3 f64, nt u32, nt * (3 u32, flags u8, face u32); flags bit k = edge k is a hard line
//!   F faces      n u32, n * u32: for every triangle of the object the face it comes from (the quad grid joins the
//!                pieces of one face)
//!   H hit        ray origin 3 f64, direction 3 f64 -> found u8, tri u32, u f64, v f64, point 3 f64, normal 3 f64
//!   C closest    point 3 f64 -> as H
//!   M map        tri u32, u f64, v f64, angle f64 (degrees), scale f64, zscale f64, offset f64, side f64 (shift along
//!                the green axis of the object, after the scale), flags u8 (bit0 the
//!                other side, bit1 projection from above, bit2 a quad grid: triangle flags bit 3 + k = side k a diagonal, bit3 kept a solid, bit4 detail Original: the object cut only on the lines of the surface), what u8 (0 proxy, 1 object), edge f64 (longest line of the
//!                object, local units, for what = 1), min f64 (a solid: the shortest line and the thinnest triangle kept, inches); with flags bit5 (fit to the surface) then: axes u8 (bit0 the width, bit1 the
//!                length), margin f64, copies u32, the footprint of the object x0 x1 y0 y1 (f64), parts f64 (what = 1:
//!                the stretched object cut into lines no longer than its size / parts, nor shorter than edge)
//!                -> proxy: n u32, n * 3 f64 ; object: nv u32, nv * 3 f64 (laid), nv * 3 f64 (the same points before
//!                   being laid, local), nt u32, nt * (3 u32, flags u8, face u32, source triangle u32): the source
//!                   triangle and the local points let the texture of the object be placed again on the bent faces
//!   G sides      angle f64, flags u8 (bit0 the other side) -> the four sides of the surface, the first one along the
//!                width of a fitted object: 4 * (n u32, n * 3 f64), width f64, length f64. Errors "fit:closed",
//!                "fit:corners n" (not four sides)
//!   Q            quit
//!
//! Local coordinates of the object: x, y lie on the surface (its footprint), z goes along the normal of the surface.
//! "Wrap" lays x, y on the surface with a discrete exponential map from the point under the mouse: distances are
//! measured along the surface, so the object is bent but not stretched. "Projection" drops x, y vertically.

// No console window on Windows: SketchUp starts the engine with its own pipes; a console program started by a windowed
// program gets a terminal window of its own (Windows Terminal on Windows 11), which also takes its input and output.
#![windows_subsystem = "windows"]

mod cut;
mod fit;
mod grid;
mod solid;

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::io::{self, BufReader, BufWriter, Read, Write};

const PROTOCOL: u32 = 7; // 7: B flag 128 = cut off what goes beyond the end of the line; 6: B flag 64 = Z locked on a line; 5: fit to the surface (M, G); the plugin and both engines go together
const MAX_DEPTH: u32 = 12;
/// the shortest line and the thinnest triangle kept in a solid (inches; SketchUp joins points closer than 0.001): the
/// standard one, and the limits of the one asked for
const SOLID_MIN: f64 = 0.004;
const SOLID_MIN_TOP: f64 = 2.0;

fn solid_min(asked: f64) -> f64 { if asked.is_finite() { asked.clamp(0.001, SOLID_MIN_TOP) } else { SOLID_MIN } }

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn mul(a: V3, k: f64) -> V3 { [a[0] * k, a[1] * k, a[2] * k] }
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn len(a: V3) -> f64 { dot(a, a).sqrt() }
fn unit(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-15 { mul(a, 1.0 / l) } else { [0.0, 0.0, 1.0] }
}

// ------------------------------------------------------------------ reading and writing

struct Cur<'a> { b: &'a [u8], i: usize }

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.i + n > self.b.len() { return Err("short request".into()); }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> Result<f64, String> { Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn v3(&mut self) -> Result<V3, String> { Ok([self.f64()?, self.f64()?, self.f64()?]) }
    fn count(&mut self, each: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n.saturating_mul(each) > self.b.len() - self.i { return Err("count too large".into()); }
        Ok(n)
    }
}

#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn u8(&mut self, x: u8) { self.0.push(x); }
    fn u32(&mut self, x: u32) { self.0.extend_from_slice(&x.to_le_bytes()); }
    fn f64(&mut self, x: f64) { self.0.extend_from_slice(&x.to_le_bytes()); }
    fn v3(&mut self, a: V3) { self.f64(a[0]); self.f64(a[1]); self.f64(a[2]); }
}

// ------------------------------------------------------------------ the surface

struct Surface {
    v: Vec<V3>,
    t: Vec<[u32; 3]>,
    tn: Vec<V3>,
    n: Vec<V3>,
    nb: Vec<Vec<u32>>, // neighbours of every vertex
    vt: Vec<Vec<u32>>, // triangles of every vertex
    grid: XyGrid,
}

struct XyGrid { min: [f64; 2], cell: f64, nx: usize, ny: usize, cells: Vec<Vec<u32>> }

impl Surface {
    fn new(v: Vec<V3>, t: Vec<[u32; 3]>) -> Surface {
        let nv = v.len();
        let mut n = vec![[0.0; 3]; nv];
        let mut tn = Vec::with_capacity(t.len());
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
        let mut vt: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for (k, tri) in t.iter().enumerate() {
            let [a, b, c] = *tri;
            let g = cross(sub(v[b as usize], v[a as usize]), sub(v[c as usize], v[a as usize]));
            tn.push(unit(g));
            for &i in tri {
                n[i as usize] = add(n[i as usize], g); // weighted by the area
                vt[i as usize].push(k as u32);
            }
            for (i, j) in [(a, b), (b, c), (c, a)] {
                if !nb[i as usize].contains(&j) { nb[i as usize].push(j); }
                if !nb[j as usize].contains(&i) { nb[j as usize].push(i); }
            }
        }
        let n = n.into_iter().map(unit).collect();
        let grid = XyGrid::new(&v, &t);
        Surface { v, t, tn, n, nb, vt, grid }
    }

    fn point(&self, k: usize, u: f64, w: f64) -> V3 {
        let [a, b, c] = self.t[k];
        let (a, b, c) = (self.v[a as usize], self.v[b as usize], self.v[c as usize]);
        add(add(mul(a, 1.0 - u - w), mul(b, u)), mul(c, w))
    }

    /// The point of the surface as a smooth curve and not as flat facets (Phong tessellation): the flat point pulled
    /// towards the tangent planes of the three corners, so a finer object follows the curve better than the facets of
    /// the surface. A corner where the surface bends sharply (its normal far from the one of the triangle: the edge of
    /// a box) keeps the flat facet. Beyond the triangle (u, v outside 0..1) the bulge of its nearest point is used.
    fn smooth_point(&self, k: usize, u: f64, w: f64) -> V3 {
        const ALPHA: f64 = 0.6;
        const SHARP: f64 = 0.8; // cos of about 37 degrees
        let flat = self.point(k, u, w);
        let (cu, cw) = (u.clamp(0.0, 1.0), w.clamp(0.0, 1.0));
        let (cu, cw) = if cu + cw > 1.0 { (cu / (cu + cw), cw / (cu + cw)) } else { (cu, cw) };
        let cs = 1.0 - cu - cw;
        let q = self.point(k, cu, cw);
        let tn = self.tn[k];
        let mut phong = [0.0; 3];
        for (i, wt) in self.t[k].iter().zip([cs, cu, cw]) {
            let pi = self.v[*i as usize];
            let mut ni = self.n[*i as usize];
            if dot(ni, tn) < SHARP { ni = tn; }
            let proj = sub(q, mul(ni, dot(sub(q, pi), ni)));
            phong = add(phong, mul(proj, wt));
        }
        let bulge = mul(sub(phong, q), ALPHA);
        if bulge.iter().all(|v| v.is_finite()) { add(flat, bulge) } else { flat }
    }

    fn normal(&self, k: usize, u: f64, w: f64) -> V3 {
        let [a, b, c] = self.t[k];
        let (u, w) = (u.clamp(0.0, 1.0), w.clamp(0.0, 1.0));
        let s = (1.0 - u - w).max(0.0);
        let m = add(add(mul(self.n[a as usize], s), mul(self.n[b as usize], u)), mul(self.n[c as usize], w));
        if len(m) < 1e-9 { self.tn[k] } else { unit(m) }
    }

    /// The nearest triangle hit by the ray: (triangle, u, v, distance).
    fn hit(&self, o: V3, d: V3) -> Option<(usize, f64, f64, f64)> {
        let mut best: Option<(usize, f64, f64, f64)> = None;
        for (k, tri) in self.t.iter().enumerate() {
            let (a, b, c) = (self.v[tri[0] as usize], self.v[tri[1] as usize], self.v[tri[2] as usize]);
            let e1 = sub(b, a);
            let e2 = sub(c, a);
            let p = cross(d, e2);
            let det = dot(e1, p);
            if det.abs() < 1e-14 { continue; }
            let inv = 1.0 / det;
            let s = sub(o, a);
            let u = dot(s, p) * inv;
            if !(-1e-9..=1.0 + 1e-9).contains(&u) { continue; }
            let q = cross(s, e1);
            let w = dot(d, q) * inv;
            if w < -1e-9 || u + w > 1.0 + 1e-9 { continue; }
            let t = dot(e2, q) * inv;
            if t > 1e-9 && best.map_or(true, |b| t < b.3) { best = Some((k, u, w, t)); }
        }
        best
    }

    /// The nearest point of the surface: (triangle, u, v).
    fn closest(&self, p: V3) -> Option<(usize, f64, f64)> {
        let mut best: Option<(usize, f64, f64, f64)> = None;
        for (k, tri) in self.t.iter().enumerate() {
            let (a, b, c) = (self.v[tri[0] as usize], self.v[tri[1] as usize], self.v[tri[2] as usize]);
            let (u, w) = closest_on_triangle(p, a, b, c);
            let q = add(add(mul(a, 1.0 - u - w), mul(b, u)), mul(c, w));
            let d = dot(sub(p, q), sub(p, q));
            if best.map_or(true, |b| d < b.3) { best = Some((k, u, w, d)); }
        }
        best.map(|b| (b.0, b.1, b.2))
    }
}

/// Barycentric (u, v) of the point of triangle a b c nearest to p (Ericson, Real-Time Collision Detection 5.1.5).
fn closest_on_triangle(p: V3, a: V3, b: V3, c: V3) -> (f64, f64) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 { return (0.0, 0.0); }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 { return (1.0, 0.0); }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 { return (d1 / (d1 - d3), 0.0); }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 { return (0.0, 1.0); }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 { return (0.0, d2 / (d2 - d6)); }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (1.0 - w, w);
    }
    let den = 1.0 / (va + vb + vc);
    (vb * den, vc * den)
}

/// Barycentric (u, v) of a 2D point in triangle a b c (u for b, v for c); None for a flat triangle.
fn bary2(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<(f64, f64)> {
    let (x1, y1) = (b[0] - a[0], b[1] - a[1]);
    let (x2, y2) = (c[0] - a[0], c[1] - a[1]);
    let det = x1 * y2 - x2 * y1;
    if det.abs() < 1e-18 { return None; }
    let (px, py) = (p[0] - a[0], p[1] - a[1]);
    Some(((px * y2 - x2 * py) / det, (x1 * py - px * y1) / det))
}

impl XyGrid {
    fn new(v: &[V3], t: &[[u32; 3]]) -> XyGrid {
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        for p in v {
            for i in 0..2 { min[i] = min[i].min(p[i]); max[i] = max[i].max(p[i]); }
        }
        if t.is_empty() || !min[0].is_finite() {
            return XyGrid { min: [0.0; 2], cell: 1.0, nx: 1, ny: 1, cells: vec![Vec::new()] };
        }
        let w = (max[0] - min[0]).max(1e-6);
        let h = (max[1] - min[1]).max(1e-6);
        let cell = ((w * h) / t.len() as f64).sqrt().max(1e-6) * 1.5;
        let nx = ((w / cell).ceil() as usize).clamp(1, 2048);
        let ny = ((h / cell).ceil() as usize).clamp(1, 2048);
        let cell = (w / nx as f64).max(h / ny as f64);
        let mut cells = vec![Vec::new(); nx * ny];
        for (k, tri) in t.iter().enumerate() {
            let xs = tri.map(|i| v[i as usize][0]);
            let ys = tri.map(|i| v[i as usize][1]);
            let (x0, x1) = (xs.iter().cloned().fold(f64::INFINITY, f64::min), xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
            let (y0, y1) = (ys.iter().cloned().fold(f64::INFINITY, f64::min), ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
            let (i0, i1) = (((x0 - min[0]) / cell) as usize, (((x1 - min[0]) / cell) as usize).min(nx - 1));
            let (j0, j1) = (((y0 - min[1]) / cell) as usize, (((y1 - min[1]) / cell) as usize).min(ny - 1));
            for j in j0.min(ny - 1)..=j1 {
                for i in i0.min(nx - 1)..=i1 { cells[j * nx + i].push(k as u32); }
            }
        }
        XyGrid { min, cell, nx, ny, cells }
    }

    fn near(&self, x: f64, y: f64) -> &[u32] {
        let i = (x - self.min[0]) / self.cell;
        let j = (y - self.min[1]) / self.cell;
        if i < 0.0 || j < 0.0 || i >= self.nx as f64 || j >= self.ny as f64 { return &[]; }
        &self.cells[j as usize * self.nx + i as usize]
    }
}

// ------------------------------------------------------------------ a surface of long triangles made finer

/// The surface with no side of a triangle longer than a sixty-fourth of its size (at most REFINE_LIMIT triangles).
/// SketchUp gives a flat face as a few big triangles and a rounded edge (a fillet) as strips as long as the face: the
/// map of the surface is made from its corners, which were then only at the ends of those triangles, far from the object,
/// and the object was carried on in a straight line beyond the little the map covered, off the surface (a frame laid
/// across a box with a rounded edge stood out of it). A side longer than the limit is cut in two at its middle; the two
/// triangles that share it use the same middle point, so the surface stays joined (no cracks).
const REFINE_PARTS: f64 = 64.0;
const REFINE_LIMIT: usize = 150_000;

fn refine(mut v: Vec<V3>, mut t: Vec<[u32; 3]>) -> (Vec<V3>, Vec<[u32; 3]>) {
    if t.is_empty() { return (v, t); }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &v {
        for i in 0..3 { lo[i] = lo[i].min(p[i]); hi[i] = hi[i].max(p[i]); }
    }
    let max = len(sub(hi, lo)) / REFINE_PARTS;
    if !(max.is_finite() && max > 1e-9) { return (v, t); }
    for _ in 0..32 {
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        for tri in &t {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                if len(sub(v[a as usize], v[b as usize])) > max { mid.insert(edge_key(a, b), 0); }
            }
        }
        if mid.is_empty() || t.len() + (mid.len() * 2) > REFINE_LIMIT { break; }
        for (&(a, b), m) in mid.iter_mut() {
            *m = v.len() as u32;
            v.push(mul(add(v[a as usize], v[b as usize]), 0.5));
        }
        let mut out = Vec::with_capacity(t.len() * 2);
        for tri in &t { split_marked(*tri, &mid, &mut out); }
        t = out;
    }
    (v, t)
}

fn edge_key(a: u32, b: u32) -> (u32, u32) { if a < b { (a, b) } else { (b, a) } }

/// A triangle cut at the middles of its marked sides (one, two or three), the turn of its corners kept.
fn split_marked(tri: [u32; 3], mid: &HashMap<(u32, u32), u32>, out: &mut Vec<[u32; 3]>) {
    let [a, b, c] = tri;
    if let Some(&m) = mid.get(&edge_key(a, b)) {
        split_marked([a, m, c], mid, out);
        split_marked([m, b, c], mid, out);
    } else if let Some(&m) = mid.get(&edge_key(b, c)) {
        split_marked([a, b, m], mid, out);
        split_marked([a, m, c], mid, out);
    } else if let Some(&m) = mid.get(&edge_key(c, a)) {
        split_marked([a, b, m], mid, out);
        split_marked([m, b, c], mid, out);
    } else {
        out.push(tri);
    }
}

// ------------------------------------------------------------------ the frame at the point under the mouse

struct Frame { p: V3, n: V3, e1: V3, e2: V3 }

fn frame(s: &Surface, k: usize, u: f64, w: f64, angle: f64, flip: bool) -> Frame {
    let p = s.point(k, u, w);
    let mut n = s.normal(k, u, w);
    if flip { n = mul(n, -1.0); }
    // the red axis of the model laid on the tangent plane (the green one where the surface faces the red axis)
    let mut e1 = sub([1.0, 0.0, 0.0], mul(n, n[0]));
    if len(e1) < 0.1 { e1 = sub([0.0, 1.0, 0.0], mul(n, n[1])); }
    let e1 = unit(e1);
    let e2 = cross(n, e1);
    let (sa, ca) = angle.to_radians().sin_cos();
    let r1 = add(mul(e1, ca), mul(e2, sa));
    let mut r2 = cross(n, r1);
    if flip { r2 = mul(r2, -1.0); } // seen from the other side the object is not mirrored
    Frame { p, n, e1: r1, e2: r2 }
}

// ------------------------------------------------------------------ the discrete exponential map

#[derive(Clone, Copy)]
struct Node { uv: [f64; 2], e1: V3, e2: V3 }

#[derive(PartialEq)]
struct Item { d: f64, v: u32, from: u32 }
impl Eq for Item {}
impl Ord for Item { fn cmp(&self, o: &Self) -> Ordering { o.d.partial_cmp(&self.d).unwrap_or(Ordering::Equal) } }
impl PartialOrd for Item { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }

const SEED: u32 = u32::MAX;

/// A vector of the surface laid on the tangent plane of a node, its length kept: its 2D coordinates there.
fn laid(d: V3, n: V3, e1: V3, e2: V3) -> [f64; 2] {
    let l = len(d);
    let mut t = sub(d, mul(n, dot(d, n)));
    let lt = len(t);
    if lt > 1e-15 { t = mul(t, l / lt); }
    [dot(t, e1), dot(t, e2)]
}

/// The tangent frame of a node carried to a vertex with normal n.
fn carried(e1: V3, n: V3) -> (V3, V3) {
    let mut a = sub(e1, mul(n, dot(e1, n)));
    if len(a) < 1e-9 { a = sub([1.0, 0.0, 0.0], mul(n, n[0])); }
    let a = unit(a);
    (a, cross(n, a))
}

struct Dem { tris: Vec<(u32, [[f64; 2]; 3])>, grid: HashMap<(i64, i64), Vec<usize>>, cell: f64 }

fn dem(s: &Surface, f: &Frame, k: usize, radius: f64, flip: bool) -> Dem {
    let sign = if flip { -1.0 } else { 1.0 };
    let mut nodes: HashMap<u32, Node> = HashMap::new();
    let mut heap = BinaryHeap::new();
    for &i in &s.t[k] {
        heap.push(Item { d: len(sub(s.v[i as usize], f.p)), v: i, from: SEED });
    }
    while let Some(Item { d, v, from }) = heap.pop() {
        if nodes.contains_key(&v) { continue; }
        let pv = s.v[v as usize];
        let nv = mul(s.n[v as usize], sign);
        let node = if from == SEED {
            let uv = laid(sub(pv, f.p), f.n, f.e1, f.e2);
            let (e1, _) = carried(f.e1, nv);
            let e1 = rotate_like(f, e1, nv);
            Node { uv, e1, e2: oriented(nv, e1, flip) }
        } else {
            // upwind average over the neighbours already placed, nearer ones count more
            let (mut su, mut sv, mut sw) = (0.0, 0.0, 0.0);
            for &q in &s.nb[v as usize] {
                if let Some(m) = nodes.get(&q) {
                    let dq = sub(pv, s.v[q as usize]);
                    let l = len(dq).max(1e-12);
                    let nq = mul(s.n[q as usize], sign);
                    let t = laid(dq, nq, m.e1, m.e2);
                    let wgt = 1.0 / l;
                    su += (m.uv[0] + t[0]) * wgt;
                    sv += (m.uv[1] + t[1]) * wgt;
                    sw += wgt;
                }
            }
            let parent = nodes[&from];
            let (e1, _) = carried(parent.e1, nv);
            Node { uv: [su / sw, sv / sw], e1, e2: oriented(nv, e1, flip) }
        };
        nodes.insert(v, node);
        if d > radius { continue; }
        for &q in &s.nb[v as usize] {
            if !nodes.contains_key(&q) {
                heap.push(Item { d: d + len(sub(s.v[q as usize], pv)), v: q, from: v });
            }
        }
    }
    // the triangles with all three corners placed, and a grid of them in the plane of the map
    let mut seen = std::collections::HashSet::new();
    let mut tris = Vec::new();
    let mut edge_sum = 0.0;
    for (&v, _) in nodes.iter() {
        for &t in &s.vt[v as usize] {
            if !seen.insert(t) { continue; }
            let c = s.t[t as usize];
            if let (Some(a), Some(b), Some(cc)) = (nodes.get(&c[0]), nodes.get(&c[1]), nodes.get(&c[2])) {
                edge_sum += ((a.uv[0] - b.uv[0]).powi(2) + (a.uv[1] - b.uv[1]).powi(2)).sqrt();
                tris.push((t, [a.uv, b.uv, cc.uv]));
            }
        }
    }
    // where the surface bends hard (a dent, a narrow fold) the map can fold over itself: a triangle turned the other way
    // in the map lies over good ones and would send points of the object to the wrong place. Only the triangles turned
    // as most of them stay (a point that falls in a gap takes the nearest one).
    let area = |uv: &[[f64; 2]; 3]| (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[2][0] - uv[0][0]) * (uv[1][1] - uv[0][1]);
    let positive = tris.iter().filter(|(_, uv)| area(uv) > 0.0).count();
    let sign = if positive * 2 >= tris.len() { 1.0 } else { -1.0 };
    let before = tris.len();
    let kept: Vec<_> = tris.iter().filter(|(_, uv)| area(uv) * sign > 0.0).cloned().collect();
    let tris = if kept.len() * 2 >= before { kept } else { tris };
    let cell = if tris.is_empty() { 1.0 } else { (edge_sum / before.max(1) as f64).max(1e-9) * 2.0 };
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (idx, (_, uv)) in tris.iter().enumerate() {
        let x0 = uv.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        let x1 = uv.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let y0 = uv.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let y1 = uv.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        for i in (x0 / cell).floor() as i64..=(x1 / cell).floor() as i64 {
            for j in (y0 / cell).floor() as i64..=(y1 / cell).floor() as i64 {
                grid.entry((i, j)).or_default().push(idx);
            }
        }
    }
    Dem { tris, grid, cell }
}

/// The source frame turned onto the normal of a corner of the first triangle.
fn rotate_like(f: &Frame, e1: V3, n: V3) -> V3 {
    let a = sub(f.e1, mul(n, dot(f.e1, n)));
    if len(a) < 1e-9 { e1 } else { unit(a) }
}

fn oriented(n: V3, e1: V3, flip: bool) -> V3 {
    let e2 = cross(n, e1);
    if flip { mul(e2, -1.0) } else { e2 }
}

impl Dem {
    /// The triangle of the surface and the barycentric (u, v) for a point of the map; outside the map, the nearest
    /// triangle with (u, v) carried on beyond it.
    fn locate(&self, p: [f64; 2]) -> Option<(u32, f64, f64)> {
        let key = ((p[0] / self.cell).floor() as i64, (p[1] / self.cell).floor() as i64);
        if let Some(list) = self.grid.get(&key) {
            for &idx in list {
                let (t, uv) = &self.tris[idx];
                if let Some((u, w)) = bary2(p, uv[0], uv[1], uv[2]) {
                    if u >= -1e-9 && w >= -1e-9 && u + w <= 1.0 + 1e-9 { return Some((*t, u, w)); }
                }
            }
        }
        let mut best: Option<(usize, f64)> = None;
        for (idx, (_, uv)) in self.tris.iter().enumerate() {
            let cx = (uv[0][0] + uv[1][0] + uv[2][0]) / 3.0 - p[0];
            let cy = (uv[0][1] + uv[1][1] + uv[2][1]) / 3.0 - p[1];
            let d = cx * cx + cy * cy;
            if best.map_or(true, |b| d < b.1) { best = Some((idx, d)); }
        }
        let (idx, _) = best?;
        let (t, uv) = &self.tris[idx];
        bary2(p, uv[0], uv[1], uv[2]).map(|(u, w)| (*t, u, w))
    }
}

// ------------------------------------------------------------------ laying points

struct Params { angle: f64, scale: f64, zscale: f64, offset: f64, side: f64, flip: bool, project: bool, top: f64 }

/// The points laid on the surface; a point that came out as no number (a surface too broken there) is put on the plane of
/// the point under the mouse instead: no NaN ever goes to SketchUp (it breaks the drawing of the view).
fn lay(s: &Surface, k: usize, u: f64, w: f64, p: &Params, pts: &[V3]) -> Vec<V3> {
    let out = lay_raw(s, k, u, w, p, pts);
    if out.iter().all(|q| q.iter().all(|v| v.is_finite())) { return out; }
    let f = frame(s, k, u, w, p.angle, p.flip);
    let f = Frame { p: if f.p.iter().all(|v| v.is_finite()) { f.p } else { [0.0; 3] }, ..f };
    out.into_iter().zip(pts.iter()).map(|(q, src)| {
        if q.iter().all(|v| v.is_finite()) { return q; }
        let plane = add(add(add(f.p, mul(f.e1, src[0] * p.scale)), mul(f.e2, src[1] * p.scale + p.side)), mul(f.n, src[2] * p.zscale + p.offset));
        if plane.iter().all(|v| v.is_finite()) { plane } else { f.p }
    }).collect()
}

fn lay_raw(s: &Surface, k: usize, u: f64, w: f64, p: &Params, pts: &[V3]) -> Vec<V3> {
    let f = frame(s, k, u, w, p.angle, p.flip);
    let height = |q: &V3| q[2] * p.zscale + p.offset;
    if p.project {
        let (sa, ca) = p.angle.to_radians().sin_cos();
        // the object is only moved along the axis, never turned or mirrored: the height always goes along the normal that
        // faces up; the surface above the object (flip) is touched by its top, so the object hangs under it
        let h = |q: &V3| if p.flip { (q[2] - p.top) * p.zscale - p.offset } else { height(q) };
        return pts.iter().map(|q| {
            let (x, y) = (q[0] * p.scale, q[1] * p.scale + p.side);
            let gx = f.p[0] + x * ca - y * sa;
            let gy = f.p[1] + x * sa + y * ca;
            let mut best: Option<(V3, V3, f64)> = None;
            for &t in s.grid.near(gx, gy) {
                let tri = s.t[t as usize];
                let (a, b, c) = (s.v[tri[0] as usize], s.v[tri[1] as usize], s.v[tri[2] as usize]);
                if let Some((bu, bw)) = bary2([gx, gy], [a[0], a[1]], [b[0], b[1]], [c[0], c[1]]) {
                    if bu >= -1e-9 && bw >= -1e-9 && bu + bw <= 1.0 + 1e-9 {
                        let at = s.smooth_point(t as usize, bu, bw);
                        let gap = (at[2] - f.p[2]).abs();
                        if best.map_or(true, |b| gap < b.2) {
                            let mut n = s.normal(t as usize, bu, bw);
                            // the plan is the x y of the model (right-handed with the axis up): the height goes along the
                            // normal that faces up, whichever way the faces of the surface turn, else the object would
                            // be mirrored (its faces turned inside out) and sunk under the surface
                            if n[2] < 0.0 { n = mul(n, -1.0); }
                            best = Some((at, n, gap));
                        }
                    }
                }
            }
            match best {
                Some((at, n, _)) => add(at, mul(n, h(q))),
                // beyond the surface: on the plane of the point under the mouse
                None => {
                    let z = f.p[2] - (f.n[0] * (gx - f.p[0]) + f.n[1] * (gy - f.p[1])) / f.n[2].abs().max(1e-6) * f.n[2].signum();
                    // f.n is the normal turned by flip: the one of the surface faced up, as above
                    let nn = if f.n[2] < 0.0 { mul(f.n, -1.0) } else { f.n };
                    add([gx, gy, z], mul(nn, h(q)))
                }
            }
        }).collect();
    }
    let reach = pts.iter().map(|q| (q[0] * q[0] + q[1] * q[1]).sqrt()).fold(0.0, f64::max) * p.scale;
    let map = dem(s, &f, k, reach * 1.25 + 1e-6, p.flip);
    pts.iter().map(|q| {
        let uv = [q[0] * p.scale, q[1] * p.scale + p.side];
        match map.locate(uv) {
            Some((t, bu, bw)) => {
                let at = s.smooth_point(t as usize, bu, bw);
                let mut n = s.normal(t as usize, bu, bw);
                if p.flip { n = mul(n, -1.0); }
                add(at, mul(n, height(q)))
            }
            None => add(add(add(f.p, mul(f.e1, uv[0])), mul(f.e2, uv[1])), mul(f.n, height(q))),
        }
    }).collect()
}

// ------------------------------------------------------------------ bending along a line or a curve (bender)

/// A line or curve (its points in order) with a frame at every point: the tangent T, the "up" direction U and the side
/// S = U x T. The red axis (X) of the object goes along T, the green one (Y) along S, the blue one (Z) along U, as Shape
/// Bender does: on a curve in one plane U is the normal of that plane (a curve drawn on the ground: U is the blue axis of
/// the model, the object bends in the plane of the curve); on a curve that is not in one plane U is carried along the
/// curve with the least turning (double reflection), starting from the blue axis of the model.
/// Each segment keeps its own straight frame and the segments meet at the corners on the bisecting plane (mitred, as
/// Follow Me): ms / mu are the side and up directions at every point, scaled so the offset lines of two segments meet
/// there. Before, the frame of a point was blended along the whole segment after it: after a sharp corner a long straight
/// segment carried a twisted object (sheared and slanting) for all its length.
struct PathFrames { p: Vec<V3>, cum: Vec<f64>, seg: Vec<V3>, ms: Vec<V3>, mu: Vec<V3> }

/// The direction halfway between a and b (unit vectors of two segments at a corner), as long as the offset of a mitred
/// corner needs (1 / cos of half the turn, at most 4: a corner that almost turns back stays bounded).
fn miter(a: V3, b: V3) -> V3 {
    let c = add(a, b);
    if len(c) < 1e-9 { return a; }
    let c = unit(c);
    mul(c, 1.0 / dot(c, a).max(0.25))
}

impl PathFrames {
    /// +lock_z+: the up direction is the blue axis of the model along the whole line (the object keeps its own height
    /// direction whatever the plane of the curve), instead of the normal of the plane / the least turning.
    fn new(raw: &[V3], reverse: bool, lock_z: bool) -> Option<PathFrames> {
        let mut p: Vec<V3> = Vec::with_capacity(raw.len());
        for q in raw {
            if p.last().map_or(true, |l| len(sub(*q, *l)) > 1e-9) { p.push(*q); }
        }
        if reverse { p.reverse(); }
        let n = p.len();
        if n < 2 { return None; }
        let mut cum = vec![0.0; n];
        for i in 1..n { cum[i] = cum[i - 1] + len(sub(p[i], p[i - 1])); }
        let total = cum[n - 1];
        if total <= 1e-9 { return None; }
        let seg: Vec<V3> = (0..n - 1).map(|i| unit(sub(p[i + 1], p[i]))).collect();
        let t: Vec<V3> = (0..n).map(|i| {
            if i == 0 { seg[0] } else if i == n - 1 { seg[n - 2] } else {
                let m = add(seg[i - 1], seg[i]);
                if len(m) < 1e-6 { seg[i] } else { unit(m) }
            }
        }).collect();
        // the plane of the curve: the sum of the turns about its centre (zero for a straight line)
        let mut c = [0.0; 3];
        for q in &p { c = add(c, *q); }
        c = mul(c, 1.0 / n as f64);
        let mut nrm = [0.0; 3];
        for i in 0..n - 1 { nrm = add(nrm, cross(sub(p[i], c), sub(p[i + 1], c))); }
        let planar = len(nrm) > 1e-9 * total * total && {
            let nn = unit(nrm);
            p.iter().all(|q| dot(sub(*q, c), nn).abs() <= 1e-3 * total.max(1e-6))
        };
        let up_of = |t: V3, want: V3| -> V3 {
            let a = sub(want, mul(t, dot(want, t)));
            if len(a) > 1e-6 { return unit(a); }
            let b = sub([1.0, 0.0, 0.0], mul(t, t[0]));
            if len(b) > 1e-6 { unit(b) } else { unit(sub([0.0, 1.0, 0.0], mul(t, t[1]))) }
        };
        let mut u = Vec::with_capacity(n);
        if lock_z {
            for i in 0..n {
                // a part of the line that goes straight up or down has no side to look at: the last up direction goes on
                let prev = if i == 0 { [0.0, 0.0, 1.0] } else { u[i - 1] };
                let want = if len(sub([0.0, 0.0, 1.0], mul(t[i], t[i][2]))) > 1e-6 { [0.0, 0.0, 1.0] } else { prev };
                u.push(up_of(t[i], want));
            }
        } else if planar {
            let mut nn = unit(nrm);
            // the side of the plane the blue axis looks at (a curve on the ground: up is +Z); a vertical plane: towards -Y,
            // then +X (the side seen from the front)
            let key = if nn[2].abs() > 1e-6 { nn[2] } else if nn[1].abs() > 1e-6 { -nn[1] } else { nn[0] };
            if key < 0.0 { nn = mul(nn, -1.0); }
            for i in 0..n { u.push(up_of(t[i], nn)); }
        } else {
            u.push(up_of(t[0], [0.0, 0.0, 1.0]));
            for i in 0..n - 1 {
                // double reflection (Wang et al. 2008): the frame carried from point i to i + 1 with the least turning
                let v1 = sub(p[i + 1], p[i]);
                let c1 = dot(v1, v1);
                if c1 < 1e-18 { let last = u[i]; u.push(up_of(t[i + 1], last)); continue; }
                let rl = sub(u[i], mul(v1, 2.0 * dot(v1, u[i]) / c1));
                let tl = sub(t[i], mul(v1, 2.0 * dot(v1, t[i]) / c1));
                let v2 = sub(t[i + 1], tl);
                let c2 = dot(v2, v2);
                let r = if c2 < 1e-18 { rl } else { sub(rl, mul(v2, 2.0 * dot(v2, rl) / c2)) };
                u.push(up_of(t[i + 1], r));
            }
        }
        // the straight frame of every segment (its up direction from the two ends, square to the segment)
        let su: Vec<V3> = (0..n - 1).map(|i| up_of(seg[i], add(u[i], u[i + 1]))).collect();
        let ss: Vec<V3> = (0..n - 1).map(|i| cross(su[i], seg[i])).collect();
        let ms: Vec<V3> = (0..n).map(|i| if i == 0 { ss[0] } else if i == n - 1 { ss[n - 2] } else { miter(ss[i - 1], ss[i]) }).collect();
        let mu: Vec<V3> = (0..n).map(|i| if i == 0 { su[0] } else if i == n - 1 { su[n - 2] } else { miter(su[i - 1], su[i]) }).collect();
        Some(PathFrames { p, cum, seg, ms, mu })
    }

    fn length(&self) -> f64 { *self.cum.last().unwrap_or(&0.0) }

    /// The point at the distance s from the start, the tangent of its segment and the side and up directions (blended
    /// linearly between the mitred ones of the two ends of the segment: the offset lines stay straight along a segment
    /// and meet at the corners). Beyond the ends: along the first or last segment.
    fn at(&self, s: f64) -> (V3, V3, V3, V3) {
        let n = self.p.len();
        let total = self.length();
        if s <= 0.0 {
            let t = self.seg[0];
            return (add(self.p[0], mul(t, s)), t, self.ms[0], self.mu[0]);
        }
        if s >= total {
            let t = self.seg[n - 2];
            return (add(self.p[n - 1], mul(t, s - total)), t, self.ms[n - 1], self.mu[n - 1]);
        }
        let i = match self.cum.binary_search_by(|c| c.partial_cmp(&s).unwrap_or(Ordering::Less)) {
            Ok(k) => k.min(n - 2),
            Err(k) => (k - 1).min(n - 2),
        };
        let l = (self.cum[i + 1] - self.cum[i]).max(1e-12);
        let f = ((s - self.cum[i]) / l).clamp(0.0, 1.0);
        let p = add(self.p[i], mul(sub(self.p[i + 1], self.p[i]), f));
        let sd = add(mul(self.ms[i], 1.0 - f), mul(self.ms[i + 1], f));
        let u = add(mul(self.mu[i], 1.0 - f), mul(self.mu[i + 1], f));
        (p, self.seg[i], sd, u)
    }
}

struct BendParams { angle: f64, scale: f64, zscale: f64, offset: f64, side: f64, d_start: f64, d_end: f64, xmin: f64, xmax: f64 }

/// The points of the object (x along its red axis, y green, z blue from its base) bent along the path: its length from
/// xmin to xmax fills the path from d_start (from the start) to d_end (from the end); y and z scaled, z raised by
/// offset, both turned by angle about the path.
fn bend(path: &PathFrames, b: &BendParams, pts: &[V3]) -> Result<Vec<V3>, String> {
    let room = path.length() - b.d_start - b.d_end;
    if room <= 1e-9 { return Err("distances".into()); }
    let span = (b.xmax - b.xmin).max(1e-12);
    let (sa, ca) = b.angle.to_radians().sin_cos();
    Ok(pts.iter().map(|q| {
        let s = b.d_start + (q[0] - b.xmin) / span * room;
        let (p, _t, side, up) = path.at(s);
        let (y, z) = (q[1] * b.scale + b.side, q[2] * b.zscale + b.offset);
        let (y, z) = (y * ca - z * sa, y * sa + z * ca);
        let out = add(add(p, mul(side, y)), mul(up, z));
        if out.iter().all(|v| v.is_finite()) { out } else { p }
    }).collect())
}

// ------------------------------------------------------------------ what lies beyond the end of the line, cut off

/// The object without the part with x > xe (a plane across its red axis): the triangles are clipped on the plane (the new
/// points are shared by the two triangles at the sides of a line, so no crack) and the cut is left open. Also the index of
/// every triangle in the object it comes from, and the face of every triangle (for the quad grid).
fn trim_x(obj: &Object, faces: &[u32], xe: f64) -> (Object, Vec<u32>, Vec<u32>) {
    let eps = 1e-9 * (1.0 + xe.abs());
    let mut v = obj.v.clone();
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut t: Vec<([u32; 3], u8, u32)> = Vec::new();
    let mut from: Vec<u32> = Vec::new();
    let mut of: Vec<u32> = Vec::new();
    for (n, (tri, flags, m)) in obj.t.iter().enumerate() {
        let ins: Vec<bool> = tri.iter().map(|&i| v[i as usize][0] <= xe + eps).collect();
        // the polygon: (point, hard flag of the line that starts there)
        let mut poly: Vec<(u32, bool)> = Vec::with_capacity(4);
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            let hard = (flags >> k) & 1 != 0;
            let (ia, ib) = (ins[k], ins[(k + 1) % 3]);
            if ia { poly.push((a, hard)); }
            if ia != ib {
                let key = if a < b { (a, b) } else { (b, a) };
                let q = match mid.get(&key) {
                    Some(&q) => q,
                    None => {
                        let (pa, pb) = (v[key.0 as usize], v[key.1 as usize]);
                        let f = ((xe - pa[0]) / (pb[0] - pa[0])).clamp(0.0, 1.0);
                        v.push([xe, pa[1] + (pb[1] - pa[1]) * f, pa[2] + (pb[2] - pa[2]) * f]);
                        let q = (v.len() - 1) as u32;
                        mid.insert(key, q);
                        q
                    }
                };
                // inside -> outside: the line goes on to the new point (its flag kept); outside -> inside: the new point
                // starts the part of the old line that is left
                if ia { poly.push((q, false)); } else { poly.push((q, hard)); }
            }
        }
        let np = poly.len();
        if np < 3 { continue; }
        let hardv: Vec<bool> = poly.iter().map(|p| p.1).collect();
        for k in 1..np - 1 {
            let h0 = if k == 1 { hardv[0] } else { false };
            let h1 = hardv[k];
            let h2 = if k + 1 == np - 1 { hardv[np - 1] } else { false };
            t.push(([poly[0].0, poly[k].0, poly[k + 1].0], (h0 as u8) | ((h1 as u8) << 1) | ((h2 as u8) << 2), *m));
            from.push(n as u32);
            of.push(faces.get(n).copied().unwrap_or(0));
        }
    }
    (Object { v, t }, from, of)
}

// ------------------------------------------------------------------ the object, cut into lines short enough to bend

struct Object { v: Vec<V3>, t: Vec<([u32; 3], u8, u32)> }

struct Split<'a> { v: Vec<V3>, mid: HashMap<(u32, u32), u32>, out: Vec<([u32; 3], u8, u32, u32)>, max: f64, src: &'a Object, from: u32 }

impl<'a> Split<'a> {
    fn long(&self, a: u32, b: u32) -> bool { len(sub(self.v[a as usize], self.v[b as usize])) > self.max }
    fn middle(&mut self, a: u32, b: u32) -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&m) = self.mid.get(&key) { return m; }
        let p = mul(add(self.v[a as usize], self.v[b as usize]), 0.5);
        self.v.push(p);
        let m = (self.v.len() - 1) as u32;
        self.mid.insert(key, m);
        m
    }
    // the decision to split a line depends on the line only, so the two triangles at its sides always agree (no cracks)
    fn tri(&mut self, a: u32, b: u32, c: u32, f: u8, face: u32, depth: u32) {
        let (fab, fbc, fca) = (f & 1, (f >> 1) & 1, (f >> 2) & 1);
        let deep = depth >= MAX_DEPTH;
        let (sab, sbc, sca) = (!deep && self.long(a, b), !deep && self.long(b, c), !deep && self.long(c, a));
        let fl = |x: u8, y: u8, z: u8| x | (y << 1) | (z << 2);
        let d = depth + 1;
        match (sab, sbc, sca) {
            (false, false, false) => self.out.push(([a, b, c], f, face, self.from)),
            (true, true, true) => {
                let (m1, m2, m3) = (self.middle(a, b), self.middle(b, c), self.middle(c, a));
                self.tri(a, m1, m3, fl(fab, 0, fca), face, d);
                self.tri(m1, b, m2, fl(fab, fbc, 0), face, d);
                self.tri(m3, m2, c, fl(0, fbc, fca), face, d);
                self.tri(m1, m2, m3, 0, face, d);
            }
            (true, false, false) => {
                let m = self.middle(a, b);
                self.tri(a, m, c, fl(fab, 0, fca), face, d);
                self.tri(m, b, c, fl(fab, fbc, 0), face, d);
            }
            (false, true, false) => {
                let m = self.middle(b, c);
                self.tri(a, b, m, fl(fab, fbc, 0), face, d);
                self.tri(a, m, c, fl(0, fbc, fca), face, d);
            }
            (false, false, true) => {
                let m = self.middle(c, a);
                self.tri(a, b, m, fl(fab, 0, fca), face, d);
                self.tri(m, b, c, fl(0, fbc, fca), face, d);
            }
            (true, true, false) => {
                let (m1, m2) = (self.middle(a, b), self.middle(b, c));
                self.tri(m1, b, m2, fl(fab, fbc, 0), face, d);
                self.tri(a, m1, m2, fl(fab, 0, 0), face, d);
                self.tri(a, m2, c, fl(0, fbc, fca), face, d);
            }
            (false, true, true) => {
                let (m2, m3) = (self.middle(b, c), self.middle(c, a));
                self.tri(a, b, m2, fl(fab, fbc, 0), face, d);
                self.tri(a, m2, m3, fl(0, 0, fca), face, d);
                self.tri(m2, c, m3, fl(fbc, fca, 0), face, d);
            }
            (true, false, true) => {
                let (m1, m3) = (self.middle(a, b), self.middle(c, a));
                self.tri(a, m1, m3, fl(fab, 0, fca), face, d);
                self.tri(m1, b, c, fl(fab, fbc, 0), face, d);
                self.tri(m1, c, m3, fl(0, fca, 0), face, d);
            }
        }
    }
    fn run(mut self) -> (Vec<V3>, Vec<([u32; 3], u8, u32, u32)>) {
        let src = self.src;
        for (k, &([a, b, c], f, face)) in src.t.iter().enumerate() {
            self.from = k as u32;
            self.tri(a, b, c, f, face, 0);
        }
        (self.v, self.out)
    }
}

// ------------------------------------------------------------------ the quad grid

type Tri = ([u32; 3], u8, u32, u32);

/// Every triangle cut into three quads (the middle of each side and the centre), each quad written as two triangles
/// whose shared line is its diagonal: flags bit 3 + k = side k is a diagonal (SketchUp keeps it soft, smooth and
/// without shadows: the way quad tools and SubD read quads). A side shared by two triangles is cut at the same middle
/// point for both, so the grid has no cracks. Works on the points before they are laid (local).
fn quads(mut v: Vec<V3>, t: Vec<Tri>) -> (Vec<V3>, Vec<Tri>) {
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut middle = |v: &mut Vec<V3>, a: u32, b: u32| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        *mid.entry(key).or_insert_with(|| {
            v.push(mul(add(v[a as usize], v[b as usize]), 0.5));
            (v.len() - 1) as u32
        })
    };
    let mut out = Vec::with_capacity(t.len() * 6);
    for ([a, b, c], f, face, from) in t {
        let (ab, bc, ca) = (middle(&mut v, a, b), middle(&mut v, b, c), middle(&mut v, c, a));
        v.push(mul(add(add(v[a as usize], v[b as usize]), v[c as usize]), 1.0 / 3.0));
        let g = (v.len() - 1) as u32;
        let (h_ab, h_bc, h_ca) = (f & 1, (f >> 1) & 1, (f >> 2) & 1);
        // [p0, p1, p2, p3] and whether each side p0p1, p1p2, p2p3, p3p0 is a hard line
        for (q, e) in [([a, ab, g, ca], [h_ab, 0, 0, h_ca]), ([b, bc, g, ab], [h_bc, 0, 0, h_ab]), ([c, ca, g, bc], [h_ca, 0, 0, h_bc])] {
            out.push(([q[0], q[1], q[2]], e[0] | (e[1] << 1) | (1 << 5), face, from));
            out.push(([q[0], q[2], q[3]], (1 << 3) | (e[2] << 1) | (e[3] << 2), face, from));
        }
    }
    (v, out)
}

// ------------------------------------------------------------------ detail "Original" (see cut.rs)

/// The triangles of the surface as they came (`orig`, before refine) seen in the plan of the object (its local x y), as
/// the object is laid at (k, u, w): the discrete exponential map for Wrap, the plan of the model turned and scaled for
/// Projection.
fn surface_regions(s: &Surface, orig: &[[u32; 3]], k: usize, u: f64, w: f64, p: &Params, obj: &Object) -> (Vec<cut::Region>, Vec<[f64; 4]>) {
    let f = frame(s, k, u, w, p.angle, p.flip);
    let scale = if p.scale.abs() > 1e-12 { p.scale } else { 1e-12 };
    // the plan of every triangle under the object (None: not under it, or not on the map)
    let mut foot: Vec<Option<[[f64; 2]; 3]>> = vec![None; orig.len()];
    if p.project {
        let (sa, ca) = p.angle.to_radians().sin_cos();
        let local = |q: V3| -> [f64; 2] {
            let (dx, dy) = (q[0] - f.p[0], q[1] - f.p[1]);
            [(dx * ca + dy * sa) / scale, ((-dx * sa + dy * ca) - p.side) / scale]
        };
        let ox0 = obj.v.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min);
        let ox1 = obj.v.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max);
        let oy0 = obj.v.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min);
        let oy1 = obj.v.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max);
        // the side of the surface the object meets: the one of the face under the object (f.n is turned by flip)
        let up = if p.flip { -f.n[2] } else { f.n[2] };
        for (i, tri) in orig.iter().enumerate() {
            if tri.iter().any(|&j| j as usize >= s.v.len()) { continue; }
            // only the side of the surface the object falls on (a closed shape: its top, not its bottom too)
            let (a, b, c) = (s.v[tri[0] as usize], s.v[tri[1] as usize], s.v[tri[2] as usize]);
            if cross(sub(b, a), sub(c, a))[2] * up <= 0.0 { continue; }
            let c: Vec<[f64; 2]> = tri.iter().map(|&j| local(s.v[j as usize])).collect();
            let (x0, x1) = (c.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min), c.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max));
            let (y0, y1) = (c.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min), c.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max));
            if x1 < ox0 || x0 > ox1 || y1 < oy0 || y0 > oy1 { continue; }
            foot[i] = Some([c[0], c[1], c[2]]);
        }
    } else {
        let reach = obj.v.iter().map(|q| (q[0] * q[0] + q[1] * q[1]).sqrt()).fold(0.0, f64::max) * p.scale;
        // the map reaches far enough to hold every corner of the triangles under the object (a big flat face: its far
        // corners too, or it would not be a region and the object would not be cut on its lines)
        let longest = orig.iter().filter(|t| t.iter().all(|&j| (j as usize) < s.v.len())).map(|t| {
            let (a, b, c) = (s.v[t[0] as usize], s.v[t[1] as usize], s.v[t[2] as usize]);
            len(sub(a, b)).max(len(sub(b, c))).max(len(sub(c, a)))
        }).fold(0.0, f64::max);
        let map = dem(s, &f, k, reach * 1.25 + longest + 1e-6, p.flip);
        // where every point of the surface lies in the map
        let mut at: HashMap<u32, [f64; 2]> = HashMap::new();
        for (t, uv) in &map.tris {
            for i in 0..3 { at.insert(s.t[*t as usize][i], uv[i]); }
        }
        for (i, tri) in orig.iter().enumerate() {
            if let (Some(a), Some(b), Some(c)) = (at.get(&tri[0]), at.get(&tri[1]), at.get(&tri[2])) {
                let l = |q: &[f64; 2]| [q[0] / scale, (q[1] - p.side) / scale];
                foot[i] = Some([l(a), l(b), l(c)]);
            }
        }
    }
    merged_regions(s, orig, &foot)
}

/// Two triangles of the surface less than this apart (degrees) count as one flat piece: no cut between them.
const FLAT_DEG: f64 = 2.0;

/// The regions of detail Original: the triangles of the surface joined where the surface does not bend (the two
/// triangles of a flat face, faces in one plane, faces turned less than FLAT_DEG from the first of the region), as long
/// as the region stays convex in the plan (a cut is a straight half-plane). So the object is cut only where the
/// surface really bends, not on the diagonals SketchUp draws inside every face.
fn merged_regions(s: &Surface, orig: &[[u32; 3]], foot: &[Option<[[f64; 2]; 3]>]) -> (Vec<cut::Region>, Vec<[f64; 4]>) {
    let n = orig.len();
    let normal = |t: &[u32; 3]| -> V3 {
        let (a, b, c) = (s.v[t[0] as usize], s.v[t[1] as usize], s.v[t[2] as usize]);
        unit(cross(sub(b, a), sub(c, a)))
    };
    let normals: Vec<V3> = orig.iter().map(|t| if foot.is_empty() { [0.0; 3] } else { normal(t) }).collect();
    // the triangles at the two sides of every line
    let mut sides: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, t) in orig.iter().enumerate() {
        if foot[i].is_none() { continue; }
        for k in 0..3 { sides.entry(edge_key(t[k], t[(k + 1) % 3])).or_default().push(i); }
    }
    let flat = FLAT_DEG.to_radians().cos();
    let turn = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    let mut used = vec![false; n];
    let mut regions = Vec::new();
    let mut boxes = Vec::new();
    for seed in 0..n {
        let Some(fp) = foot[seed] else { continue };
        if used[seed] { continue; }
        used[seed] = true;
        // the outline of the region: points of the surface (their plan in `at`), turned counter-clockwise
        let mut at: HashMap<u32, [f64; 2]> = HashMap::new();
        let t = orig[seed];
        for k in 0..3 { at.insert(t[k], fp[k]); }
        let mut lp: Vec<u32> = if turn(fp[0], fp[1], fp[2]) >= 0.0 { vec![t[0], t[1], t[2]] } else { vec![t[0], t[2], t[1]] };
        let size = {
            let d = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            d(fp[0], fp[1]).max(d(fp[1], fp[2])).max(d(fp[2], fp[0])).max(1e-12)
        };
        let eps = size * size * 1e-9;
        let mut grown = true;
        while grown {
            grown = false;
            let mut i = 0;
            while i < lp.len() {
                let (a, b) = (lp[i], lp[(i + 1) % lp.len()]);
                let cand = sides.get(&edge_key(a, b)).and_then(|l| l.iter().copied().find(|&j| !used[j]));
                if let Some(j) = cand {
                    let tj = orig[j];
                    let fj = foot[j].unwrap();
                    let c = (0..3).find(|&k| tj[k] != a && tj[k] != b).map(|k| (tj[k], fj[k]));
                    if let Some((cv, cp)) = c {
                        let same_corner = |v: u32, q: [f64; 2]| at.get(&v).map_or(true, |o| (o[0] - q[0]).abs() + (o[1] - q[1]).abs() <= size * 1e-9);
                        let ok = !lp.contains(&cv)
                            && (0..3).all(|k| same_corner(tj[k], fj[k]))
                            && crate::dot(normals[j], normals[seed]) >= flat
                            && {
                                let m = lp.len();
                                let pa = at[&lp[(i + m - 1) % m]];
                                let (qa, qb) = (at[&a], at[&b]);
                                let nb = at[&lp[(i + 2) % m]];
                                // the corner of the new triangle on the outside of a b, and the outline still convex
                                turn(qa, qb, cp) < -eps && turn(pa, qa, cp) >= -eps && turn(qa, cp, qb) >= -eps && turn(cp, qb, nb) >= -eps
                            };
                        if ok {
                            at.insert(cv, cp);
                            lp.insert(i + 1, cv);
                            used[j] = true;
                            grown = true;
                            continue;
                        }
                    }
                }
                i += 1;
            }
        }
        let pts: Vec<[f64; 2]> = lp.iter().map(|v| at[v]).collect();
        if let Some((r, bb)) = cut::polygon(&pts) { regions.push(r); boxes.push(bb); }
    }
    (regions, boxes)
}

/// The planes x = const of the object where the line has its vertices (bent at (b), the object from xmin to xmax).
fn path_cuts(path: &PathFrames, b: &BendParams) -> Vec<f64> {
    let room = path.length() - b.d_start - b.d_end;
    let span = b.xmax - b.xmin;
    let n = path.cum.len();
    let mut xs: Vec<f64> = (1..n.saturating_sub(1)).map(|i| b.xmin + (path.cum[i] - b.d_start) / room * span)
        .filter(|x| x.is_finite() && *x > b.xmin && *x < b.xmax).collect();
    xs.sort_by(|a, c| a.partial_cmp(c).unwrap_or(Ordering::Equal));
    xs.dedup_by(|a, c| (*a - *c).abs() <= span.abs() * 1e-9);
    xs
}

// ------------------------------------------------------------------ fit to the surface (see fit.rs)

const MAX_COPIES: u32 = 200;
/// the most triangles of all the copies together
const MAX_FIT_TRIS: usize = 600_000;

struct FitAsk { axes: u8, margin: f64, copies: u32, x: [f64; 2], y: [f64; 2], parts: f64 }

/// Where one copy of the object goes on the square of the surface: u = au x + bu, v = av y + bv; sx, sy: how many
/// units of the surface one unit of the object becomes.
struct Tile { au: f64, bu: f64, av: f64, bv: f64, sx: f64, sy: f64 }

struct Cutting { quad: bool, keep_solid: bool, original: bool, edge: f64, min: f64 }

fn fit_first(s: &Surface, map: &fit::Fit, angle: f64, flip: bool) -> usize {
    match s.closest(map.middle(s)) {
        Some((k, u, w)) => map.first(s, frame(s, k, u, w, angle, flip).e1),
        None => 0,
    }
}

/// The copies of the object. A fitted axis goes from border to border, the margin kept; the copies stand side by side
/// along the width (along the length when only that is fitted), the margin between them too. An axis not fitted keeps
/// the size of the object (scale) and follows the point under the mouse.
#[allow(clippy::too_many_arguments)]
fn tiles(s: &Surface, map: &fit::Fit, first: usize, a: &FitAsk, p: &Params, k: usize, u: f64, w: f64) -> Result<Vec<Tile>, String> {
    let size = map.size(first);
    let [i, j, l] = s.t[k];
    let (qi, qj, ql) = (map.uv[i as usize], map.uv[j as usize], map.uv[l as usize]);
    let mouse = fit::from_map(first, [qi[0] * (1.0 - u - w) + qj[0] * u + ql[0] * w, qi[1] * (1.0 - u - w) + qj[1] * u + ql[1] * w]);
    let margin = if a.margin.is_finite() { a.margin.max(0.0) } else { 0.0 };
    let (fx, fy) = (a.axes & 1 != 0, a.axes & 2 != 0);
    let copies = if fx || fy { a.copies } else { 1 };
    // (a, b, stretch) of one axis for the copy n of `parts`
    let axis = |fitted: bool, size: f64, span: [f64; 2], here: f64, shift: f64, n: u32, parts: u32| -> Result<(f64, f64, f64), String> {
        if !fitted { return Ok((p.scale / size, here + shift / size, p.scale)); }
        let wide = span[1] - span[0];
        let each = (size - margin * (parts as f64 + 1.0)) / parts as f64;
        if !(each > 1e-6) { return Err("fit:margin".into()); }
        if !(wide > 1e-9) { return Ok((0.0, (margin + (each + margin) * n as f64 + each / 2.0) / size, 1.0)); }
        let k = each / wide / size;
        Ok((k, (margin + (each + margin) * n as f64) / size - k * span[0], each / wide))
    };
    (0..copies).map(|n| {
        let (nx, px) = if fx { (n, copies) } else { (0, 1) };
        let (ny, py) = if fx { (0, 1) } else { (n, copies) };
        let (au, bu, sx) = axis(fx, size[0], a.x, mouse[0], 0.0, nx, px)?;
        let (av, bv, sy) = axis(fy, size[1], a.y, mouse[1], p.side, ny, py)?;
        Ok(Tile { au, bu, av, bv, sx, sy })
    }).collect()
}

fn fit_lay(s: &Surface, map: &fit::Fit, first: usize, tile: &Tile, p: &Params, pts: &[V3]) -> Vec<V3> {
    pts.iter().map(|q| {
        let at = fit::to_map(first, [tile.au * q[0] + tile.bu, tile.av * q[1] + tile.bv]);
        let found = map.locate(s, at).map(|(t, bu, bw)| {
            let mut n = s.normal(t, bu, bw);
            if p.flip { n = mul(n, -1.0); }
            add(s.smooth_point(t, bu, bw), mul(n, q[2] * p.zscale + p.offset))
        });
        match found {
            Some(o) if o.iter().all(|v| v.is_finite()) => o,
            _ => { let m = map.middle(s); if m.iter().all(|v| v.is_finite()) { m } else { [0.0; 3] } }
        }
    }).collect()
}

/// The simplified object in every copy; its last two points (the reference of the plugin) once, at the end.
fn fit_proxy(s: &Surface, map: &fit::Fit, first: usize, tiles: &[Tile], p: &Params, proxy: &[V3]) -> Vec<V3> {
    let cut = proxy.len().saturating_sub(2);
    let mut out = Vec::with_capacity(cut * tiles.len() + 2);
    for tile in tiles { out.extend(fit_lay(s, map, first, tile, p, &proxy[..cut])); }
    if let Some(tile) = tiles.first() { out.extend(fit_lay(s, map, first, tile, p, &proxy[cut..])); }
    out
}

/// how far out (on the square) the border of the surface goes for detail Original
const BORDER_OUT: f64 = 1e-3;

/// The triangles of the surface as they came, in the plan of one copy (its stretched x y), for detail Original.
fn fit_regions(s: &Surface, map: &fit::Fit, first: usize, tile: &Tile, orig: &[[u32; 3]], obj: &Object) -> (Vec<cut::Region>, Vec<[f64; 4]>) {
    let lo = |i: usize| obj.v.iter().map(|q| q[i]).fold(f64::INFINITY, f64::min);
    let hi = |i: usize| obj.v.iter().map(|q| q[i]).fold(f64::NEG_INFINITY, f64::max);
    let (x0, x1, y0, y1) = (lo(0), hi(0), lo(1), hi(1));
    let au = if tile.au.abs() > 1e-15 { tile.au } else { 1e-15 };
    let av = if tile.av.abs() > 1e-15 { tile.av } else { 1e-15 };
    let foot: Vec<Option<[[f64; 2]; 3]>> = orig.iter().map(|t| {
        if t.iter().any(|&j| j as usize >= s.v.len()) { return None; }
        let c = t.map(|j| {
            // the corners on the border of the surface pushed a little out: an end of the object lying right on the
            // border stays inside the region (rounding left parts of it out, the object opened)
            let r = fit::from_map(first, map.uv[j as usize]).map(|x| if x <= 1e-9 { x - BORDER_OUT } else if x >= 1.0 - 1e-9 { x + BORDER_OUT } else { x });
            [(r[0] - tile.bu) / au * tile.sx, (r[1] - tile.bv) / av * tile.sy]
        });
        if c.iter().any(|q| !(q[0].is_finite() && q[1].is_finite())) { return None; }
        let out = c.iter().all(|q| q[0] < x0) || c.iter().all(|q| q[0] > x1) || c.iter().all(|q| q[1] < y0) || c.iter().all(|q| q[1] > y1);
        if out { None } else { Some(c) }
    }).collect();
    merged_regions(s, orig, &foot)
}

/// The two ends of the object along the axis `i` that fit one against the other (same corners, same area): their
/// triangles, to take away where two copies touch, so the copies join into one piece. None: the ends differ.
fn joints(obj: &Object, i: usize, span: [f64; 2]) -> Option<(Vec<bool>, Vec<bool>)> {
    let tol = (span[1] - span[0]) * 1e-6;
    if !(tol > 0.0) { return None; }
    let (a, b) = match i { 0 => (1, 2), _ => (0, 2) };
    let end = |at: f64| -> (Vec<bool>, f64, Vec<(i64, i64)>) {
        let mut area = 0.0;
        let mut corners = Vec::new();
        let flags = obj.t.iter().map(|x| {
            let q = x.0.map(|n| obj.v[n as usize]);
            if !q.iter().all(|p| (p[i] - at).abs() <= tol) { return false; }
            area += len(cross(sub(q[1], q[0]), sub(q[2], q[0])));
            for p in q { corners.push(((p[a] / tol / 10.0).round() as i64, (p[b] / tol / 10.0).round() as i64)); }
            true
        }).collect();
        corners.sort_unstable();
        corners.dedup();
        (flags, area, corners)
    };
    let (low, la, lc) = end(span[0]);
    let (high, ha, hc) = end(span[1]);
    if la > 0.0 && lc == hc && (la - ha).abs() <= la * 1e-6 { Some((low, high)) } else { None }
}

/// The whole object in every copy: stretched to the size it gets on the surface before it is cut into short lines (cut
/// first and stretched after, the lines grew with the stretch), then laid; the local points go back to the measures of
/// the object (the texture is placed from them).
#[allow(clippy::too_many_arguments)]
fn fit_object(s: &Surface, map: &fit::Fit, first: usize, tiles: &[Tile], a: &FitAsk, p: &Params, orig: &[[u32; 3]], obj: &Object,
              faces: &[u32], how: &Cutting) -> Result<(Vec<V3>, Vec<V3>, Vec<Tri>), String> {
    let along = if a.axes & 1 != 0 { 0 } else { 1 };
    let ends = if tiles.len() > 1 && a.margin <= 1e-9 { joints(obj, along, if along == 0 { a.x } else { a.y }) } else { None };
    let (mut all_pts, mut all_v, mut all_t): (Vec<V3>, Vec<V3>, Vec<Tri>) = (Vec::new(), Vec::new(), Vec::new());
    for (n, tile) in tiles.iter().enumerate() {
        let sx = if tile.sx.abs() > 1e-9 { tile.sx.abs() } else { 1.0 };
        let sy = if tile.sy.abs() > 1e-9 { tile.sy.abs() } else { 1.0 };
        let tile = &Tile { sx, sy, ..*tile };
        // without the ends that touch the next copy or the one before; `of`: the triangle and face each one was
        let mut of = Vec::with_capacity(obj.t.len());
        for k in 0..obj.t.len() {
            let gone = ends.as_ref().map_or(false, |(low, high)| (n > 0 && low[k]) || (n + 1 < tiles.len() && high[k]));
            if !gone { of.push(k); }
        }
        let wide = Object { v: obj.v.iter().map(|q| [q[0] * sx, q[1] * sy, q[2]]).collect(), t: of.iter().map(|&k| obj.t[k]).collect() };
        let kept: Vec<u32> = if faces.len() == obj.t.len() { of.iter().map(|&k| faces[k]).collect() } else { Vec::new() };
        let (mut v, mut t) = if how.original {
            let (regions, boxes) = fit_regions(s, map, first, tile, orig, &wide);
            let (v, t) = cut::cut(&wide, &regions, &boxes);
            if how.quad { quads(v, t) } else { (v, t) }
        } else {
            // the lines as long as the stretched object asks, not shorter than the surface needs
            let long = (0..3).map(|i| wide.v.iter().map(|q| q[i]).fold(f64::NEG_INFINITY, f64::max) - wide.v.iter().map(|q| q[i]).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
            let parts = if a.parts.is_finite() { a.parts.clamp(1.0, 256.0) } else { 24.0 };
            object_mesh(&wide, &kept, how.quad, how.edge.max(long / parts))
        };
        for x in t.iter_mut() { x.3 = of[x.3 as usize] as u32; }
        for q in v.iter_mut() { q[0] /= sx; q[1] /= sy; }
        let mut pts = fit_lay(s, map, first, tile, p, &v);
        if how.keep_solid { solid::clean(&mut pts, &mut v, &mut t, how.min); }
        if how.quad { grid::pair_quads(&v, &mut t); }
        let base = all_pts.len() as u32;
        all_pts.append(&mut pts);
        all_v.append(&mut v);
        all_t.extend(t.into_iter().map(|(c, f, face, from)| (c.map(|i| i + base), f, face, from)));
        if all_t.len() > MAX_FIT_TRIS { return Err("fit:heavy".into()); }
    }
    Ok((all_pts, all_v, all_t))
}

// ------------------------------------------------------------------ the requests

struct State { surface: Option<Surface>, fit: Option<fit::Fit>, orig: Vec<[u32; 3]>, proxy: Vec<V3>, object: Option<Object>, faces: Vec<u32>, path: Vec<V3> }

/// The object cut into lines no longer than `edge` (quads: a grid of squares, or three quads per triangle).
fn object_mesh(obj: &Object, faces: &[u32], quad: bool, edge: f64) -> (Vec<V3>, Vec<Tri>) {
    let max = if edge > 1e-9 { edge } else { f64::INFINITY };
    if quad && faces.len() == obj.t.len() && max.is_finite() {
        // without the triangles that have no area: the grid cannot cut them with their neighbours, the object would open
        let size = obj.v.iter().flatten().fold(1.0f64, |m, x| m.max(x.abs()));
        let kept = cut::without_flat(obj, size * 1e-7);
        let clean = Object { v: obj.v.clone(), t: kept.iter().map(|x| (x.0, x.1, x.2)).collect() };
        let of: Vec<u32> = kept.iter().map(|x| faces[x.3 as usize]).collect();
        let (v, mut t) = grid::grid(&clean, &of, max);
        for x in t.iter_mut() { x.3 = kept[x.3 as usize].3; }
        (v, t)
    } else if quad {
        let (v, t) = Split { v: obj.v.clone(), mid: HashMap::new(), out: Vec::new(), max: max * 2.0, src: obj, from: 0 }.run();
        quads(v, t)
    } else {
        Split { v: obj.v.clone(), mid: HashMap::new(), out: Vec::new(), max, src: obj, from: 0 }.run()
    }
}

/// The answer of a whole object: laid points, local points, triangles.
fn object_answer(out: &mut Out, pts: Vec<V3>, v: &[V3], t: Vec<Tri>) {
    out.u32(pts.len() as u32);
    for q in pts { out.v3(q); }
    for q in v { out.v3(*q); }
    out.u32(t.len() as u32);
    for (tri, f, face, from) in t {
        for i in tri { out.u32(i); }
        out.u8(f);
        out.u32(face);
        out.u32(from);
    }
}

fn hit_answer(out: &mut Out, s: &Surface, found: Option<(usize, f64, f64)>) {
    match found {
        Some((k, u, w)) => {
            out.u8(1);
            out.u32(k as u32);
            out.f64(u);
            out.f64(w);
            out.v3(s.point(k, u, w));
            out.v3(s.normal(k, u, w));
        }
        None => out.u8(0),
    }
}

fn handle(st: &mut State, cmd: u8, payload: &[u8], out: &mut Out) -> Result<bool, String> {
    let mut c = Cur { b: payload, i: 0 };
    match cmd {
        b'V' => out.u32(PROTOCOL),
        b'S' => {
            let nv = c.count(24)?;
            let mut v = Vec::with_capacity(nv);
            for _ in 0..nv { v.push(c.v3()?); }
            let nt = c.count(12)?;
            let mut t = Vec::with_capacity(nt);
            for _ in 0..nt {
                let tri = [c.u32()?, c.u32()?, c.u32()?];
                if tri.iter().any(|&i| i as usize >= nv) { return Err("bad triangle".into()); }
                t.push(tri);
            }
            // the triangles as they came (their corners stay the first points after refine): detail Original cuts the
            // object on these lines only, not on the extra ones refine adds
            st.orig = t.clone();
            let (v, t) = refine(v, t);
            st.surface = Some(Surface::new(v, t));
            st.fit = None;
        }
        b'P' => {
            let n = c.count(24)?;
            st.proxy = (0..n).map(|_| c.v3()).collect::<Result<_, _>>()?;
        }
        b'O' => {
            let nv = c.count(24)?;
            let v = (0..nv).map(|_| c.v3()).collect::<Result<Vec<_>, _>>()?;
            let nt = c.count(17)?;
            let mut t = Vec::with_capacity(nt);
            for _ in 0..nt {
                let tri = [c.u32()?, c.u32()?, c.u32()?];
                if tri.iter().any(|&i| i as usize >= nv) { return Err("bad triangle".into()); }
                t.push((tri, c.u8()?, c.u32()?));
            }
            st.object = Some(Object { v, t });
            st.faces.clear();
        }
        b'F' => {
            let n = c.count(4)?;
            st.faces = (0..n).map(|_| c.u32()).collect::<Result<_, _>>()?;
        }
        b'H' | b'C' => {
            let s = st.surface.as_ref().ok_or("no surface")?;
            let found = if cmd == b'H' {
                let (o, d) = (c.v3()?, c.v3()?);
                s.hit(o, unit(d)).map(|h| (h.0, h.1, h.2))
            } else {
                s.closest(c.v3()?)
            };
            hit_answer(out, s, found);
        }
        b'M' => {
            let s = st.surface.as_ref().ok_or("no surface")?;
            let k = c.u32()? as usize;
            if k >= s.t.len() { return Err("bad triangle".into()); }
            let (u, w) = (c.f64()?, c.f64()?);
            let p = Params { angle: c.f64()?, scale: c.f64()?, zscale: c.f64()?, offset: c.f64()?, side: c.f64()?, flip: false, project: false, top: 0.0 };
            let flags = c.u8()?;
            // the highest point of the object along the drop (a projection seen from below hangs it by its top)
            let top = st.proxy.iter().chain(st.object.iter().flat_map(|o| o.v.iter())).map(|q| q[2]).fold(f64::NEG_INFINITY, f64::max);
            let p = Params { flip: flags & 1 != 0, project: flags & 2 != 0, top: if top.is_finite() { top } else { 0.0 }, ..p };
            let quad = flags & 4 != 0;
            let keep_solid = flags & 8 != 0;
            let original = flags & 16 != 0;
            let what = c.u8()?;
            let edge = c.f64()?;
            let min = solid_min(c.f64()?);
            if flags & 32 != 0 {
                let a = FitAsk { axes: c.u8()? & 3, margin: c.f64()?, copies: c.u32()?.clamp(1, MAX_COPIES), x: [c.f64()?, c.f64()?], y: [c.f64()?, c.f64()?], parts: c.f64()? };
                if st.fit.is_none() { st.fit = Some(fit::Fit::new(s)?); }
                let map = st.fit.as_ref().ok_or("no surface")?;
                let first = fit_first(s, map, p.angle, p.flip);
                let tiles = tiles(s, map, first, &a, &p, k, u, w)?;
                if what == 0 {
                    let pts = fit_proxy(s, map, first, &tiles, &p, &st.proxy);
                    out.u32(pts.len() as u32);
                    for q in pts { out.v3(q); }
                } else {
                    let obj = st.object.as_ref().ok_or("no object")?;
                    let how = Cutting { quad, keep_solid, original, edge, min };
                    let (pts, v, t) = fit_object(s, map, first, &tiles, &a, &p, &st.orig, obj, &st.faces, &how)?;
                    object_answer(out, pts, &v, t);
                }
            } else if what == 0 {
                let pts = lay(s, k, u, w, &p, &st.proxy);
                out.u32(pts.len() as u32);
                for q in pts { out.v3(q); }
            } else {
                let obj = st.object.as_ref().ok_or("no object")?;
                let (mut v, mut t) = if original {
                    let (regions, boxes) = surface_regions(s, &st.orig, k, u, w, &p, obj);
                    let (v, t) = cut::cut(obj, &regions, &boxes);
                    if quad { quads(v, t) } else { (v, t) }
                } else {
                    object_mesh(obj, &st.faces, quad, edge)
                };
                let mut pts = lay(s, k, u, w, &p, &v);
                // a solid: no line or triangle SketchUp would join or refuse (its tolerance is 0.001 inch)
                if keep_solid { solid::clean(&mut pts, &mut v, &mut t, min); }
                if quad { grid::pair_quads(&v, &mut t); }
                object_answer(out, pts, &v, t);
            }
        }
        b'G' => {
            let s = st.surface.as_ref().ok_or("no surface")?;
            let angle = c.f64()?;
            let flip = c.u8()? & 1 != 0;
            if st.fit.is_none() { st.fit = Some(fit::Fit::new(s)?); }
            let map = st.fit.as_ref().ok_or("no surface")?;
            let first = fit_first(s, map, angle, flip);
            for n in 0..4 {
                let side = &map.sides[(first + n) % 4];
                out.u32(side.len() as u32);
                for &i in side { out.v3(s.v[i as usize]); }
            }
            for x in map.size(first) { out.f64(x); }
        }
        b'L' => {
            // the line or curve of the bender: its points in order
            let n = c.count(24)?;
            st.path = (0..n).map(|_| c.v3()).collect::<Result<_, _>>()?;
        }
        b'B' => {
            // bent along the line: angle scale zscale offset side d_start d_end xmin xmax (f64; side: the object moved
            // sideways from the line, along the side direction), flags (1 reverse, 4 quads,
            // 8 solid, 16 detail Original: cut only at the vertices of the line, 64 Z locked, 128 cut off what lies beyond the
            // end of the line), what (0 the preview, 1 the whole
            // object), edge
            let b = BendParams { angle: c.f64()?, scale: c.f64()?, zscale: c.f64()?, offset: c.f64()?, side: c.f64()?, d_start: c.f64()?,
                                 d_end: c.f64()?, xmin: c.f64()?, xmax: c.f64()? };
            let flags = c.u8()?;
            let what = c.u8()?;
            let edge = c.f64()?;
            let min = solid_min(c.f64()?);
            let path = PathFrames::new(&st.path, flags & 1 != 0, flags & 64 != 0).ok_or("no line")?;
            // the red-axis coordinate where the object reaches the end of the line (flag 128): beyond it nothing is kept
            let end_x = |bp: &BendParams| -> f64 {
                let room = path.length() - bp.d_start - bp.d_end;
                bp.xmin + (path.length() - bp.d_start) / room.max(1e-12) * (bp.xmax - bp.xmin)
            };
            if what == 0 {
                let mut proxy = st.proxy.clone();
                if flags & 128 != 0 {
                    // the lines of the preview (pairs of points) clipped at the end of the line
                    let xe = end_x(&b);
                    let mut kept: Vec<V3> = Vec::with_capacity(proxy.len());
                    for pair in proxy.chunks(2) {
                        if pair.len() < 2 { kept.extend_from_slice(pair); continue; }
                        let (p, q) = (pair[0], pair[1]);
                        let (ip, iq) = (p[0] <= xe, q[0] <= xe);
                        if ip && iq { kept.push(p); kept.push(q); }
                        else if ip != iq {
                            let f = (xe - p[0]) / (q[0] - p[0]);
                            let m = [xe, p[1] + (q[1] - p[1]) * f, p[2] + (q[2] - p[2]) * f];
                            if ip { kept.push(p); kept.push(m); } else { kept.push(m); kept.push(q); }
                        }
                    }
                    // the two points of the reference (the last two) stay as they were sent
                    let n = st.proxy.len();
                    if n >= 2 { kept.push(st.proxy[n - 2]); kept.push(st.proxy[n - 1]); }
                    proxy = kept;
                }
                let pts = bend(&path, &b, &proxy)?;
                out.u32(pts.len() as u32);
                for q in pts { out.v3(q); }
            } else {
                let obj = st.object.as_ref().ok_or("no object")?;
                // The object stretched to the length it gets on the line BEFORE it is cut into short lines: cut first and
                // stretched after, every piece grew with the stretch (a line three times the object: pieces three times
                // longer, the curve made of few long straight pieces, a poor result). Only its red axis is stretched, so
                // the width and the height are not cut more than needed.
                let span = (b.xmax - b.xmin).max(1e-12);
                let room = path.length() - b.d_start - b.d_end;
                let k = if room > span * 1.0001 { room / span } else { 1.0 };
                let stretched;
                let src = if k > 1.0 {
                    stretched = Object { v: obj.v.iter().map(|q| [b.xmin + (q[0] - b.xmin) * k, q[1], q[2]]).collect(), t: obj.t.clone() };
                    &stretched
                } else {
                    obj
                };
                let bs = BendParams { xmax: b.xmin + span * k, ..b };
                // flag 128: what lies beyond the end of the line is cut off before the object is cut into lines to bend
                let trimmed;
                let mut origin: Option<Vec<u32>> = None;
                let mut face_of: Vec<u32> = st.faces.clone();
                let src = {
                    let xe = end_x(&bs);
                    if flags & 128 != 0 && xe < bs.xmax - 1e-9 * (1.0 + xe.abs()) {
                        let (o, from, of) = trim_x(src, &st.faces, xe);
                        trimmed = o;
                        origin = Some(from);
                        face_of = of;
                        &trimmed
                    } else {
                        src
                    }
                };
                let (mut v, mut t) = if flags & 16 != 0 {
                    let (regions, boxes) = cut::slabs(&path_cuts(&path, &bs));
                    let (v, t) = cut::cut(src, &regions, &boxes);
                    if flags & 4 != 0 { quads(v, t) } else { (v, t) }
                } else {
                    object_mesh(src, &face_of, flags & 4 != 0, edge)
                };
                if let Some(from) = &origin { for x in t.iter_mut() { x.3 = from[x.3 as usize]; } }
                let mut pts = bend(&path, &bs, &v)?;
                if flags & 8 != 0 { solid::clean(&mut pts, &mut v, &mut t, min); }
                if flags & 4 != 0 { grid::pair_quads(&v, &mut t); }
                // the local points back to the measures of the object: the texture is placed from them
                if k > 1.0 { for q in v.iter_mut() { q[0] = b.xmin + (q[0] - b.xmin) / k; } }
                object_answer(out, pts, &v, t);
            }
        }
        b'Q' => return Ok(false),
        _ => return Err(format!("unknown request {}", cmd)),
    }
    Ok(true)
}

/// The requests and answers over one connection, until it closes or Q comes.
fn serve<R: Read, W: Write>(mut inp: R, mut outp: W) {
    let mut st = State { surface: None, fit: None, orig: Vec::new(), proxy: Vec::new(), object: None, faces: Vec::new(), path: Vec::new() };
    loop {
        let mut head = [0u8; 5];
        if inp.read_exact(&mut head).is_err() { break; }
        let n = u32::from_le_bytes([head[1], head[2], head[3], head[4]]) as usize;
        let mut payload = vec![0u8; n];
        if inp.read_exact(&mut payload).is_err() { break; }
        let mut out = Out::default();
        let (status, go) = match handle(&mut st, head[0], &payload, &mut out) {
            Ok(go) => (0u8, go),
            Err(e) => {
                out = Out::default();
                out.0.extend_from_slice(e.as_bytes());
                (1u8, true)
            }
        };
        let _ = outp.write_all(&[status]);
        let _ = outp.write_all(&(out.0.len() as u32).to_le_bytes());
        let _ = outp.write_all(&out.0);
        if outp.flush().is_err() || !go { break; }
    }
}

/// `--port-file <file> --token <text>`: SketchUp starts the engine with no standard input or output at all (as robo
/// boolean does: pipes of a program started by SketchUp can be taken by the system), the engine listens on the loopback
/// only (127.0.0.1, a free port), writes the port into the file and serves the one connection that first sends the
/// token (a random text made by robo mold for this start). Without arguments: standard input and output (tests).
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if let (Some(file), Some(token)) = (arg("--port-file"), arg("--token")) {
        let listener = match std::net::TcpListener::bind("127.0.0.1:0") {
            Ok(l) => l,
            Err(_) => return,
        };
        let port = match listener.local_addr() {
            Ok(a) => a.port(),
            Err(_) => return,
        };
        let tmp = format!("{}.part", file);
        if std::fs::write(&tmp, port.to_string()).is_err() || std::fs::rename(&tmp, &file).is_err() { return; }
        for _attempt in 0..4 {
            let (stream, _) = match listener.accept() {
                Ok(s) => s,
                Err(_) => return,
            };
            let _ = stream.set_nodelay(true);
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(20)));
            let mut first = vec![0u8; token.len()];
            let mut r = &stream;
            if r.read_exact(&mut first).is_err() || first != token.as_bytes() { continue; } // not robo mold: next one
            let _ = stream.set_read_timeout(None);
            let reader = match stream.try_clone() {
                Ok(s) => s,
                Err(_) => return,
            };
            serve(BufReader::with_capacity(1 << 20, reader), BufWriter::with_capacity(1 << 20, stream));
            return;
        }
        return;
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve(BufReader::with_capacity(1 << 20, stdin.lock()), BufWriter::with_capacity(1 << 20, stdout.lock()));
}
