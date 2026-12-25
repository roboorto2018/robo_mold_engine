//! Detail "Original": the object is cut only where the surface or the line bends, nowhere else.
//!
//! On a surface every piece of the object lies over ONE triangle of the surface (seen in the plan of the object, x y),
//! so the piece is laid flat on that triangle and the bend happens only on the lines of the surface. Along a line every
//! piece lies over ONE segment of the line (between two vertical planes x = const), so the object turns only at the
//! vertices of the line: as many bends as the curve has segments.
//!
//! Every region is a convex polygon given by its half-planes a x + b y + c >= 0 (a, b of unit length). A triangle of
//! the object (any orientation: also its upright sides, the half-planes are vertical planes) is clipped by each region
//! that overlaps it (Sutherland-Hodgman) and every piece is cut into triangles from its first corner. The hard lines of
//! the object stay hard, the new lines are soft. A point on a line shared by two regions goes to one of them only (the
//! side whose normal points to +x, then +y), so an upright face lying on such a line is not made twice. Points made at
//! the same place by the two triangles at the sides of a line are joined. The regions share each triangle out: no part
//! twice, none lost; a part no region covers (over a hole of the surface, beyond its border) stays a piece.
//! At the end the pieces are sewn: a point of one piece lying on the side of another (a neighbour cut by more lines)
//! becomes a point of that side too, so a closed object stays closed (no point in the middle of a side).

use std::collections::HashMap;

use crate::{cross, len, sub, Object, Tri, V3};

pub type Region = Vec<[f64; 3]>;

const EPS_REL: f64 = 1e-9;

/// The object cut by the regions; `bbox` of each region (x0, y0, x1, y1) finds the ones over a triangle quickly.
pub fn cut(obj: &Object, regions: &[Region], bbox: &[[f64; 4]]) -> (Vec<V3>, Vec<Tri>) {
    let mut size = 0.0f64;
    for q in &obj.v { for k in 0..3 { size = size.max(q[k].abs()); } }
    let eps = (size.max(1.0)) * EPS_REL;
    let tol = size.max(1.0) * JOIN_REL;
    let mut weld = Weld { v: Vec::new(), at: HashMap::new(), tol };
    // a grid of the regions over the plan of the object
    let mut cell = 0.0;
    for b in bbox { cell += ((b[2] - b[0]).max(0.0) + (b[3] - b[1]).max(0.0)).min(1e12); }
    cell = (cell / (2.0 * bbox.len().max(1) as f64)).max(size * 1e-4).max(1e-9);
    let key = |x: f64| -> i64 { (x / cell).floor().clamp(-1e15, 1e15) as i64 };
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut wide: Vec<usize> = Vec::new(); // regions too big for the grid (the open ends of a line)
    for (i, b) in bbox.iter().enumerate() {
        let span = ((b[2] - b[0]) / cell).max((b[3] - b[1]) / cell);
        if !span.is_finite() || span > 64.0 { wide.push(i); continue; }
        for x in key(b[0])..=key(b[2]) { for y in key(b[1])..=key(b[3]) { grid.entry((x, y)).or_default().push(i); } }
    }
    let mut pieces_out: Vec<Piece> = Vec::new();
    for (tri, flags, face, k) in without_flat(obj, size.max(1.0) * 1e-7) {
        let p: Vec<V3> = tri.iter().map(|&i| obj.v[i as usize]).collect();
        let start = vec![(p[0], flags & 1), (p[1], (flags >> 1) & 1), (p[2], (flags >> 2) & 1)];
        let x0 = p.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min);
        let x1 = p.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max);
        let y0 = p.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min);
        let y1 = p.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max);
        let mut cand: Vec<usize> = wide.iter().copied().filter(|&i| overlaps(&bbox[i], x0, y0, x1, y1, eps)).collect();
        for x in key(x0)..=key(x1) {
            for y in key(y0)..=key(y1) {
                if let Some(list) = grid.get(&(x, y)) { cand.extend(list.iter().copied()); }
            }
        }
        cand.sort_unstable();
        cand.dedup();
        // every region clips the whole triangle: the fewest pieces, cut only on the lines of the regions
        cand.retain(|&r| overlaps(&bbox[r], x0, y0, x1, y1, eps));
        let mut pieces: Vec<Vec<(V3, u8)>> = Vec::new();
        let mut got = 0.0;
        for &r in &cand {
            let mut poly = start.clone();
            for h in &regions[r] {
                poly = clip(&poly, *h, eps);
                if poly.len() < 3 { break; }
            }
            if poly.len() < 3 || thin(&poly, tol) { continue; }
            got += poly_area(&poly);
            pieces.push(poly);
        }
        // the pieces do not make the triangle (a thin gap between regions, regions one over another where the surface
        // folds on the plan, a hole or the border of the surface): this triangle is shared out instead
        let area = poly_area(&start);
        if (got - area).abs() > area * SHARE_REL { pieces = shared(start, &cand, regions, bbox, eps, tol); }
        if pieces.is_empty() {
            let corners = (0..3).map(|i| (weld.id(p[i]), (flags >> i) & 1)).collect();
            pieces_out.push(Piece { corners, face, from: k });
            continue;
        }
        for poly in pieces {
            let corners = poly.iter().map(|(q, f)| (weld.id(*q), *f)).collect();
            pieces_out.push(Piece { corners, face, from: k });
        }
    }
    let out = sew(&weld.v, pieces_out, tol);
    (weld.v, out)
}

/// how far the areas of the pieces of a triangle may be from its own before it is shared out (rounding only)
const SHARE_REL: f64 = 1e-9;

/// The triangle shared out among the regions: each takes its part of what is left, so no part is taken twice and none is
/// lost; what no region takes stays a piece too. More pieces (the rest is cut on the lines of the regions carried on),
/// so only for the triangles that need it.
fn shared(start: Vec<(V3, u8)>, cand: &[usize], regions: &[Region], bbox: &[[f64; 4]], eps: f64, tol: f64) -> Vec<Vec<(V3, u8)>> {
    let mut left: Vec<Vec<(V3, u8)>> = vec![start];
    let mut pieces: Vec<Vec<(V3, u8)>> = Vec::new();
    for &r in cand {
        if left.is_empty() { break; }
        let mut next: Vec<Vec<(V3, u8)>> = Vec::with_capacity(left.len());
        for poly in left {
            // far from the region: nothing to cut (a big triangle over many regions has many parts left)
            let b = &bbox[r];
            if poly.iter().all(|q| q.0[0] < b[0] - eps) || poly.iter().all(|q| q.0[0] > b[2] + eps)
                || poly.iter().all(|q| q.0[1] < b[1] - eps) || poly.iter().all(|q| q.0[1] > b[3] + eps) {
                next.push(poly);
                continue;
            }
            let mut taken = poly.clone();
            for h in &regions[r] {
                taken = clip(&taken, *h, eps);
                if taken.len() < 3 { break; }
            }
            if taken.len() < 3 || thin(&taken, tol) { next.push(poly); continue; }
            pieces.push(taken);
            // the rest: outside the first line of the region, then inside it but outside the second, and so on
            let mut rest = poly;
            for h in &regions[r] {
                let out_of = clip(&rest, [-h[0], -h[1], -h[2]], eps);
                if out_of.len() >= 3 && !thin(&out_of, tol) { next.push(out_of); }
                rest = clip(&rest, *h, eps);
                if rest.len() < 3 { break; }
            }
        }
        left = next;
    }
    pieces.append(&mut left);
    pieces
}

/// points nearer than this share of the size of the object are one point, and a point this near to a side lies on it
const JOIN_REL: f64 = 1e-8;

/// A piece of the object: a convex polygon, every corner with the hard flag of the side that leaves it.
struct Piece { corners: Vec<(u32, u8)>, face: u32, from: u32 }

/// The pieces into triangles, sewn: every point lying on a side of a piece is put on that side first.
fn sew(v: &[V3], pieces: Vec<Piece>, tol: f64) -> Vec<Tri> {
    // a grid of the points, its cells about as long as a side
    let mut total = 0.0;
    let mut sides = 0usize;
    for piece in &pieces {
        let n = piece.corners.len();
        for i in 0..n { total += len(sub(v[piece.corners[i].0 as usize], v[piece.corners[(i + 1) % n].0 as usize])); sides += 1; }
    }
    let cell = (total / sides.max(1) as f64).max(tol * 10.0);
    let key = |p: V3| [0, 1, 2].map(|i| (p[i] / cell).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut used = vec![false; v.len()];
    for piece in &pieces { for c in &piece.corners { used[c.0 as usize] = true; } }
    for (i, &p) in v.iter().enumerate() { if used[i] { grid.entry(key(p)).or_default().push(i as u32); } }
    // the points strictly between the ends of the side a b, in order from a
    let between = |a: u32, b: u32| -> Vec<u32> {
        let (pa, pb) = (v[a as usize], v[b as usize]);
        let d = sub(pb, pa);
        let long = len(d);
        if !(long > tol * 2.0) { return Vec::new(); }
        let steps = (long / cell).ceil().min(100_000.0) as usize;
        let mut cells: Vec<[i64; 3]> = Vec::new();
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let c = key([pa[0] + d[0] * t, pa[1] + d[1] * t, pa[2] + d[2] * t]);
            for x in -1..=1 { for y in -1..=1 { for z in -1..=1 { cells.push([c[0] + x, c[1] + y, c[2] + z]); } } }
        }
        cells.sort_unstable();
        cells.dedup();
        let mut found: Vec<(f64, u32)> = Vec::new();
        for c in cells {
            let Some(list) = grid.get(&c) else { continue };
            for &q in list {
                if q == a || q == b { continue; }
                let w = sub(v[q as usize], pa);
                let t = (w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / (long * long);
                if t * long <= tol || (1.0 - t) * long <= tol { continue; }
                if len(sub(w, [d[0] * t, d[1] * t, d[2] * t])) <= tol { found.push((t, q)); }
            }
        }
        found.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal).then(x.1.cmp(&y.1)));
        found.into_iter().map(|x| x.1).collect()
    };
    let mut out = Vec::new();
    for piece in &pieces {
        let n = piece.corners.len();
        let mut ring: Vec<(u32, u8)> = Vec::with_capacity(n + 2);
        for i in 0..n {
            let (a, f) = piece.corners[i];
            let b = piece.corners[(i + 1) % n].0;
            if a == b { continue; } // a side of no length: its flag goes with it
            ring.push((a, f));
            for q in between(a, b) { ring.push((q, f)); }
        }
        ears(v, ring, tol, piece.face, piece.from, &mut out);
    }
    out
}

/// A convex polygon, some of its points in a line, cut into triangles with an area: again and again the best corner is
/// cut off, never leaving only points in a line behind.
fn ears(v: &[V3], mut ring: Vec<(u32, u8)>, tol: f64, face: u32, from: u32, out: &mut Vec<Tri>) {
    // the height of the triangle a b c over its longest side
    let height = |a: u32, b: u32, c: u32| -> f64 {
        let (a, b, c) = (v[a as usize], v[b as usize], v[c as usize]);
        let long = len(sub(b, a)).max(len(sub(c, b))).max(len(sub(a, c)));
        if long <= 0.0 { 0.0 } else { len(cross(sub(b, a), sub(c, a))) / long }
    };
    while ring.len() > 3 {
        let n = ring.len();
        let mut best: Option<(usize, f64)> = None;
        for i in 0..n {
            let (a, b, c) = (ring[(i + n - 1) % n].0, ring[i].0, ring[(i + 1) % n].0);
            let h = height(a, b, c);
            if h <= tol || best.is_some_and(|x| x.1 >= h) { continue; }
            // what is left must still have an area
            let flat = (0..n).filter(|&j| j != i).all(|j| {
                let q = ring[j].0;
                q == a || q == c || height(a, q, c) <= tol
            });
            if !flat { best = Some((i, h)); }
        }
        let Some((i, _)) = best else { break };
        let p = (i + n - 1) % n;
        let (a, fa) = ring[p];
        let (b, fb) = ring[i];
        let c = ring[(i + 1) % n].0;
        if a != b && b != c && c != a { out.push(([a, b, c], fa | (fb << 1), face, from)); }
        ring[p].1 = 0; // the side a c is a new one
        ring.remove(i);
    }
    // the last triangle (or, with no corner left to cut, what remains as a fan)
    let n = ring.len();
    for i in 1..n.saturating_sub(1) {
        let (a, b, c) = (ring[0].0, ring[i].0, ring[i + 1].0);
        if a == b || b == c || c == a { continue; }
        let fab = if i == 1 { ring[0].1 } else { 0 };
        let fca = if i + 1 == n - 1 { ring[n - 1].1 } else { 0 };
        out.push(([a, b, c], fab | (ring[i].1 << 1) | (fca << 2), face, from));
    }
}

/// The triangles of the object without those with no area (three points on one line, as SketchUp makes them along a
/// side with many points). No region covers such a triangle, so it would stay whole while its neighbours are cut, and a
/// closed object would open there. Each one is taken away and the triangle on its long side is cut at its third point.
/// Every triangle comes with the index of the one of the object it lies on.
pub fn without_flat(obj: &Object, thin: f64) -> Vec<Tri> {
    let mut t: Vec<Tri> = obj.t.iter().enumerate().map(|(k, &(tri, f, face))| (tri, f, face, k as u32)).collect();
    let mut alive = vec![true; t.len()];
    let mut lines: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    let key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    for (i, x) in t.iter().enumerate() { for s in 0..3 { lines.entry(key(x.0[s], x.0[(s + 1) % 3])).or_default().push(i); } }
    // the long side of a triangle with no area, or None for one with an area
    let flat = |tri: [u32; 3]| -> Option<usize> {
        let p = tri.map(|i| obj.v[i as usize]);
        let side = |s: usize| len(sub(p[(s + 1) % 3], p[s]));
        let long = (1..3).fold(0, |m, s| if side(s) > side(m) { s } else { m });
        let l = side(long);
        if l > thin && len(cross(sub(p[1], p[0]), sub(p[2], p[0]))) / l <= thin { Some(long) } else { None }
    };
    for _pass in 0..200 {
        let mut changed = false;
        let mut i = 0;
        while i < t.len() {
            let here = i;
            i += 1;
            if !alive[here] { continue; }
            let (tri, f, _, _) = t[here];
            let Some(s) = flat(tri) else { continue; };
            let (a, b, c) = (tri[s], tri[(s + 1) % 3], tri[(s + 2) % 3]);
            let on: Vec<usize> = lines.get(&key(a, b)).map(|l| l.iter().copied().filter(|&o| o != here && alive[o]).collect()).unwrap_or_default();
            if on.len() != 1 { continue; }
            let o = on[0];
            let (other, of, oface, ok) = t[o];
            // a longer triangle with no area on this side goes first
            if flat(other).is_some_and(|l| key(other[l], other[(l + 1) % 3]) != key(a, b)) { continue; }
            let Some(j) = (0..3).find(|&j| key(other[j], other[(j + 1) % 3]) == key(a, b)) else { continue; };
            let (x, y, d) = (other[j], other[(j + 1) % 3], other[(j + 2) % 3]);
            if d == c { continue; }
            // hard: the two halves of the long side as that side or as the side of the triangle taken away
            let long_hard = ((f >> s) | (of >> j)) & 1;
            let bc = (f >> ((s + 1) % 3)) & 1;
            let ca = (f >> ((s + 2) % 3)) & 1;
            let (xc, cy) = if x == a { (ca | long_hard, bc | long_hard) } else { (bc | long_hard, ca | long_hard) };
            let (yd, dx) = ((of >> ((j + 1) % 3)) & 1, (of >> ((j + 2) % 3)) & 1);
            alive[here] = false;
            alive[o] = false;
            for new in [([x, c, d], xc | (dx << 2), oface, ok), ([c, y, d], cy | (yd << 1), oface, ok)] {
                let n = t.len();
                for s in 0..3 { lines.entry(key(new.0[s], new.0[(s + 1) % 3])).or_default().push(n); }
                t.push(new);
                alive.push(true);
            }
            changed = true;
        }
        if !changed { break; }
    }
    t.into_iter().zip(alive).filter(|x| x.1).map(|x| x.0).collect()
}

/// A piece with no width: all its points in one line (the sewing puts them on the sides of its neighbours).
fn thin(poly: &[(V3, u8)], tol: f64) -> bool {
    let n = poly.len();
    let mut long = 0.0f64;
    for i in 0..n { for j in i + 1..n { long = long.max(len(sub(poly[i].0, poly[j].0))); } }
    long <= tol || poly_area(poly) <= long * tol * 0.5
}

fn overlaps(b: &[f64; 4], x0: f64, y0: f64, x1: f64, y1: f64, eps: f64) -> bool {
    !(b[2] < x0 - eps || b[0] > x1 + eps || b[3] < y0 - eps || b[1] > y1 + eps)
}

/// Inside a half-plane: clearly on its side, or on its line and the half-plane looks to +x (then +y).
fn inside(d: f64, h: [f64; 3], eps: f64) -> bool {
    if d > eps { return true; }
    if d < -eps { return false; }
    h[0] > 1e-12 || (h[0].abs() <= 1e-12 && h[1] > 0.0)
}

/// Sutherland-Hodgman: the polygon (each corner with the hard flag of the side that leaves it) cut by a half-plane.
fn clip(poly: &[(V3, u8)], h: [f64; 3], eps: f64) -> Vec<(V3, u8)> {
    let side = |p: &V3| h[0] * p[0] + h[1] * p[1] + h[2];
    let n = poly.len();
    let mut out = Vec::with_capacity(n + 2);
    for i in 0..n {
        let (a, fa) = poly[i];
        let (b, _) = poly[(i + 1) % n];
        let (da, db) = (side(&a), side(&b));
        let (ain, bin) = (inside(da, h, eps), inside(db, h, eps));
        if ain {
            out.push((a, fa));
            if !bin { out.push((cross_point(a, b, da, db), 0)); } // the side along the cut is a new, soft line
        } else if bin {
            out.push((cross_point(a, b, da, db), fa));
        }
    }
    out
}

/// Where the line a b crosses the line of the half-plane; worked out from the same end whatever the order of a and b,
/// so the two triangles at the sides of a line get the very same point.
fn cross_point(a: V3, b: V3, da: f64, db: f64) -> V3 {
    let (p, q, dp, dq) = if a < b { (a, b, da, db) } else { (b, a, db, da) };
    let den = dp - dq;
    let t = if den.abs() < 1e-300 { 0.5 } else { (dp / den).clamp(0.0, 1.0) };
    [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t]
}

fn poly_area(poly: &[(V3, u8)]) -> f64 {
    let mut s = [0.0; 3];
    let o = poly[0].0;
    for i in 1..poly.len() - 1 {
        let c = cross(sub(poly[i].0, o), sub(poly[i + 1].0, o));
        s = [s[0] + c[0], s[1] + c[1], s[2] + c[2]];
    }
    len(s) * 0.5
}

struct Weld { v: Vec<V3>, at: HashMap<(i64, i64, i64), Vec<u32>>, tol: f64 }

impl Weld {
    /// The point already there within the tolerance (also across the border of a cell), or a new one.
    fn id(&mut self, p: V3) -> u32 {
        let c = self.tol * 4.0;
        let k = ((p[0] / c).floor() as i64, (p[1] / c).floor() as i64, (p[2] / c).floor() as i64);
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let Some(list) = self.at.get(&(k.0 + x, k.1 + y, k.2 + z)) else { continue };
                    if let Some(&i) = list.iter().find(|&&i| len(sub(self.v[i as usize], p)) <= self.tol) { return i; }
                }
            }
        }
        self.v.push(p);
        let i = (self.v.len() - 1) as u32;
        self.at.entry(k).or_default().push(i);
        i
    }
}

/// The half-planes of a triangle of the plan (any turn), or None when it has no area.
pub fn triangle(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<(Region, [f64; 4])> {
    let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    let scale = ((b[0] - a[0]).abs() + (b[1] - a[1]).abs() + (c[0] - a[0]).abs() + (c[1] - a[1]).abs()).max(1e-300);
    if !area.is_finite() || area.abs() <= scale * scale * 1e-12 { return None; }
    let pts = if area > 0.0 { [a, b, c] } else { [a, c, b] };
    let mut r = Vec::with_capacity(3);
    for i in 0..3 {
        let (p, q) = (pts[i], pts[(i + 1) % 3]);
        // left of p -> q is inside
        let (nx, ny) = (-(q[1] - p[1]), q[0] - p[0]);
        let l = (nx * nx + ny * ny).sqrt();
        r.push([nx / l, ny / l, -(nx * p[0] + ny * p[1]) / l]);
    }
    let bbox = [
        pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
        pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
        pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
        pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max),
    ];
    Some((r, bbox))
}

/// The half-planes of a convex polygon of the plan turned counter-clockwise (sides of no length skipped), or None.
pub fn polygon(pts: &[[f64; 2]]) -> Option<(Region, [f64; 4])> {
    if pts.len() < 3 { return None; }
    if pts.len() == 3 { return triangle(pts[0], pts[1], pts[2]); }
    let mut area = 0.0;
    for i in 0..pts.len() {
        let (p, q) = (pts[i], pts[(i + 1) % pts.len()]);
        area += p[0] * q[1] - q[0] * p[1];
    }
    if !area.is_finite() || area <= 0.0 { return None; }
    let mut r = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let (p, q) = (pts[i], pts[(i + 1) % pts.len()]);
        let (nx, ny) = (-(q[1] - p[1]), q[0] - p[0]);
        let l = (nx * nx + ny * ny).sqrt();
        if l <= 1e-300 { continue; }
        r.push([nx / l, ny / l, -(nx * p[0] + ny * p[1]) / l]);
    }
    let bbox = [
        pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min),
        pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
        pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max),
        pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max),
    ];
    Some((r, bbox))
}

/// The slabs between the planes x = xs (sorted), the first and the last open: they cover the whole plan.
pub fn slabs(xs: &[f64]) -> (Vec<Region>, Vec<[f64; 4]>) {
    let big = 1e300;
    let mut regions = Vec::with_capacity(xs.len() + 1);
    let mut boxes = Vec::with_capacity(xs.len() + 1);
    for i in 0..=xs.len() {
        let mut r = Vec::new();
        let lo = if i > 0 { r.push([1.0, 0.0, -xs[i - 1]]); xs[i - 1] } else { -big };
        let hi = if i < xs.len() { r.push([-1.0, 0.0, xs[i]]); xs[i] } else { big };
        regions.push(r);
        boxes.push([lo, -big, hi, big]);
    }
    (regions, boxes)
}
