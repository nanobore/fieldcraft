//! 2D models of planar regions: the meshes plane stress, plane strain and axisymmetric analyses
//! run on.
//!
//! A region is bounded by loops of *curves* (polylines; the first loop is the outer boundary, the
//! others are holes). [`mesh_region`] divides every curve by the size, meshes the region with the
//! free quadrilateral mesher or the free triangle mesher of [`crate::quad`] on those boundary
//! nodes, and adds mid-side nodes for quadratic elements (on the boundary polyline for boundary
//! edges, at the chord midpoint inside). Every element edge on a curve is reported with the
//! curve's id, so a mesher above can tag it with the geometry it came from.
//!
//! [`face_boundary`] gives the curves of one planar face of a tessellated body: the face's
//! boundary loops in the XY plane, split where the neighbouring face changes (each curve's id is
//! the neighbour's face index, the B-rep edge the two faces share) and at sharp corners.

use std::collections::BTreeMap;

use fieldcraft_model::ElementKind;

use crate::quad::{QuadOptions, free_quad_mesh, free_tri_mesh};
use crate::size::{UniformSize, divide_polyline, edge_divisions, even_divisions, ideal_divisions};
use crate::surface::weld::weld;
use crate::{Error, Result};

/// Round-off in a face's height, relative to it.
const ROUND_OFF: f64 = 1e-12; // unit-factors: relative to the coordinate

/// A boundary curve: a polyline from its start to the start of the next curve of its loop (the
/// end point is not repeated), and an id reported on the element edges that lie on it.
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    pub id: Option<u32>,
    pub points: Vec<[f64; 2]>,
}

/// A planar mesh of 2D elements in the XY plane.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanarMesh {
    pub kind: ElementKind,
    pub nodes: Vec<[f64; 2]>,
    /// Counterclockwise node lists in the model's node order (corners, then mid-side nodes).
    pub elements: Vec<Vec<u32>>,
    /// Element edges on a curve with an id: (element index, edge number from 1, curve id).
    pub edges: Vec<(usize, u8, u32)>,
    /// The node at the start of each curve with an id: (node, curve id).
    pub corners: Vec<(u32, u32)>,
}

/// Turns sharper than this (radians) start a new curve in [`face_boundary`], so corners stay
/// nodes of the mesh.
const CORNER_ANGLE: f64 = std::f64::consts::PI / 6.0;

/// Mesh the region bounded by `loops` with elements of `kind` (tri3, tri6, quad4 or quad8) of
/// about `size`.
pub fn mesh_region(loops: &[Vec<Curve>], kind: ElementKind, size: f64, opts: &QuadOptions) -> Result<PlanarMesh> {
    if kind.dimension() != 2 {
        return Err(Error::Invalid(format!("a planar mesh has tri3, tri6, quad4 or quad8 elements, not {}", kind.name())));
    }
    if !(size > 0.0 && size.is_finite()) {
        return Err(Error::invalid(crate::message!["the element size must be a positive number, got ", crate::message::length(size)]));
    }
    if loops.is_empty() || loops.iter().any(Vec::is_empty) {
        return Err(Error::Invalid("a region needs at least one loop of curves".into()));
    }
    let quads = matches!(kind, ElementKind::Quad4 | ElementKind::Quad8);
    let quadratic = kind.is_quadratic();
    let field = UniformSize(size);
    // Boundary points per loop, the curve of each boundary segment, and the boundary mid points.
    let mut boundary: Vec<Vec<[f64; 2]>> = Vec::with_capacity(loops.len());
    let mut segment_curve: Vec<Option<u32>> = Vec::new();
    let mut segment_mid: Vec<[f64; 2]> = Vec::new();
    let mut curve_starts: Vec<(usize, u32)> = Vec::new();
    for (l, curves) in loops.iter().enumerate() {
        let polylines: Vec<Vec<[f64; 3]>> = curves
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let next = curves.get((i + 1) % curves.len()).and_then(|n| n.points.first()).copied();
                c.points.iter().chain(next.as_ref()).map(|p| [p[0], p[1], 0.0]).collect()
            })
            .collect();
        let mut counts: Vec<usize> = polylines
            .iter()
            .map(|p| if quads { ideal_divisions(&field, p).and_then(even_divisions) } else { edge_divisions(&field, p) })
            .collect::<Result<_>>()?;
        // Enough points per loop for the meshers: 3 for triangles; 4 for a lone quad loop, 6 with
        // holes.
        let least = if !quads {
            3
        } else if loops.len() > 1 {
            6
        } else {
            4
        };
        while counts.iter().sum::<usize>() < least {
            let longest = (0..counts.len()).max_by(|&a, &b| counts[a].cmp(&counts[b]).then(b.cmp(&a))).unwrap_or(0);
            if let Some(c) = counts.get_mut(longest) {
                *c += if quads { 2 } else { 1 };
            }
        }
        let mut pts = Vec::new();
        for ((poly, n), curve) in polylines.iter().zip(&counts).zip(curves) {
            let fine = divide_polyline(&field, poly, if quadratic { 2 * n } else { *n })?;
            let step = if quadratic { 2 } else { 1 };
            if let Some(id) = curve.id {
                curve_starts.push((boundary.iter().map(Vec::len).sum::<usize>() + pts.len(), id));
            }
            for k in 0..*n {
                let p = fine.get(step * k).ok_or_else(|| Error::Failed("curve division".into()))?;
                pts.push([p[0], p[1]]);
                segment_curve.push(curve.id);
                let m = if quadratic { fine.get(2 * k + 1) } else { None }.copied().unwrap_or_default();
                segment_mid.push([m[0], m[1]]);
            }
        }
        if pts.len() < 3 {
            return Err(Error::Invalid(format!("loop {l} is too short to mesh")));
        }
        boundary.push(pts);
    }
    let (nodes, corners_of): (Vec<[f64; 2]>, Vec<Vec<u32>>) = if quads {
        let m = free_quad_mesh(&boundary, &field, opts)?;
        (m.nodes, m.quads.iter().map(|q| q.to_vec()).collect())
    } else {
        let m = free_tri_mesh(&boundary, &field, opts)?;
        (m.nodes, m.triangles.iter().map(|t| t.to_vec()).collect())
    };
    // Boundary segment of a node pair: segment k of loop l joins its points k and k + 1.
    let mut segment: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut offset = 0usize;
    let mut s = 0usize;
    for pts in &boundary {
        let n = pts.len();
        for k in 0..n {
            let (a, b) = ((offset + k) as u32, (offset + (k + 1) % n) as u32);
            segment.insert((a.min(b), a.max(b)), s);
            s += 1;
        }
        offset += n;
    }
    let mut nodes = nodes;
    let mut mids: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut elements = Vec::with_capacity(corners_of.len());
    let mut edges = Vec::new();
    for (e, corners) in corners_of.iter().enumerate() {
        let mut list = corners.clone();
        for (i, local) in kind.edges().iter().enumerate() {
            let (Some(&a), Some(&b)) = (local.first().and_then(|x| corners.get(*x)), local.get(1).and_then(|x| corners.get(*x))) else {
                return Err(Error::Failed("element edge".into()));
            };
            let key = (a.min(b), a.max(b));
            let on = segment.get(&key).copied();
            if let Some(id) = on.and_then(|s| segment_curve.get(s).copied().flatten()) {
                edges.push((e, i as u8 + 1, id));
            }
            if quadratic {
                let id = match mids.get(&key) {
                    Some(id) => *id,
                    None => {
                        let p = match on.and_then(|s| segment_mid.get(s)) {
                            Some(m) => *m,
                            None => {
                                let (pa, pb) =
                                    (nodes.get(a as usize).copied().unwrap_or_default(), nodes.get(b as usize).copied().unwrap_or_default());
                                [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])]
                            }
                        };
                        nodes.push(p);
                        let id = u32::try_from(nodes.len() - 1).map_err(|_| Error::Limit("too many nodes".into()))?;
                        mids.insert(key, id);
                        id
                    }
                };
                list.push(id);
            }
        }
        elements.push(list);
    }
    let corners = curve_starts.into_iter().map(|(n, id)| (n as u32, id)).collect();
    Ok(PlanarMesh { kind, nodes, elements, edges, corners })
}

/// The boundary of one planar face or arbitrary 3D plane slice of a triangulated body, projected
/// into a 2D XY frame.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceBoundary {
    /// The outer loop first, then the holes; each curve's id is the face index of the neighbour
    /// (or sliced face) it borders (`None` where no neighbour was found).
    pub loops: Vec<Vec<Curve>>,
    /// The face's Z (or signed plane offset along the plane normal).
    pub z: f64,
    /// Out-of-plane extent `max(p·n) - min(p·n)` of the source 3D body along the plane normal.
    pub thickness: f64,
}

/// Right-handed orthonormal basis `(u, v, n)` for a plane with unit normal `normal`.
/// When `normal` is parallel to `±Z`, `(u, v)` stays `(+X, +Y)` so XY faces keep exact coordinates.
fn plane_basis(normal: [f64; 3]) -> Result<([f64; 3], [f64; 3], [f64; 3])> {
    let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if !(len > 0.0 && len.is_finite()) {
        return Err(Error::Invalid("plane normal must be non-zero and finite".into()));
    }
    let n = [normal[0] / len, normal[1] / len, normal[2] / len];
    const PARALLEL_Z: f64 = 1.0 - 1e-6; // unit-factors: unit normal dot product
    if n[2].abs() >= PARALLEL_Z {
        let sign = if n[2] >= 0.0 { 1.0 } else { -1.0 };
        return Ok(([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, sign]));
    }
    let ref_axis = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    // u = normalize(ref_axis × n), v = n × u
    let ux = ref_axis[1] * n[2] - ref_axis[2] * n[1];
    let uy = ref_axis[2] * n[0] - ref_axis[0] * n[2];
    let uz = ref_axis[0] * n[1] - ref_axis[1] * n[0];
    let ul = (ux * ux + uy * uy + uz * uz).sqrt();
    let u = [ux / ul, uy / ul, uz / ul];
    let v = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]];
    Ok((u, v, n))
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The boundary of face `face` of a triangulated body (`tri_face` gives each triangle's face):
/// the face must lie in a plane of constant Z (within `tolerance`); points of neighbouring faces
/// within `tolerance` are the same point.
pub fn face_boundary(positions: &[[f64; 3]], triangles: &[[u32; 3]], tri_face: &[u32], face: u32, tolerance: f64) -> Result<FaceBoundary> {
    face_boundary_inner(positions, triangles, tri_face, face, tolerance, true)
}

/// Like [`face_boundary`], but accepts a planar face of **any** orientation in 3D and projects it
/// into a deterministic 2D XY frame (preserving XY coordinates verbatim when parallel to XY),
/// reporting the source body's out-of-plane `thickness`.
pub fn face_boundary_any_plane(positions: &[[f64; 3]], triangles: &[[u32; 3]], tri_face: &[u32], face: u32, tolerance: f64) -> Result<FaceBoundary> {
    face_boundary_inner(positions, triangles, tri_face, face, tolerance, false)
}

fn face_boundary_inner(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    tri_face: &[u32],
    face: u32,
    tolerance: f64,
    require_xy: bool,
) -> Result<FaceBoundary> {
    if !(tolerance >= 0.0 && tolerance.is_finite()) {
        return Err(Error::invalid(crate::message!["tolerance must be a non-negative number, got ", crate::message::length(tolerance)]));
    }
    if let Some(v) = triangles.iter().flatten().find(|v| **v as usize >= positions.len()) {
        return Err(Error::Invalid(format!("triangle vertex {v} is out of range")));
    }
    if tri_face.len() != triangles.len() {
        return Err(Error::Invalid("every triangle needs its face".into()));
    }
    // One weld of the whole tessellation: each face's copies of a shared point become one point,
    // so neighbours meet on welded edges.
    let welded = weld(positions, triangles, 0.0, tolerance)?;
    let xyz = welded.points;
    let face_of = |t: usize| welded.source_triangle.get(t).and_then(|s| tri_face.get(*s as usize)).copied();
    let mine: Vec<[u32; 3]> = welded.triangles.iter().enumerate().filter(|(t, _)| face_of(*t) == Some(face)).map(|(_, w)| *w).collect();
    if mine.is_empty() {
        return Err(Error::Invalid(format!("face {face} has no triangles")));
    }
    let (u, v_ax, n_ax) = if require_xy {
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    } else {
        let mut nsum = [0.0; 3];
        for w in &mine {
            let (Some(&a), Some(&b), Some(&c)) = (xyz.get(w[0] as usize), xyz.get(w[1] as usize), xyz.get(w[2] as usize)) else {
                continue;
            };
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            nsum[0] += ab[1] * ac[2] - ab[2] * ac[1];
            nsum[1] += ab[2] * ac[0] - ab[0] * ac[2];
            nsum[2] += ab[0] * ac[1] - ab[1] * ac[0];
        }
        plane_basis(nsum)?
    };
    let origin = mine.first().and_then(|w| xyz.get(w[0] as usize)).copied().unwrap_or_default();
    let z = dot3(origin, n_ax);
    let flat =
        mine.iter().flatten().filter_map(|v| xyz.get(*v as usize)).all(|p| (dot3(*p, n_ax) - z).abs() <= tolerance.max(ROUND_OFF * (1.0 + z.abs())));
    if !flat {
        return Err(Error::Invalid(if require_xy {
            "the face does not lie in a plane parallel to XY (a 2D model lies in the XY plane)".into()
        } else {
            "the face is not planar within tolerance".into()
        }));
    }
    let (mut n_lo, mut n_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in &xyz {
        let d = dot3(*p, n_ax);
        n_lo = n_lo.min(d);
        n_hi = n_hi.max(d);
    }
    let thickness = if n_lo.is_finite() && n_hi.is_finite() { (n_hi - n_lo).max(0.0) } else { 0.0 };
    // Project 3D coordinates into the 2D frame (keeping XY exact when parallel to XY).
    let xy: Vec<[f64; 2]> = if n_ax[2].abs() >= 1.0 - 1e-6 {
        xyz.iter().map(|p| [p[0], p[1]]).collect()
    } else {
        xyz.iter().map(|p| [dot3(*p, u), dot3(*p, v_ax)]).collect()
    };
    // Boundary edges: directed edges whose reverse is not in the face.
    let mut directed: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for w in &mine {
        for k in 0..3 {
            *directed.entry((w[k], w[(k + 1) % 3])).or_default() += 1;
        }
    }
    let mut next: BTreeMap<u32, u32> = BTreeMap::new();
    for (&(a, b), &count) in &directed {
        if directed.contains_key(&(b, a)) {
            continue;
        }
        if count > 1 || next.insert(a, b).is_some() {
            return Err(Error::Invalid("the face's boundary touches itself (a non-manifold face); split the face".into()));
        }
    }
    // Neighbours: the other faces' welded edges, by their ends.
    let mut other_faces: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for (t, w) in welded.triangles.iter().enumerate() {
        let Some(f) = face_of(t).filter(|f| *f != face) else { continue };
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            other_faces.entry((a.min(b), a.max(b))).or_insert(f);
        }
    }
    let neighbour = |a: u32, b: u32| other_faces.get(&(a.min(b), a.max(b))).copied();
    // Chain the boundary into loops, each started at its smallest vertex id.
    let mut loops: Vec<(f64, Vec<Curve>)> = Vec::new();
    let mut unused: BTreeMap<u32, u32> = next.clone();
    while let Some((&start, _)) = unused.iter().next() {
        let mut chain = vec![start];
        let mut v = start;
        loop {
            let Some(w) = unused.remove(&v) else {
                return Err(Error::Invalid("the face's boundary is not closed".into()));
            };
            if w == start {
                break;
            }
            chain.push(w);
            v = w;
            if chain.len() > next.len() {
                return Err(Error::Failed("boundary chaining did not close".into()));
            }
        }
        let at = |i: usize| chain.get(i % chain.len()).and_then(|v| xy.get(*v as usize)).copied().unwrap_or_default();
        let n = chain.len();
        let ids: Vec<Option<u32>> = (0..n).map(|i| neighbour(chain[i], chain[(i + 1) % n])).collect();
        // A curve starts where the neighbour changes or the boundary turns sharply.
        let starts: Vec<bool> = (0..n)
            .map(|i| {
                let (p, q, r) = (at(i + n - 1), at(i), at(i + 1));
                let (u, w) = ([q[0] - p[0], q[1] - p[1]], [r[0] - q[0], r[1] - q[1]]);
                let turn = crate::vec3::atan2(u[0] * w[1] - u[1] * w[0], u[0] * w[0] + u[1] * w[1]).abs();
                ids[i] != ids[(i + n - 1) % n] || turn > CORNER_ANGLE
            })
            .collect();
        let first = starts.iter().position(|s| *s).unwrap_or(0);
        let mut curves: Vec<Curve> = Vec::new();
        for k in 0..n {
            let i = (first + k) % n;
            let p = at(i);
            if starts[i] || curves.is_empty() {
                curves.push(Curve { id: ids[i], points: Vec::new() });
            }
            if let Some(c) = curves.last_mut() {
                c.points.push(p);
            }
        }
        let area: f64 = (0..n).map(|i| at(i)[0] * at(i + 1)[1] - at(i + 1)[0] * at(i)[1]).sum::<f64>() / 2.0;
        loops.push((area.abs(), curves));
    }
    // The outer loop encloses the most area.
    let outer = (0..loops.len()).max_by(|&a, &b| loops[a].0.total_cmp(&loops[b].0).then(b.cmp(&a))).unwrap_or(0);
    let mut out = Vec::with_capacity(loops.len());
    if outer < loops.len() {
        out.push(loops.remove(outer).1);
    }
    out.extend(loops.into_iter().map(|l| l.1));
    Ok(FaceBoundary { loops: out, z, thickness })
}

/// Slice a closed triangulated 3D body with an arbitrary plane `(origin, normal)` and return its
/// 2D cross-section boundary loops in the plane's local XY frame, tagging each boundary curve with
/// the source 3D face index (`tri_face`) that was sliced.
pub fn slice_boundary(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    tri_face: &[u32],
    origin: [f64; 3],
    normal: [f64; 3],
    tolerance: f64,
) -> Result<FaceBoundary> {
    if !(tolerance >= 0.0 && tolerance.is_finite()) {
        return Err(Error::invalid(crate::message!["tolerance must be a non-negative number, got ", crate::message::length(tolerance)]));
    }
    if let Some(v) = triangles.iter().flatten().find(|v| **v as usize >= positions.len()) {
        return Err(Error::Invalid(format!("triangle vertex {v} is out of range")));
    }
    if tri_face.len() != triangles.len() {
        return Err(Error::Invalid("every triangle needs its face".into()));
    }
    let (u, v_ax, n_ax) = plane_basis(normal)?;
    let welded = weld(positions, triangles, 0.0, tolerance)?;
    let xyz = &welded.points;
    let face_of = |t: usize| welded.source_triangle.get(t).and_then(|s| tri_face.get(*s as usize)).copied();
    let d0 = dot3(origin, n_ax);
    let (mut n_lo, mut n_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in xyz {
        let d = dot3(*p, n_ax);
        n_lo = n_lo.min(d);
        n_hi = n_hi.max(d);
    }
    let thickness = if n_lo.is_finite() && n_hi.is_finite() { (n_hi - n_lo).max(0.0) } else { 0.0 };
    let scale_ref = thickness.max(1.0);
    let eps = tolerance.max(1e-9 * scale_ref);
    // Symbolic perturbation: vertices sitting right on the plane are nudged to +eps so every
    // crossing triangle produces a clean, watertight 1-segment cut with no double-counted edges.
    let signed: Vec<f64> = xyz
        .iter()
        .map(|p| {
            let d = dot3(*p, n_ax) - d0;
            if d.abs() <= eps { eps } else { d }
        })
        .collect();
    let proj = |p: [f64; 3]| -> [f64; 2] { if n_ax[2].abs() >= 1.0 - 1e-6 { [p[0], p[1]] } else { [dot3(p, u), dot3(p, v_ax)] } };
    let mut segs: Vec<([f64; 2], [f64; 2], Option<u32>)> = Vec::new();
    for (ti, w) in welded.triangles.iter().enumerate() {
        let (Some(&p0), Some(&p1), Some(&p2)) = (xyz.get(w[0] as usize), xyz.get(w[1] as usize), xyz.get(w[2] as usize)) else {
            continue;
        };
        let (Some(&s0), Some(&s1), Some(&s2)) = (signed.get(w[0] as usize), signed.get(w[1] as usize), signed.get(w[2] as usize)) else {
            continue;
        };
        let pos = [s0 > 0.0, s1 > 0.0, s2 > 0.0];
        let count_pos = pos.iter().filter(|b| **b).count();
        if count_pos == 0 || count_pos == 3 {
            continue;
        }
        let pts = [p0, p1, p2];
        let ds = [s0, s1, s2];
        let mut crossings = Vec::with_capacity(2);
        for k in 0..3 {
            let j = (k + 1) % 3;
            if pos[k] != pos[j] {
                let t = ds[k] / (ds[k] - ds[j]);
                let q = [pts[k][0] + t * (pts[j][0] - pts[k][0]), pts[k][1] + t * (pts[j][1] - pts[k][1]), pts[k][2] + t * (pts[j][2] - pts[k][2])];
                crossings.push((k, proj(q)));
            }
        }
        if crossings.len() != 2 {
            continue;
        }
        // Orient segment so the interior of the solid lies to the left in the (u, v) plane:
        // cross product (tri_normal × plane_normal) gives the tangent along the cut boundary.
        let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let ac = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let tn = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
        let want3 = [tn[1] * n_ax[2] - tn[2] * n_ax[1], tn[2] * n_ax[0] - tn[0] * n_ax[2], tn[0] * n_ax[1] - tn[1] * n_ax[0]];
        let want2 = proj(want3);
        let (mut a, mut b) = (crossings[0].1, crossings[1].1);
        let seg = [b[0] - a[0], b[1] - a[1]];
        if seg[0] * seg[0] + seg[1] * seg[1] <= eps * eps {
            continue;
        }
        if seg[0] * want2[0] + seg[1] * want2[1] < 0.0 {
            std::mem::swap(&mut a, &mut b);
        }
        segs.push((a, b, face_of(ti)));
    }
    if segs.is_empty() {
        return Err(Error::Invalid("the slice plane does not intersect the body".into()));
    }
    // Weld 2D segment endpoints within `snap` tolerance into indexed vertices.
    let snap = (tolerance.max(1e-7 * scale_ref)).max(1e-9);
    let mut verts: Vec<[f64; 2]> = Vec::new();
    let mut lookup: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    let mut intern = |p: [f64; 2]| -> usize {
        let gx = (p[0] / snap).floor() as i64;
        let gy = (p[1] / snap).floor() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = lookup.get(&(gx + dx, gy + dy)) {
                    for &vi in bucket {
                        let q = verts[vi];
                        if libm::hypot(q[0] - p[0], q[1] - p[1]) <= snap {
                            return vi;
                        }
                    }
                }
            }
        }
        let id = verts.len();
        verts.push(p);
        lookup.entry((gx, gy)).or_default().push(id);
        id
    };
    let mut next: BTreeMap<usize, (usize, Option<u32>)> = BTreeMap::new();
    for (a, b, face_id) in segs {
        let va = intern(a);
        let vb = intern(b);
        if va == vb {
            continue;
        }
        next.entry(va).or_insert((vb, face_id));
    }
    let mut unused = next.clone();
    let mut raw_loops: Vec<(f64, Vec<Curve>)> = Vec::new();
    while let Some((&start, _)) = unused.iter().next() {
        let mut chain = Vec::new();
        let mut ids = Vec::new();
        let mut v = start;
        loop {
            let Some((w, fid)) = unused.remove(&v) else {
                return Err(Error::Invalid("the slice boundary did not form closed loops (is the body closed?)".into()));
            };
            chain.push(v);
            ids.push(fid);
            if w == start {
                break;
            }
            v = w;
            if chain.len() > next.len() {
                return Err(Error::Failed("slice boundary chaining did not close".into()));
            }
        }
        if chain.len() < 3 {
            continue;
        }
        let n = chain.len();
        let at = |i: usize| verts[chain[i % n]];
        let area: f64 = (0..n).map(|i| at(i)[0] * at(i + 1)[1] - at(i + 1)[0] * at(i)[1]).sum::<f64>() / 2.0;
        let starts: Vec<bool> = (0..n)
            .map(|i| {
                let (p, q, r) = (at(i + n - 1), at(i), at(i + 1));
                let (u2, w2) = ([q[0] - p[0], q[1] - p[1]], [r[0] - q[0], r[1] - q[1]]);
                let turn = crate::vec3::atan2(u2[0] * w2[1] - u2[1] * w2[0], u2[0] * w2[0] + u2[1] * w2[1]).abs();
                ids[i] != ids[(i + n - 1) % n] || turn > CORNER_ANGLE
            })
            .collect();
        let first = starts.iter().position(|s| *s).unwrap_or(0);
        let mut curves: Vec<Curve> = Vec::new();
        for k in 0..n {
            let i = (first + k) % n;
            let p = at(i);
            if starts[i] || curves.is_empty() {
                curves.push(Curve { id: ids[i], points: Vec::new() });
            }
            if let Some(c) = curves.last_mut() {
                c.points.push(p);
            }
        }
        raw_loops.push((area.abs(), curves));
    }
    if raw_loops.is_empty() {
        return Err(Error::Invalid("the slice produced no closed 2D region".into()));
    }
    let outer = (0..raw_loops.len()).max_by(|&a, &b| raw_loops[a].0.total_cmp(&raw_loops[b].0).then(b.cmp(&a))).unwrap_or(0);
    let mut out = Vec::with_capacity(raw_loops.len());
    if outer < raw_loops.len() {
        out.push(raw_loops.remove(outer).1);
    }
    out.extend(raw_loops.into_iter().map(|l| l.1));
    Ok(FaceBoundary { loops: out, z: d0, thickness })
}

/// Maximum subdivision segments per curved SVG command (caps hostile input).
const SVG_MAX_SUBDIV: usize = 256;
/// Maximum total vertices emitted by [`svg_loops`].
const SVG_MAX_VERTICES: usize = 100_000;

/// Parse closed 2D loops from an SVG document (`<path>`, `<polygon>`, `<rect>`, `<circle>`) or a
/// raw SVG path `d` string (`M/m`, `L/l`, `H/h`, `V/v`, `C/c`, `S/s`, `Q/q`, `T/t`, `A/a`, `Z/z`),
/// tessellating curves to within `chord_tolerance` and scaling coordinates by `scale`.
///
/// Full SVG XML inputs flip Y (`y -> -y`) from SVG's Y-down screen coordinates into CAD Y-up;
/// raw path `d` strings keep `(x, y)` as given. Returns `(loops, edge_names)` where outer loops
/// come first and each segment receives a deterministic id (`e1`, `e2`, …).
pub fn svg_loops(input: &str, chord_tolerance: f64, scale: f64) -> Result<(Vec<Vec<Curve>>, BTreeMap<u32, String>)> {
    if !(chord_tolerance > 0.0 && chord_tolerance.is_finite()) {
        return Err(Error::Invalid(format!("SVG chord tolerance must be positive and finite, got {chord_tolerance}")));
    }
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(Error::Invalid(format!("SVG scale must be positive and finite, got {scale}")));
    }
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(Error::Invalid("SVG input is empty".into()));
    }
    let mut polylines: Vec<Vec<[f64; 2]>> = Vec::new();
    let is_xml = trimmed.contains('<');
    if is_xml {
        extract_svg_xml(trimmed, chord_tolerance / scale, &mut polylines)?;
        // Flip SVG Y-down to CAD Y-up and scale.
        for poly in &mut polylines {
            for pt in poly {
                pt[0] *= scale;
                pt[1] = -pt[1] * scale;
            }
        }
    } else {
        parse_svg_path_d(trimmed, chord_tolerance / scale, &mut polylines)?;
        for poly in &mut polylines {
            for pt in poly {
                pt[0] *= scale;
                pt[1] *= scale;
            }
        }
    }
    // Remove tiny duplicate consecutive points and compute areas.
    let mut rings: Vec<(f64, Vec<[f64; 2]>)> = Vec::new();
    let eps = chord_tolerance * 1e-3;
    for raw in polylines {
        let mut pts: Vec<[f64; 2]> = Vec::new();
        for p in raw {
            if !p[0].is_finite() || !p[1].is_finite() {
                return Err(Error::Invalid("SVG path contains non-finite coordinates".into()));
            }
            if pts.last().is_none_or(|q| libm::hypot(p[0] - q[0], p[1] - q[1]) > eps) {
                pts.push(p);
            }
        }
        if pts.len() >= 2
            && let (Some(&first), Some(&last)) = (pts.first(), pts.last())
            && libm::hypot(first[0] - last[0], first[1] - last[1]) <= eps
        {
            pts.pop();
        }
        if pts.len() < 3 {
            continue;
        }
        let n = pts.len();
        let area: f64 = (0..n).map(|i| pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]).sum::<f64>() / 2.0;
        if area.abs() > eps * eps {
            rings.push((area.abs(), pts));
        }
    }
    if rings.is_empty() {
        return Err(Error::Invalid("SVG input contains no closed 2D loops with non-zero area".into()));
    }
    // Largest area first (outer boundary), remaining loops as holes.
    let outer = (0..rings.len()).max_by(|&a, &b| rings[a].0.total_cmp(&rings[b].0).then(b.cmp(&a))).unwrap_or(0);
    let mut ordered = Vec::with_capacity(rings.len());
    ordered.push(rings.remove(outer).1);
    ordered.extend(rings.into_iter().map(|(_, p)| p));
    let mut next_id = 0u32;
    let mut names = BTreeMap::new();
    let mut out_loops = Vec::with_capacity(ordered.len());
    for pts in ordered {
        let n = pts.len();
        let starts: Vec<bool> = (0..n)
            .map(|i| {
                let (p, q, r) = (pts[(i + n - 1) % n], pts[i], pts[(i + 1) % n]);
                let (u2, w2) = ([q[0] - p[0], q[1] - p[1]], [r[0] - q[0], r[1] - q[1]]);
                crate::vec3::atan2(u2[0] * w2[1] - u2[1] * w2[0], u2[0] * w2[0] + u2[1] * w2[1]).abs() > CORNER_ANGLE
            })
            .collect();
        let first = starts.iter().position(|s| *s).unwrap_or(0);
        let mut curves: Vec<Curve> = Vec::new();
        for k in 0..n {
            let i = (first + k) % n;
            if starts[i] || curves.is_empty() {
                next_id += 1;
                names.insert(next_id, format!("e{next_id}"));
                curves.push(Curve { id: Some(next_id), points: Vec::new() });
            }
            if let Some(c) = curves.last_mut() {
                c.points.push(pts[i]);
            }
        }
        out_loops.push(curves);
    }
    Ok((out_loops, names))
}

fn extract_svg_xml(xml: &str, tol: f64, out: &mut Vec<Vec<[f64; 2]>>) -> Result<()> {
    let mut rest = xml;
    while let Some(lt) = rest.find('<') {
        rest = &rest[lt + 1..];
        let Some(gt) = rest.find('>') else { break };
        let tag = rest[..gt].trim();
        rest = &rest[gt + 1..];
        if tag.starts_with('/') || tag.starts_with('!') || tag.starts_with('?') {
            continue;
        }
        let name = tag.split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or("");
        match name {
            "path" => {
                if let Some(d) = xml_attr(tag, "d") {
                    parse_svg_path_d(&d, tol, out)?;
                }
            }
            "polygon" | "polyline" => {
                if let Some(pts_str) = xml_attr(tag, "points") {
                    let nums = parse_number_list(&pts_str);
                    let mut poly = Vec::new();
                    for pair in nums.as_chunks::<2>().0 {
                        poly.push([pair[0], pair[1]]);
                    }
                    if poly.len() >= 3 {
                        out.push(poly);
                    }
                }
            }
            "rect" => {
                let x = xml_attr(tag, "x").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                let y = xml_attr(tag, "y").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                let w = xml_attr(tag, "width").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                let h = xml_attr(tag, "height").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                if w > 0.0 && h > 0.0 {
                    out.push(vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]]);
                }
            }
            "circle" => {
                let cx = xml_attr(tag, "cx").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                let cy = xml_attr(tag, "cy").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                let r = xml_attr(tag, "r").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                if r > 0.0 {
                    let n = arc_steps(r, 2.0 * std::f64::consts::PI, tol).max(16);
                    let pts = (0..n)
                        .map(|i| {
                            let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                            [cx + r * libm::cos(a), cy + r * libm::sin(a)]
                        })
                        .collect();
                    out.push(pts);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn xml_attr(tag: &str, name: &str) -> Option<String> {
    let bytes = tag.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' && bytes[i] != b'/' {
            i += 1;
        }
        let key = &tag[start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        if quote != b'"' && quote != b'\'' {
            continue;
        }
        i += 1;
        let vstart = i;
        while i < bytes.len() && bytes[i] != quote {
            i += 1;
        }
        let val = &tag[vstart..i];
        if i < bytes.len() {
            i += 1;
        }
        if key == name {
            return Some(val.to_string());
        }
    }
    None
}

fn parse_number_list(s: &str) -> Vec<f64> {
    s.split(|c: char| c.is_ascii_whitespace() || c == ',').filter(|t| !t.is_empty()).filter_map(|t| t.parse::<f64>().ok()).collect()
}

fn arc_steps(radius: f64, sweep: f64, tol: f64) -> usize {
    let r = radius.abs().max(1e-12);
    let ratio = (1.0 - tol / r).clamp(-1.0, 1.0);
    let dtheta = 2.0 * libm::acos(ratio);
    let n = if dtheta > 1e-6 { (sweep.abs() / dtheta).ceil() as usize } else { SVG_MAX_SUBDIV };
    n.clamp(2, SVG_MAX_SUBDIV)
}

fn parse_svg_path_d(d: &str, tol: f64, out: &mut Vec<Vec<[f64; 2]>>) -> Result<()> {
    let bytes = d.as_bytes();
    let mut i = 0usize;
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && (bytes[*idx].is_ascii_whitespace() || bytes[*idx] == b',') {
            *idx += 1;
        }
    };
    let next_num = |idx: &mut usize| -> Option<f64> {
        skip_ws(idx);
        if *idx >= bytes.len() {
            return None;
        }
        let start = *idx;
        if bytes[*idx] == b'+' || bytes[*idx] == b'-' {
            *idx += 1;
        }
        let mut digits = false;
        while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
            digits = true;
            *idx += 1;
        }
        if *idx < bytes.len() && bytes[*idx] == b'.' {
            *idx += 1;
            while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
                digits = true;
                *idx += 1;
            }
        }
        if !digits {
            *idx = start;
            return None;
        }
        if *idx < bytes.len() && (bytes[*idx] == b'e' || bytes[*idx] == b'E') {
            let exp_start = *idx;
            *idx += 1;
            if *idx < bytes.len() && (bytes[*idx] == b'+' || bytes[*idx] == b'-') {
                *idx += 1;
            }
            let mut exp_digits = false;
            while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
                exp_digits = true;
                *idx += 1;
            }
            if !exp_digits {
                *idx = exp_start;
            }
        }
        d[start..*idx].parse::<f64>().ok()
    };
    let next_flag = |idx: &mut usize| -> Option<bool> {
        skip_ws(idx);
        if *idx < bytes.len() && (bytes[*idx] == b'0' || bytes[*idx] == b'1') {
            let flag = bytes[*idx] == b'1';
            *idx += 1;
            Some(flag)
        } else {
            None
        }
    };

    let mut cmd = b'\0';
    let mut cur = [0.0, 0.0];
    let mut start_pt = [0.0, 0.0];
    let mut last_ctrl: Option<[f64; 2]> = None;
    let mut last_quad_ctrl: Option<[f64; 2]> = None;
    let mut poly: Vec<[f64; 2]> = Vec::new();
    let mut total_verts = 0usize;
    let push_pt = |poly: &mut Vec<[f64; 2]>, total: &mut usize, pt: [f64; 2]| -> Result<()> {
        *total += 1;
        if *total > SVG_MAX_VERTICES {
            return Err(Error::Invalid(format!("SVG path exceeds {SVG_MAX_VERTICES} vertices")));
        }
        poly.push(pt);
        Ok(())
    };

    loop {
        skip_ws(&mut i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
        } else if cmd == b'\0' {
            return Err(Error::Invalid("SVG path must start with a command letter (e.g. M)".into()));
        }
        let rel = cmd.is_ascii_lowercase();
        match cmd.to_ascii_uppercase() {
            b'M' => {
                let (Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i)) else {
                    return Err(Error::Invalid("SVG M command requires x y coordinates".into()));
                };
                if poly.len() >= 3 {
                    out.push(std::mem::take(&mut poly));
                } else {
                    poly.clear();
                }
                cur = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                start_pt = cur;
                push_pt(&mut poly, &mut total_verts, cur)?;
                last_ctrl = None;
                last_quad_ctrl = None;
                // Per SVG spec, subsequent coordinate pairs after M/m are implicit L/l.
                cmd = if rel { b'l' } else { b'L' };
            }
            b'L' => {
                let (Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i)) else {
                    return Err(Error::Invalid("SVG L command requires x y coordinates".into()));
                };
                cur = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                push_pt(&mut poly, &mut total_verts, cur)?;
                last_ctrl = None;
                last_quad_ctrl = None;
            }
            b'H' => {
                let Some(x) = next_num(&mut i) else {
                    return Err(Error::Invalid("SVG H command requires x coordinate".into()));
                };
                cur[0] = if rel { cur[0] + x } else { x };
                push_pt(&mut poly, &mut total_verts, cur)?;
                last_ctrl = None;
                last_quad_ctrl = None;
            }
            b'V' => {
                let Some(y) = next_num(&mut i) else {
                    return Err(Error::Invalid("SVG V command requires y coordinate".into()));
                };
                cur[1] = if rel { cur[1] + y } else { y };
                push_pt(&mut poly, &mut total_verts, cur)?;
                last_ctrl = None;
                last_quad_ctrl = None;
            }
            b'C' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) =
                    (next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i))
                else {
                    return Err(Error::Invalid("SVG C command requires 6 numbers".into()));
                };
                let p0 = cur;
                let p1 = if rel { [cur[0] + x1, cur[1] + y1] } else { [x1, y1] };
                let p2 = if rel { [cur[0] + x2, cur[1] + y2] } else { [x2, y2] };
                let p3 = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                sample_cubic(p0, p1, p2, p3, tol, &mut poly, &mut total_verts)?;
                cur = p3;
                last_ctrl = Some(p2);
                last_quad_ctrl = None;
            }
            b'S' => {
                let (Some(x2), Some(y2), Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i)) else {
                    return Err(Error::Invalid("SVG S command requires 4 numbers".into()));
                };
                let p0 = cur;
                let p1 = last_ctrl.map_or(p0, |c| [2.0 * p0[0] - c[0], 2.0 * p0[1] - c[1]]);
                let p2 = if rel { [cur[0] + x2, cur[1] + y2] } else { [x2, y2] };
                let p3 = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                sample_cubic(p0, p1, p2, p3, tol, &mut poly, &mut total_verts)?;
                cur = p3;
                last_ctrl = Some(p2);
                last_quad_ctrl = None;
            }
            b'Q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i)) else {
                    return Err(Error::Invalid("SVG Q command requires 4 numbers".into()));
                };
                let p0 = cur;
                let q1 = if rel { [cur[0] + x1, cur[1] + y1] } else { [x1, y1] };
                let p3 = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                let c1 = [p0[0] + (2.0 / 3.0) * (q1[0] - p0[0]), p0[1] + (2.0 / 3.0) * (q1[1] - p0[1])];
                let c2 = [p3[0] + (2.0 / 3.0) * (q1[0] - p3[0]), p3[1] + (2.0 / 3.0) * (q1[1] - p3[1])];
                sample_cubic(p0, c1, c2, p3, tol, &mut poly, &mut total_verts)?;
                cur = p3;
                last_ctrl = None;
                last_quad_ctrl = Some(q1);
            }
            b'T' => {
                let (Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i)) else {
                    return Err(Error::Invalid("SVG T command requires 2 numbers".into()));
                };
                let p0 = cur;
                let q1 = last_quad_ctrl.map_or(p0, |c| [2.0 * p0[0] - c[0], 2.0 * p0[1] - c[1]]);
                let p3 = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                let c1 = [p0[0] + (2.0 / 3.0) * (q1[0] - p0[0]), p0[1] + (2.0 / 3.0) * (q1[1] - p0[1])];
                let c2 = [p3[0] + (2.0 / 3.0) * (q1[0] - p3[0]), p3[1] + (2.0 / 3.0) * (q1[1] - p3[1])];
                sample_cubic(p0, c1, c2, p3, tol, &mut poly, &mut total_verts)?;
                cur = p3;
                last_ctrl = None;
                last_quad_ctrl = Some(q1);
            }
            b'A' => {
                let (Some(rx), Some(ry), Some(rot_deg), Some(large_arc), Some(sweep), Some(x), Some(y)) =
                    (next_num(&mut i), next_num(&mut i), next_num(&mut i), next_flag(&mut i), next_flag(&mut i), next_num(&mut i), next_num(&mut i))
                else {
                    return Err(Error::Invalid("SVG A command requires rx ry x-axis-rotation large-arc-flag sweep-flag x y".into()));
                };
                let p1 = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                sample_svg_arc(cur, p1, rx, ry, rot_deg, large_arc, sweep, tol, &mut poly, &mut total_verts)?;
                cur = p1;
                last_ctrl = None;
                last_quad_ctrl = None;
            }
            b'Z' => {
                if poly.len() >= 3 {
                    out.push(std::mem::take(&mut poly));
                } else {
                    poly.clear();
                }
                cur = start_pt;
                last_ctrl = None;
                last_quad_ctrl = None;
                cmd = b'\0';
            }
            other => return Err(Error::Invalid(format!("unsupported SVG path command `{}`", other as char))),
        }
    }
    if poly.len() >= 3 {
        out.push(poly);
    }
    Ok(())
}

fn sample_cubic(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], tol: f64, poly: &mut Vec<[f64; 2]>, total: &mut usize) -> Result<()> {
    // Estimate flatness from control-polygon deviation to chord p0-p3.
    let chord = libm::hypot(p3[0] - p0[0], p3[1] - p0[1]);
    let hull = libm::hypot(p1[0] - p0[0], p1[1] - p0[1]) + libm::hypot(p2[0] - p1[0], p2[1] - p1[1]) + libm::hypot(p3[0] - p2[0], p3[1] - p2[1]);
    let excess = (hull - chord).max(0.0);
    let n = if tol > 0.0 && excess > 0.0 { ((excess / tol).sqrt().ceil() as usize * 2).clamp(2, SVG_MAX_SUBDIV) } else { 1 };
    for k in 1..=n {
        let t = k as f64 / n as f64;
        let u = 1.0 - t;
        let pt = [
            u * u * u * p0[0] + 3.0 * u * u * t * p1[0] + 3.0 * u * t * t * p2[0] + t * t * t * p3[0],
            u * u * u * p0[1] + 3.0 * u * u * t * p1[1] + 3.0 * u * t * t * p2[1] + t * t * t * p3[1],
        ];
        *total += 1;
        if *total > SVG_MAX_VERTICES {
            return Err(Error::Invalid(format!("SVG path exceeds {SVG_MAX_VERTICES} vertices")));
        }
        poly.push(pt);
    }
    Ok(())
}

/// W3C SVG 1.1 Appendix F.6.5–F.6.6 endpoint-to-center elliptical arc parameterization.
#[allow(clippy::too_many_arguments)]
fn sample_svg_arc(
    p0: [f64; 2],
    p1: [f64; 2],
    rx_in: f64,
    ry_in: f64,
    rot_deg: f64,
    large_arc: bool,
    sweep: bool,
    tol: f64,
    poly: &mut Vec<[f64; 2]>,
    total: &mut usize,
) -> Result<()> {
    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if libm::hypot(p1[0] - p0[0], p1[1] - p0[1]) <= 1e-12 || rx <= 1e-12 || ry <= 1e-12 {
        *total += 1;
        if *total > SVG_MAX_VERTICES {
            return Err(Error::Invalid(format!("SVG path exceeds {SVG_MAX_VERTICES} vertices")));
        }
        poly.push(p1);
        return Ok(());
    }
    let phi = rot_deg.to_radians();
    let (cos_p, sin_p) = (libm::cos(phi), libm::sin(phi));
    let dx = 0.5 * (p0[0] - p1[0]);
    let dy = 0.5 * (p0[1] - p1[1]);
    let x1p = cos_p * dx + sin_p * dy;
    let y1p = -sin_p * dx + cos_p * dy;
    let lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lam > 1.0 {
        let s = lam.sqrt();
        rx *= s;
        ry *= s;
    }
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = (rx2 * y1p2 + ry2 * x1p2).max(1e-30);
    let sign = if large_arc == sweep { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);
    let cx = cos_p * cxp - sin_p * cyp + 0.5 * (p0[0] + p1[0]);
    let cy = sin_p * cxp + cos_p * cyp + 0.5 * (p0[1] + p1[1]);
    let vec_angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let det = ux * vy - uy * vx;
        libm::atan2(det, dot)
    };
    let vx1 = (x1p - cxp) / rx;
    let vy1 = (y1p - cyp) / ry;
    let vx2 = (-x1p - cxp) / rx;
    let vy2 = (-y1p - cyp) / ry;
    let theta1 = vec_angle(1.0, 0.0, vx1, vy1);
    let mut dtheta = vec_angle(vx1, vy1, vx2, vy2);
    if !sweep && dtheta > 0.0 {
        dtheta -= 2.0 * std::f64::consts::PI;
    } else if sweep && dtheta < 0.0 {
        dtheta += 2.0 * std::f64::consts::PI;
    }
    let n = arc_steps(rx.max(ry), dtheta, tol);
    for k in 1..=n {
        let ang = theta1 + dtheta * (k as f64 / n as f64);
        let (ca, sa) = (libm::cos(ang), libm::sin(ang));
        let pt = [cx + cos_p * rx * ca - sin_p * ry * sa, cy + sin_p * rx * ca + cos_p * ry * sa];
        *total += 1;
        if *total > SVG_MAX_VERTICES {
            return Err(Error::Invalid(format!("SVG path exceeds {SVG_MAX_VERTICES} vertices")));
        }
        poly.push(pt);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square_with_hole() -> Vec<Vec<Curve>> {
        let side = |id: u32, a: [f64; 2]| Curve { id: Some(id), points: vec![a] };
        let outer = vec![side(1, [0.0, 0.0]), side(2, [4.0, 0.0]), side(3, [4.0, 3.0]), side(4, [0.0, 3.0])];
        let circle: Vec<[f64; 2]> = (0..32).map(|k| 2.0 * std::f64::consts::PI * k as f64 / 32.0).map(|t| [2.0 + t.cos(), 1.5 + t.sin()]).collect();
        vec![outer, vec![Curve { id: Some(5), points: circle }]]
    }

    #[test]
    fn regions_mesh_with_every_element_kind_and_report_curve_edges() {
        let loops = square_with_hole();
        let area_want = 12.0 - std::f64::consts::PI;
        for kind in [ElementKind::Tri3, ElementKind::Tri6, ElementKind::Quad4, ElementKind::Quad8] {
            let m = mesh_region(&loops, kind, 0.4, &QuadOptions::default()).unwrap();
            assert!(m.elements.iter().all(|e| e.len() == kind.node_count()));
            // Area by the corner polygons (the hole's chords make it a little larger).
            let area: f64 = m
                .elements
                .iter()
                .map(|e| {
                    let c: Vec<[f64; 2]> = e[..kind.corner_count()].iter().map(|v| m.nodes[*v as usize]).collect();
                    (0..c.len()).map(|i| c[i][0] * c[(i + 1) % c.len()][1] - c[(i + 1) % c.len()][0] * c[i][1]).sum::<f64>() / 2.0
                })
                .sum();
            assert!(area > area_want && area - area_want < 0.1, "{kind:?}: {area}");
            // Edges on each curve: the right side (x = 4, curve 2) has length 3.
            let on_right: Vec<_> = m.edges.iter().filter(|e| e.2 == 2).collect();
            assert!(!on_right.is_empty());
            for (e, edge, _) in on_right {
                let local = kind.edges()[usize::from(*edge) - 1];
                for i in local {
                    assert!((m.nodes[m.elements[*e][*i] as usize][0] - 4.0).abs() < 1e-12, "{kind:?}");
                }
            }
            // Quadratic mid-side nodes on the hole lie on its polyline (radius 1 within the chord sag).
            assert_eq!(m.corners.len(), 5);
            assert_eq!(mesh_region(&loops, kind, 0.4, &QuadOptions::default()).unwrap(), m, "deterministic");
        }
        assert!(mesh_region(&loops, ElementKind::Hex8, 0.4, &QuadOptions::default()).is_err());
        assert!(mesh_region(&loops, ElementKind::Quad4, 0.0, &QuadOptions::default()).is_err());
        assert!(mesh_region(&loops, ElementKind::Quad4, f64::NAN, &QuadOptions::default()).is_err());
        assert!(mesh_region(&[], ElementKind::Quad4, 1.0, &QuadOptions::default()).is_err());
        assert!(mesh_region(&loops, ElementKind::Tri3, 0.02, &QuadOptions { max_elements: 1000, ..QuadOptions::default() }).is_err());
    }

    #[test]
    fn a_tessellated_face_gives_its_loops_and_neighbours() {
        // A unit cube's bottom face (z = 0, faces 0), split into two triangles; four side faces 1–4
        // with their own copies of the points.
        let p = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            // Side y = 0 (face 1).
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            // Side x = 1 (face 2).
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ];
        let tris = vec![[0, 2, 1], [0, 3, 2], [4, 5, 6], [7, 8, 9]];
        let faces = vec![0, 0, 1, 2];
        let b = face_boundary(&p, &tris, &faces, 0, 1e-9).unwrap();
        assert_eq!(b.loops.len(), 1);
        let ids: Vec<Option<u32>> = b.loops[0].iter().map(|c| c.id).collect();
        assert!(ids.contains(&Some(1)) && ids.contains(&Some(2)) && ids.contains(&None), "{ids:?}");
        let points: usize = b.loops[0].iter().map(|c| c.points.len()).sum();
        assert_eq!(points, 4);
        assert!(face_boundary(&p, &tris, &faces, 1, 1e-9).is_err(), "face 1 is vertical");
        assert!(face_boundary(&p, &tris, &faces, 7, 1e-9).is_err());
        assert!(face_boundary(&p, &[[0, 1, 99]], &[0], 0, 1e-9).is_err());
        assert!(face_boundary(&p, &tris, &faces, 0, f64::NAN).is_err());
    }

    #[test]
    fn arbitrary_plane_slice_and_svg_loops_mesh_cleanly() {
        // Closed 4 x 2 x 3 box triangulated (12 triangles, 6 face ids 0..6).
        let (lx, ly, lz) = (4.0, 2.0, 3.0);
        let p = vec![[0.0, 0.0, 0.0], [lx, 0.0, 0.0], [lx, ly, 0.0], [0.0, ly, 0.0], [0.0, 0.0, lz], [lx, 0.0, lz], [lx, ly, lz], [0.0, ly, lz]];
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2], // face 0: -z
            [4, 5, 6],
            [4, 6, 7], // face 1: +z
            [0, 1, 5],
            [0, 5, 4], // face 2: -y
            [2, 3, 7],
            [2, 7, 6], // face 3: +y
            [0, 4, 7],
            [0, 7, 3], // face 4: -x
            [1, 2, 6],
            [1, 6, 5], // face 5: +x
        ];
        let faces = vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
        // Vertical face (face 2, y = 0) succeeds with face_boundary_any_plane and reports thickness ly = 2.0.
        let fb = face_boundary_any_plane(&p, &tris, &faces, 2, 1e-9).unwrap();
        assert_eq!(fb.loops.len(), 1);
        assert!((fb.thickness - ly).abs() < 1e-12, "thickness={}", fb.thickness);
        // Horizontal mid-plane slice at z = 1.5 -> 4 x 2 rectangle, thickness lz = 3.0, tagged by faces 2,3,4,5.
        let sb = slice_boundary(&p, &tris, &faces, [0.0, 0.0, 1.5], [0.0, 0.0, 1.0], 1e-7).unwrap();
        assert_eq!(sb.loops.len(), 1);
        assert!((sb.thickness - lz).abs() < 1e-12);
        let ids: Vec<Option<u32>> = sb.loops[0].iter().map(|c| c.id).collect();
        for f in [2, 3, 4, 5] {
            assert!(ids.contains(&Some(f)), "missing face {f} in {ids:?}");
        }
        let m = mesh_region(&sb.loops, ElementKind::Quad4, 0.5, &QuadOptions::default()).unwrap();
        assert!(m.elements.len() >= 16);
        // Vertical slice at y = 1.0 (XZ plane) -> 4 x 3 rectangle, thickness ly = 2.0.
        let sv = slice_boundary(&p, &tris, &faces, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 1e-7).unwrap();
        assert!((sv.thickness - ly).abs() < 1e-12);
        let mv = mesh_region(&sv.loops, ElementKind::Quad4, 0.5, &QuadOptions::default()).unwrap();
        assert!(mv.elements.len() >= 24);
        // SVG 90-degree curved bend with outer arc R = 2.0 and inner arc R = 1.0 (channel width 1.0).
        let d = "M 0 2 L 0 0 A 2 2 0 0 1 2 -2 L 5 -2 L 5 -1 L 2 -1 A 1 1 0 0 0 1 0 L 1 2 Z";
        let (svg_l, svg_names) = svg_loops(d, 0.01, 1.0).unwrap();
        assert_eq!(svg_l.len(), 1);
        assert!(svg_names.len() >= 4);
        let ms = mesh_region(&svg_l, ElementKind::Quad4, 0.25, &QuadOptions::default()).unwrap();
        let exact_area = 2.0 * 1.0 + 0.25 * std::f64::consts::PI * (4.0 - 1.0) + 3.0 * 1.0;
        let area: f64 = ms
            .elements
            .iter()
            .map(|e| {
                let c: Vec<[f64; 2]> = e[..4].iter().map(|v| ms.nodes[*v as usize]).collect();
                (0..4).map(|i| c[i][0] * c[(i + 1) % 4][1] - c[(i + 1) % 4][0] * c[i][1]).sum::<f64>() / 2.0
            })
            .sum();
        assert!((area - exact_area).abs() < 0.05, "area={area:.4}, exact={exact_area:.4}");
    }
}
