//! Steady ohmic electric conduction and Tier 1 electrophoresis (dilute multi-species
//! electromigration and diffusion in 2D and 3D gels/channels).
//!
//! # Equations
//! 1. **Electric conduction:** −∇·(σ ∇φ) = 0 with Dirichlet electrode potentials φ = V₀ and
//!    Neumann normal current density loads J_n = −σ ∇φ · **n**. Solved by nested dissection and
//!    supernodal sparse Cholesky ([`crate::cholesky`]), producing nodal potential φ, electric
//!    field **E** = −∇φ, current density **J** = σ **E**, electrode currents, and volumetric
//!    Joule heating Q = **J** · **E**.
//! 2. **Species drift–diffusion (SUPG):** for each migrating species s (DNA fragment, protein,
//!    ion, tracking dye),
//!    ∂c_s/∂t + ∇·(−D_s ∇c_s + (μ_s(|**E**|) + μ_eof) **E** c_s) = 0,
//!    discretized in 2D or 3D with SUPG stabilization ([`fieldcraft_fem::transport`]) and
//!    integrated in time with the generalized trapezoidal (θ) method:
//!    (M_s + θ Δt A_s) c^{n+1} = (M_s − (1 − θ) Δt A_s) c^n + Δt f.
//!    The nonsymmetric system is solved by deterministic right-preconditioned GMRES with ILU(0)
//!    preconditioning ([`crate::gmres`]); the ILU(0) factor is built once per species and reused
//!    across all increments.
//!
//! # Determinism
//! Elements assemble in label order, dot products and ILU(0) triangular solves run in fixed
//! index order, and sparse matrix–vector products use [`Csr::mul`], so results are bit-for-bit
//! identical on any thread count.

use std::collections::BTreeSet;

use fieldcraft_fem::transport::{ElectricPoint, TransportElement, boundary_face_weights, edge_weights};
use fieldcraft_fem::{DofLayout, DofSet};
use fieldcraft_model::{
    BoundaryCondition, ELECTRIC_POTENTIAL_DOF, ElementKind, InitialConcentration, Load, Model, Procedure, Resolved, SectionKind, Step,
};

use crate::cholesky::{Factor, FactorError, UpperColumns};
use crate::constraints::{Budget, Reduction};
use crate::gmres::{GmresOptions, Preconditioner, solve_gmres};
use crate::ordering::fill_reducing_order;
use crate::sparse::{Csr, NodeGraph, add_block};
use crate::system::hold;
use crate::{Error, Limits, Result, Stats};

/// Most concentration values kept across frames × nodes × species before thinning frames.
pub const MAX_CONCENTRATION_VALUES: usize = 50_000_000;

/// One electrode's net electric current (positive = current entering the medium).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ElectrodeCurrent {
    pub name: String,
    pub voltage: f64,
    /// Net current into the medium, A.
    pub current: f64,
}

/// Result of an electric conduction step (and the electric sub-result of electrophoresis).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ElectricResult {
    pub step: String,
    /// Sorted mesh node labels; per-node vectors follow this order.
    pub nodes: Vec<u32>,
    /// Nodal electric potential φ, V.
    pub potential: Vec<f64>,
    /// Volume-averaged nodal electric field E = −∇φ, V/m.
    pub electric_field: Vec<[f64; 3]>,
    /// Volume-averaged nodal current density J = σ E, A/m².
    pub current_density: Vec<[f64; 3]>,
    /// Volume-averaged nodal volumetric Joule heating Q = J · E, W/m³.
    pub joule_heating: Vec<f64>,
    /// Nodal reaction current (K φ − f) at prescribed potential nodes, A.
    pub reaction_current: Vec<f64>,
    /// Total current per prescribed electric_potential boundary condition.
    pub electrodes: Vec<ElectrodeCurrent>,
    /// Total Joule heating power ∫ J · E dΩ across the domain, W.
    pub total_power: f64,
    pub stats: Stats,
    pub warnings: Vec<String>,
}

/// Time-history and final band metrics for one migrating species.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpeciesResult {
    pub name: String,
    /// Nodal concentrations per frame (matching [`ElectrophoresisResult::times`]).
    pub frames: Vec<Vec<f64>>,
    /// Integrated total species quantity ∫ c dΩ at each frame.
    pub mass_history: Vec<f64>,
    /// Concentration-weighted band centroid (x, y, z) in metres at each frame.
    pub centroid_history: Vec<[f64; 3]>,
    /// Concentration-weighted standard deviation (σx, σy, σz) in metres at each frame.
    pub spread_history: Vec<[f64; 3]>,
    /// Coordinates (m) of the peak concentration node at the final frame.
    pub peak_position: [f64; 3],
    /// Maximum nodal concentration at the final frame.
    pub peak_concentration: f64,
    /// Total GMRES iterations taken for this species.
    pub gmres_iterations: usize,
}

impl SpeciesResult {
    /// Nodal concentrations at the final frame.
    pub fn concentration(&self) -> &[f64] {
        self.frames.last().map(Vec::as_slice).unwrap_or_default()
    }
}

/// Result of an electrophoresis step (electric field + multi-species transport).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ElectrophoresisResult {
    pub step: String,
    /// Sorted mesh node labels; per-node vectors follow this order.
    pub nodes: Vec<u32>,
    /// Underlying ohmic electric conduction solution.
    pub electric: ElectricResult,
    /// Time (s) of each recorded frame (`[0.0]` for steady state).
    pub times: Vec<f64>,
    /// Results per species, in the step's species order.
    pub species: Vec<SpeciesResult>,
    pub warnings: Vec<String>,
}

impl ElectrophoresisResult {
    /// Look up one species result by name.
    pub fn species_by_name(&self, name: &str) -> Option<&SpeciesResult> {
        self.species.iter().find(|s| s.name == name)
    }
}

#[derive(Debug, Clone)]
struct Elem {
    label: u32,
    kind: ElementKind,
    nodes: Vec<usize>,
    xyz: Vec<[f64; 3]>,
    thickness: f64,
    conductivity: [f64; 3],
    eof_mobility: f64,
}

impl Elem {
    fn kernel(&self) -> Result<TransportElement<'_>> {
        TransportElement::new(self.kind, &self.xyz, self.thickness).map_err(|e| Error::element(self.label, e))
    }
}

struct ElectricMesh {
    labels: Vec<u32>,
    xyz: Vec<[f64; 3]>,
    elements: Vec<Elem>,
    layout: DofLayout,
    dim: usize,
    default_thickness: f64,
}

impl ElectricMesh {
    fn new(model: &Model, resolved: &Resolved, max_dofs: usize) -> Result<ElectricMesh> {
        let mut raw = Vec::new();
        let mut dim: Option<usize> = None;
        let mut default_thickness = 1.0;
        for (name, section) in model.sections() {
            let (el_dim, thickness) = match section.kind {
                SectionKind::Solid {} => (3, 1.0),
                SectionKind::PlaneStress { thickness }
                | SectionKind::PlaneStrain { thickness }
                | SectionKind::GeneralizedPlaneStrain { thickness } => (2, thickness),
                _ => {
                    return Err(Error::NotSupported(format!(
                        "electric conduction in {} sections (section `{name}`); 2D planar and 3D solid elements are supported",
                        section.kind.name()
                    )));
                }
            };
            if let Some(prev) = dim {
                if prev != el_dim {
                    return Err(Error::NotSupported("mixing 2D and 3D sections in one electric/electrophoresis step is not supported".into()));
                }
            } else {
                dim = Some(el_dim);
                default_thickness = thickness;
            }
            let material = model
                .material(&section.material)
                .ok_or_else(|| Error::Invalid(format!("section `{name}`: material `{}` is missing", section.material)))?;
            let electric = material
                .electric
                .ok_or_else(|| Error::Invalid(format!("material `{}` has no electrical properties (`electric`)", section.material)))?;
            let conductivity = electric.conductivity.axes();
            let eof = electric.electroosmotic_mobility;
            let set = resolved.sets.get(&section.set).ok_or_else(|| Error::Invalid(format!("set `{}` is not resolved", section.set)))?;
            for &label in &set.elements {
                let el = model.element(label).ok_or_else(|| Error::Invalid(format!("element {label} is missing")))?;
                raw.push((label, el.kind, el.nodes.clone(), thickness, conductivity, eof));
            }
        }
        if raw.is_empty() {
            return Err(Error::Invalid("the model has no 2D or 3D elements assigned to a section".into()));
        }
        raw.sort_by_key(|e| e.0);
        let layout = DofLayout::uniform(raw.iter().flat_map(|e| e.2.iter().copied()), DofSet::ELECTRIC_POTENTIAL);
        if layout.dofs() > max_dofs {
            return Err(Error::Limit(format!("the model has {} electric unknowns; the limit is {max_dofs}", layout.dofs())));
        }
        let labels: Vec<u32> = (0..layout.nodes()).filter_map(|s| layout.label(s)).collect();
        let xyz: Vec<[f64; 3]> = labels
            .iter()
            .map(|l| model.node(*l).map(|n| n.xyz).ok_or_else(|| Error::Invalid(format!("node {l} is missing"))))
            .collect::<Result<_>>()?;
        let mut elements = Vec::with_capacity(raw.len());
        for (label, kind, nodes, thickness, conductivity, eof_mobility) in raw {
            let idx: Vec<usize> = nodes.iter().filter_map(|n| layout.node(*n)).collect();
            let el_xyz = idx.iter().filter_map(|i| xyz.get(*i).copied()).collect();
            elements.push(Elem { label, kind, nodes: idx, xyz: el_xyz, thickness, conductivity, eof_mobility });
        }
        Ok(ElectricMesh { labels, xyz, elements, layout, dim: dim.unwrap_or(3), default_thickness })
    }

    fn node_of(&self, what: &str, label: u32) -> Result<usize> {
        self.layout.node(label).ok_or_else(|| Error::Invalid(format!("{what}: node {label} belongs to no meshed element")))
    }

    fn graph(&self) -> NodeGraph {
        NodeGraph::new(self.labels.len(), self.elements.iter().map(|e| e.nodes.as_slice()))
    }

    /// Assemble scalar nodal integration weights w_a = ∫ N_a dΩ for mass and centroid integrals.
    fn nodal_weights(&self) -> Result<Vec<f64>> {
        let mut w = vec![0.0; self.labels.len()];
        for e in &self.elements {
            let ew = e.kernel()?.nodal_weights().map_err(|err| Error::element(e.label, err))?;
            for (&idx, &val) in e.nodes.iter().zip(&ew) {
                if let Some(slot) = w.get_mut(idx) {
                    *slot += val;
                }
            }
        }
        Ok(w)
    }
}

/// Add a boundary flux `flux_value` (per area) over a set's exterior faces (3D) or edges (2D)
/// into `rhs`.
fn add_boundary_flux(
    model: &Model,
    resolved: &Resolved,
    mesh: &ElectricMesh,
    load_name: &str,
    set: &str,
    flux_value: f64,
    rhs: &mut [f64],
) -> Result<()> {
    let Some(rset) = resolved.sets.get(set) else {
        return Err(Error::Invalid(format!("load `{load_name}`: set `{set}` is not resolved")));
    };
    if mesh.dim == 3 {
        if rset.faces.is_empty() {
            return Err(Error::Invalid(format!("load `{load_name}`: set `{set}` has no element faces")));
        }
        for fc in &rset.faces {
            let labels = model
                .face_nodes(*fc)
                .ok_or_else(|| Error::Invalid(format!("load `{load_name}`: element {} face {} is missing", fc.element, fc.face)))?;
            let idx: Vec<usize> = labels.iter().map(|l| mesh.node_of(&format!("load `{load_name}`"), *l)).collect::<Result<_>>()?;
            let xyz: Vec<[f64; 3]> = idx.iter().filter_map(|i| mesh.xyz.get(*i).copied()).collect();
            let w = boundary_face_weights(&xyz).map_err(|e| Error::element(fc.element, e))?;
            for (&i, &wi) in idx.iter().zip(&w) {
                if let Some(slot) = rhs.get_mut(i) {
                    *slot += wi * flux_value;
                }
            }
        }
    } else {
        let edges = resolved.planar_edges(set);
        if edges.is_empty() {
            return Err(Error::Invalid(format!("load `{load_name}`: set `{set}` has no 2D element edges")));
        }
        for edge in edges {
            let labels = model
                .edge_nodes(edge)
                .ok_or_else(|| Error::Invalid(format!("load `{load_name}`: element {} edge {} is missing", edge.element, edge.edge)))?;
            let idx: Vec<usize> = labels.iter().map(|l| mesh.node_of(&format!("load `{load_name}`"), *l)).collect::<Result<_>>()?;
            let xyz: Vec<[f64; 3]> = idx.iter().filter_map(|i| mesh.xyz.get(*i).copied()).collect();
            let thickness = mesh
                .elements
                .binary_search_by_key(&edge.element, |e| e.label)
                .ok()
                .and_then(|i| mesh.elements.get(i))
                .map_or(mesh.default_thickness, |e| e.thickness);
            let w = edge_weights(&xyz, thickness).map_err(|e| Error::element(edge.element, e))?;
            for (&i, &wi) in idx.iter().zip(&w) {
                if let Some(slot) = rhs.get_mut(i) {
                    *slot += wi * flux_value;
                }
            }
        }
    }
    Ok(())
}

/// Solve steady ohmic electric conduction on an already-validated model, step, and mesh.
fn solve_electric_on(
    model: &Model,
    resolved: &Resolved,
    mesh: &ElectricMesh,
    step: &Step,
    limits: &Limits,
    warnings: &[String],
) -> Result<(ElectricResult, NodeGraph)> {
    fieldcraft_model::progress::check().map_err(Error::Model)?;
    let graph = mesh.graph();
    let mut k = graph.zero_matrix(&mesh.layout);
    for e in &mesh.elements {
        let ke = e.kernel()?.conduction(e.conductivity).map_err(|err| Error::element(e.label, err))?;
        add_block(&mut k, &mesh.layout, &e.nodes, DofSet::ELECTRIC_POTENTIAL, &ke.data)?;
    }

    // Current density loads.
    let mut f = vec![0.0; mesh.layout.dofs()];
    for name in &step.loads {
        let Some(load) = model.load(name) else { continue };
        if let Load::CurrentDensity { set, density } = load {
            add_boundary_flux(model, resolved, mesh, name, set, *density, &mut f)?;
        }
    }

    // Prescribed electric potentials.
    let mut prescribed = vec![None; mesh.layout.dofs()];
    let mut electrode_sets: Vec<(String, f64, Vec<usize>)> = Vec::new();
    for name in &step.boundary_conditions {
        let bc = model.boundary_condition(name).ok_or_else(|| Error::Invalid(format!("boundary condition `{name}` is missing")))?;
        let Some(v) = bc.value(ELECTRIC_POTENTIAL_DOF) else { continue };
        let mut nodes = Vec::new();
        for &label in resolved.target_nodes(bc.target()) {
            let Some(n) = mesh.layout.node(label) else { continue };
            hold(prescribed.get_mut(n), v, |old| {
                format!("node {label} is held at both {old} V and {v} V (boundary condition `{name}` and another)")
            })?;
            nodes.push(n);
        }
        electrode_sets.push((name.clone(), v, nodes));
    }

    let order = fill_reducing_order(&mesh.xyz, &graph.adjacency);
    let budget = Budget { max_bytes: limits.max_factor_entries.saturating_mul(8), pattern_entries: graph.entries(&mesh.layout), matrices: 1 };
    let fixed_copy = prescribed.clone();
    let eqs = Reduction::new(&mesh.layout, std::iter::empty(), &order, &[], |_| Ok(fixed_copy), budget)?;
    let free = eqs.neq();
    let (phi, factor_entries) = if free == 0 {
        let p: Vec<f64> = prescribed.iter().map(|v| v.unwrap_or(0.0)).collect();
        (p, 0)
    } else {
        let [kff] = eqs.reduce([&k])?;
        let chol = Factor::new(&UpperColumns::from_symmetric(&kff), limits.max_factor_entries).map_err(|e| match e {
            FactorError::TooLarge { entries, limit } => Error::factor_limit(entries, limit),
            FactorError::OutOfMemory { entries } => Error::Limit(format!("not enough memory for electric factorization ({entries} entries)")),
            FactorError::Internal(what) => Error::Internal(what),
            FactorError::Cancelled => Error::Model(fieldcraft_model::Error::Cancelled),
            FactorError::NotPositiveDefinite { column } | FactorError::Singular { column } => {
                let node = eqs.eq_dof.get(column).and_then(|d| mesh.layout.locate(*d)).map(|(slot, _)| slot);
                let label = node.and_then(|n| mesh.labels.get(n)).copied().unwrap_or(0);
                Error::Singular(format!(
                    "the electric potential is undetermined at node {label}: prescribe an electric_potential boundary condition on its part of the model"
                ))
            }
        })?;
        let factor_entries = chol.entries();
        drop(kff);
        let mut q = eqs.rhs(&f, &k);
        chol.solve(&mut q)?;
        let phi = eqs.expand(&q, true);
        if phi.iter().any(|v| !v.is_finite()) {
            return Err(Error::Singular("electric potential solution is not finite".into()));
        }
        (phi, factor_entries)
    };

    // Reaction currents I = K φ - f at prescribed nodes.
    let reaction_current = eqs.reactions(&k, &phi, &f);
    let electrodes: Vec<ElectrodeCurrent> = electrode_sets
        .into_iter()
        .map(|(name, voltage, nodes)| {
            let current: f64 = nodes.iter().filter_map(|&i| reaction_current.get(i)).sum();
            ElectrodeCurrent { name, voltage, current }
        })
        .collect();

    // Volume-weighted nodal E, J, Q and total Joule power.
    let n_nodes = mesh.labels.len();
    let mut e_sum = vec![[0.0; 3]; n_nodes];
    let mut j_sum = vec![[0.0; 3]; n_nodes];
    let mut q_sum = vec![0.0; n_nodes];
    let mut w_sum = vec![0.0; n_nodes];
    let mut total_power = 0.0;

    for el in &mesh.elements {
        let el_phi: Vec<f64> = el.nodes.iter().map(|&i| phi.get(i).copied().unwrap_or(0.0)).collect();
        let pts: Vec<ElectricPoint> = el.kernel()?.field_and_current(el.conductivity, &el_phi).map_err(|err| Error::element(el.label, err))?;
        let mut el_vol = 0.0;
        let (mut em, mut jm, mut qm) = ([0.0; 3], [0.0; 3], 0.0);
        for p in &pts {
            el_vol += p.volume;
            total_power += p.volume * p.joule_heating;
            for c in 0..3 {
                em[c] += p.volume * p.field[c];
                jm[c] += p.volume * p.current_density[c];
            }
            qm += p.volume * p.joule_heating;
        }
        if el_vol > 0.0 {
            let e_avg = em.map(|v| v / el_vol);
            let j_avg = jm.map(|v| v / el_vol);
            let q_avg = qm / el_vol;
            for &ni in &el.nodes {
                if let (Some(es), Some(js), Some(qs), Some(ws)) = (e_sum.get_mut(ni), j_sum.get_mut(ni), q_sum.get_mut(ni), w_sum.get_mut(ni)) {
                    for c in 0..3 {
                        es[c] += el_vol * e_avg[c];
                        js[c] += el_vol * j_avg[c];
                    }
                    *qs += el_vol * q_avg;
                    *ws += el_vol;
                }
            }
        }
    }

    let mut electric_field = vec![[0.0; 3]; n_nodes];
    let mut current_density = vec![[0.0; 3]; n_nodes];
    let mut joule_heating = vec![0.0; n_nodes];
    for i in 0..n_nodes {
        let w = w_sum.get(i).copied().unwrap_or(0.0);
        if w > 0.0 {
            if let (Some(ed), Some(es)) = (electric_field.get_mut(i), e_sum.get(i)) {
                *ed = es.map(|v| v / w);
            }
            if let (Some(jd), Some(js)) = (current_density.get_mut(i), j_sum.get(i)) {
                *jd = js.map(|v| v / w);
            }
            if let (Some(qd), Some(&qs)) = (joule_heating.get_mut(i), q_sum.get(i)) {
                *qd = qs / w;
            }
        }
    }

    let stats = Stats { dofs: mesh.layout.dofs(), equations: free, factor_entries, lanczos_vectors: 0 };
    let result = ElectricResult {
        step: step.name.clone(),
        nodes: mesh.labels.clone(),
        potential: phi,
        electric_field,
        current_density,
        joule_heating,
        reaction_current,
        electrodes,
        total_power,
        stats,
        warnings: warnings.to_vec(),
    };
    Ok((result, graph))
}

/// Extract the free-DOF submatrix A_ff and the coupling matrix A_fp (implicitly via `shift_rhs`)
/// from a full nonsymmetric CSR matrix `a` given prescribed nodal values `prescribed`.
struct FreeSystem {
    /// Global node index of each free unknown `0..n_free`.
    free_to_node: Vec<usize>,
    /// Free unknown index of each global node (`usize::MAX` if prescribed).
    node_to_free: Vec<usize>,
    /// Nonsymmetric CSR matrix over `0..n_free`.
    a_ff: Csr<f64>,
}

impl FreeSystem {
    fn build(a: &Csr<f64>, prescribed: &[Option<f64>]) -> FreeSystem {
        let n = a.n;
        let mut free_to_node = Vec::with_capacity(n);
        let mut node_to_free = vec![usize::MAX; n];
        for (i, p) in prescribed.iter().enumerate().take(n) {
            if p.is_none() {
                let fi = free_to_node.len();
                free_to_node.push(i);
                if let Some(slot) = node_to_free.get_mut(i) {
                    *slot = fi;
                }
            }
        }
        let n_free = free_to_node.len();
        let mut ptr = Vec::with_capacity(n_free + 1);
        let mut idx = Vec::new();
        let mut val = Vec::new();
        ptr.push(0);
        for &r in &free_to_node {
            let (cols, vals) = a.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                let fc = node_to_free.get(c).copied().unwrap_or(usize::MAX);
                if fc != usize::MAX {
                    idx.push(fc);
                    val.push(v);
                }
            }
            ptr.push(idx.len());
        }
        FreeSystem { free_to_node, node_to_free, a_ff: Csr { n: n_free, ptr, idx, val } }
    }

    /// Build the reduced RHS b_f = rhs_f − A_fp c_p for the current prescribed values.
    fn reduced_rhs(&self, full_a: &Csr<f64>, full_rhs: &[f64], prescribed_vals: &[Option<f64>]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.free_to_node.len());
        for &r in &self.free_to_node {
            let mut sum = full_rhs.get(r).copied().unwrap_or(0.0);
            let (cols, vals) = full_a.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                if let Some(Some(cp)) = prescribed_vals.get(c) {
                    sum -= v * cp;
                }
            }
            out.push(sum);
        }
        out
    }

    /// Expand free solution `x_f` and `prescribed_vals` back to a full nodal vector.
    fn expand(&self, x_f: &[f64], prescribed_vals: &[Option<f64>]) -> Vec<f64> {
        let n = prescribed_vals.len();
        let mut out = vec![0.0; n];
        for i in 0..n {
            if let Some(slot) = out.get_mut(i) {
                *slot = match prescribed_vals.get(i).copied().flatten() {
                    Some(v) => v,
                    None => {
                        let fi = self.node_to_free.get(i).copied().unwrap_or(usize::MAX);
                        x_f.get(fi).copied().unwrap_or(0.0)
                    }
                };
            }
        }
        out
    }
}

/// Compute total species amount ∫ c dΩ, centroid, and per-axis standard deviation from nodal
/// concentrations `c`, node coordinates `xyz`, and nodal integration weights `weights`.
fn band_moments(c: &[f64], xyz: &[[f64; 3]], weights: &[f64]) -> (f64, [f64; 3], [f64; 3]) {
    let mut mass = 0.0;
    let mut pos_mass = 0.0;
    let mut mom1 = [0.0; 3];
    for ((&ci, x), &wi) in c.iter().zip(xyz).zip(weights) {
        mass += wi * ci;
        let w = wi * ci.max(0.0);
        pos_mass += w;
        for k in 0..3 {
            mom1[k] += w * x[k];
        }
    }
    if !(pos_mass > 0.0) {
        return (mass, [0.0; 3], [0.0; 3]);
    }
    let centroid = mom1.map(|v| v / pos_mass);
    let mut var = [0.0; 3];
    for ((&ci, x), &wi) in c.iter().zip(xyz).zip(weights) {
        let w = wi * ci.max(0.0);
        for k in 0..3 {
            let d = x[k] - centroid[k];
            var[k] += w * d * d;
        }
    }
    let spread = var.map(|v| (v / pos_mass).max(0.0).sqrt());
    (mass, centroid, spread)
}

fn find_step<'m>(model: &'m Model, step: Option<&str>, kind: &str, pred: impl Fn(&Procedure) -> bool) -> Result<&'m Step> {
    if let Some(name) = step {
        let s = model.step(name).ok_or_else(|| Error::Invalid(format!("step `{name}` does not exist")))?;
        if !pred(&s.procedure) {
            return Err(Error::Invalid(format!("step `{name}` is a {} step, not {kind}", s.procedure.name())));
        }
        Ok(s)
    } else {
        let mut found = model.steps().iter().filter(|s| pred(&s.procedure));
        let first = found.next().ok_or_else(|| Error::Invalid(format!("the model has no {kind} step")))?;
        if found.next().is_some() {
            return Err(Error::Invalid(format!("the model has several {kind} steps; name the one to solve")));
        }
        Ok(first)
    }
}

/// Solve an [`Procedure::ElectricConduction`] step.
pub fn solve_electric(model: &Model, step: Option<&str>, limits: &Limits) -> Result<ElectricResult> {
    let resolved = model.resolve()?;
    let step = find_step(model, step, "electric_conduction", |p| matches!(p, Procedure::ElectricConduction {}))?;
    let mesh = ElectricMesh::new(model, &resolved, limits.max_dofs)?;
    let warnings: Vec<String> = resolved.warnings.iter().map(ToString::to_string).collect();
    let (res, _) = solve_electric_on(model, &resolved, &mesh, step, limits, &warnings)?;
    Ok(res)
}

/// Solve an [`Procedure::Electrophoresis`] step (steady or transient).
pub fn solve_electrophoresis(model: &Model, step: Option<&str>, limits: &Limits) -> Result<ElectrophoresisResult> {
    let resolved = model.resolve()?;
    let step = find_step(model, step, "electrophoresis", |p| matches!(p, Procedure::Electrophoresis(_)))?;
    let Procedure::Electrophoresis(ep) = &step.procedure else {
        return Err(Error::Internal("expected electrophoresis procedure".into()));
    };
    let mesh = ElectricMesh::new(model, &resolved, limits.max_dofs)?;
    let warnings: Vec<String> = resolved.warnings.iter().map(ToString::to_string).collect();

    // 1. Solve ohmic electric conduction for φ, E, J, and Joule heating.
    let (electric, graph) = solve_electric_on(model, &resolved, &mesh, step, limits, &warnings)?;
    let weights = mesh.nodal_weights()?;
    let n_nodes = mesh.labels.len();
    let transport_layout = DofLayout::uniform(mesh.labels.iter().copied(), DofSet::CONCENTRATION);

    // Determine recording schedule for transient steps.
    let (n_increments, dt, theta, frame_indices, times) = if let Some(tr) = ep.transient {
        let n_inc = (tr.end_time / tr.increment).ceil().max(1.0) as usize;
        let dt = tr.end_time / n_inc as f64;
        let max_by_mem = (MAX_CONCENTRATION_VALUES / (n_nodes.max(1) * ep.species.len().max(1))).max(2);
        let max_frames = (tr.frames as usize).min(max_by_mem).min(n_inc + 1).max(2);
        let mut keep = BTreeSet::new();
        keep.insert(0usize);
        keep.insert(n_inc);
        if max_frames > 2 {
            let intervals = max_frames - 1;
            for f in 1..intervals {
                let idx = (f * n_inc + intervals / 2) / intervals;
                keep.insert(idx.min(n_inc));
            }
        }
        let kept: Vec<usize> = keep.into_iter().collect();
        let times: Vec<f64> = kept.iter().map(|&k| k as f64 * dt).collect();
        (n_inc, dt, tr.theta, kept, times)
    } else {
        (0usize, 0.0, 1.0, vec![0usize], vec![0.0])
    };

    // 2. Solve drift–diffusion for each species.
    let mut species_results = Vec::with_capacity(ep.species.len());
    let gmres_opts = GmresOptions::default();

    for sp in &ep.species {
        fieldcraft_model::progress::check().map_err(Error::Model)?;
        let (mut m_mat, mut a_mat) = (graph.zero_matrix(&transport_layout), graph.zero_matrix(&transport_layout));
        for e in &mesh.elements {
            let el_phi: Vec<f64> = e.nodes.iter().map(|&i| electric.potential.get(i).copied().unwrap_or(0.0)).collect();
            let eof = if ep.electroosmotic { e.eof_mobility } else { 0.0 };
            let (me, ae) = e
                .kernel()?
                .advection_diffusion_supg(sp.diffusivity, &el_phi, |e_mag| sp.mobility.evaluate(e_mag) + eof)
                .map_err(|err| Error::element(e.label, err))?;
            add_block(&mut m_mat, &transport_layout, &e.nodes, DofSet::CONCENTRATION, &me.data)?;
            add_block(&mut a_mat, &transport_layout, &e.nodes, DofSet::CONCENTRATION, &ae.data)?;
        }

        // Species Dirichlet BCs (with optional amplitudes).
        let mut prescribed = vec![None; n_nodes];
        let mut bc_amplitudes: Vec<(usize, &fieldcraft_model::Amplitude, f64)> = Vec::new();
        for name in &step.boundary_conditions {
            let Some(bc) = model.boundary_condition(name) else { continue };
            let BoundaryCondition::Concentration { target, species, value } = bc else { continue };
            if species != &sp.name {
                continue;
            }
            let amp = model.amplitude_of_boundary_condition(name);
            for &label in resolved.target_nodes(target) {
                let Some(n) = mesh.layout.node(label) else { continue };
                hold(prescribed.get_mut(n), *value, |old| {
                    format!("node {label} has conflicting concentrations {old} and {value} for species `{}`", sp.name)
                })?;
                if let Some(a) = amp {
                    bc_amplitudes.push((n, a, *value));
                }
            }
        }

        // Species Neumann flux loads (with optional amplitudes).
        let mut base_flux = vec![0.0; n_nodes];
        let mut scaled_fluxes: Vec<(&fieldcraft_model::Amplitude, Vec<f64>)> = Vec::new();
        for name in &step.loads {
            let Some(load) = model.load(name) else { continue };
            let Load::SpeciesFlux { set, species, flux } = load else { continue };
            if species != &sp.name {
                continue;
            }
            if let Some(amp) = model.amplitude_of_load(name) {
                let mut v = vec![0.0; n_nodes];
                add_boundary_flux(model, &resolved, &mesh, name, set, *flux, &mut v)?;
                scaled_fluxes.push((amp, v));
            } else {
                add_boundary_flux(model, &resolved, &mesh, name, set, *flux, &mut base_flux)?;
            }
        }

        let mut total_iters = 0usize;
        let frames: Vec<Vec<f64>> = if ep.transient.is_none() {
            // Steady state: A c = f.
            if prescribed.iter().all(Option::is_none) {
                return Err(Error::Singular(format!(
                    "steady electrophoresis of species `{}` needs at least one concentration boundary condition (or set `transient`)",
                    sp.name
                )));
            }
            let free_sys = FreeSystem::build(&a_mat, &prescribed);
            let c_sol = if free_sys.a_ff.n == 0 {
                free_sys.expand(&[], &prescribed)
            } else {
                let precond = Preconditioner::ilu0(&free_sys.a_ff)?;
                let rhs_f = free_sys.reduced_rhs(&a_mat, &base_flux, &prescribed);
                let mut x_f = vec![0.0; free_sys.a_ff.n];
                let stats = solve_gmres(&free_sys.a_ff, &precond, &rhs_f, &mut x_f, gmres_opts)?;
                total_iters += stats.iterations;
                free_sys.expand(&x_f, &prescribed)
            };
            vec![c_sol]
        } else {
            // Transient θ-method: (M + θ Δt A) c^{n+1} = (M − (1 − θ) Δt A) c^n + Δt f.
            let set_nodes: BTreeSet<u32> = match &sp.initial {
                InitialConcentration::Set { set, .. } => resolved.sets.get(set).map(|s| s.nodes.iter().copied().collect()).unwrap_or_default(),
                _ => BTreeSet::new(),
            };
            let mut c: Vec<f64> = mesh.labels.iter().zip(&mesh.xyz).map(|(label, &x)| sp.initial.evaluate(x, set_nodes.contains(label))).collect();
            // Enforce t = 0 prescribed values on initial state.
            let mut cur_prescribed = prescribed.clone();
            for &(idx, amp, base) in &bc_amplitudes {
                if let Some(slot) = cur_prescribed.get_mut(idx) {
                    *slot = Some(base * amp.value(0.0));
                }
            }
            for (ci, &p) in c.iter_mut().zip(&cur_prescribed) {
                if let Some(v) = p {
                    *ci = v;
                }
            }

            // Build L = M + θ Δt A and R = M - (1 - θ) Δt A once.
            let lhs = m_mat.add_scaled(theta * dt, &a_mat)?;
            let rhs_mat = m_mat.add_scaled(-(1.0 - theta) * dt, &a_mat)?;

            let free_sys = FreeSystem::build(&lhs, &prescribed);
            let precond = if free_sys.a_ff.n > 0 { Some(Preconditioner::ilu0(&free_sys.a_ff)?) } else { None };

            let mut recorded = Vec::with_capacity(frame_indices.len());
            let mut next_frame = 0usize;
            if frame_indices.first() == Some(&0) {
                recorded.push(c.clone());
                next_frame = 1;
            }

            let mut rc = vec![0.0; n_nodes];
            let mut x_f: Vec<f64> = free_sys.free_to_node.iter().map(|&i| c.get(i).copied().unwrap_or(0.0)).collect();

            for step_k in 1..=n_increments {
                fieldcraft_model::progress::check().map_err(Error::Model)?;
                let t_prev = (step_k - 1) as f64 * dt;
                let t_next = step_k as f64 * dt;

                // Evaluate prescribed values at t_next.
                if !bc_amplitudes.is_empty() {
                    cur_prescribed.clone_from(&prescribed);
                    for &(idx, amp, base) in &bc_amplitudes {
                        if let Some(slot) = cur_prescribed.get_mut(idx) {
                            *slot = Some(base * amp.value(t_next));
                        }
                    }
                }

                // R c^n + Δt (θ f^{n+1} + (1 - θ) f^n).
                rhs_mat.mul(&c, &mut rc);
                for (rci, &bf) in rc.iter_mut().zip(&base_flux) {
                    *rci += dt * bf;
                }
                for (amp, vec_f) in &scaled_fluxes {
                    let scale = dt * (theta * amp.value(t_next) + (1.0 - theta) * amp.value(t_prev));
                    for (rci, &vf) in rc.iter_mut().zip(vec_f) {
                        *rci += scale * vf;
                    }
                }

                if let Some(pre) = &precond {
                    let b_f = free_sys.reduced_rhs(&lhs, &rc, &cur_prescribed);
                    let stats = solve_gmres(&free_sys.a_ff, pre, &b_f, &mut x_f, gmres_opts)?;
                    total_iters += stats.iterations;
                }
                c = free_sys.expand(&x_f, &cur_prescribed);

                if frame_indices.get(next_frame) == Some(&step_k) {
                    recorded.push(c.clone());
                    next_frame += 1;
                }
            }
            recorded
        };

        // Compute per-frame mass, centroid, spread, and final peak.
        let mut mass_history = Vec::with_capacity(frames.len());
        let mut centroid_history = Vec::with_capacity(frames.len());
        let mut spread_history = Vec::with_capacity(frames.len());
        for f in &frames {
            let (m, ctr, spr) = band_moments(f, &mesh.xyz, &weights);
            mass_history.push(m);
            centroid_history.push(ctr);
            spread_history.push(spr);
        }
        let last = frames.last().map(Vec::as_slice).unwrap_or_default();
        let (peak_idx, peak_concentration) =
            last.iter().enumerate().fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
        let peak_position = mesh.xyz.get(peak_idx).copied().unwrap_or([0.0; 3]);
        let peak_concentration = if peak_concentration.is_finite() { peak_concentration } else { 0.0 };

        species_results.push(SpeciesResult {
            name: sp.name.clone(),
            frames,
            mass_history,
            centroid_history,
            spread_history,
            peak_position,
            peak_concentration,
            gmres_iterations: total_iters,
        });
    }

    Ok(ElectrophoresisResult { step: step.name.clone(), nodes: mesh.labels, electric, times, species: species_results, warnings })
}
