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

use fieldcraft_fem::transport::{ElectricPoint, TransportElement, boundary_face_weights, edge_weights, outflow_edge_matrix, outflow_face_matrix};
use fieldcraft_fem::{DofLayout, DofSet};
use fieldcraft_model::{
    BoundaryCondition, CouplingMode, ELECTRIC_POTENTIAL_DOF, Electrophoresis, ElementEdge, ElementFace, ElementKind, FARADAY, H_PLUS_DIFFUSIVITY,
    H_PLUS_MOBILITY, InitialConcentration, Load, Model, OH_MINUS_DIFFUSIVITY, OH_MINUS_MOBILITY, Procedure, Resolved, SectionKind, Species, Step,
    solve_local_ph, water_ions,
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

/// Minimum ionic conductivity floor (S/m) applied only at fully ion-depleted nodes in Tier 2 so
/// the electric conduction matrix remains strictly positive definite.
const MIN_IONIC_CONDUCTIVITY: f64 = 1.0e-7;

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
    /// Instantaneous eluted flux ∫ max(v · n, 0) c dΓ leaving across `species_outflow` boundaries
    /// at each recorded frame (empty/zeros when no outflow BC applies).
    #[serde(default)]
    pub eluted_flux_history: Vec<f64>,
    /// Cumulative species amount ∫_0^T F_out(t) dt that exited through `species_outflow`
    /// boundaries over the run (same units as `mass_history`; `final_mass + total_eluted ≈ initial_mass`).
    #[serde(default)]
    pub total_eluted: f64,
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
    /// Underlying ohmic (Tier 1) or final-frame coupled (Tier 2) electric conduction solution.
    pub electric: ElectricResult,
    /// Time (s) of each recorded frame (`[0.0]` for steady state).
    pub times: Vec<f64>,
    /// Results per species, in the step's species order.
    pub species: Vec<SpeciesResult>,
    pub warnings: Vec<String>,
    /// Nodal electric potential φ (V) at each recorded frame in Tier 2 coupled runs (empty in
    /// Tier 1 where `electric.potential` is time-invariant).
    #[serde(default)]
    pub potential_frames: Vec<Vec<f64>>,
    /// Nodal ionic conductivity σ (S/m) at each recorded frame in Tier 2 coupled runs.
    #[serde(default)]
    pub conductivity_frames: Vec<Vec<f64>>,
    /// Nodal pH at each recorded frame in Tier 2 `buffer_equilibrium` runs.
    #[serde(default)]
    pub ph_frames: Vec<Vec<f64>>,
    /// Total nonlinear Picard iterations taken across the run (0 in Tier 1).
    #[serde(default)]
    pub picard_iterations: usize,
}

impl ElectrophoresisResult {
    /// Look up one species result by name.
    pub fn species_by_name(&self, name: &str) -> Option<&SpeciesResult> {
        self.species.iter().find(|s| s.name == name)
    }

    /// Nodal electric potential φ (V) at recorded `frame` (falls back to static `electric.potential`
    /// in Tier 1).
    pub fn potential_at_frame(&self, frame: usize) -> &[f64] {
        self.potential_frames.get(frame).map(Vec::as_slice).unwrap_or(self.electric.potential.as_slice())
    }

    /// Nodal ionic conductivity σ (S/m) at recorded `frame`, when available (Tier 2).
    pub fn conductivity_at_frame(&self, frame: usize) -> Option<&[f64]> {
        self.conductivity_frames.get(frame).map(Vec::as_slice)
    }

    /// Nodal pH at recorded `frame`, when available (Tier 2 `buffer_equilibrium`).
    pub fn ph_at_frame(&self, frame: usize) -> Option<&[f64]> {
        self.ph_frames.get(frame).map(Vec::as_slice)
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
    fn new(model: &Model, resolved: &Resolved, max_dofs: usize, require_electric: bool) -> Result<ElectricMesh> {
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
            let (conductivity, eof) = match material.electric {
                Some(electric) => (electric.conductivity.axes(), electric.electroosmotic_mobility),
                None if !require_electric => ([0.0; 3], 0.0),
                None => {
                    return Err(Error::Invalid(format!("material `{}` has no electrical properties (`electric`)", section.material)));
                }
            };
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
    let mesh = ElectricMesh::new(model, &resolved, limits.max_dofs, true)?;
    let warnings: Vec<String> = resolved.warnings.iter().map(ToString::to_string).collect();
    let (res, _) = solve_electric_on(model, &resolved, &mesh, step, limits, &warnings)?;
    Ok(res)
}

/// Deduplicated outflow boundary faces (3D) or edges (2D) collected from active `species_outflow`
/// boundary conditions for one species.
struct OutflowTargets {
    faces_3d: Vec<ElementFace>,
    edges_2d: Vec<ElementEdge>,
}

impl OutflowTargets {
    fn is_empty(&self) -> bool {
        self.faces_3d.is_empty() && self.edges_2d.is_empty()
    }
}

fn collect_outflow_targets(model: &Model, resolved: &Resolved, mesh: &ElectricMesh, step: &Step, species_name: &str) -> Result<OutflowTargets> {
    let mut faces = BTreeSet::new();
    let mut edges = BTreeSet::new();
    for name in &step.boundary_conditions {
        let Some(bc) = model.boundary_condition(name) else { continue };
        let BoundaryCondition::SpeciesOutflow { target, species } = bc else { continue };
        if let Some(sp) = species
            && sp != species_name
        {
            continue;
        }
        let Some(set_name) = target.set() else {
            return Err(Error::Invalid(format!("boundary condition `{name}`: species_outflow requires a set target")));
        };
        let Some(rset) = resolved.sets.get(set_name) else {
            return Err(Error::Invalid(format!("boundary condition `{name}`: set `{set_name}` is not resolved")));
        };
        if mesh.dim == 3 {
            if rset.faces.is_empty() {
                return Err(Error::Invalid(format!("boundary condition `{name}`: set `{set_name}` has no 3D element faces for species_outflow")));
            }
            for &fc in &rset.faces {
                faces.insert(fc);
            }
        } else {
            let e_list = resolved.planar_edges(set_name);
            if e_list.is_empty() {
                return Err(Error::Invalid(format!("boundary condition `{name}`: set `{set_name}` has no 2D element edges for species_outflow")));
            }
            for ed in e_list {
                edges.insert(ed);
            }
        }
    }
    Ok(OutflowTargets { faces_3d: faces.into_iter().collect(), edges_2d: edges.into_iter().collect() })
}

/// Assemble upwinded open advective outflow `∫ max(v · n, 0) N_a N_b dΓ` into `a_mat` and return
/// nodal elution flux weights `w_a = ∫ max(v · n, 0) N_a dΓ` so `dot(w, c)` is the instantaneous
/// eluted flux leaving the domain.
#[allow(clippy::too_many_arguments)]
fn add_outflow_boundary(
    model: &Model,
    mesh: &ElectricMesh,
    transport_layout: &DofLayout,
    targets: &OutflowTargets,
    phi: &[f64],
    sp: &Species,
    electroosmotic: bool,
    nodal_alpha: Option<&[f64]>,
    a_mat: &mut Csr<f64>,
) -> Result<Vec<f64>> {
    let n_nodes = mesh.labels.len();
    let mut flux_w = vec![0.0; n_nodes];
    if targets.is_empty() {
        return Ok(flux_w);
    }
    let elem_centroid = |el: &Elem| -> [f64; 3] {
        let count = el.xyz.len().max(1) as f64;
        let mut c = [0.0; 3];
        for p in &el.xyz {
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
        }
        c.map(|v| v / count)
    };
    if mesh.dim == 3 {
        for &fc in &targets.faces_3d {
            let Ok(ei) = mesh.elements.binary_search_by_key(&fc.element, |e| e.label) else { continue };
            let Some(el) = mesh.elements.get(ei) else { continue };
            let el_phi: Vec<f64> = el.nodes.iter().map(|&i| phi.get(i).copied().unwrap_or(0.0)).collect();
            let e_el = el.kernel()?.mean_electric_field(&el_phi).map_err(|err| Error::element(el.label, err))?;
            let e_mag = (e_el[0] * e_el[0] + e_el[1] * e_el[1] + e_el[2] * e_el[2]).sqrt();
            let mu_base = sp.mobility.evaluate(e_mag);
            let eof = if electroosmotic { el.eof_mobility } else { 0.0 };
            let labels = model.face_nodes(fc).ok_or_else(|| Error::Invalid(format!("outflow face {}:{} is missing", fc.element, fc.face)))?;
            let idx: Vec<usize> = labels.iter().map(|l| mesh.node_of("species_outflow", *l)).collect::<Result<_>>()?;
            let xyz: Vec<[f64; 3]> = idx.iter().filter_map(|&i| mesh.xyz.get(i).copied()).collect();
            let vel: Vec<[f64; 3]> = idx
                .iter()
                .map(|&i| {
                    let a = nodal_alpha.and_then(|v| v.get(i).copied()).unwrap_or(1.0);
                    let mu = mu_base * a + eof;
                    [mu * e_el[0], mu * e_el[1], mu * e_el[2]]
                })
                .collect();
            let (b_mat, fw) = outflow_face_matrix(&xyz, &vel, elem_centroid(el)).map_err(|err| Error::element(fc.element, err))?;
            add_block(a_mat, transport_layout, &idx, DofSet::CONCENTRATION, &b_mat.data)?;
            for (&i, &w) in idx.iter().zip(&fw) {
                if let Some(slot) = flux_w.get_mut(i) {
                    *slot += w;
                }
            }
        }
    } else {
        for &ed in &targets.edges_2d {
            let Ok(ei) = mesh.elements.binary_search_by_key(&ed.element, |e| e.label) else { continue };
            let Some(el) = mesh.elements.get(ei) else { continue };
            let el_phi: Vec<f64> = el.nodes.iter().map(|&i| phi.get(i).copied().unwrap_or(0.0)).collect();
            let e_el = el.kernel()?.mean_electric_field(&el_phi).map_err(|err| Error::element(el.label, err))?;
            let e_mag = (e_el[0] * e_el[0] + e_el[1] * e_el[1] + e_el[2] * e_el[2]).sqrt();
            let mu_base = sp.mobility.evaluate(e_mag);
            let eof = if electroosmotic { el.eof_mobility } else { 0.0 };
            let labels = model.edge_nodes(ed).ok_or_else(|| Error::Invalid(format!("outflow edge {}:{} is missing", ed.element, ed.edge)))?;
            let idx: Vec<usize> = labels.iter().map(|l| mesh.node_of("species_outflow", *l)).collect::<Result<_>>()?;
            let xyz: Vec<[f64; 3]> = idx.iter().filter_map(|&i| mesh.xyz.get(i).copied()).collect();
            let vel: Vec<[f64; 3]> = idx
                .iter()
                .map(|&i| {
                    let a = nodal_alpha.and_then(|v| v.get(i).copied()).unwrap_or(1.0);
                    let mu = mu_base * a + eof;
                    [mu * e_el[0], mu * e_el[1], mu * e_el[2]]
                })
                .collect();
            let (b_mat, fw) = outflow_edge_matrix(&xyz, &vel, el.thickness, elem_centroid(el)).map_err(|err| Error::element(ed.element, err))?;
            add_block(a_mat, transport_layout, &idx, DofSet::CONCENTRATION, &b_mat.data)?;
            for (&i, &w) in idx.iter().zip(&fw) {
                if let Some(slot) = flux_w.get_mut(i) {
                    *slot += w;
                }
            }
        }
    }
    Ok(flux_w)
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn build_species_result(
    name: String,
    frames: Vec<Vec<f64>>,
    eluted_flux_history: Vec<f64>,
    total_eluted: f64,
    gmres_iterations: usize,
    xyz: &[[f64; 3]],
    weights: &[f64],
) -> SpeciesResult {
    let mut mass_history = Vec::with_capacity(frames.len());
    let mut centroid_history = Vec::with_capacity(frames.len());
    let mut spread_history = Vec::with_capacity(frames.len());
    for f in &frames {
        let (m, ctr, spr) = band_moments(f, xyz, weights);
        mass_history.push(m);
        centroid_history.push(ctr);
        spread_history.push(spr);
    }
    let last = frames.last().map(Vec::as_slice).unwrap_or_default();
    let (peak_idx, peak_concentration) =
        last.iter().enumerate().fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
    let peak_position = xyz.get(peak_idx).copied().unwrap_or([0.0; 3]);
    let peak_concentration = if peak_concentration.is_finite() { peak_concentration } else { 0.0 };
    SpeciesResult {
        name,
        frames,
        mass_history,
        centroid_history,
        spread_history,
        peak_position,
        peak_concentration,
        gmres_iterations,
        eluted_flux_history,
        total_eluted,
    }
}

fn frame_schedule(ep: &Electrophoresis, n_nodes: usize) -> (usize, f64, f64, Vec<usize>, Vec<f64>) {
    if let Some(tr) = ep.transient {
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
    }
}

/// Solve an [`Procedure::Electrophoresis`] step (Tier 1 dilute or Tier 2 electroneutral /
/// buffer-equilibrium, steady or transient).
pub fn solve_electrophoresis(model: &Model, step: Option<&str>, limits: &Limits) -> Result<ElectrophoresisResult> {
    let resolved = model.resolve()?;
    let step = find_step(model, step, "electrophoresis", |p| matches!(p, Procedure::Electrophoresis(_)))?;
    let Procedure::Electrophoresis(ep) = &step.procedure else {
        return Err(Error::Internal("expected electrophoresis procedure".into()));
    };
    let require_electric = matches!(
        ep.coupling,
        CouplingMode::Dilute
            | CouplingMode::Electroneutral { background_conductivity: true, .. }
            | CouplingMode::BufferEquilibrium { background_conductivity: true, .. }
    );
    let mesh = ElectricMesh::new(model, &resolved, limits.max_dofs, require_electric)?;
    let warnings: Vec<String> = resolved.warnings.iter().map(ToString::to_string).collect();

    if !matches!(ep.coupling, CouplingMode::Dilute) {
        return solve_electrophoresis_coupled(model, &resolved, &mesh, step, ep, limits, warnings);
    }

    // Tier 1: solve static ohmic electric conduction once for φ, E, J, and Joule heating.
    let (electric, graph) = solve_electric_on(model, &resolved, &mesh, step, limits, &warnings)?;
    let weights = mesh.nodal_weights()?;
    let n_nodes = mesh.labels.len();
    let transport_layout = DofLayout::uniform(mesh.labels.iter().copied(), DofSet::CONCENTRATION);
    let (n_increments, dt, theta, frame_indices, times) = frame_schedule(ep, n_nodes);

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
        // Open advective outflow BCs (upwinded max(v · n, 0) on boundary faces/edges).
        let outflow_targets = collect_outflow_targets(model, &resolved, &mesh, step, &sp.name)?;
        let outflow_w =
            add_outflow_boundary(model, &mesh, &transport_layout, &outflow_targets, &electric.potential, sp, ep.electroosmotic, None, &mut a_mat)?;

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
        let mut total_eluted = 0.0;
        let mut eluted_flux_history = Vec::with_capacity(frame_indices.len());
        let frames: Vec<Vec<f64>> = if ep.transient.is_none() {
            // Steady state: A c = f.
            if prescribed.iter().all(Option::is_none) && outflow_targets.is_empty() {
                return Err(Error::Singular(format!(
                    "steady electrophoresis of species `{}` needs at least one concentration or species_outflow boundary condition (or set `transient`)",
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
            eluted_flux_history.push(dot_slice(&outflow_w, &c_sol));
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
            let mut flux_prev = dot_slice(&outflow_w, &c);
            if frame_indices.first() == Some(&0) {
                recorded.push(c.clone());
                eluted_flux_history.push(flux_prev);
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
                let flux_next = dot_slice(&outflow_w, &c);
                total_eluted += dt * (theta * flux_next + (1.0 - theta) * flux_prev);
                flux_prev = flux_next;

                if frame_indices.get(next_frame) == Some(&step_k) {
                    recorded.push(c.clone());
                    eluted_flux_history.push(flux_next);
                    next_frame += 1;
                }
            }
            recorded
        };

        species_results.push(build_species_result(sp.name.clone(), frames, eluted_flux_history, total_eluted, total_iters, &mesh.xyz, &weights));
    }

    Ok(ElectrophoresisResult {
        step: step.name.clone(),
        nodes: mesh.labels,
        electric,
        times,
        species: species_results,
        warnings,
        potential_frames: Vec::new(),
        conductivity_frames: Vec::new(),
        ph_frames: Vec::new(),
        picard_iterations: 0,
    })
}

/// Tier 2 coupled electroneutral Nernst–Planck and weak-acid/weak-base buffer-equilibrium solver
/// (Saville & Palusinski 1986; Bercovici, Lele & Santiago 2009; Newman & Thomas-Alyea 2004).
fn solve_electrophoresis_coupled(
    model: &Model,
    resolved: &Resolved,
    mesh: &ElectricMesh,
    step: &Step,
    ep: &Electrophoresis,
    limits: &Limits,
    mut warnings: Vec<String>,
) -> Result<ElectrophoresisResult> {
    let n_nodes = mesh.labels.len();
    let n_species = ep.species.len();
    let graph = mesh.graph();
    let weights = mesh.nodal_weights()?;
    let transport_layout = DofLayout::uniform(mesh.labels.iter().copied(), DofSet::CONCENTRATION);
    let (n_increments, dt, theta, frame_indices, times) = frame_schedule(ep, n_nodes);

    let (counter_ion_idx, buffer_eq, diffusion_potential, use_bg_sigma) = match &ep.coupling {
        CouplingMode::Electroneutral { counter_ion, diffusion_potential, background_conductivity } => {
            let ci = counter_ion.as_deref().and_then(|name| ep.species.iter().position(|s| s.name == name));
            (ci, false, *diffusion_potential, *background_conductivity)
        }
        CouplingMode::BufferEquilibrium { diffusion_potential, background_conductivity } => {
            (None, true, *diffusion_potential, *background_conductivity)
        }
        CouplingMode::Dilute => return Err(Error::Internal("coupled solver invoked for dilute mode".into())),
    };

    // Nodal background conductivity (volume-averaged from material.electric when requested).
    let mut bg_sigma = vec![0.0; n_nodes];
    if use_bg_sigma {
        let mut w_bg = vec![0.0; n_nodes];
        for el in &mesh.elements {
            let s_iso = (el.conductivity[0] + el.conductivity[1] + el.conductivity[2]) / 3.0;
            for &ni in &el.nodes {
                if let (Some(bs), Some(ws)) = (bg_sigma.get_mut(ni), w_bg.get_mut(ni)) {
                    *bs += s_iso;
                    *ws += 1.0;
                }
            }
        }
        for (bs, &ws) in bg_sigma.iter_mut().zip(&w_bg) {
            if ws > 0.0 {
                *bs /= ws;
            }
        }
    }

    // Electric boundary conditions, current density loads, ordering, and reduction (built once).
    let mut f_curr = vec![0.0; mesh.layout.dofs()];
    for name in &step.loads {
        let Some(load) = model.load(name) else { continue };
        if let Load::CurrentDensity { set, density } = load {
            add_boundary_flux(model, resolved, mesh, name, set, *density, &mut f_curr)?;
        }
    }
    let mut electric_prescribed = vec![None; mesh.layout.dofs()];
    let mut electrode_sets: Vec<(String, f64, Vec<usize>)> = Vec::new();
    for name in &step.boundary_conditions {
        let bc = model.boundary_condition(name).ok_or_else(|| Error::Invalid(format!("boundary condition `{name}` is missing")))?;
        let Some(v) = bc.value(ELECTRIC_POTENTIAL_DOF) else { continue };
        let mut nodes = Vec::new();
        for &label in resolved.target_nodes(bc.target()) {
            let Some(n) = mesh.layout.node(label) else { continue };
            hold(electric_prescribed.get_mut(n), v, |old| {
                format!("node {label} is held at both {old} V and {v} V (boundary condition `{name}` and another)")
            })?;
            nodes.push(n);
        }
        electrode_sets.push((name.clone(), v, nodes));
    }
    let order = fill_reducing_order(&mesh.xyz, &graph.adjacency);
    let budget = Budget { max_bytes: limits.max_factor_entries.saturating_mul(8), pattern_entries: graph.entries(&mesh.layout), matrices: 1 };
    let fixed_copy = electric_prescribed.clone();
    let eqs_phi = Reduction::new(&mesh.layout, std::iter::empty(), &order, &[], |_| Ok(fixed_copy), budget)?;
    let free_phi = eqs_phi.neq();

    // Per-species BCs, loads, outflow targets, and initial concentrations.
    let mut sp_prescribed: Vec<Vec<Option<f64>>> = Vec::with_capacity(n_species);
    let mut sp_bc_amps: Vec<Vec<(usize, &fieldcraft_model::Amplitude, f64)>> = Vec::with_capacity(n_species);
    let mut sp_base_flux: Vec<Vec<f64>> = Vec::with_capacity(n_species);
    let mut sp_scaled_flux: Vec<Vec<(&fieldcraft_model::Amplitude, Vec<f64>)>> = Vec::with_capacity(n_species);
    let mut sp_outflow: Vec<OutflowTargets> = Vec::with_capacity(n_species);
    let mut c_cur: Vec<Vec<f64>> = Vec::with_capacity(n_species);

    for sp in &ep.species {
        let mut prescribed = vec![None; n_nodes];
        let mut bc_amplitudes = Vec::new();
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
        let mut base_flux = vec![0.0; n_nodes];
        let mut scaled_fluxes = Vec::new();
        for name in &step.loads {
            let Some(load) = model.load(name) else { continue };
            let Load::SpeciesFlux { set, species, flux } = load else { continue };
            if species != &sp.name {
                continue;
            }
            if let Some(amp) = model.amplitude_of_load(name) {
                let mut v = vec![0.0; n_nodes];
                add_boundary_flux(model, resolved, mesh, name, set, *flux, &mut v)?;
                scaled_fluxes.push((amp, v));
            } else {
                add_boundary_flux(model, resolved, mesh, name, set, *flux, &mut base_flux)?;
            }
        }
        let outflow = collect_outflow_targets(model, resolved, mesh, step, &sp.name)?;
        let set_nodes: BTreeSet<u32> = match &sp.initial {
            InitialConcentration::Set { set, .. } => resolved.sets.get(set).map(|s| s.nodes.iter().copied().collect()).unwrap_or_default(),
            _ => BTreeSet::new(),
        };
        let mut c0: Vec<f64> = mesh.labels.iter().zip(&mesh.xyz).map(|(label, &x)| sp.initial.evaluate(x, set_nodes.contains(label))).collect();
        for &(idx, amp, base) in &bc_amplitudes {
            if let Some(slot) = c0.get_mut(idx) {
                *slot = base * amp.value(0.0);
            }
        }
        for (ci, &p) in c0.iter_mut().zip(&prescribed) {
            if let Some(v) = p {
                *ci = v;
            }
        }
        sp_prescribed.push(prescribed);
        sp_bc_amps.push(bc_amplitudes);
        sp_base_flux.push(base_flux);
        sp_scaled_flux.push(scaled_fluxes);
        sp_outflow.push(outflow);
        c_cur.push(c0);
    }

    let mut ph_cur = vec![7.0; n_nodes];
    let mut nodal_e_mag = vec![0.0; n_nodes];
    let mut nodal_sigma = vec![MIN_IONIC_CONDUCTIVITY; n_nodes];
    let mut nodal_alpha: Vec<Vec<f64>> = vec![vec![1.0; n_nodes]; n_species];
    let mut nodal_z_eff: Vec<Vec<f64>> = ep.species.iter().map(|sp| vec![sp.valence; n_nodes]).collect();

    // Helper: enforce local electroneutrality / acid–base pH equilibrium and update conductivity.
    let update_chemistry =
        |c_all: &mut [Vec<f64>], ph: &mut [f64], e_mag: &[f64], sigma_out: &mut [f64], alpha_out: &mut [Vec<f64>], z_eff_out: &mut [Vec<f64>]| {
            let mut ph_buf: Vec<(f64, fieldcraft_model::AcidBase, f64)> = Vec::with_capacity(n_species);
            for n in 0..n_nodes {
                if let Some(ci_idx) = counter_ion_idx {
                    let z_ci = ep.species.get(ci_idx).map_or(1.0, |s| s.valence);
                    let mut other_charge = 0.0;
                    for (s, sp) in ep.species.iter().enumerate() {
                        if s == ci_idx {
                            continue;
                        }
                        let c_val = c_all.get(s).and_then(|v| v.get(n)).copied().unwrap_or(0.0).max(0.0);
                        other_charge += sp.valence * c_val;
                    }
                    let c_ci = (-other_charge / z_ci).max(0.0);
                    if let Some(slot) = c_all.get_mut(ci_idx).and_then(|v| v.get_mut(n)) {
                        *slot = c_ci;
                    }
                }
                let ph_n = if buffer_eq {
                    ph_buf.clear();
                    for (s, sp) in ep.species.iter().enumerate() {
                        let c_val = c_all.get(s).and_then(|v| v.get(n)).copied().unwrap_or(0.0).max(0.0);
                        ph_buf.push((sp.valence, sp.acid_base, c_val));
                    }
                    let guess = ph.get(n).copied().unwrap_or(7.0);
                    let solved = solve_local_ph(&ph_buf, guess);
                    if let Some(slot) = ph.get_mut(n) {
                        *slot = solved;
                    }
                    solved
                } else {
                    7.0
                };

                let em = e_mag.get(n).copied().unwrap_or(0.0);
                let mut sig = bg_sigma.get(n).copied().unwrap_or(0.0);
                for (s, sp) in ep.species.iter().enumerate() {
                    let a = if buffer_eq { sp.acid_base.ionized_fraction(ph_n) } else { 1.0 };
                    let ze = sp.valence * a;
                    if let Some(slot) = alpha_out.get_mut(s).and_then(|v| v.get_mut(n)) {
                        *slot = a;
                    }
                    if let Some(slot) = z_eff_out.get_mut(s).and_then(|v| v.get_mut(n)) {
                        *slot = ze;
                    }
                    let c_val = c_all.get(s).and_then(|v| v.get(n)).copied().unwrap_or(0.0).max(0.0);
                    let mu_eff = sp.mobility.evaluate(em) * a;
                    // z_eff and mu_eff share sign for anions and cations, so z_eff * mu_eff >= 0.
                    sig += FARADAY * (ze * mu_eff).abs() * c_val;
                }
                if buffer_eq {
                    let (h, oh) = water_ions(ph_n);
                    sig += FARADAY * (H_PLUS_MOBILITY * h + OH_MINUS_MOBILITY.abs() * oh);
                }
                if let Some(slot) = sigma_out.get_mut(n) {
                    *slot = sig.max(MIN_IONIC_CONDUCTIVITY);
                }
            }
        };

    // Helper: solve variable-conductivity electric conduction + optional diffusion current RHS.
    let solve_phi = |sigma: &[f64], c_all: &[Vec<f64>], z_eff: &[Vec<f64>], ph: &[f64]| -> Result<(Vec<f64>, Csr<f64>, Vec<f64>, usize)> {
        let mut k = graph.zero_matrix(&mesh.layout);
        let mut f = f_curr.clone();
        let (h_nodal, oh_nodal): (Vec<f64>, Vec<f64>) =
            if buffer_eq && diffusion_potential { ph.iter().map(|&p| water_ions(p)).unzip() } else { (Vec::new(), Vec::new()) };
        let ones_pos = [1.0; 20];
        let ones_neg = [-1.0; 20];

        for el in &mesh.elements {
            let kernel = el.kernel()?;
            let el_sigma: Vec<f64> = el.nodes.iter().map(|&i| sigma.get(i).copied().unwrap_or(MIN_IONIC_CONDUCTIVITY)).collect();
            let ke = kernel.conduction_nodal(&el_sigma).map_err(|err| Error::element(el.label, err))?;
            add_block(&mut k, &mesh.layout, &el.nodes, DofSet::ELECTRIC_POTENTIAL, &ke.data)?;

            if diffusion_potential {
                for (s, sp) in ep.species.iter().enumerate() {
                    if sp.valence == 0.0 {
                        continue;
                    }
                    let el_z: Vec<f64> = el.nodes.iter().map(|&i| z_eff.get(s).and_then(|v| v.get(i)).copied().unwrap_or(0.0)).collect();
                    let el_c: Vec<f64> = el.nodes.iter().map(|&i| c_all.get(s).and_then(|v| v.get(i)).copied().unwrap_or(0.0)).collect();
                    let df = kernel.diffusion_current_rhs(FARADAY * sp.diffusivity, &el_z, &el_c).map_err(|err| Error::element(el.label, err))?;
                    for (&ni, &val) in el.nodes.iter().zip(&df) {
                        if let Some(slot) = f.get_mut(ni) {
                            *slot += val;
                        }
                    }
                }
                if buffer_eq {
                    let en = el.nodes.len();
                    let el_h: Vec<f64> = el.nodes.iter().map(|&i| h_nodal.get(i).copied().unwrap_or(0.0)).collect();
                    let el_oh: Vec<f64> = el.nodes.iter().map(|&i| oh_nodal.get(i).copied().unwrap_or(0.0)).collect();
                    let zp = ones_pos.get(..en).unwrap_or_default();
                    let zn = ones_neg.get(..en).unwrap_or_default();
                    let df_h = kernel.diffusion_current_rhs(FARADAY * H_PLUS_DIFFUSIVITY, zp, &el_h).map_err(|err| Error::element(el.label, err))?;
                    let df_oh =
                        kernel.diffusion_current_rhs(FARADAY * OH_MINUS_DIFFUSIVITY, zn, &el_oh).map_err(|err| Error::element(el.label, err))?;
                    for ((&ni, &vh), &voh) in el.nodes.iter().zip(&df_h).zip(&df_oh) {
                        if let Some(slot) = f.get_mut(ni) {
                            *slot += vh + voh;
                        }
                    }
                }
            }
        }

        let (phi, factor_entries) = if free_phi == 0 {
            (electric_prescribed.iter().map(|v| v.unwrap_or(0.0)).collect(), 0)
        } else {
            let [kff] = eqs_phi.reduce([&k])?;
            let chol = Factor::new(&UpperColumns::from_symmetric(&kff), limits.max_factor_entries).map_err(|e| match e {
                FactorError::TooLarge { entries, limit } => Error::factor_limit(entries, limit),
                FactorError::OutOfMemory { entries } => Error::Limit(format!("not enough memory for electric factorization ({entries} entries)")),
                FactorError::Internal(what) => Error::Internal(what),
                FactorError::Cancelled => Error::Model(fieldcraft_model::Error::Cancelled),
                FactorError::NotPositiveDefinite { column } | FactorError::Singular { column } => {
                    let node = eqs_phi.eq_dof.get(column).and_then(|d| mesh.layout.locate(*d)).map(|(slot, _)| slot);
                    let label = node.and_then(|n| mesh.labels.get(n)).copied().unwrap_or(0);
                    Error::Singular(format!(
                        "the electric potential is undetermined at node {label}: prescribe an electric_potential boundary condition on its part of the model"
                    ))
                }
            })?;
            let entries = chol.entries();
            drop(kff);
            let mut q = eqs_phi.rhs(&f, &k);
            chol.solve(&mut q)?;
            let phi = eqs_phi.expand(&q, true);
            if phi.iter().any(|v| !v.is_finite()) {
                return Err(Error::Singular("coupled electric potential solution is not finite".into()));
            }
            (phi, entries)
        };
        Ok((phi, k, f, factor_entries))
    };

    // Helper: update nodal |E| from φ (for field-dependent gel mobility evaluation).
    let update_nodal_e_mag = |phi: &[f64], e_mag_out: &mut [f64]| -> Result<()> {
        let mut sum = vec![0.0; n_nodes];
        let mut cnt = vec![0.0; n_nodes];
        for el in &mesh.elements {
            let el_phi: Vec<f64> = el.nodes.iter().map(|&i| phi.get(i).copied().unwrap_or(0.0)).collect();
            let e = el.kernel()?.mean_electric_field(&el_phi).map_err(|err| Error::element(el.label, err))?;
            let em = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
            for &ni in &el.nodes {
                if let (Some(s), Some(c)) = (sum.get_mut(ni), cnt.get_mut(ni)) {
                    *s += em;
                    *c += 1.0;
                }
            }
        }
        for ((dst, &s), &c) in e_mag_out.iter_mut().zip(&sum).zip(&cnt) {
            *dst = if c > 0.0 { s / c } else { 0.0 };
        }
        Ok(())
    };

    // Helper: assemble (M, A, outflow_weights) for one species at given φ and α.
    let assemble_species = |s: usize, phi: &[f64], alpha: Option<&[f64]>| -> Result<(Csr<f64>, Csr<f64>, Vec<f64>)> {
        let sp = ep.species.get(s).ok_or_else(|| Error::Internal("species index out of range".into()))?;
        let (mut m_mat, mut a_mat) = (graph.zero_matrix(&transport_layout), graph.zero_matrix(&transport_layout));
        for e in &mesh.elements {
            let el_phi: Vec<f64> = e.nodes.iter().map(|&i| phi.get(i).copied().unwrap_or(0.0)).collect();
            let el_alpha: Option<Vec<f64>> = alpha.map(|a| e.nodes.iter().map(|&i| a.get(i).copied().unwrap_or(1.0)).collect());
            let eof = if ep.electroosmotic { e.eof_mobility } else { 0.0 };
            let (me, ae) = e
                .kernel()?
                .advection_diffusion_supg_with_alpha(sp.diffusivity, &el_phi, el_alpha.as_deref(), |em| sp.mobility.evaluate(em), eof)
                .map_err(|err| Error::element(e.label, err))?;
            add_block(&mut m_mat, &transport_layout, &e.nodes, DofSet::CONCENTRATION, &me.data)?;
            add_block(&mut a_mat, &transport_layout, &e.nodes, DofSet::CONCENTRATION, &ae.data)?;
        }
        let targets = sp_outflow.get(s).ok_or_else(|| Error::Internal("outflow targets out of range".into()))?;
        let fw = add_outflow_boundary(model, mesh, &transport_layout, targets, phi, sp, ep.electroosmotic, alpha, &mut a_mat)?;
        Ok((m_mat, a_mat, fw))
    };

    // Initial coupled electric state at t = 0.
    update_chemistry(&mut c_cur, &mut ph_cur, &nodal_e_mag, &mut nodal_sigma, &mut nodal_alpha, &mut nodal_z_eff);
    let (phi_init, _, _, _) = solve_phi(&nodal_sigma, &c_cur, &nodal_z_eff, &ph_cur)?;
    update_nodal_e_mag(&phi_init, &mut nodal_e_mag)?;
    update_chemistry(&mut c_cur, &mut ph_cur, &nodal_e_mag, &mut nodal_sigma, &mut nodal_alpha, &mut nodal_z_eff);
    let (mut phi_cur, mut last_k, mut last_f, mut last_factor_entries) = solve_phi(&nodal_sigma, &c_cur, &nodal_z_eff, &ph_cur)?;

    let gmres_opts = GmresOptions::default();
    let mut total_gmres = vec![0usize; n_species];
    let mut total_eluted = vec![0.0; n_species];
    let mut total_picard = 0usize;
    let mut nonconverged_steps = 0usize;
    let mut sp_frames: Vec<Vec<Vec<f64>>> = vec![Vec::with_capacity(frame_indices.len()); n_species];
    let mut sp_eluted_hist: Vec<Vec<f64>> = vec![Vec::with_capacity(frame_indices.len()); n_species];
    let mut potential_frames: Vec<Vec<f64>> = Vec::with_capacity(frame_indices.len());
    let mut conductivity_frames: Vec<Vec<f64>> = Vec::with_capacity(frame_indices.len());
    let mut ph_frames: Vec<Vec<f64>> = if buffer_eq { Vec::with_capacity(frame_indices.len()) } else { Vec::new() };

    if ep.transient.is_none() {
        // Steady coupled solve by Picard iteration.
        let mut converged = false;
        let mut last_outflow_w = vec![vec![0.0; n_nodes]; n_species];
        for iter in 0..ep.nonlinear.max_iterations {
            fieldcraft_model::progress::check().map_err(Error::Model)?;
            total_picard += 1;
            let phi_old = phi_cur.clone();
            let c_old = c_cur.clone();
            let mut max_dc = 0.0f64;

            for s in 0..n_species {
                if counter_ion_idx == Some(s) {
                    continue;
                }
                let sp = ep.species.get(s).ok_or_else(|| Error::Internal("species index".into()))?;
                let prescribed = sp_prescribed.get(s).ok_or_else(|| Error::Internal("prescribed".into()))?;
                let targets = sp_outflow.get(s).ok_or_else(|| Error::Internal("outflow".into()))?;
                if prescribed.iter().all(Option::is_none) && targets.is_empty() {
                    return Err(Error::Singular(format!(
                        "steady electrophoresis of species `{}` needs at least one concentration or species_outflow boundary condition (or set `transient`)",
                        sp.name
                    )));
                }
                let alpha = buffer_eq.then(|| nodal_alpha.get(s).map(Vec::as_slice)).flatten();
                let (_, a_mat, fw) = assemble_species(s, &phi_cur, alpha)?;
                if let Some(slot) = last_outflow_w.get_mut(s) {
                    *slot = fw;
                }
                let free_sys = FreeSystem::build(&a_mat, prescribed);
                let c_new = if free_sys.a_ff.n == 0 {
                    free_sys.expand(&[], prescribed)
                } else {
                    let precond = Preconditioner::ilu0(&free_sys.a_ff)?;
                    let base_f = sp_base_flux.get(s).map(Vec::as_slice).unwrap_or_default();
                    let rhs_f = free_sys.reduced_rhs(&a_mat, base_f, prescribed);
                    let mut x_f: Vec<f64> =
                        free_sys.free_to_node.iter().map(|&i| c_cur.get(s).and_then(|v| v.get(i)).copied().unwrap_or(0.0)).collect();
                    let stats = solve_gmres(&free_sys.a_ff, &precond, &rhs_f, &mut x_f, gmres_opts)?;
                    if let Some(it) = total_gmres.get_mut(s) {
                        *it += stats.iterations;
                    }
                    free_sys.expand(&x_f, prescribed)
                };
                let omega = if iter == 0 { 1.0 } else { ep.nonlinear.relaxation };
                let scale = c_new.iter().map(|v| v.abs()).fold(1.0e-12f64, f64::max);
                if let (Some(dst), Some(prev)) = (c_cur.get_mut(s), c_old.get(s)) {
                    for ((d, &p), &nw) in dst.iter_mut().zip(prev).zip(&c_new) {
                        let upd = (1.0 - omega) * p + omega * nw;
                        let rel = (upd - p).abs() / scale;
                        if rel > max_dc {
                            max_dc = rel;
                        }
                        *d = upd;
                    }
                }
            }
            update_chemistry(&mut c_cur, &mut ph_cur, &nodal_e_mag, &mut nodal_sigma, &mut nodal_alpha, &mut nodal_z_eff);
            let (phi_new, k_new, f_new, fe_new) = solve_phi(&nodal_sigma, &c_cur, &nodal_z_eff, &ph_cur)?;
            let phi_scale = phi_new.iter().map(|v| v.abs()).fold(1.0e-12f64, f64::max);
            let max_dphi = phi_new.iter().zip(&phi_old).map(|(a, b)| (a - b).abs() / phi_scale).fold(0.0f64, f64::max);
            phi_cur = phi_new;
            last_k = k_new;
            last_f = f_new;
            last_factor_entries = fe_new;
            update_nodal_e_mag(&phi_cur, &mut nodal_e_mag)?;
            if max_dc <= ep.nonlinear.tolerance && max_dphi <= ep.nonlinear.tolerance {
                converged = true;
                break;
            }
        }
        if !converged {
            warnings.push(format!(
                "steady coupled electrophoresis reached {} Picard iterations without meeting tolerance {:.2e}",
                ep.nonlinear.max_iterations, ep.nonlinear.tolerance
            ));
        }
        for s in 0..n_species {
            if let Some(frames) = sp_frames.get_mut(s) {
                frames.push(c_cur.get(s).cloned().unwrap_or_default());
            }
            if let (Some(eh), Some(fw), Some(cs)) = (sp_eluted_hist.get_mut(s), last_outflow_w.get(s), c_cur.get(s)) {
                eh.push(dot_slice(fw, cs));
            }
        }
        potential_frames.push(phi_cur.clone());
        conductivity_frames.push(nodal_sigma.clone());
        if buffer_eq {
            ph_frames.push(ph_cur.clone());
        }
    } else {
        // Transient coupled θ-method with Picard iteration per increment.
        // Cache initial A^0 and outflow weights for the (1 - θ) explicit part of step 1.
        let mut prev_a: Vec<Option<Csr<f64>>> = vec![None; n_species];
        let mut prev_flux_out = vec![0.0; n_species];
        for s in 0..n_species {
            if counter_ion_idx == Some(s) {
                continue;
            }
            let alpha = buffer_eq.then(|| nodal_alpha.get(s).map(Vec::as_slice)).flatten();
            let (_, a0, fw0) = assemble_species(s, &phi_cur, alpha)?;
            if let Some(slot) = prev_flux_out.get_mut(s) {
                *slot = dot_slice(&fw0, c_cur.get(s).map(Vec::as_slice).unwrap_or_default());
            }
            if let Some(slot) = prev_a.get_mut(s) {
                *slot = Some(a0);
            }
        }

        let mut next_frame = 0usize;
        if frame_indices.first() == Some(&0) {
            for s in 0..n_species {
                if let Some(frames) = sp_frames.get_mut(s) {
                    frames.push(c_cur.get(s).cloned().unwrap_or_default());
                }
                if let Some(eh) = sp_eluted_hist.get_mut(s) {
                    eh.push(prev_flux_out.get(s).copied().unwrap_or(0.0));
                }
            }
            potential_frames.push(phi_cur.clone());
            conductivity_frames.push(nodal_sigma.clone());
            if buffer_eq {
                ph_frames.push(ph_cur.clone());
            }
            next_frame = 1;
        }

        let mut cur_prescribed = sp_prescribed.clone();
        let mut ac_prev = vec![0.0; n_nodes];
        let mut mc_prev = vec![0.0; n_nodes];

        for step_k in 1..=n_increments {
            fieldcraft_model::progress::check().map_err(Error::Model)?;
            let t_prev = (step_k - 1) as f64 * dt;
            let t_next = step_k as f64 * dt;

            // Evaluate t_next prescribed BCs and explicit (1 - θ) A^n c^n terms once per increment.
            let mut explicit_rhs: Vec<Vec<f64>> = vec![Vec::new(); n_species];
            for s in 0..n_species {
                if counter_ion_idx == Some(s) {
                    continue;
                }
                if let (Some(amps), Some(base_p), Some(cur_p)) = (sp_bc_amps.get(s), sp_prescribed.get(s), cur_prescribed.get_mut(s))
                    && !amps.is_empty()
                {
                    cur_p.clone_from(base_p);
                    for &(idx, amp, base) in amps {
                        if let Some(slot) = cur_p.get_mut(idx) {
                            *slot = Some(base * amp.value(t_next));
                        }
                    }
                }
                let mut rhs_extra = vec![0.0; n_nodes];
                if theta < 1.0
                    && let (Some(Some(a_prev)), Some(c_p)) = (prev_a.get(s), c_cur.get(s))
                {
                    a_prev.mul(c_p, &mut ac_prev);
                    let w_exp = -(1.0 - theta) * dt;
                    for (r, &ac) in rhs_extra.iter_mut().zip(&ac_prev) {
                        *r += w_exp * ac;
                    }
                }
                if let Some(bf) = sp_base_flux.get(s) {
                    for (r, &b) in rhs_extra.iter_mut().zip(bf) {
                        *r += dt * b;
                    }
                }
                if let Some(sf) = sp_scaled_flux.get(s) {
                    for (amp, vec_f) in sf {
                        let scale = dt * (theta * amp.value(t_next) + (1.0 - theta) * amp.value(t_prev));
                        for (r, &vf) in rhs_extra.iter_mut().zip(vec_f) {
                            *r += scale * vf;
                        }
                    }
                }
                if let Some(slot) = explicit_rhs.get_mut(s) {
                    *slot = rhs_extra;
                }
            }

            let c_prev_step = c_cur.clone();
            let mut last_a: Vec<Option<Csr<f64>>> = vec![None; n_species];
            let mut last_fw: Vec<Vec<f64>> = vec![vec![0.0; n_nodes]; n_species];
            let mut step_converged = false;

            for iter in 0..ep.nonlinear.max_iterations {
                fieldcraft_model::progress::check().map_err(Error::Model)?;
                total_picard += 1;
                let phi_old = phi_cur.clone();
                let c_old = c_cur.clone();
                let mut max_dc = 0.0f64;

                for s in 0..n_species {
                    if counter_ion_idx == Some(s) {
                        continue;
                    }
                    let alpha = buffer_eq.then(|| nodal_alpha.get(s).map(Vec::as_slice)).flatten();
                    let (m_mat, a_mat, fw) = assemble_species(s, &phi_cur, alpha)?;
                    // Mass-conserving θ-method: (M^{n+1} + θ Δt A^{n+1}) c^{n+1} = M^{n+1} c^n - (1 - θ) Δt A^n c^n + Δt f.
                    let lhs = m_mat.add_scaled(theta * dt, &a_mat)?;
                    let c_n = c_prev_step.get(s).map(Vec::as_slice).unwrap_or_default();
                    m_mat.mul(c_n, &mut mc_prev);
                    let extra = explicit_rhs.get(s).map(Vec::as_slice).unwrap_or_default();
                    for (m_val, &e_val) in mc_prev.iter_mut().zip(extra) {
                        *m_val += e_val;
                    }
                    let prescribed = cur_prescribed.get(s).map(Vec::as_slice).unwrap_or_default();
                    let free_sys = FreeSystem::build(&lhs, prescribed);
                    let c_new = if free_sys.a_ff.n == 0 {
                        free_sys.expand(&[], prescribed)
                    } else {
                        let precond = Preconditioner::ilu0(&free_sys.a_ff)?;
                        let b_f = free_sys.reduced_rhs(&lhs, &mc_prev, prescribed);
                        let mut x_f: Vec<f64> =
                            free_sys.free_to_node.iter().map(|&i| c_cur.get(s).and_then(|v| v.get(i)).copied().unwrap_or(0.0)).collect();
                        let stats = solve_gmres(&free_sys.a_ff, &precond, &b_f, &mut x_f, gmres_opts)?;
                        if let Some(it) = total_gmres.get_mut(s) {
                            *it += stats.iterations;
                        }
                        free_sys.expand(&x_f, prescribed)
                    };

                    let omega = if iter == 0 { 1.0 } else { ep.nonlinear.relaxation };
                    let scale = c_new.iter().map(|v| v.abs()).fold(1.0e-12f64, f64::max);
                    if let (Some(dst), Some(prev)) = (c_cur.get_mut(s), c_old.get(s)) {
                        for ((d, &p), &nw) in dst.iter_mut().zip(prev).zip(&c_new) {
                            let upd = (1.0 - omega) * p + omega * nw;
                            let rel = (upd - p).abs() / scale;
                            if rel > max_dc {
                                max_dc = rel;
                            }
                            *d = upd;
                        }
                    }
                    if let Some(slot) = last_a.get_mut(s) {
                        *slot = Some(a_mat);
                    }
                    if let Some(slot) = last_fw.get_mut(s) {
                        *slot = fw;
                    }
                }

                update_chemistry(&mut c_cur, &mut ph_cur, &nodal_e_mag, &mut nodal_sigma, &mut nodal_alpha, &mut nodal_z_eff);
                let (phi_new, k_new, f_new, fe_new) = solve_phi(&nodal_sigma, &c_cur, &nodal_z_eff, &ph_cur)?;
                let phi_scale = phi_new.iter().map(|v| v.abs()).fold(1.0e-12f64, f64::max);
                let max_dphi = phi_new.iter().zip(&phi_old).map(|(a, b)| (a - b).abs() / phi_scale).fold(0.0f64, f64::max);
                phi_cur = phi_new;
                last_k = k_new;
                last_f = f_new;
                last_factor_entries = fe_new;
                update_nodal_e_mag(&phi_cur, &mut nodal_e_mag)?;

                if max_dc <= ep.nonlinear.tolerance && max_dphi <= ep.nonlinear.tolerance {
                    step_converged = true;
                    break;
                }
            }

            if !step_converged {
                nonconverged_steps += 1;
            }
            prev_a = last_a;

            // Accumulate eluted mass across outflow boundaries.
            let mut cur_flux_out = vec![0.0; n_species];
            for s in 0..n_species {
                let flux_next = match (last_fw.get(s), c_cur.get(s)) {
                    (Some(fw), Some(cs)) => dot_slice(fw, cs),
                    _ => 0.0,
                };
                let flux_prev = prev_flux_out.get(s).copied().unwrap_or(0.0);
                if let Some(te) = total_eluted.get_mut(s) {
                    *te += dt * (theta * flux_next + (1.0 - theta) * flux_prev);
                }
                if let Some(cf) = cur_flux_out.get_mut(s) {
                    *cf = flux_next;
                }
            }
            prev_flux_out = cur_flux_out;

            if frame_indices.get(next_frame) == Some(&step_k) {
                for s in 0..n_species {
                    if let Some(frames) = sp_frames.get_mut(s) {
                        frames.push(c_cur.get(s).cloned().unwrap_or_default());
                    }
                    if let Some(eh) = sp_eluted_hist.get_mut(s) {
                        eh.push(prev_flux_out.get(s).copied().unwrap_or(0.0));
                    }
                }
                potential_frames.push(phi_cur.clone());
                conductivity_frames.push(nodal_sigma.clone());
                if buffer_eq {
                    ph_frames.push(ph_cur.clone());
                }
                next_frame += 1;
            }
        }
        if nonconverged_steps > 0 {
            warnings.push(format!(
                "{nonconverged_steps} of {n_increments} coupled electrophoresis increments reached {} Picard iterations without meeting tolerance {:.2e}",
                ep.nonlinear.max_iterations, ep.nonlinear.tolerance
            ));
        }
    }

    // Build final ElectricResult from the converged final-frame σ and φ.
    let reaction_current = eqs_phi.reactions(&last_k, &phi_cur, &last_f);
    let electrodes: Vec<ElectrodeCurrent> = electrode_sets
        .into_iter()
        .map(|(name, voltage, nodes)| {
            let current: f64 = nodes.iter().filter_map(|&i| reaction_current.get(i)).sum();
            ElectrodeCurrent { name, voltage, current }
        })
        .collect();
    let mut e_sum = vec![[0.0; 3]; n_nodes];
    let mut j_sum = vec![[0.0; 3]; n_nodes];
    let mut q_sum = vec![0.0; n_nodes];
    let mut w_sum = vec![0.0; n_nodes];
    let mut total_power = 0.0;
    for el in &mesh.elements {
        let el_phi: Vec<f64> = el.nodes.iter().map(|&i| phi_cur.get(i).copied().unwrap_or(0.0)).collect();
        let el_sigma: Vec<f64> = el.nodes.iter().map(|&i| nodal_sigma.get(i).copied().unwrap_or(MIN_IONIC_CONDUCTIVITY)).collect();
        let pts = el.kernel()?.field_and_current_nodal(&el_sigma, &el_phi).map_err(|err| Error::element(el.label, err))?;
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
    let stats = Stats { dofs: mesh.layout.dofs(), equations: free_phi, factor_entries: last_factor_entries, lanczos_vectors: 0 };
    let electric = ElectricResult {
        step: step.name.clone(),
        nodes: mesh.labels.clone(),
        potential: phi_cur,
        electric_field,
        current_density,
        joule_heating,
        reaction_current,
        electrodes,
        total_power,
        stats,
        warnings: warnings.clone(),
    };

    let species_results: Vec<SpeciesResult> = ep
        .species
        .iter()
        .zip(sp_frames)
        .zip(sp_eluted_hist)
        .zip(total_eluted)
        .zip(total_gmres)
        .map(|((((sp, frames), eh), te), gmres)| build_species_result(sp.name.clone(), frames, eh, te, gmres, &mesh.xyz, &weights))
        .collect();

    Ok(ElectrophoresisResult {
        step: step.name.clone(),
        nodes: mesh.labels.clone(),
        electric,
        times,
        species: species_results,
        warnings,
        potential_frames,
        conductivity_frames,
        ph_frames,
        picard_iterations: total_picard,
    })
}
