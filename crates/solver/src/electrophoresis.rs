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

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use fieldcraft_fem::heat::face_film;
use fieldcraft_fem::transport::{
    ElectricPoint, TransportElement, boundary_face_weights, edge_film, edge_film_axisymmetric, edge_weights, edge_weights_axisymmetric,
    outflow_edge_matrix, outflow_edge_matrix_axisymmetric, outflow_face_matrix,
};
use fieldcraft_fem::{DofLayout, DofSet};
use fieldcraft_model::{
    BoundaryCondition, CouplingMode, Detector, DetectorKind, ELECTRIC_POTENTIAL_DOF, Electrophoresis, ElementEdge, ElementFace, ElementKind, FARADAY,
    GelKind, H_PLUS_DIFFUSIVITY, H_PLUS_MOBILITY, InitialConcentration, Load, MobilityLaw, Model, OH_MINUS_DIFFUSIVITY, OH_MINUS_MOBILITY, Procedure,
    Resolved, SectionKind, Species, Step, TEMPERATURE_DOF, ThermalCoupling, TimeIntegrator, solve_local_ph, water_ions,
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
    /// Maximum nodal concentration at the initial frame (t = 0).
    #[serde(default)]
    pub initial_peak_concentration: f64,
    /// Peak concentration enrichment ratio `peak_concentration / initial_peak_concentration` (> 1
    /// indicates isotachophoretic stacking).
    #[serde(default)]
    pub enrichment_factor: f64,
    /// Spatial band compression ratio `σ_0 / σ_final` along the migration axis (> 1 indicates band
    /// focusing/stacking).
    #[serde(default)]
    pub compression_ratio: f64,
    /// Theoretical plate count `N = (||x_final - x_0|| / σ_final)²` (Giddings 1991).
    #[serde(default)]
    pub plate_count: f64,
}

/// Pairwise spatial separation and chromatographic/electrophoretic resolution between two adjacent
/// analyte bands (`R_s = ||x_a - x_b|| / (2 * (σ_a + σ_b))`; Foley & Dorsey 1983; Giddings 1991).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BandResolution {
    pub species_a: String,
    pub species_b: String,
    /// Euclidean separation distance between final centroids, m.
    pub separation: f64,
    /// Dimensionless spatial resolution R_s (≥ 1.5 indicates baseline separation).
    pub resolution: f64,
}

/// Pairwise temporal resolution at a virtual detector (`R_s = |t_R,a - t_R,b| / (2 * (σ_t,a + σ_t,b))`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TemporalResolution {
    pub species_a: String,
    pub species_b: String,
    /// Dimensionless temporal resolution R_s at the detector.
    pub resolution: f64,
}

/// Electropherogram trace of one species at a virtual detector.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DetectorSpeciesTrace {
    pub name: String,
    /// Sampled concentration at each recorded frame time in [`ElectrophoresisResult::times`].
    pub signal: Vec<f64>,
    /// Retention / migration time `t_R = ∫ t S(t) dt / ∫ S(t) dt` (s), when signal is non-zero.
    pub retention_time: Option<f64>,
    /// Temporal standard deviation `σ_t` (s) around `t_R`, when signal is non-zero.
    pub temporal_spread: Option<f64>,
    /// Peak concentration signal observed at the detector.
    pub peak_signal: f64,
    /// Time (s) of the peak signal, when signal is non-zero.
    pub peak_time: Option<f64>,
}

/// Virtual detector (LIF / UV spot, cross-section plane, or boundary set) electropherogram result.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DetectorTrace {
    pub name: String,
    pub species: Vec<DetectorSpeciesTrace>,
    #[serde(default)]
    pub temporal_resolutions: Vec<TemporalResolution>,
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
    /// Adjacent-pair spatial band resolutions `R_s` across localized analyte species at the final frame.
    #[serde(default)]
    pub resolutions: Vec<BandResolution>,
    /// Smallest adjacent-pair spatial resolution `R_s` across localized analyte species (`None` when
    /// fewer than two localized bands exist).
    #[serde(default)]
    pub min_resolution: Option<f64>,
    /// Time-resolved electropherogram traces recorded at configured virtual detectors.
    #[serde(default)]
    pub detectors: Vec<DetectorTrace>,
    /// Nodal temperature `T(x, t)` (K) at each recorded frame when Tier 2c `thermal_coupling` is active.
    #[serde(default)]
    pub temperature_frames: Vec<Vec<f64>>,
    /// Maximum temperature rise `max(T - T_ref)` (K) over the run when `thermal_coupling` is active.
    #[serde(default)]
    pub max_temperature_rise: f64,
}

impl ElectrophoresisResult {
    /// Look up one species result by name.
    pub fn species_by_name(&self, name: &str) -> Option<&SpeciesResult> {
        self.species.iter().find(|s| s.name == name)
    }

    /// Look up one virtual detector trace by name.
    pub fn detector_by_name(&self, name: &str) -> Option<&DetectorTrace> {
        self.detectors.iter().find(|d| d.name == name)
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

    /// Nodal temperature (K) at recorded `frame`, when available (Tier 2c `thermal_coupling`).
    pub fn temperature_at_frame(&self, frame: usize) -> Option<&[f64]> {
        self.temperature_frames.get(frame).map(Vec::as_slice)
    }
}

#[derive(Debug, Clone)]
struct Elem {
    label: u32,
    kind: ElementKind,
    nodes: Vec<usize>,
    xyz: Vec<[f64; 3]>,
    thickness: f64,
    axisymmetric: bool,
    conductivity: [f64; 3],
    eof_mobility: f64,
    thermal_k: [f64; 3],
    thermal_rho_cp: f64,
    gel: Option<GelKind>,
}

impl Elem {
    fn kernel(&self) -> Result<TransportElement<'_>> {
        if self.axisymmetric {
            TransportElement::new_axisymmetric(self.kind, &self.xyz).map_err(|e| Error::element(self.label, e))
        } else {
            TransportElement::new(self.kind, &self.xyz, self.thickness).map_err(|e| Error::element(self.label, e))
        }
    }
}

struct ElectricMesh {
    labels: Vec<u32>,
    xyz: Vec<[f64; 3]>,
    elements: Vec<Elem>,
    layout: DofLayout,
    dim: usize,
    default_thickness: f64,
    axisymmetric: bool,
}

impl ElectricMesh {
    fn new(model: &Model, resolved: &Resolved, max_dofs: usize, require_electric: bool, require_thermal: bool) -> Result<ElectricMesh> {
        let mut raw = Vec::new();
        let mut dim: Option<usize> = None;
        let mut axisymmetric: Option<bool> = None;
        let mut default_thickness = 1.0;
        for (name, section) in model.sections() {
            let (el_dim, thickness, is_axi) = match section.kind {
                SectionKind::Solid {} => (3, 1.0, false),
                SectionKind::PlaneStress { thickness }
                | SectionKind::PlaneStrain { thickness }
                | SectionKind::GeneralizedPlaneStrain { thickness } => (2, thickness, false),
                SectionKind::Axisymmetric { .. } => (2, 1.0, true),
                _ => {
                    return Err(Error::NotSupported(format!(
                        "electric conduction in {} sections (section `{name}`); 2D planar, 2D axisymmetric and 3D solid elements are supported",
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
            if let Some(prev_axi) = axisymmetric {
                if prev_axi != is_axi {
                    return Err(Error::NotSupported(
                        "mixing axisymmetric and non-axisymmetric sections in one electric/electrophoresis step is not supported".into(),
                    ));
                }
            } else {
                axisymmetric = Some(is_axi);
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
            let (thermal_k, thermal_rho_cp) = if require_thermal {
                let k = material
                    .thermal
                    .and_then(|t| t.conductivity)
                    .ok_or_else(|| Error::Invalid(format!("material `{}` has no thermal conductivity for thermal_coupling", section.material)))?
                    .axes();
                let cp = material.thermal.and_then(|t| t.specific_heat).unwrap_or(0.0);
                let rho = material.density.unwrap_or(0.0);
                (k, rho * cp)
            } else {
                ([0.0; 3], 0.0)
            };
            let set = resolved.sets.get(&section.set).ok_or_else(|| Error::Invalid(format!("set `{}` is not resolved", section.set)))?;
            let gel = material.gel;
            for &label in &set.elements {
                let el = model.element(label).ok_or_else(|| Error::Invalid(format!("element {label} is missing")))?;
                raw.push((label, el.kind, el.nodes.clone(), thickness, conductivity, eof, thermal_k, thermal_rho_cp, gel));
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
        let is_axi = axisymmetric.unwrap_or(false);
        let mut elements = Vec::with_capacity(raw.len());
        for (label, kind, nodes, thickness, conductivity, eof_mobility, thermal_k, thermal_rho_cp, gel) in raw {
            let idx: Vec<usize> = nodes.iter().filter_map(|n| layout.node(*n)).collect();
            let el_xyz = idx.iter().filter_map(|i| xyz.get(*i).copied()).collect();
            elements.push(Elem {
                label,
                kind,
                nodes: idx,
                xyz: el_xyz,
                thickness,
                axisymmetric: is_axi,
                conductivity,
                eof_mobility,
                thermal_k,
                thermal_rho_cp,
                gel,
            });
        }
        Ok(ElectricMesh { labels, xyz, elements, layout, dim: dim.unwrap_or(3), default_thickness, axisymmetric: is_axi })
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

    /// Average element `GelKind::conductivity_factor()` at each node (for `IonInMedium` nodal
    /// conductivity evaluation across multi-zone well/gel domains).
    fn nodal_gel_factor(&self) -> Vec<f64> {
        let n = self.labels.len();
        let mut sum = vec![0.0; n];
        let mut cnt = vec![0.0; n];
        for e in &self.elements {
            let f = e.gel.unwrap_or(GelKind::FreeSolution).conductivity_factor();
            for &ni in &e.nodes {
                if let (Some(s), Some(c)) = (sum.get_mut(ni), cnt.get_mut(ni)) {
                    *s += f;
                    *c += 1.0;
                }
            }
        }
        sum.iter().zip(&cnt).map(|(&s, &c)| if c > 0.0 { s / c } else { 1.0 }).collect()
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
            let w = if mesh.axisymmetric { edge_weights_axisymmetric(&xyz) } else { edge_weights(&xyz, thickness) }
                .map_err(|e| Error::element(edge.element, e))?;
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
    let mesh = ElectricMesh::new(model, &resolved, limits.max_dofs, true, false)?;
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
            let mu_base = sp.mobility.evaluate_in_gel(e_mag, el.gel);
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
            let mu_base = sp.mobility.evaluate_in_gel(e_mag, el.gel);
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
            let (b_mat, fw) = if el.axisymmetric {
                outflow_edge_matrix_axisymmetric(&xyz, &vel, elem_centroid(el))
            } else {
                outflow_edge_matrix(&xyz, &vel, el.thickness, elem_centroid(el))
            }
            .map_err(|err| Error::element(ed.element, err))?;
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
    let first = frames.first().map(Vec::as_slice).unwrap_or_default();
    let initial_peak_raw = first.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let initial_peak_concentration = if initial_peak_raw.is_finite() { initial_peak_raw.max(0.0) } else { 0.0 };

    let last = frames.last().map(Vec::as_slice).unwrap_or_default();
    let (peak_idx, peak_concentration) =
        last.iter().enumerate().fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
    let peak_position = xyz.get(peak_idx).copied().unwrap_or([0.0; 3]);
    let peak_concentration = if peak_concentration.is_finite() { peak_concentration } else { 0.0 };

    let enrichment_factor = if initial_peak_concentration > 0.0 { peak_concentration / initial_peak_concentration } else { 1.0 };

    let (c0, c1) = (centroid_history.first().copied().unwrap_or([0.0; 3]), centroid_history.last().copied().unwrap_or([0.0; 3]));
    let disp = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]];
    let travel = (disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]).sqrt();
    let s0 = spread_history.first().copied().unwrap_or([0.0; 3]);
    let s1 = spread_history.last().copied().unwrap_or([0.0; 3]);
    let (sig0, sig1) = if travel > 1.0e-12 {
        let u = [disp[0] / travel, disp[1] / travel, disp[2] / travel];
        let p0 = ((u[0] * s0[0]).powi(2) + (u[1] * s0[1]).powi(2) + (u[2] * s0[2]).powi(2)).sqrt();
        let p1 = ((u[0] * s1[0]).powi(2) + (u[1] * s1[1]).powi(2) + (u[2] * s1[2]).powi(2)).sqrt();
        (p0, p1)
    } else {
        let p0 = (s0[0] * s0[0] + s0[1] * s0[1] + s0[2] * s0[2]).sqrt();
        let p1 = (s1[0] * s1[0] + s1[1] * s1[1] + s1[2] * s1[2]).sqrt();
        (p0, p1)
    };
    let compression_ratio = if sig1 > 0.0 && sig0 > 0.0 { sig0 / sig1 } else { 1.0 };
    let plate_count = if sig1 > 0.0 && travel > 0.0 { (travel / sig1).powi(2) } else { 0.0 };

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
        initial_peak_concentration,
        enrichment_factor,
        compression_ratio,
        plate_count,
    }
}

/// Pairwise spatial resolution R_s = ||x_a - x_b|| / (2 * (σ_a + σ_b)) across adjacent localized
/// analyte bands (sorted along the dominant migration direction).
fn compute_band_resolutions(species: &[SpeciesResult], ep: &Electrophoresis) -> (Vec<BandResolution>, Option<f64>) {
    let mut indices: Vec<usize> = ep
        .species
        .iter()
        .enumerate()
        .filter(|(i, sp)| sp.initial.is_localized() && species.get(*i).and_then(|r| r.mass_history.last()).is_some_and(|&m| m > 1.0e-18))
        .map(|(i, _)| i)
        .collect();
    if indices.len() < 2 {
        return (Vec::new(), None);
    }
    // Dominant migration axis (unit vector of mean displacement across localized bands, fallback X).
    let mut mean_disp = [0.0; 3];
    for &idx in &indices {
        if let Some(sr) = species.get(idx) {
            let c0 = sr.centroid_history.first().copied().unwrap_or([0.0; 3]);
            let c1 = sr.centroid_history.last().copied().unwrap_or([0.0; 3]);
            for k in 0..3 {
                mean_disp[k] += c1[k] - c0[k];
            }
        }
    }
    let norm = (mean_disp[0] * mean_disp[0] + mean_disp[1] * mean_disp[1] + mean_disp[2] * mean_disp[2]).sqrt();
    let axis = if norm > 1.0e-12 { [mean_disp[0] / norm, mean_disp[1] / norm, mean_disp[2] / norm] } else { [1.0, 0.0, 0.0] };
    indices.sort_by(|&a, &b| {
        let proj = |i: usize| {
            let c = species.get(i).and_then(|r| r.centroid_history.last()).copied().unwrap_or([0.0; 3]);
            c[0] * axis[0] + c[1] * axis[1] + c[2] * axis[2]
        };
        proj(a).total_cmp(&proj(b)).then_with(|| a.cmp(&b))
    });

    let mut pairs = Vec::with_capacity(indices.len().saturating_sub(1));
    let mut min_rs = f64::INFINITY;
    for w in indices.windows(2) {
        let (Some(&ia), Some(&ib)) = (w.first(), w.get(1)) else { continue };
        let (Some(sa), Some(sb)) = (species.get(ia), species.get(ib)) else { continue };
        let ca = sa.centroid_history.last().copied().unwrap_or([0.0; 3]);
        let cb = sb.centroid_history.last().copied().unwrap_or([0.0; 3]);
        let d = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
        let sep = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let u = if sep > 1.0e-12 { [d[0] / sep, d[1] / sep, d[2] / sep] } else { axis };
        let sp_a = sa.spread_history.last().copied().unwrap_or([0.0; 3]);
        let sp_b = sb.spread_history.last().copied().unwrap_or([0.0; 3]);
        let sig_a = ((u[0] * sp_a[0]).powi(2) + (u[1] * sp_a[1]).powi(2) + (u[2] * sp_a[2]).powi(2)).sqrt();
        let sig_b = ((u[0] * sp_b[0]).powi(2) + (u[1] * sp_b[1]).powi(2) + (u[2] * sp_b[2]).powi(2)).sqrt();
        let denom = 2.0 * (sig_a + sig_b);
        let rs = if denom > 0.0 { sep / denom } else { 0.0 };
        if rs < min_rs {
            min_rs = rs;
        }
        pairs.push(BandResolution { species_a: sa.name.clone(), species_b: sb.name.clone(), separation: sep, resolution: rs });
    }
    let min_res = if min_rs.is_finite() { Some(min_rs) } else { None };
    (pairs, min_res)
}

/// Deterministic Dijkstra geodesic distance (m) along mesh element edges from every node of `set`.
fn geodesic_distances_from_set(mesh: &ElectricMesh, resolved: &Resolved, set_name: &str) -> Result<Vec<f64>> {
    let rset = resolved.sets.get(set_name).ok_or_else(|| Error::Invalid(format!("initial concentration references unresolved set `{set_name}`")))?;
    let n = mesh.labels.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for el in &mesh.elements {
        for (a_pos, &u) in el.nodes.iter().enumerate() {
            let Some(pu) = mesh.xyz.get(u) else { continue };
            for &v in el.nodes.iter().skip(a_pos + 1) {
                let Some(pv) = mesh.xyz.get(v) else { continue };
                let dx = pv[0] - pu[0];
                let dy = pv[1] - pu[1];
                let dz = pv[2] - pu[2];
                let len = (dx * dx + dy * dy + dz * dz).sqrt();
                if let Some(list) = adj.get_mut(u) {
                    list.push((v, len));
                }
                if let Some(list) = adj.get_mut(v) {
                    list.push((u, len));
                }
            }
        }
    }
    for list in &mut adj {
        list.sort_by_key(|&(v, _)| v);
        list.dedup_by_key(|(v, _)| *v);
    }

    let mut dist = vec![f64::INFINITY; n];
    let mut heap: BinaryHeap<(Reverse<u64>, usize)> = BinaryHeap::new();
    let mut seed_count = 0usize;
    for &label in &rset.nodes {
        if let Some(idx) = mesh.layout.node(label)
            && let Some(slot) = dist.get_mut(idx)
            && *slot > 0.0
        {
            *slot = 0.0;
            heap.push((Reverse(0.0f64.to_bits()), idx));
            seed_count += 1;
        }
    }
    if seed_count == 0 {
        return Err(Error::Invalid(format!("set `{set_name}` has no meshed nodes for geodesic distance initial condition")));
    }

    while let Some((Reverse(d_bits), u)) = heap.pop() {
        let d_u = f64::from_bits(d_bits);
        if d_u > dist.get(u).copied().unwrap_or(f64::INFINITY) {
            continue;
        }
        if let Some(neighbors) = adj.get(u) {
            for &(v, w) in neighbors {
                let cand = d_u + w;
                if let Some(slot) = dist.get_mut(v)
                    && cand < *slot
                {
                    *slot = cand;
                    heap.push((Reverse(cand.to_bits()), v));
                }
            }
        }
    }
    Ok(dist)
}

/// Normalize nodal potential `φ` to `[0, 1]`. Returns `None` if potential is uniform or empty.
fn normalized_potential(phi: &[f64]) -> Option<Vec<f64>> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in phi {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    let span = hi - lo;
    if !(span > 0.0 && span.is_finite()) {
        return None;
    }
    Some(phi.iter().map(|&v| ((v - lo) / span).clamp(0.0, 1.0)).collect())
}

/// Evaluate a species' initial concentration across all mesh nodes, supporting all Cartesian,
/// set-based, geodesic-distance, and normalized-potential distributions.
fn evaluate_species_initial(
    mesh: &ElectricMesh,
    resolved: &Resolved,
    sp: &Species,
    dist_cache: &mut BTreeMap<String, Vec<f64>>,
    phi_norm: Option<&[f64]>,
) -> Result<Vec<f64>> {
    let set_nodes: BTreeSet<u32> = match &sp.initial {
        InitialConcentration::Set { set, .. } => resolved.sets.get(set).map(|s| s.nodes.iter().copied().collect()).unwrap_or_default(),
        _ => BTreeSet::new(),
    };
    let dist_key: Option<&str> = match &sp.initial {
        InitialConcentration::DistanceBand { set, .. } | InitialConcentration::DistanceInterface { set, .. } => Some(set.as_str()),
        _ => None,
    };
    if let Some(key) = dist_key
        && !dist_cache.contains_key(key)
    {
        let d = geodesic_distances_from_set(mesh, resolved, key)?;
        dist_cache.insert(key.to_string(), d);
    }
    if matches!(sp.initial, InitialConcentration::PotentialBand { .. } | InitialConcentration::PotentialInterface { .. }) && phi_norm.is_none() {
        return Err(Error::Invalid(format!(
            "species `{}` uses a potential-referenced initial condition, which requires a non-uniform electric potential difference",
            sp.name
        )));
    }
    let dists = dist_key.and_then(|k| dist_cache.get(k));
    let mut out = Vec::with_capacity(mesh.labels.len());
    for (idx, (label, &x)) in mesh.labels.iter().zip(&mesh.xyz).enumerate() {
        let d = dists.and_then(|v| v.get(idx).copied());
        let p = phi_norm.and_then(|v| v.get(idx).copied());
        out.push(sp.initial.evaluate_with_field(x, set_nodes.contains(label), d, p));
    }
    Ok(out)
}

/// Virtual detector accumulator for time-resolved electropherogram traces and temporal moments.
struct DetectorTracker {
    names: Vec<String>,
    node_sets: Vec<Vec<usize>>,
    species_names: Vec<String>,
    localized: Vec<bool>,
    // Indexed [det][species].
    signals: Vec<Vec<Vec<f64>>>,
    m0: Vec<Vec<f64>>,
    m1: Vec<Vec<f64>>,
    m2: Vec<Vec<f64>>,
    peak_val: Vec<Vec<f64>>,
    peak_time: Vec<Vec<Option<f64>>>,
    prev_val: Vec<Vec<f64>>,
    prev_time: Option<f64>,
}

impl DetectorTracker {
    fn new(detectors: &[Detector], species: &[Species], mesh: &ElectricMesh, resolved: &Resolved, n_frames: usize) -> Result<Self> {
        let mut names = Vec::with_capacity(detectors.len());
        let mut node_sets = Vec::with_capacity(detectors.len());
        for det in detectors {
            let nodes: Vec<usize> = match &det.kind {
                DetectorKind::Point { position } => {
                    let mut best = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    for (i, x) in mesh.xyz.iter().enumerate() {
                        let d2 = (x[0] - position[0]).powi(2) + (x[1] - position[1]).powi(2) + (x[2] - position[2]).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = i;
                        }
                    }
                    vec![best]
                }
                DetectorKind::Set { set } => {
                    let rset =
                        resolved.sets.get(set).ok_or_else(|| Error::Invalid(format!("detector `{}`: set `{set}` is not resolved", det.name)))?;
                    let idxs: Vec<usize> = rset.nodes.iter().filter_map(|l| mesh.layout.node(*l)).collect();
                    if idxs.is_empty() {
                        return Err(Error::Invalid(format!("detector `{}`: set `{set}` has no meshed nodes", det.name)));
                    }
                    idxs
                }
                DetectorKind::Plane { axis, position, half_width } => {
                    let ax = usize::from(*axis);
                    let mut min_c = f64::INFINITY;
                    let mut max_c = f64::NEG_INFINITY;
                    let mut min_d = f64::INFINITY;
                    for x in &mesh.xyz {
                        let c = x.get(ax).copied().unwrap_or(0.0);
                        min_c = min_c.min(c);
                        max_c = max_c.max(c);
                        min_d = min_d.min((c - *position).abs());
                    }
                    let tol = if *half_width > 0.0 { *half_width } else { min_d + 1.0e-6 * (max_c - min_c).max(1.0e-9) };
                    let mut idxs: Vec<usize> = mesh
                        .xyz
                        .iter()
                        .enumerate()
                        .filter(|(_, x)| (x.get(ax).copied().unwrap_or(0.0) - *position).abs() <= tol)
                        .map(|(i, _)| i)
                        .collect();
                    if idxs.is_empty() {
                        let tol2 = min_d + 1.0e-6 * (max_c - min_c).max(1.0e-9);
                        idxs = mesh
                            .xyz
                            .iter()
                            .enumerate()
                            .filter(|(_, x)| (x.get(ax).copied().unwrap_or(0.0) - *position).abs() <= tol2)
                            .map(|(i, _)| i)
                            .collect();
                    }
                    idxs
                }
            };
            names.push(det.name.clone());
            node_sets.push(nodes);
        }
        let nd = names.len();
        let ns = species.len();
        Ok(Self {
            names,
            node_sets,
            species_names: species.iter().map(|s| s.name.clone()).collect(),
            localized: species.iter().map(|s| s.initial.is_localized()).collect(),
            signals: vec![vec![Vec::with_capacity(n_frames); ns]; nd],
            m0: vec![vec![0.0; ns]; nd],
            m1: vec![vec![0.0; ns]; nd],
            m2: vec![vec![0.0; ns]; nd],
            peak_val: vec![vec![0.0; ns]; nd],
            peak_time: vec![vec![None; ns]; nd],
            prev_val: vec![vec![0.0; ns]; nd],
            prev_time: None,
        })
    }

    fn sample_one(nodes: &[usize], c: &[f64]) -> f64 {
        if nodes.is_empty() {
            return 0.0;
        }
        let sum: f64 = nodes.iter().map(|&i| c.get(i).copied().unwrap_or(0.0)).sum();
        sum / nodes.len() as f64
    }

    /// Record a time point for one species (used in Tier 1 where species solve one at a time).
    fn sample_species(&mut self, sp_idx: usize, t: f64, c: &[f64], record_frame: bool, reset_time: bool) {
        if self.names.is_empty() {
            return;
        }
        let t_prev = if reset_time { None } else { self.prev_time };
        for d in 0..self.names.len() {
            let val = self.node_sets.get(d).map_or(0.0, |nodes| Self::sample_one(nodes, c)).max(0.0);
            if let Some(tp) = t_prev {
                let dt = (t - tp).max(0.0);
                let vp = self.prev_val.get(d).and_then(|v| v.get(sp_idx)).copied().unwrap_or(0.0);
                if let Some(s) = self.m0.get_mut(d).and_then(|v| v.get_mut(sp_idx)) {
                    *s += 0.5 * dt * (vp + val);
                }
                if let Some(s) = self.m1.get_mut(d).and_then(|v| v.get_mut(sp_idx)) {
                    *s += 0.5 * dt * (tp * vp + t * val);
                }
                if let Some(s) = self.m2.get_mut(d).and_then(|v| v.get_mut(sp_idx)) {
                    *s += 0.5 * dt * (tp * tp * vp + t * t * val);
                }
            }
            if let Some(slot) = self.prev_val.get_mut(d).and_then(|v| v.get_mut(sp_idx)) {
                *slot = val;
            }
            if let Some(pv) = self.peak_val.get_mut(d).and_then(|v| v.get_mut(sp_idx))
                && val > *pv
            {
                *pv = val;
                if let Some(pt) = self.peak_time.get_mut(d).and_then(|v| v.get_mut(sp_idx)) {
                    *pt = Some(t);
                }
            }
            if record_frame && let Some(sig) = self.signals.get_mut(d).and_then(|v| v.get_mut(sp_idx)) {
                sig.push(val);
            }
        }
        self.prev_time = Some(t);
    }

    /// Record a time point for all species together (used in Tier 2 coupled solves).
    fn sample_all(&mut self, t: f64, c_all: &[Vec<f64>], record_frame: bool) {
        if self.names.is_empty() {
            return;
        }
        let t_prev = self.prev_time;
        for d in 0..self.names.len() {
            let nodes = self.node_sets.get(d).map(Vec::as_slice).unwrap_or_default();
            for s in 0..self.species_names.len() {
                let c = c_all.get(s).map(Vec::as_slice).unwrap_or_default();
                let val = Self::sample_one(nodes, c).max(0.0);
                if let Some(tp) = t_prev {
                    let dt = (t - tp).max(0.0);
                    let vp = self.prev_val.get(d).and_then(|v| v.get(s)).copied().unwrap_or(0.0);
                    if let Some(slot) = self.m0.get_mut(d).and_then(|v| v.get_mut(s)) {
                        *slot += 0.5 * dt * (vp + val);
                    }
                    if let Some(slot) = self.m1.get_mut(d).and_then(|v| v.get_mut(s)) {
                        *slot += 0.5 * dt * (tp * vp + t * val);
                    }
                    if let Some(slot) = self.m2.get_mut(d).and_then(|v| v.get_mut(s)) {
                        *slot += 0.5 * dt * (tp * tp * vp + t * t * val);
                    }
                }
                if let Some(slot) = self.prev_val.get_mut(d).and_then(|v| v.get_mut(s)) {
                    *slot = val;
                }
                if let Some(pv) = self.peak_val.get_mut(d).and_then(|v| v.get_mut(s))
                    && val > *pv
                {
                    *pv = val;
                    if let Some(pt) = self.peak_time.get_mut(d).and_then(|v| v.get_mut(s)) {
                        *pt = Some(t);
                    }
                }
                if record_frame && let Some(sig) = self.signals.get_mut(d).and_then(|v| v.get_mut(s)) {
                    sig.push(val);
                }
            }
        }
        self.prev_time = Some(t);
    }

    fn finish(self) -> Vec<DetectorTrace> {
        let mut out = Vec::with_capacity(self.names.len());
        for (d, name) in self.names.into_iter().enumerate() {
            let mut sp_traces = Vec::with_capacity(self.species_names.len());
            for (s, sp_name) in self.species_names.iter().enumerate() {
                let signal = self.signals.get(d).and_then(|v| v.get(s)).cloned().unwrap_or_default();
                let m0 = self.m0.get(d).and_then(|v| v.get(s)).copied().unwrap_or(0.0);
                let m1 = self.m1.get(d).and_then(|v| v.get(s)).copied().unwrap_or(0.0);
                let m2 = self.m2.get(d).and_then(|v| v.get(s)).copied().unwrap_or(0.0);
                let (retention_time, temporal_spread) = if m0 > 1.0e-18 {
                    let tr = m1 / m0;
                    let var = (m2 / m0 - tr * tr).max(0.0);
                    (Some(tr), Some(var.sqrt()))
                } else {
                    (None, None)
                };
                let peak_signal = self.peak_val.get(d).and_then(|v| v.get(s)).copied().unwrap_or(0.0);
                let peak_time = self.peak_time.get(d).and_then(|v| v.get(s)).copied().flatten();
                sp_traces.push(DetectorSpeciesTrace { name: sp_name.clone(), signal, retention_time, temporal_spread, peak_signal, peak_time });
            }
            // Pairwise temporal resolution across localized bands with valid retention times.
            let mut detected: Vec<usize> = sp_traces
                .iter()
                .enumerate()
                .filter(|&(i, tr)| self.localized.get(i).copied().unwrap_or(false) && tr.retention_time.is_some())
                .map(|(i, _)| i)
                .collect();
            detected.sort_by(|&a, &b| {
                let ta = sp_traces.get(a).and_then(|t| t.retention_time).unwrap_or(0.0);
                let tb = sp_traces.get(b).and_then(|t| t.retention_time).unwrap_or(0.0);
                ta.total_cmp(&tb).then_with(|| a.cmp(&b))
            });
            let mut temporal_resolutions = Vec::new();
            for w in detected.windows(2) {
                let (Some(&ia), Some(&ib)) = (w.first(), w.get(1)) else { continue };
                let (Some(ta), Some(tb)) = (sp_traces.get(ia), sp_traces.get(ib)) else { continue };
                if let (Some(tra), Some(trb), Some(sa), Some(sb)) = (ta.retention_time, tb.retention_time, ta.temporal_spread, tb.temporal_spread) {
                    let denom = 2.0 * (sa + sb);
                    let rs = if denom > 0.0 { (trb - tra).abs() / denom } else { 0.0 };
                    temporal_resolutions.push(TemporalResolution { species_a: ta.name.clone(), species_b: tb.name.clone(), resolution: rs });
                }
            }
            out.push(DetectorTrace { name, species: sp_traces, temporal_resolutions });
        }
        out
    }
}

/// Pre-factored SPD thermal system for Tier 2c electro-thermal Joule heating coupling.
struct ThermalSystem {
    eqs: Reduction,
    lhs: Csr<f64>,
    rhs_mat: Option<Csr<f64>>,
    factor: Option<Factor>,
    base_rhs: Vec<f64>,
    prescribed: Vec<Option<f64>>,
    transient: bool,
    dt: f64,
    theta: f64,
}

impl ThermalSystem {
    fn build(
        model: &Model,
        resolved: &Resolved,
        mesh: &ElectricMesh,
        graph: &NodeGraph,
        order: &[usize],
        step: &Step,
        tc: ThermalCoupling,
        dt: f64,
        theta: f64,
        is_transient_ep: bool,
        limits: &Limits,
    ) -> Result<Self> {
        let t_layout = DofLayout::uniform(mesh.labels.iter().copied(), DofSet::TEMPERATURE);
        let n_nodes = mesh.labels.len();
        let transient = is_transient_ep && tc.transient_heat && dt > 0.0;
        let mut k_t = graph.zero_matrix(&t_layout);
        let mut c_t = if transient { Some(graph.zero_matrix(&t_layout)) } else { None };
        let mut base_rhs = vec![0.0; n_nodes];

        for el in &mesh.elements {
            let kernel = el.kernel()?;
            let ke = kernel.conduction(el.thermal_k).map_err(|e| Error::element(el.label, e))?;
            add_block(&mut k_t, &t_layout, &el.nodes, DofSet::TEMPERATURE, &ke.data)?;
            // 2.5D top/bottom wall convective cooling on finite-depth 2D planar channels:
            // adds H_ab = ∫ h_tb N_a N_b dA and f_a = ∫ h_tb T_sink N_a dA.
            if mesh.dim == 2 && !mesh.axisymmetric && tc.surface_film > 0.0 {
                let (h_tb, fw_tb) = kernel.planar_surface_convection(tc.surface_film).map_err(|e| Error::element(el.label, e))?;
                add_block(&mut k_t, &t_layout, &el.nodes, DofSet::TEMPERATURE, &h_tb.data)?;
                for (&i, &wi) in el.nodes.iter().zip(&fw_tb) {
                    if let Some(slot) = base_rhs.get_mut(i) {
                        *slot += wi * tc.surface_sink;
                    }
                }
            }
            if let Some(c_mat) = c_t.as_mut() {
                if !(el.thermal_rho_cp > 0.0 && el.thermal_rho_cp.is_finite()) {
                    return Err(Error::Invalid(format!(
                        "element {}: transient thermal_coupling requires positive material density and specific_heat",
                        el.label
                    )));
                }
                let mut me = kernel.mass().map_err(|e| Error::element(el.label, e))?;
                for v in &mut me.data {
                    *v *= el.thermal_rho_cp;
                }
                add_block(c_mat, &t_layout, &el.nodes, DofSet::TEMPERATURE, &me.data)?;
            }
        }

        // Thermal loads: Convection (Robin film + sink RHS), SurfaceFlux, HeatSource.
        for name in &step.loads {
            let Some(load) = model.load(name) else { continue };
            match load {
                Load::Convection { set, film, sink } => {
                    let rset = resolved.sets.get(set).ok_or_else(|| Error::Invalid(format!("load `{name}`: set `{set}` is not resolved")))?;
                    if mesh.dim == 3 {
                        if rset.faces.is_empty() {
                            return Err(Error::Invalid(format!("load `{name}`: set `{set}` has no element faces")));
                        }
                        for fc in &rset.faces {
                            let labels = model
                                .face_nodes(*fc)
                                .ok_or_else(|| Error::Invalid(format!("load `{name}`: element {} face {} is missing", fc.element, fc.face)))?;
                            let idx: Vec<usize> = labels.iter().map(|l| mesh.node_of(&format!("load `{name}`"), *l)).collect::<Result<_>>()?;
                            let xyz: Vec<[f64; 3]> = idx.iter().filter_map(|&i| mesh.xyz.get(i).copied()).collect();
                            let h_mat = face_film(&xyz, *film).map_err(|e| Error::element(fc.element, e))?;
                            add_block(&mut k_t, &t_layout, &idx, DofSet::TEMPERATURE, &h_mat.data)?;
                            let w = boundary_face_weights(&xyz).map_err(|e| Error::element(fc.element, e))?;
                            for (&i, &wi) in idx.iter().zip(&w) {
                                if let Some(slot) = base_rhs.get_mut(i) {
                                    *slot += wi * film * sink;
                                }
                            }
                        }
                    } else {
                        let edges = resolved.planar_edges(set);
                        if edges.is_empty() {
                            return Err(Error::Invalid(format!("load `{name}`: set `{set}` has no 2D boundary edges")));
                        }
                        for ed in &edges {
                            let labels = model
                                .edge_nodes(*ed)
                                .ok_or_else(|| Error::Invalid(format!("load `{name}`: element {} edge {} is missing", ed.element, ed.edge)))?;
                            let idx: Vec<usize> = labels.iter().map(|l| mesh.node_of(&format!("load `{name}`"), *l)).collect::<Result<_>>()?;
                            let xyz: Vec<[f64; 3]> = idx.iter().filter_map(|&i| mesh.xyz.get(i).copied()).collect();
                            let h_mat =
                                if mesh.axisymmetric { edge_film_axisymmetric(&xyz, *film) } else { edge_film(&xyz, mesh.default_thickness, *film) }
                                    .map_err(|e| Error::element(ed.element, e))?;
                            add_block(&mut k_t, &t_layout, &idx, DofSet::TEMPERATURE, &h_mat.data)?;
                            let w = if mesh.axisymmetric { edge_weights_axisymmetric(&xyz) } else { edge_weights(&xyz, mesh.default_thickness) }
                                .map_err(|e| Error::element(ed.element, e))?;
                            for (&i, &wi) in idx.iter().zip(&w) {
                                if let Some(slot) = base_rhs.get_mut(i) {
                                    *slot += wi * film * sink;
                                }
                            }
                        }
                    }
                }
                Load::SurfaceFlux { set, flux } => {
                    add_boundary_flux(model, resolved, mesh, name, set, *flux, &mut base_rhs)?;
                }
                Load::HeatSource { set, power } => {
                    let rset = resolved.sets.get(set).ok_or_else(|| Error::Invalid(format!("load `{name}`: set `{set}` is not resolved")))?;
                    let el_set: BTreeSet<u32> = rset.elements.iter().copied().collect();
                    for el in &mesh.elements {
                        if !el_set.contains(&el.label) {
                            continue;
                        }
                        let w = el.kernel()?.nodal_weights().map_err(|e| Error::element(el.label, e))?;
                        for (&i, &wi) in el.nodes.iter().zip(&w) {
                            if let Some(slot) = base_rhs.get_mut(i) {
                                *slot += wi * power;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Temperature Dirichlet BCs.
        let mut prescribed = vec![None; n_nodes];
        for name in &step.boundary_conditions {
            let Some(bc) = model.boundary_condition(name) else { continue };
            let Some(t_val) = bc.value(TEMPERATURE_DOF) else { continue };
            for &label in resolved.target_nodes(bc.target()) {
                let Some(n) = t_layout.node(label) else { continue };
                hold(prescribed.get_mut(n), t_val, |old| {
                    format!("node {label} is held at both {old} K and {t_val} K (boundary condition `{name}` and another)")
                })?;
            }
        }

        let (lhs, rhs_mat) = if let Some(c_mat) = c_t {
            let l = c_mat.add_scaled(theta * dt, &k_t)?;
            let r = c_mat.add_scaled(-(1.0 - theta) * dt, &k_t)?;
            (l, Some(r))
        } else {
            (k_t, None)
        };

        let budget = Budget { max_bytes: limits.max_factor_entries.saturating_mul(8), pattern_entries: graph.entries(&t_layout), matrices: 1 };
        let fixed_copy = prescribed.clone();
        let eqs = Reduction::new(&t_layout, std::iter::empty(), order, &[], |_| Ok(fixed_copy), budget)?;
        let factor = if eqs.neq() == 0 {
            None
        } else {
            let [kff] = eqs.reduce([&lhs])?;
            let chol = Factor::new(&UpperColumns::from_symmetric(&kff), limits.max_factor_entries).map_err(|e| match e {
                FactorError::TooLarge { entries, limit } => Error::factor_limit(entries, limit),
                FactorError::OutOfMemory { entries } => Error::Limit(format!("not enough memory for thermal factorization ({entries} entries)")),
                FactorError::Internal(what) => Error::Internal(what),
                FactorError::Cancelled => Error::Model(fieldcraft_model::Error::Cancelled),
                FactorError::NotPositiveDefinite { .. } | FactorError::Singular { .. } => {
                    Error::Singular("thermal coupling system is singular: add a temperature BC or convection cooling load".into())
                }
            })?;
            Some(chol)
        };

        Ok(Self { eqs, lhs, rhs_mat, factor, base_rhs, prescribed, transient, dt, theta })
    }

    /// Assemble volumetric Joule heating source `f_q = ∫ N σ |∇φ|² dΩ` across all elements.
    fn joule_rhs(mesh: &ElectricMesh, sigma: &[f64], phi: &[f64]) -> Result<Vec<f64>> {
        let mut f_q = vec![0.0; mesh.labels.len()];
        for el in &mesh.elements {
            let el_sigma: Vec<f64> = el.nodes.iter().map(|&i| sigma.get(i).copied().unwrap_or(0.0)).collect();
            let el_phi: Vec<f64> = el.nodes.iter().map(|&i| phi.get(i).copied().unwrap_or(0.0)).collect();
            let fq_el = el.kernel()?.joule_source_nodal(&el_sigma, &el_phi).map_err(|e| Error::element(el.label, e))?;
            for (&i, &v) in el.nodes.iter().zip(&fq_el) {
                if let Some(slot) = f_q.get_mut(i) {
                    *slot += v;
                }
            }
        }
        Ok(f_q)
    }

    fn solve(&self, t_prev: &[f64], f_q_prev: &[f64], f_q_cur: &[f64]) -> Result<Vec<f64>> {
        let Some(chol) = &self.factor else {
            return Ok(self.prescribed.iter().map(|v| v.unwrap_or(0.0)).collect());
        };
        let n = self.base_rhs.len();
        let mut rhs = vec![0.0; n];
        if self.transient
            && let Some(r_mat) = &self.rhs_mat
        {
            r_mat.mul(t_prev, &mut rhs);
            for (((r, &b), &qp), &qc) in rhs.iter_mut().zip(&self.base_rhs).zip(f_q_prev).zip(f_q_cur) {
                *r += self.dt * (b + self.theta * qc + (1.0 - self.theta) * qp);
            }
        } else {
            for ((r, &b), &qc) in rhs.iter_mut().zip(&self.base_rhs).zip(f_q_cur) {
                *r = b + qc;
            }
        }
        let mut q = self.eqs.rhs(&rhs, &self.lhs);
        chol.solve(&mut q)?;
        let t_sol = self.eqs.expand(&q, true);
        if t_sol.iter().any(|v| !v.is_finite()) {
            return Err(Error::Singular("coupled Joule heating temperature solution is not finite".into()));
        }
        Ok(t_sol)
    }
}

/// Fast pre-solve preview of an electrophoresis step's `t = 0` initial state: evaluates all
/// species initial concentrations (including geodesic-distance and normalized-potential plugs and
/// LE/TE interfaces), initial electric potential, and (for Tier 2) initial pH, ionic conductivity,
/// and temperature without running any transport time increments.
pub fn preview_electrophoresis_initial(model: &Model, step: Option<&str>, limits: &Limits) -> Result<ElectrophoresisResult> {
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
    let mesh = ElectricMesh::new(model, &resolved, limits.max_dofs, require_electric, false)?;
    let warnings: Vec<String> = resolved.warnings.iter().map(ToString::to_string).collect();
    let n_nodes = mesh.labels.len();
    let weights = mesh.nodal_weights()?;

    // Quick initial Laplace electric potential (uses material conductivity if present, else unit σ = 1).
    let (electric, _) = if require_electric {
        solve_electric_on(model, &resolved, &mesh, step, limits, &warnings)?
    } else {
        let mut unit_mesh = ElectricMesh {
            labels: mesh.labels.clone(),
            xyz: mesh.xyz.clone(),
            elements: mesh.elements.clone(),
            layout: mesh.layout.clone(),
            dim: mesh.dim,
            default_thickness: mesh.default_thickness,
            axisymmetric: mesh.axisymmetric,
        };
        for el in &mut unit_mesh.elements {
            el.conductivity = [1.0, 1.0, 1.0];
        }
        solve_electric_on(model, &resolved, &unit_mesh, step, limits, &warnings)?
    };
    let phi_norm = normalized_potential(&electric.potential);
    let mut dist_cache = BTreeMap::new();
    let mut c0_all = Vec::with_capacity(ep.species.len());
    for sp in &ep.species {
        let mut c0 = evaluate_species_initial(&mesh, &resolved, sp, &mut dist_cache, phi_norm.as_deref())?;
        for name in &step.boundary_conditions {
            let Some(bc) = model.boundary_condition(name) else { continue };
            let BoundaryCondition::Concentration { target, species, value } = bc else { continue };
            if species != &sp.name {
                continue;
            }
            let scale = model.amplitude_of_boundary_condition(name).map_or(1.0, |a| a.value(0.0));
            for &label in resolved.target_nodes(target) {
                if let Some(n) = mesh.layout.node(label)
                    && let Some(slot) = c0.get_mut(n)
                {
                    *slot = *value * scale;
                }
            }
        }
        c0_all.push(c0);
    }

    let mut ph_frames = Vec::new();
    let mut conductivity_frames = Vec::new();
    if matches!(ep.coupling, CouplingMode::BufferEquilibrium { .. } | CouplingMode::Electroneutral { .. }) {
        let buffer_eq = matches!(ep.coupling, CouplingMode::BufferEquilibrium { .. });
        let nodal_gel_fac = mesh.nodal_gel_factor();
        let mut ph_vec = vec![7.0; n_nodes];
        let mut sig_vec = vec![MIN_IONIC_CONDUCTIVITY; n_nodes];
        let mut ph_buf = Vec::with_capacity(ep.species.len());
        for n in 0..n_nodes {
            let ph_n = if buffer_eq {
                ph_buf.clear();
                for (s, sp) in ep.species.iter().enumerate() {
                    let c_val = c0_all.get(s).and_then(|v| v.get(n)).copied().unwrap_or(0.0).max(0.0);
                    ph_buf.push((sp.valence, sp.acid_base, c_val));
                }
                let solved = solve_local_ph(&ph_buf, 7.0);
                if let Some(slot) = ph_vec.get_mut(n) {
                    *slot = solved;
                }
                solved
            } else {
                7.0
            };
            let mut sig = 0.0;
            let mut eta_rel = 1.0;
            let gel_f = nodal_gel_fac.get(n).copied().unwrap_or(1.0);
            for (s, sp) in ep.species.iter().enumerate() {
                let a = if buffer_eq { sp.acid_base.ionized_fraction(ph_n) } else { 1.0 };
                let c_val = c0_all.get(s).and_then(|v| v.get(n)).copied().unwrap_or(0.0).max(0.0);
                if let Some(visc) = sp.viscosity {
                    eta_rel = (eta_rel * visc.relative_viscosity(c_val)).min(100.0);
                }
                let mu_base = match sp.mobility {
                    MobilityLaw::IonInMedium { free_mobility } => free_mobility * gel_f,
                    _ => sp.mobility.evaluate(0.0),
                };
                // Charged subspecies has concentration α_i c_i with full valence z_i and full
                // mobility μ_i, so σ = F Σ |z_i μ_i| α_i c_i (Saville & Palusinski 1986).
                let mu_eff = mu_base * a;
                sig += FARADAY * (sp.valence * mu_eff).abs() * c_val;
            }
            if buffer_eq {
                let (h, oh) = water_ions(ph_n);
                sig += FARADAY * (H_PLUS_MOBILITY * h + OH_MINUS_MOBILITY.abs() * oh);
            }
            if let Some(slot) = sig_vec.get_mut(n) {
                *slot = (sig / eta_rel).max(MIN_IONIC_CONDUCTIVITY);
            }
        }
        conductivity_frames.push(sig_vec);
        if buffer_eq {
            ph_frames.push(ph_vec);
        }
    }
    let temperature_frames = ep.thermal_coupling.map(|tc| vec![vec![tc.initial_temperature; n_nodes]]).unwrap_or_default();

    let species_results: Vec<SpeciesResult> = ep
        .species
        .iter()
        .zip(c0_all)
        .map(|(sp, c0)| build_species_result(sp.name.clone(), vec![c0], vec![0.0], 0.0, 0, &mesh.xyz, &weights))
        .collect();
    let (resolutions, min_resolution) = compute_band_resolutions(&species_results, ep);

    Ok(ElectrophoresisResult {
        step: step.name.clone(),
        nodes: mesh.labels,
        electric,
        times: vec![0.0],
        species: species_results,
        warnings,
        potential_frames: Vec::new(),
        conductivity_frames,
        ph_frames,
        picard_iterations: 0,
        resolutions,
        min_resolution,
        detectors: Vec::new(),
        temperature_frames,
        max_temperature_rise: 0.0,
    })
}

/// Precomputed edge-based algebraic Flux-Corrected Transport (FEM-FCT, Kuzmin, *J. Comput.
/// Phys.* 228:2517–2534, 2009; Zalesak 1979) operator built from pure Galerkin `(M_C, A)` on a
/// structurally symmetric CSR pattern.
#[derive(Clone)]
struct FctOperator {
    /// Positive lumped mass diagonal `m_i = ∑_j (M_C)_{ij}`.
    m_l: Vec<f64>,
    /// Low-order M-matrix transport operator `L = A + D` (every off-diagonal `l_ij <= 0`).
    l_mat: Csr<f64>,
    /// Diagonal of `L` (used for automatic CFL-safe `theta_eff`).
    l_diag: Vec<f64>,
    /// Undirected mesh edges `(i, j, m_ij, d_ij)` with `i < j` in deterministic sorted order.
    edges: Vec<(usize, usize, f64, f64)>,
}

impl FctOperator {
    fn build(m_mat: &Csr<f64>, a_mat: &Csr<f64>) -> Self {
        let n = a_mat.n;
        let mut m_l = vec![0.0; n];
        for (i, slot) in m_l.iter_mut().enumerate() {
            let (_, vals) = m_mat.row(i);
            let sum: f64 = vals.iter().copied().sum();
            *slot = sum.max(1.0e-30);
        }
        let mut l_mat = a_mat.clone();
        let mut diag_pos = vec![0usize; n];
        for (i, slot) in diag_pos.iter_mut().enumerate() {
            let start = l_mat.ptr.get(i).copied().unwrap_or(0);
            let end = l_mat.ptr.get(i + 1).copied().unwrap_or(start);
            if let Some(cols) = l_mat.idx.get(start..end)
                && let Ok(off) = cols.binary_search(&i)
            {
                *slot = start + off;
            }
        }
        let mut edges = Vec::with_capacity(a_mat.val.len() / 2);
        for i in 0..n {
            let start = a_mat.ptr.get(i).copied().unwrap_or(0);
            let end = a_mat.ptr.get(i + 1).copied().unwrap_or(start);
            let di = diag_pos.get(i).copied().unwrap_or(0);
            for at in start..end {
                let Some(&j) = a_mat.idx.get(at) else { continue };
                if j <= i {
                    continue;
                }
                let j_start = a_mat.ptr.get(j).copied().unwrap_or(0);
                let j_end = a_mat.ptr.get(j + 1).copied().unwrap_or(j_start);
                let Some(j_off) = a_mat.idx.get(j_start..j_end).and_then(|cols| cols.binary_search(&i).ok()) else {
                    continue;
                };
                let at_ji = j_start + j_off;
                let dj = diag_pos.get(j).copied().unwrap_or(0);
                let a_ij = a_mat.val.get(at).copied().unwrap_or(0.0);
                let a_ji = a_mat.val.get(at_ji).copied().unwrap_or(0.0);
                let m_ij = m_mat.val.get(at).copied().unwrap_or(0.0);
                let d_ij = 0.0_f64.max(a_ij).max(a_ji);
                if d_ij > 0.0 {
                    if let Some(v) = l_mat.val.get_mut(at) {
                        *v -= d_ij;
                    }
                    if let Some(v) = l_mat.val.get_mut(di) {
                        *v += d_ij;
                    }
                    if let Some(v) = l_mat.val.get_mut(at_ji) {
                        *v -= d_ij;
                    }
                    if let Some(v) = l_mat.val.get_mut(dj) {
                        *v += d_ij;
                    }
                }
                edges.push((i, j, m_ij, d_ij));
            }
        }
        let l_diag = l_mat.diagonal();
        FctOperator { m_l, l_mat, l_diag, edges }
    }

    /// Build the strictly diagonally dominant M-matrix `M_L + scale * L`.
    fn low_order_lhs(&self, scale: f64) -> Csr<f64> {
        let mut mat = self.l_mat.map_values(|v| scale * v);
        for (i, &mi) in self.m_l.iter().enumerate() {
            let start = mat.ptr.get(i).copied().unwrap_or(0);
            let end = mat.ptr.get(i + 1).copied().unwrap_or(start);
            if let Some(cols) = mat.idx.get(start..end)
                && let Ok(off) = cols.binary_search(&i)
                && let Some(slot) = mat.val.get_mut(start + off)
            {
                *slot += mi;
            }
        }
        mat
    }

    /// Smallest `θ ∈ [0.5, 1.0]` guaranteeing `(M_L − (1 − θ) Δt L)` preserves positivity and the
    /// local discrete maximum principle on the active support (nodes `i` where `c_prev` is nonzero
    /// at `i` or any graph neighbor `j` in row `i` of `L`, or all free nodes when `c_prev` is
    /// `None`). Skipping completely empty high-speed zones (such as an empty free-solution loading
    /// well after DNA enters the gel) keeps second-order `θ = 0.5` in the gel.
    fn cfl_theta(&self, dt: f64, prescribed: &[Option<f64>], c_prev: Option<&[f64]>) -> f64 {
        if dt <= 0.0 {
            return 0.5;
        }
        let thresh = c_prev.map(|c| {
            let c_max = c.iter().copied().fold(0.0_f64, f64::max);
            1.0e-12 * c_max
        });
        let mut min_ratio = f64::INFINITY;
        for (i, (&mi, &li)) in self.m_l.iter().zip(&self.l_diag).enumerate() {
            if prescribed.get(i).copied().flatten().is_some() {
                continue;
            }
            if let (Some(c), Some(t)) = (c_prev, thresh) {
                let (cols, _) = self.l_mat.row(i);
                let active = cols.iter().any(|&j| c.get(j).copied().unwrap_or(0.0) > t);
                if !active {
                    continue;
                }
            }
            if li > 0.0 {
                let ratio = mi / (dt * li);
                if ratio < min_ratio {
                    min_ratio = ratio;
                }
            }
        }
        if !min_ratio.is_finite() { 0.5 } else { (1.0 - 0.99 * min_ratio).clamp(0.5, 1.0) }
    }
}

/// Compute the Zalesak-limited low-order RHS `M_L u_tilde + θ Δt f^{n+1} + ∑ α_{ij} f_{ij}`
/// blending the monotone half-step `u_tilde` with the high-order Galerkin candidate `u_h`
/// (Kuzmin 2009, eqs. 37–45).
#[allow(clippy::too_many_arguments)]
fn fct_limited_rhs(
    fct_cur: &FctOperator,
    fct_prev: &FctOperator,
    c_n: &[f64],
    u_h: &[f64],
    f_prev_rhs: &[f64],
    f_next_rhs: &[f64],
    dt: f64,
    theta_eff: f64,
    prescribed: &[Option<f64>],
) -> Vec<f64> {
    let n = fct_cur.m_l.len();
    let mut l_prev_cn = vec![0.0; n];
    if theta_eff < 1.0 {
        fct_prev.l_mat.mul(c_n, &mut l_prev_cn);
    }
    let w_exp = (1.0 - theta_eff) * dt;
    let mut rhs_tilde = vec![0.0; n];
    let mut u_tilde = vec![0.0; n];
    for i in 0..n {
        let mi = fct_cur.m_l.get(i).copied().unwrap_or(1.0);
        let cn = c_n.get(i).copied().unwrap_or(0.0);
        let lc = l_prev_cn.get(i).copied().unwrap_or(0.0);
        let fp = f_prev_rhs.get(i).copied().unwrap_or(0.0);
        let rt = mi * cn - w_exp * lc + fp;
        if let Some(slot) = rhs_tilde.get_mut(i) {
            *slot = rt;
        }
        let ut = prescribed.get(i).copied().flatten().unwrap_or(rt / mi);
        if let Some(slot) = u_tilde.get_mut(i) {
            *slot = ut;
        }
    }

    let mut u_max = vec![0.0; n];
    let mut u_min = vec![0.0; n];
    for i in 0..n {
        let ut = u_tilde.get(i).copied().unwrap_or(0.0);
        let cn = c_n.get(i).copied().unwrap_or(0.0);
        if let Some(slot) = u_max.get_mut(i) {
            *slot = ut.max(cn);
        }
        if let Some(slot) = u_min.get_mut(i) {
            *slot = ut.min(cn);
        }
    }

    let mut raw_flux = Vec::with_capacity(fct_cur.edges.len());
    let mut p_pos = vec![0.0; n];
    let mut p_neg = vec![0.0; n];
    for (&(i, j, m_ij, d_cur), &(_, _, _, d_prev)) in fct_cur.edges.iter().zip(&fct_prev.edges) {
        let ui_t = u_tilde.get(i).copied().unwrap_or(0.0);
        let uj_t = u_tilde.get(j).copied().unwrap_or(0.0);
        let ci = c_n.get(i).copied().unwrap_or(0.0);
        let cj = c_n.get(j).copied().unwrap_or(0.0);
        if let Some(slot) = u_max.get_mut(i) {
            *slot = slot.max(uj_t).max(cj);
        }
        if let Some(slot) = u_min.get_mut(i) {
            *slot = slot.min(uj_t).min(cj);
        }
        if let Some(slot) = u_max.get_mut(j) {
            *slot = slot.max(ui_t).max(ci);
        }
        if let Some(slot) = u_min.get_mut(j) {
            *slot = slot.min(ui_t).min(ci);
        }

        let uhi = u_h.get(i).copied().unwrap_or(0.0);
        let uhj = u_h.get(j).copied().unwrap_or(0.0);
        let dui = uhi - ci;
        let duj = uhj - cj;
        let mut fe = m_ij * (dui - duj) + dt * (theta_eff * d_cur * (uhi - uhj) + (1.0 - theta_eff) * d_prev * (ci - cj));
        // Zalesak/Kuzmin prelimiter: zero out fluxes directed down a gradient of u_tilde.
        if fe * (uj_t - ui_t) > 0.0 {
            fe = 0.0;
        }
        raw_flux.push(fe);
        if fe > 0.0 {
            if let Some(slot) = p_pos.get_mut(i) {
                *slot += fe;
            }
            if let Some(slot) = p_neg.get_mut(j) {
                *slot -= fe;
            }
        } else if fe < 0.0 {
            if let Some(slot) = p_neg.get_mut(i) {
                *slot += fe;
            }
            if let Some(slot) = p_pos.get_mut(j) {
                *slot -= fe;
            }
        }
    }

    let mut r_pos = vec![1.0; n];
    let mut r_neg = vec![1.0; n];
    for i in 0..n {
        if prescribed.get(i).copied().flatten().is_some() {
            continue;
        }
        let mi = fct_cur.m_l.get(i).copied().unwrap_or(1.0);
        let ut = u_tilde.get(i).copied().unwrap_or(0.0);
        let q_pos = mi * (u_max.get(i).copied().unwrap_or(ut) - ut).max(0.0);
        let q_neg = mi * (u_min.get(i).copied().unwrap_or(ut) - ut).min(0.0);
        let pp = p_pos.get(i).copied().unwrap_or(0.0);
        let pn = p_neg.get(i).copied().unwrap_or(0.0);
        if pp > 1.0e-30
            && let Some(slot) = r_pos.get_mut(i)
        {
            *slot = (q_pos / pp).clamp(0.0, 1.0);
        }
        if pn < -1.0e-30
            && let Some(slot) = r_neg.get_mut(i)
        {
            *slot = (q_neg / pn).clamp(0.0, 1.0);
        }
    }

    let mut rhs_corr = rhs_tilde;
    for (rc, &fnx) in rhs_corr.iter_mut().zip(f_next_rhs) {
        *rc += fnx;
    }
    for (&(i, j, _, _), &fe) in fct_cur.edges.iter().zip(&raw_flux) {
        if fe == 0.0 {
            continue;
        }
        let alpha = if fe > 0.0 {
            r_pos.get(i).copied().unwrap_or(0.0).min(r_neg.get(j).copied().unwrap_or(0.0))
        } else {
            r_neg.get(i).copied().unwrap_or(0.0).min(r_pos.get(j).copied().unwrap_or(0.0))
        };
        let corr = alpha * fe;
        if let Some(slot) = rhs_corr.get_mut(i) {
            *slot += corr;
        }
        if let Some(slot) = rhs_corr.get_mut(j) {
            *slot -= corr;
        }
    }
    rhs_corr
}

/// TR-BDF2 constants (Bank et al. 1985; Hosea & Shampine 1996): γ = 2 − √2, α = γ / 2.
const TR_BDF2_GAMMA: f64 = 2.0 - std::f64::consts::SQRT_2;
const TR_BDF2_ALPHA: f64 = 0.5 * TR_BDF2_GAMMA;
const TR_BDF2_W1: f64 = 1.0 / (TR_BDF2_GAMMA * (2.0 - TR_BDF2_GAMMA));
const TR_BDF2_W0: f64 = 1.0 - TR_BDF2_W1;

fn frame_schedule(ep: &Electrophoresis, n_nodes: usize) -> (usize, f64, f64, TimeIntegrator, Vec<usize>, Vec<f64>) {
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
        (n_inc, dt, tr.theta, tr.integrator, kept, times)
    } else {
        (0usize, 0.0, 1.0, TimeIntegrator::Theta, vec![0usize], vec![0.0])
    }
}

/// Initial nodal fields carried forward from a previously solved electrophoresis step
/// (multi-stage voltage switching, preparative fraction extraction, or multi-step continuation).
#[derive(Debug, Clone, Default)]
pub struct ElectrophoresisInitialState {
    /// Per-species `(node_label, concentration)` pairs.
    pub species: BTreeMap<String, Vec<(u32, f64)>>,
    /// Optional initial nodal temperature `(node_label, temperature [K])` for electro-thermal steps.
    pub temperature: Option<Vec<(u32, f64)>>,
}

/// Map `(node_label, value)` continuation pairs onto `mesh.labels`, validating finiteness and
/// mesh compatibility.
fn map_initial_field(mesh: &ElectricMesh, name: &str, pairs: &[(u32, f64)]) -> Result<Vec<f64>> {
    let mut by_label = BTreeMap::new();
    for &(label, val) in pairs {
        if !val.is_finite() {
            return Err(Error::Invalid(format!("initial continuation field `{name}` has non-finite value at node {label}")));
        }
        by_label.insert(label, val);
    }
    let mut out = Vec::with_capacity(mesh.labels.len());
    for &label in &mesh.labels {
        let Some(&val) = by_label.get(&label) else {
            return Err(Error::Invalid(format!(
                "initial continuation field `{name}` is missing node {label} (continuation step must share the same mesh)"
            )));
        };
        out.push(val);
    }
    Ok(out)
}

/// Solve an [`Procedure::Electrophoresis`] step (Tier 1 dilute or Tier 2 electroneutral /
/// buffer-equilibrium, steady or transient).
pub fn solve_electrophoresis(model: &Model, step: Option<&str>, limits: &Limits) -> Result<ElectrophoresisResult> {
    solve_electrophoresis_with_initial(model, step, None, limits)
}

/// Solve an [`Procedure::Electrophoresis`] step starting from optional nodal fields carried
/// forward from a prior electrophoresis step (e.g., voltage switching or fraction extraction).
pub fn solve_electrophoresis_with_initial(
    model: &Model,
    step: Option<&str>,
    initial: Option<&ElectrophoresisInitialState>,
    limits: &Limits,
) -> Result<ElectrophoresisResult> {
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
    let require_thermal = ep.thermal_coupling.is_some();
    let mesh = ElectricMesh::new(model, &resolved, limits.max_dofs, require_electric, require_thermal)?;
    let warnings: Vec<String> = resolved.warnings.iter().map(ToString::to_string).collect();

    let has_viscosity = ep.species.iter().any(|s| s.viscosity.is_some());
    if !matches!(ep.coupling, CouplingMode::Dilute) || ep.thermal_coupling.is_some() || has_viscosity {
        return solve_electrophoresis_coupled(model, &resolved, &mesh, step, ep, initial, limits, warnings);
    }

    // Tier 1: solve static ohmic electric conduction once for φ, E, J, and Joule heating.
    let (electric, graph) = solve_electric_on(model, &resolved, &mesh, step, limits, &warnings)?;
    let weights = mesh.nodal_weights()?;
    let n_nodes = mesh.labels.len();
    let transport_layout = DofLayout::uniform(mesh.labels.iter().copied(), DofSet::CONCENTRATION);
    let (n_increments, dt, theta, integrator, frame_indices, times) = frame_schedule(ep, n_nodes);
    let phi_norm = normalized_potential(&electric.potential);
    let mut dist_cache: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut detector_tracker = DetectorTracker::new(&ep.detectors, &ep.species, &mesh, &resolved, frame_indices.len())?;

    // 2. Solve drift–diffusion for each species.
    let mut species_results = Vec::with_capacity(ep.species.len());
    let gmres_opts = GmresOptions::default();

    for (sp_idx, sp) in ep.species.iter().enumerate() {
        fieldcraft_model::progress::check().map_err(Error::Model)?;
        let (mut m_mat, mut a_mat) = (graph.zero_matrix(&transport_layout), graph.zero_matrix(&transport_layout));
        for e in &mesh.elements {
            let el_phi: Vec<f64> = e.nodes.iter().map(|&i| electric.potential.get(i).copied().unwrap_or(0.0)).collect();
            let eof = if ep.electroosmotic { e.eof_mobility } else { 0.0 };
            let d_el = sp.mobility.diffusivity_in_gel(sp.diffusivity, e.gel, ep.temperature);
            let (me, ae) = if integrator == TimeIntegrator::Fct {
                e.kernel()?
                    .advection_diffusion_galerkin_with_alpha(d_el, &el_phi, None, |e_mag| sp.mobility.evaluate_in_gel(e_mag, e.gel), eof)
                    .map_err(|err| Error::element(e.label, err))?
            } else {
                e.kernel()?
                    .advection_diffusion_supg(d_el, &el_phi, |e_mag| sp.mobility.evaluate_in_gel(e_mag, e.gel) + eof)
                    .map_err(|err| Error::element(e.label, err))?
            };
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
            detector_tracker.sample_species(sp_idx, 0.0, &c_sol, true, true);
            vec![c_sol]
        } else {
            // Transient integration: θ-method or L-stable 2nd-order BDF2 (with backward-Euler step 1).
            let mut c = match initial.and_then(|st| st.species.get(&sp.name)) {
                Some(pairs) => map_initial_field(&mesh, &sp.name, pairs)?,
                None => evaluate_species_initial(&mesh, &resolved, sp, &mut dist_cache, phi_norm.as_deref())?,
            };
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

            let fct_op = (integrator == TimeIntegrator::Fct).then(|| FctOperator::build(&m_mat, &a_mat));
            let th_fct = fct_op.as_ref().map_or(theta, |f| f.cfl_theta(dt, &prescribed, None));
            let (lhs_main, rhs_explicit, lhs_be_opt) = match integrator {
                TimeIntegrator::Theta => (m_mat.add_scaled(theta * dt, &a_mat)?, Some(m_mat.add_scaled(-(1.0 - theta) * dt, &a_mat)?), None),
                TimeIntegrator::Bdf2 => (m_mat.add_scaled((2.0 / 3.0) * dt, &a_mat)?, None, Some(m_mat.add_scaled(dt, &a_mat)?)),
                TimeIntegrator::TrBdf2 => (m_mat.add_scaled(TR_BDF2_ALPHA * dt, &a_mat)?, Some(m_mat.add_scaled(-TR_BDF2_ALPHA * dt, &a_mat)?), None),
                TimeIntegrator::Fct => (m_mat.add_scaled(th_fct * dt, &a_mat)?, Some(m_mat.add_scaled(-(1.0 - th_fct) * dt, &a_mat)?), None),
            };
            let free_main = FreeSystem::build(&lhs_main, &prescribed);
            let pre_main = if free_main.a_ff.n > 0 { Some(Preconditioner::ilu0(&free_main.a_ff)?) } else { None };
            let free_be = lhs_be_opt.as_ref().map(|l| FreeSystem::build(l, &prescribed));
            let pre_be = match &free_be {
                Some(fs) if fs.a_ff.n > 0 => Some(Preconditioner::ilu0(&fs.a_ff)?),
                _ => None,
            };
            let lhs_fct_lo = fct_op.as_ref().map(|f| f.low_order_lhs(th_fct * dt));
            let free_fct_lo = lhs_fct_lo.as_ref().map(|l| FreeSystem::build(l, &prescribed));
            let pre_fct_lo = match &free_fct_lo {
                Some(fs) if fs.a_ff.n > 0 => Some(Preconditioner::ilu0(&fs.a_ff)?),
                _ => None,
            };
            let mut fct_use_m_precond = false;
            let mut f_prev_buf = vec![0.0; n_nodes];
            let mut f_next_buf = vec![0.0; n_nodes];

            let mut recorded = Vec::with_capacity(frame_indices.len());
            let mut next_frame = 0usize;
            let mut flux_prev = dot_slice(&outflow_w, &c);
            let rec0 = frame_indices.first() == Some(&0);
            detector_tracker.sample_species(sp_idx, 0.0, &c, rec0, true);
            if rec0 {
                recorded.push(c.clone());
                eluted_flux_history.push(flux_prev);
                next_frame = 1;
            }

            let mut rc = vec![0.0; n_nodes];
            let mut c_hist = vec![0.0; n_nodes];
            let mut c_prev = c.clone();
            let mut x_f: Vec<f64> = free_main.free_to_node.iter().map(|&i| c.get(i).copied().unwrap_or(0.0)).collect();

            for step_k in 1..=n_increments {
                fieldcraft_model::progress::check().map_err(Error::Model)?;
                let t_prev = (step_k - 1) as f64 * dt;
                let t_next = step_k as f64 * dt;

                // Evaluate prescribed values at t_next (updated again for t_star inside TR-BDF2).
                let eval_prescribed_at = |t_eval: f64, dst: &mut Vec<Option<f64>>| {
                    if !bc_amplitudes.is_empty() {
                        dst.clone_from(&prescribed);
                        for &(idx, amp, base) in &bc_amplitudes {
                            if let Some(slot) = dst.get_mut(idx) {
                                *slot = Some(base * amp.value(t_eval));
                            }
                        }
                    }
                };

                let (c_next, flux_star_opt) = match integrator {
                    TimeIntegrator::Theta => {
                        eval_prescribed_at(t_next, &mut cur_prescribed);
                        if let Some(rhs_mat) = &rhs_explicit {
                            rhs_mat.mul(&c, &mut rc);
                        }
                        for (rci, &bf) in rc.iter_mut().zip(&base_flux) {
                            *rci += dt * bf;
                        }
                        for (amp, vec_f) in &scaled_fluxes {
                            let scale = dt * (theta * amp.value(t_next) + (1.0 - theta) * amp.value(t_prev));
                            for (rci, &vf) in rc.iter_mut().zip(vec_f) {
                                *rci += scale * vf;
                            }
                        }
                        if let Some(pre) = &pre_main {
                            let b_f = free_main.reduced_rhs(&lhs_main, &rc, &cur_prescribed);
                            let stats = solve_gmres(&free_main.a_ff, pre, &b_f, &mut x_f, gmres_opts)?;
                            total_iters += stats.iterations;
                        }
                        (free_main.expand(&x_f, &cur_prescribed), None)
                    }
                    TimeIntegrator::Bdf2 if step_k == 1 => {
                        eval_prescribed_at(t_next, &mut cur_prescribed);
                        // Backward-Euler bootstrap step (O(dt²) local error preserves global 2nd order).
                        m_mat.mul(&c, &mut rc);
                        for (rci, &bf) in rc.iter_mut().zip(&base_flux) {
                            *rci += dt * bf;
                        }
                        for (amp, vec_f) in &scaled_fluxes {
                            let scale = dt * amp.value(t_next);
                            for (rci, &vf) in rc.iter_mut().zip(vec_f) {
                                *rci += scale * vf;
                            }
                        }
                        let c1 = if let (Some(lhs_be), Some(fs_be)) = (&lhs_be_opt, &free_be) {
                            if let Some(pre) = &pre_be {
                                let b_f = fs_be.reduced_rhs(lhs_be, &rc, &cur_prescribed);
                                let stats = solve_gmres(&fs_be.a_ff, pre, &b_f, &mut x_f, gmres_opts)?;
                                total_iters += stats.iterations;
                            }
                            fs_be.expand(&x_f, &cur_prescribed)
                        } else {
                            c.clone()
                        };
                        (c1, None)
                    }
                    TimeIntegrator::Bdf2 => {
                        eval_prescribed_at(t_next, &mut cur_prescribed);
                        // BDF2: (M + (2/3) Δt A) c^{n+1} = M ((4/3) c^n - (1/3) c^{n-1}) + (2/3) Δt f^{n+1}.
                        for ((ch, &cn), &cnm1) in c_hist.iter_mut().zip(&c).zip(&c_prev) {
                            *ch = (4.0 / 3.0) * cn - (1.0 / 3.0) * cnm1;
                        }
                        m_mat.mul(&c_hist, &mut rc);
                        let f_scale = (2.0 / 3.0) * dt;
                        for (rci, &bf) in rc.iter_mut().zip(&base_flux) {
                            *rci += f_scale * bf;
                        }
                        for (amp, vec_f) in &scaled_fluxes {
                            let scale = f_scale * amp.value(t_next);
                            for (rci, &vf) in rc.iter_mut().zip(vec_f) {
                                *rci += scale * vf;
                            }
                        }
                        if let Some(pre) = &pre_main {
                            let b_f = free_main.reduced_rhs(&lhs_main, &rc, &cur_prescribed);
                            let stats = solve_gmres(&free_main.a_ff, pre, &b_f, &mut x_f, gmres_opts)?;
                            total_iters += stats.iterations;
                        }
                        (free_main.expand(&x_f, &cur_prescribed), None)
                    }
                    TimeIntegrator::TrBdf2 => {
                        let t_star = t_prev + TR_BDF2_GAMMA * dt;
                        // Stage 1 (TR to t_star): (M + α Δt A) c* = (M - α Δt A) c^n + α Δt (f^n + f*).
                        eval_prescribed_at(t_star, &mut cur_prescribed);
                        if let Some(rhs_mat) = &rhs_explicit {
                            rhs_mat.mul(&c, &mut rc);
                        }
                        let f_s1 = TR_BDF2_GAMMA * dt;
                        for (rci, &bf) in rc.iter_mut().zip(&base_flux) {
                            *rci += f_s1 * bf;
                        }
                        for (amp, vec_f) in &scaled_fluxes {
                            let scale = TR_BDF2_ALPHA * dt * (amp.value(t_prev) + amp.value(t_star));
                            for (rci, &vf) in rc.iter_mut().zip(vec_f) {
                                *rci += scale * vf;
                            }
                        }
                        if let Some(pre) = &pre_main {
                            let b_f = free_main.reduced_rhs(&lhs_main, &rc, &cur_prescribed);
                            let stats = solve_gmres(&free_main.a_ff, pre, &b_f, &mut x_f, gmres_opts)?;
                            total_iters += stats.iterations;
                        }
                        let c_star = free_main.expand(&x_f, &cur_prescribed);
                        let f_star = dot_slice(&outflow_w, &c_star);

                        // Stage 2 (BDF2 to t_next): (M + α Δt A) c^{n+1} = M (w1 c* + w0 c^n) + α Δt f^{n+1}.
                        eval_prescribed_at(t_next, &mut cur_prescribed);
                        for ((ch, &cs), &cn) in c_hist.iter_mut().zip(&c_star).zip(&c) {
                            *ch = TR_BDF2_W1 * cs + TR_BDF2_W0 * cn;
                        }
                        m_mat.mul(&c_hist, &mut rc);
                        let f_s2 = TR_BDF2_ALPHA * dt;
                        for (rci, &bf) in rc.iter_mut().zip(&base_flux) {
                            *rci += f_s2 * bf;
                        }
                        for (amp, vec_f) in &scaled_fluxes {
                            let scale = f_s2 * amp.value(t_next);
                            for (rci, &vf) in rc.iter_mut().zip(vec_f) {
                                *rci += scale * vf;
                            }
                        }
                        if let Some(pre) = &pre_main {
                            let b_f = free_main.reduced_rhs(&lhs_main, &rc, &cur_prescribed);
                            let stats = solve_gmres(&free_main.a_ff, pre, &b_f, &mut x_f, gmres_opts)?;
                            total_iters += stats.iterations;
                        }
                        (free_main.expand(&x_f, &cur_prescribed), Some(f_star))
                    }
                    TimeIntegrator::Fct => {
                        eval_prescribed_at(t_next, &mut cur_prescribed);
                        f_prev_buf.fill(0.0);
                        f_next_buf.fill(0.0);
                        let w_p = (1.0 - th_fct) * dt;
                        let w_n = th_fct * dt;
                        for ((fp, fnx), &bf) in f_prev_buf.iter_mut().zip(&mut f_next_buf).zip(&base_flux) {
                            *fp += w_p * bf;
                            *fnx += w_n * bf;
                        }
                        for (amp, vec_f) in &scaled_fluxes {
                            let sp = w_p * amp.value(t_prev);
                            let sn = w_n * amp.value(t_next);
                            for ((fp, fnx), &vf) in f_prev_buf.iter_mut().zip(&mut f_next_buf).zip(vec_f) {
                                *fp += sp * vf;
                                *fnx += sn * vf;
                            }
                        }
                        if let Some(rhs_mat) = &rhs_explicit {
                            rhs_mat.mul(&c, &mut rc);
                        }
                        for ((rci, &fp), &fnx) in rc.iter_mut().zip(&f_prev_buf).zip(&f_next_buf) {
                            *rci += fp + fnx;
                        }
                        if let (Some(p_main), Some(p_lo)) = (&pre_main, &pre_fct_lo) {
                            let b_f = free_main.reduced_rhs(&lhs_main, &rc, &cur_prescribed);
                            let active_pre = if fct_use_m_precond { p_lo } else { p_main };
                            let stats = match solve_gmres(&free_main.a_ff, active_pre, &b_f, &mut x_f, gmres_opts) {
                                Ok(s) => s,
                                Err(Error::NotConverged(_)) if !fct_use_m_precond => {
                                    // Pure-Galerkin ILU(0) hit a near-zero pivot at high local Cr;
                                    // switch permanently to the strictly diagonally dominant
                                    // M-matrix preconditioner `ILU(0)(M_L + θ Δt L)`.
                                    fct_use_m_precond = true;
                                    for (slot, &i) in x_f.iter_mut().zip(&free_main.free_to_node) {
                                        *slot = c.get(i).copied().unwrap_or(0.0);
                                    }
                                    solve_gmres(&free_main.a_ff, p_lo, &b_f, &mut x_f, gmres_opts)?
                                }
                                Err(e) => return Err(e),
                            };
                            total_iters += stats.iterations;
                        }
                        let u_h = free_main.expand(&x_f, &cur_prescribed);
                        let c_lim = if let (Some(fop), Some(lhs_lo), Some(fs_lo)) = (&fct_op, &lhs_fct_lo, &free_fct_lo) {
                            let rhs_corr = fct_limited_rhs(fop, fop, &c, &u_h, &f_prev_buf, &f_next_buf, dt, th_fct, &cur_prescribed);
                            if let Some(pre) = &pre_fct_lo {
                                let b_f = fs_lo.reduced_rhs(lhs_lo, &rhs_corr, &cur_prescribed);
                                let stats = solve_gmres(&fs_lo.a_ff, pre, &b_f, &mut x_f, gmres_opts)?;
                                total_iters += stats.iterations;
                            }
                            fs_lo.expand(&x_f, &cur_prescribed)
                        } else {
                            u_h
                        };
                        (c_lim, None)
                    }
                };
                c_prev = c;
                c = c_next;
                let flux_next = dot_slice(&outflow_w, &c);
                if let Some(f_star) = flux_star_opt {
                    total_eluted += 0.5 * TR_BDF2_GAMMA * dt * (flux_prev + f_star) + 0.5 * (1.0 - TR_BDF2_GAMMA) * dt * (f_star + flux_next);
                } else {
                    let out_w = if integrator == TimeIntegrator::Bdf2 { 0.5 } else { theta };
                    total_eluted += dt * (out_w * flux_next + (1.0 - out_w) * flux_prev);
                }
                flux_prev = flux_next;

                let rec = frame_indices.get(next_frame) == Some(&step_k);
                detector_tracker.sample_species(sp_idx, t_next, &c, rec, false);
                if rec {
                    recorded.push(c.clone());
                    eluted_flux_history.push(flux_next);
                    next_frame += 1;
                }
            }
            recorded
        };

        species_results.push(build_species_result(sp.name.clone(), frames, eluted_flux_history, total_eluted, total_iters, &mesh.xyz, &weights));
    }

    let (resolutions, min_resolution) = compute_band_resolutions(&species_results, ep);
    let detectors = detector_tracker.finish();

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
        resolutions,
        min_resolution,
        detectors,
        temperature_frames: Vec::new(),
        max_temperature_rise: 0.0,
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
    initial: Option<&ElectrophoresisInitialState>,
    limits: &Limits,
    mut warnings: Vec<String>,
) -> Result<ElectrophoresisResult> {
    let n_nodes = mesh.labels.len();
    let n_species = ep.species.len();
    let graph = mesh.graph();
    let weights = mesh.nodal_weights()?;
    let transport_layout = DofLayout::uniform(mesh.labels.iter().copied(), DofSet::CONCENTRATION);
    let (n_increments, dt, theta, integrator, frame_indices, times) = frame_schedule(ep, n_nodes);

    let (dilute_mode, counter_ion_idx, buffer_eq, diffusion_potential, use_bg_sigma) = match &ep.coupling {
        CouplingMode::Dilute => (true, None, false, false, true),
        CouplingMode::Electroneutral { counter_ion, diffusion_potential, background_conductivity } => {
            let ci = counter_ion.as_deref().and_then(|name| ep.species.iter().position(|s| s.name == name));
            (false, ci, false, *diffusion_potential, *background_conductivity)
        }
        CouplingMode::BufferEquilibrium { diffusion_potential, background_conductivity } => {
            (false, None, true, *diffusion_potential, *background_conductivity)
        }
    };
    let thermal_cfg = ep.thermal_coupling;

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

    // Precompute normalized Laplace potential if any species uses a potential-referenced IC.
    let needs_pot_ic =
        ep.species.iter().any(|s| matches!(s.initial, InitialConcentration::PotentialBand { .. } | InitialConcentration::PotentialInterface { .. }));
    let init_phi_norm: Option<Vec<f64>> = if needs_pot_ic {
        let mut k0 = graph.zero_matrix(&mesh.layout);
        for el in &mesh.elements {
            let ke = el.kernel()?.conduction([1.0, 1.0, 1.0]).map_err(|err| Error::element(el.label, err))?;
            add_block(&mut k0, &mesh.layout, &el.nodes, DofSet::ELECTRIC_POTENTIAL, &ke.data)?;
        }
        let phi0 = if free_phi == 0 {
            electric_prescribed.iter().map(|v| v.unwrap_or(0.0)).collect()
        } else {
            let [kff] = eqs_phi.reduce([&k0])?;
            let chol = Factor::new(&UpperColumns::from_symmetric(&kff), limits.max_factor_entries)
                .map_err(|e| Error::Singular(format!("initial Laplace solve failed for potential-referenced IC: {e:?}")))?;
            let mut q = eqs_phi.rhs(&f_curr, &k0);
            chol.solve(&mut q)?;
            eqs_phi.expand(&q, true)
        };
        normalized_potential(&phi0)
    } else {
        None
    };
    let mut dist_cache: BTreeMap<String, Vec<f64>> = BTreeMap::new();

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
        let mut c0 = match initial.and_then(|st| st.species.get(&sp.name)) {
            Some(pairs) => map_initial_field(mesh, &sp.name, pairs)?,
            None => evaluate_species_initial(mesh, resolved, sp, &mut dist_cache, init_phi_norm.as_deref())?,
        };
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

    // Optional Tier 2c pre-factored thermal system.
    let thermal_sys = if let Some(tc) = thermal_cfg {
        Some(ThermalSystem::build(model, resolved, mesh, &graph, &order, step, tc, dt, theta, ep.transient.is_some(), limits)?)
    } else {
        None
    };
    let mut temp_cur: Vec<f64> = match thermal_cfg {
        Some(tc) => {
            let mut t0 = match initial.and_then(|st| st.temperature.as_deref()) {
                Some(pairs) => map_initial_field(mesh, "temperature", pairs)?,
                None => vec![tc.initial_temperature; n_nodes],
            };
            if let Some(ts) = &thermal_sys {
                for (ti, &p) in t0.iter_mut().zip(&ts.prescribed) {
                    if let Some(v) = p {
                        *ti = v;
                    }
                }
            }
            t0
        }
        None => vec![ep.temperature; n_nodes],
    };
    let mut detector_tracker = DetectorTracker::new(&ep.detectors, &ep.species, mesh, resolved, frame_indices.len())?;

    let has_viscosity = ep.species.iter().any(|s| s.viscosity.is_some());
    let nodal_gel_fac = mesh.nodal_gel_factor();
    let mut ph_cur = vec![7.0; n_nodes];
    let mut nodal_e_mag = vec![0.0; n_nodes];
    let mut nodal_sigma = vec![MIN_IONIC_CONDUCTIVITY; n_nodes];
    let mut nodal_alpha: Vec<Vec<f64>> = vec![vec![1.0; n_nodes]; n_species];
    let mut nodal_visc_factor = vec![1.0; n_nodes];

    // Helper: enforce local electroneutrality / acid–base pH equilibrium and update conductivity
    // and Walden viscosity scaling (including Tier 2c temperature scaling when thermal_coupling is
    // enabled and any neutral viscosity agents such as glycerol, Ficoll, or sucrose).
    let update_chemistry = |c_all: &mut [Vec<f64>],
                            ph: &mut [f64],
                            e_mag: &[f64],
                            temp: &[f64],
                            sigma_out: &mut [f64],
                            alpha_out: &mut [Vec<f64>],
                            visc_out: &mut [f64]| {
        let mut ph_buf: Vec<(f64, fieldcraft_model::AcidBase, f64)> = Vec::with_capacity(n_species);
        for n in 0..n_nodes {
            let t_n = temp.get(n).copied().unwrap_or(ep.temperature);
            let t_sig_fac = thermal_cfg.map_or(1.0, |tc| tc.conductivity_factor(t_n));
            let mut eta_rel = 1.0;
            if has_viscosity {
                for (s, sp) in ep.species.iter().enumerate() {
                    if let Some(visc) = sp.viscosity {
                        let c_val = c_all.get(s).and_then(|v| v.get(n)).copied().unwrap_or(0.0).max(0.0);
                        eta_rel = (eta_rel * visc.relative_viscosity(c_val)).min(100.0);
                    }
                }
            }
            let visc_f = (1.0 / eta_rel).clamp(0.01, 1.0);
            if let Some(slot) = visc_out.get_mut(n) {
                *slot = visc_f;
            }
            if dilute_mode {
                let sig = bg_sigma.get(n).copied().unwrap_or(MIN_IONIC_CONDUCTIVITY) * t_sig_fac * visc_f;
                if let Some(slot) = sigma_out.get_mut(n) {
                    *slot = sig.max(MIN_IONIC_CONDUCTIVITY);
                }
                continue;
            }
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
            let gel_f = nodal_gel_fac.get(n).copied().unwrap_or(1.0);
            let mut sig = bg_sigma.get(n).copied().unwrap_or(0.0);
            for (s, sp) in ep.species.iter().enumerate() {
                let a = if buffer_eq { sp.acid_base.ionized_fraction(ph_n) } else { 1.0 };
                if let Some(slot) = alpha_out.get_mut(s).and_then(|v| v.get_mut(n)) {
                    *slot = a;
                }
                if sp.valence == 0.0 {
                    continue;
                }
                let c_val = c_all.get(s).and_then(|v| v.get(n)).copied().unwrap_or(0.0).max(0.0);
                let mu_base = match sp.mobility {
                    MobilityLaw::IonInMedium { free_mobility } => free_mobility * gel_f,
                    _ => sp.mobility.evaluate(em),
                };
                let mu_eff = mu_base * a;
                // Charged subspecies has concentration α_i c_i with full ionic valence z_i and
                // full mobility μ_i, so conductivity is linear in α_i:
                // σ = F Σ |z_i μ_i| α_i c_i = F Σ |z_i μ_i^eff| c_i (Saville & Palusinski 1986;
                // Bercovici, Lele & Santiago 2009).
                sig += FARADAY * (sp.valence * mu_eff).abs() * c_val;
            }
            if buffer_eq {
                let (h, oh) = water_ions(ph_n);
                sig += FARADAY * (H_PLUS_MOBILITY * h + OH_MINUS_MOBILITY.abs() * oh);
            }
            if let Some(slot) = sigma_out.get_mut(n) {
                *slot = (sig * t_sig_fac * visc_f).max(MIN_IONIC_CONDUCTIVITY);
            }
        }
    };

    // Helper: solve variable-conductivity electric conduction + optional diffusion current RHS.
    let solve_phi = |sigma: &[f64],
                     c_all: &[Vec<f64>],
                     alpha: &[Vec<f64>],
                     ph: &[f64],
                     visc: &[f64]|
     -> Result<(Vec<f64>, Csr<f64>, Vec<f64>, usize)> {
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
                let en = el.nodes.len();
                let v_elem = if has_viscosity && !el.nodes.is_empty() {
                    el.nodes.iter().map(|&i| visc.get(i).copied().unwrap_or(1.0)).sum::<f64>() / el.nodes.len() as f64
                } else {
                    1.0
                };
                for (s, sp) in ep.species.iter().enumerate() {
                    if sp.valence == 0.0 {
                        continue;
                    }
                    // Weak-electrolyte diffusive charge flux is -F z_i D_i ∇(α_i c_i),
                    // with Stokes-Einstein viscosity scaling so Nernst-Einstein stays exact.
                    let z_buf = [sp.valence; 20];
                    let el_z = z_buf.get(..en).unwrap_or_default();
                    let el_c_ion: Vec<f64> = el
                        .nodes
                        .iter()
                        .map(|&i| {
                            let a = alpha.get(s).and_then(|v| v.get(i)).copied().unwrap_or(1.0);
                            let c = c_all.get(s).and_then(|v| v.get(i)).copied().unwrap_or(0.0);
                            a * c
                        })
                        .collect();
                    let d_el = sp.mobility.diffusivity_in_gel(sp.diffusivity, el.gel, ep.temperature) * v_elem;
                    let df = kernel.diffusion_current_rhs(FARADAY * d_el, el_z, &el_c_ion).map_err(|err| Error::element(el.label, err))?;
                    for (&ni, &val) in el.nodes.iter().zip(&df) {
                        if let Some(slot) = f.get_mut(ni) {
                            *slot += val;
                        }
                    }
                }
                if buffer_eq {
                    let el_h: Vec<f64> = el.nodes.iter().map(|&i| h_nodal.get(i).copied().unwrap_or(0.0)).collect();
                    let el_oh: Vec<f64> = el.nodes.iter().map(|&i| oh_nodal.get(i).copied().unwrap_or(0.0)).collect();
                    let zp = ones_pos.get(..en).unwrap_or_default();
                    let zn = ones_neg.get(..en).unwrap_or_default();
                    let df_h = kernel
                        .diffusion_current_rhs(FARADAY * H_PLUS_DIFFUSIVITY * v_elem, zp, &el_h)
                        .map_err(|err| Error::element(el.label, err))?;
                    let df_oh = kernel
                        .diffusion_current_rhs(FARADAY * OH_MINUS_DIFFUSIVITY * v_elem, zn, &el_oh)
                        .map_err(|err| Error::element(el.label, err))?;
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

    // Helper: assemble (M, A, outflow_weights) for one species at given φ, α, temperature T, and viscosity.
    let assemble_species = |s: usize, phi: &[f64], alpha: Option<&[f64]>, temp: &[f64], visc: &[f64]| -> Result<(Csr<f64>, Csr<f64>, Vec<f64>)> {
        let sp = ep.species.get(s).ok_or_else(|| Error::Internal("species index out of range".into()))?;
        let (mut m_mat, mut a_mat) = (graph.zero_matrix(&transport_layout), graph.zero_matrix(&transport_layout));
        // Combine acid–base ionized fraction α(pH), Walden thermal mobility scaling μ(T)/μ(T_ref),
        // and Walden cosolute viscosity scaling 1 / η_rel(c).
        let combined_alpha: Option<Vec<f64>> = if alpha.is_some() || thermal_cfg.is_some() || has_viscosity {
            Some(
                (0..n_nodes)
                    .map(|i| {
                        let a = alpha.and_then(|v| v.get(i).copied()).unwrap_or(1.0);
                        let tm = thermal_cfg.map_or(1.0, |tc| tc.mobility_factor(temp.get(i).copied().unwrap_or(ep.temperature)));
                        let vf = if has_viscosity { visc.get(i).copied().unwrap_or(1.0) } else { 1.0 };
                        a * tm * vf
                    })
                    .collect(),
            )
        } else {
            None
        };
        for e in &mesh.elements {
            let el_phi: Vec<f64> = e.nodes.iter().map(|&i| phi.get(i).copied().unwrap_or(0.0)).collect();
            let el_alpha: Option<Vec<f64>> = combined_alpha.as_ref().map(|a| e.nodes.iter().map(|&i| a.get(i).copied().unwrap_or(1.0)).collect());
            let t_elem = if !e.nodes.is_empty() {
                e.nodes.iter().map(|&i| temp.get(i).copied().unwrap_or(ep.temperature)).sum::<f64>() / e.nodes.len() as f64
            } else {
                ep.temperature
            };
            let v_elem = if has_viscosity && !e.nodes.is_empty() {
                e.nodes.iter().map(|&i| visc.get(i).copied().unwrap_or(1.0)).sum::<f64>() / e.nodes.len() as f64
            } else {
                1.0
            };
            let d_base = sp.mobility.diffusivity_in_gel(sp.diffusivity, e.gel, ep.temperature);
            let d_eff = match thermal_cfg {
                Some(tc) => d_base * tc.diffusivity_factor(t_elem) * v_elem,
                None => d_base * v_elem,
            };
            let eof = if ep.electroosmotic { e.eof_mobility * thermal_cfg.map_or(1.0, |tc| tc.mobility_factor(t_elem)) * v_elem } else { 0.0 };
            let (me, ae) = if integrator == TimeIntegrator::Fct {
                e.kernel()?
                    .advection_diffusion_galerkin_with_alpha(d_eff, &el_phi, el_alpha.as_deref(), |em| sp.mobility.evaluate_in_gel(em, e.gel), eof)
                    .map_err(|err| Error::element(e.label, err))?
            } else {
                e.kernel()?
                    .advection_diffusion_supg_with_alpha(d_eff, &el_phi, el_alpha.as_deref(), |em| sp.mobility.evaluate_in_gel(em, e.gel), eof)
                    .map_err(|err| Error::element(e.label, err))?
            };
            add_block(&mut m_mat, &transport_layout, &e.nodes, DofSet::CONCENTRATION, &me.data)?;
            add_block(&mut a_mat, &transport_layout, &e.nodes, DofSet::CONCENTRATION, &ae.data)?;
        }
        let targets = sp_outflow.get(s).ok_or_else(|| Error::Internal("outflow targets out of range".into()))?;
        let fw = add_outflow_boundary(model, mesh, &transport_layout, targets, phi, sp, ep.electroosmotic, combined_alpha.as_deref(), &mut a_mat)?;
        Ok((m_mat, a_mat, fw))
    };

    // Initial coupled electric state at t = 0.
    update_chemistry(&mut c_cur, &mut ph_cur, &nodal_e_mag, &temp_cur, &mut nodal_sigma, &mut nodal_alpha, &mut nodal_visc_factor);
    let (phi_init, _, _, _) = solve_phi(&nodal_sigma, &c_cur, &nodal_alpha, &ph_cur, &nodal_visc_factor)?;
    update_nodal_e_mag(&phi_init, &mut nodal_e_mag)?;
    update_chemistry(&mut c_cur, &mut ph_cur, &nodal_e_mag, &temp_cur, &mut nodal_sigma, &mut nodal_alpha, &mut nodal_visc_factor);
    let (mut phi_cur, mut last_k, mut last_f, mut last_factor_entries) = solve_phi(&nodal_sigma, &c_cur, &nodal_alpha, &ph_cur, &nodal_visc_factor)?;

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
    let mut temperature_frames: Vec<Vec<f64>> = if thermal_cfg.is_some() { Vec::with_capacity(frame_indices.len()) } else { Vec::new() };
    let mut max_temp_rise = 0.0f64;

    if ep.transient.is_none() {
        // Steady coupled solve by Picard iteration.
        let mut converged = false;
        let mut last_outflow_w = vec![vec![0.0; n_nodes]; n_species];
        for iter in 0..ep.nonlinear.max_iterations {
            fieldcraft_model::progress::check().map_err(Error::Model)?;
            total_picard += 1;
            let phi_old = phi_cur.clone();
            let c_old = c_cur.clone();
            let t_old = temp_cur.clone();
            let mut max_dc = 0.0f64;
            let mut max_dt = 0.0f64;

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
                let (_, a_mat, fw) = assemble_species(s, &phi_cur, alpha, &temp_cur, &nodal_visc_factor)?;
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
            if let (Some(ts), Some(tc)) = (&thermal_sys, thermal_cfg) {
                let f_q = ThermalSystem::joule_rhs(mesh, &nodal_sigma, &phi_cur)?;
                let t_new = ts.solve(&temp_cur, &f_q, &f_q)?;
                let omega = if iter == 0 { 1.0 } else { ep.nonlinear.relaxation };
                let t_scale = tc.reference_temperature.max(1.0);
                for ((dst, &p), &nw) in temp_cur.iter_mut().zip(&t_old).zip(&t_new) {
                    let upd = (1.0 - omega) * p + omega * nw;
                    let rel = (upd - p).abs() / t_scale;
                    if rel > max_dt {
                        max_dt = rel;
                    }
                    *dst = upd;
                }
            }
            update_chemistry(&mut c_cur, &mut ph_cur, &nodal_e_mag, &temp_cur, &mut nodal_sigma, &mut nodal_alpha, &mut nodal_visc_factor);
            let (phi_new, k_new, f_new, fe_new) = solve_phi(&nodal_sigma, &c_cur, &nodal_alpha, &ph_cur, &nodal_visc_factor)?;
            let phi_scale = phi_new.iter().map(|v| v.abs()).fold(1.0e-12f64, f64::max);
            let max_dphi = phi_new.iter().zip(&phi_old).map(|(a, b)| (a - b).abs() / phi_scale).fold(0.0f64, f64::max);
            phi_cur = phi_new;
            last_k = k_new;
            last_f = f_new;
            last_factor_entries = fe_new;
            update_nodal_e_mag(&phi_cur, &mut nodal_e_mag)?;
            if max_dc <= ep.nonlinear.tolerance && max_dphi <= ep.nonlinear.tolerance && max_dt <= ep.nonlinear.tolerance {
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
        detector_tracker.sample_all(0.0, &c_cur, true);
        potential_frames.push(phi_cur.clone());
        conductivity_frames.push(nodal_sigma.clone());
        if buffer_eq {
            ph_frames.push(ph_cur.clone());
        }
        if let Some(tc) = thermal_cfg {
            for &ti in &temp_cur {
                let rise = ti - tc.reference_temperature;
                if rise > max_temp_rise {
                    max_temp_rise = rise;
                }
            }
            temperature_frames.push(temp_cur.clone());
        }
    } else {
        // Transient coupled θ-method with Picard iteration per increment.
        // Cache initial A^0 (and FCT operator when using FEM-FCT) and outflow weights.
        let mut prev_a: Vec<Option<Csr<f64>>> = vec![None; n_species];
        let mut prev_fct: Vec<Option<FctOperator>> = vec![None; n_species];
        let mut prev_flux_out = vec![0.0; n_species];
        for s in 0..n_species {
            if counter_ion_idx == Some(s) {
                continue;
            }
            let alpha = buffer_eq.then(|| nodal_alpha.get(s).map(Vec::as_slice)).flatten();
            let (m0, a0, fw0) = assemble_species(s, &phi_cur, alpha, &temp_cur, &nodal_visc_factor)?;
            if let Some(slot) = prev_flux_out.get_mut(s) {
                *slot = dot_slice(&fw0, c_cur.get(s).map(Vec::as_slice).unwrap_or_default());
            }
            if integrator == TimeIntegrator::Fct
                && let Some(slot) = prev_fct.get_mut(s)
            {
                *slot = Some(FctOperator::build(&m0, &a0));
            }
            if let Some(slot) = prev_a.get_mut(s) {
                *slot = Some(a0);
            }
        }
        let mut f_q_prev = if thermal_sys.is_some() { ThermalSystem::joule_rhs(mesh, &nodal_sigma, &phi_cur)? } else { Vec::new() };

        let mut next_frame = 0usize;
        let rec0 = frame_indices.first() == Some(&0);
        detector_tracker.sample_all(0.0, &c_cur, rec0);
        if rec0 {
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
            if thermal_cfg.is_some() {
                temperature_frames.push(temp_cur.clone());
            }
            next_frame = 1;
        }

        let mut cur_prescribed = sp_prescribed.clone();
        let mut ac_prev = vec![0.0; n_nodes];
        let mut mc_prev = vec![0.0; n_nodes];
        let mut c_hist = vec![0.0; n_nodes];
        let mut c_prev2_step: Option<Vec<Vec<f64>>> = None;
        let n_stages = if integrator == TimeIntegrator::TrBdf2 { 2usize } else { 1usize };

        for step_k in 1..=n_increments {
            fieldcraft_model::progress::check().map_err(Error::Model)?;
            let t_prev = (step_k - 1) as f64 * dt;
            let t_next = step_k as f64 * dt;
            let c_inc_start = c_cur.clone();
            let t_inc_start = temp_cur.clone();
            let f_q_inc_start = f_q_prev.clone();

            for stage in 0..n_stages {
                let (t_st_prev, t_st_next, dt_lhs, dt_exp, f_w_prev, f_w_next, hist_blend) = match integrator {
                    TimeIntegrator::Theta | TimeIntegrator::Fct => {
                        (t_prev, t_next, theta * dt, (1.0 - theta) * dt, (1.0 - theta) * dt, theta * dt, None)
                    }
                    TimeIntegrator::Bdf2 => {
                        if step_k >= 2 && c_prev2_step.is_some() {
                            (t_prev, t_next, (2.0 / 3.0) * dt, 0.0, 0.0, (2.0 / 3.0) * dt, Some((4.0 / 3.0, -1.0 / 3.0)))
                        } else {
                            (t_prev, t_next, dt, 0.0, 0.0, dt, None)
                        }
                    }
                    TimeIntegrator::TrBdf2 => {
                        let t_star = t_prev + TR_BDF2_GAMMA * dt;
                        if stage == 0 {
                            // Stage 1: trapezoidal over γ Δt.
                            (t_prev, t_star, TR_BDF2_ALPHA * dt, TR_BDF2_ALPHA * dt, TR_BDF2_ALPHA * dt, TR_BDF2_ALPHA * dt, None)
                        } else {
                            // Stage 2: BDF2 over (1 − γ) Δt blending c* and c^n.
                            (t_star, t_next, TR_BDF2_ALPHA * dt, 0.0, 0.0, TR_BDF2_ALPHA * dt, Some((TR_BDF2_W1, TR_BDF2_W0)))
                        }
                    }
                };

                // Evaluate stage-end prescribed BCs and explicit RHS terms once per stage.
                let mut explicit_rhs: Vec<Vec<f64>> = vec![Vec::new(); n_species];
                let mut sp_fct_theta: Vec<f64> = vec![theta; n_species];
                let mut sp_f_prev_rhs: Vec<Vec<f64>> = vec![Vec::new(); n_species];
                let mut sp_f_next_rhs: Vec<Vec<f64>> = vec![Vec::new(); n_species];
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
                                *slot = Some(base * amp.value(t_st_next));
                            }
                        }
                    }
                    let (dt_exp_s, fw_p_s, fw_n_s) = if integrator == TimeIntegrator::Fct {
                        let pres_s = cur_prescribed.get(s).map(Vec::as_slice).unwrap_or_default();
                        let c_prev_s = c_cur.get(s).map(Vec::as_slice);
                        let th_s = prev_fct.get(s).and_then(Option::as_ref).map_or(0.5, |f| f.cfl_theta(dt, pres_s, c_prev_s));
                        if let Some(slot) = sp_fct_theta.get_mut(s) {
                            *slot = th_s;
                        }
                        ((1.0 - th_s) * dt, (1.0 - th_s) * dt, th_s * dt)
                    } else {
                        (dt_exp, f_w_prev, f_w_next)
                    };
                    let mut rhs_extra = vec![0.0; n_nodes];
                    if dt_exp_s > 0.0
                        && let (Some(Some(a_prev)), Some(c_p)) = (prev_a.get(s), c_cur.get(s))
                    {
                        a_prev.mul(c_p, &mut ac_prev);
                        for (r, &ac) in rhs_extra.iter_mut().zip(&ac_prev) {
                            *r -= dt_exp_s * ac;
                        }
                    }
                    let mut fp_vec = vec![0.0; n_nodes];
                    let mut fn_vec = vec![0.0; n_nodes];
                    if let Some(bf) = sp_base_flux.get(s) {
                        for ((fp, fnx), &b) in fp_vec.iter_mut().zip(&mut fn_vec).zip(bf) {
                            *fp += fw_p_s * b;
                            *fnx += fw_n_s * b;
                        }
                    }
                    if let Some(sf) = sp_scaled_flux.get(s) {
                        for (amp, vec_f) in sf {
                            let sp_v = fw_p_s * amp.value(t_st_prev);
                            let sn_v = fw_n_s * amp.value(t_st_next);
                            for ((fp, fnx), &vf) in fp_vec.iter_mut().zip(&mut fn_vec).zip(vec_f) {
                                *fp += sp_v * vf;
                                *fnx += sn_v * vf;
                            }
                        }
                    }
                    for ((r, &fp), &fnx) in rhs_extra.iter_mut().zip(&fp_vec).zip(&fn_vec) {
                        *r += fp + fnx;
                    }
                    if let Some(slot) = explicit_rhs.get_mut(s) {
                        *slot = rhs_extra;
                    }
                    if integrator == TimeIntegrator::Fct {
                        if let Some(slot) = sp_f_prev_rhs.get_mut(s) {
                            *slot = fp_vec;
                        }
                        if let Some(slot) = sp_f_next_rhs.get_mut(s) {
                            *slot = fn_vec;
                        }
                    }
                }

                let c_stage_start = c_cur.clone();
                let mut last_a: Vec<Option<Csr<f64>>> = vec![None; n_species];
                let mut last_fct: Vec<Option<FctOperator>> = vec![None; n_species];
                let mut last_fw: Vec<Vec<f64>> = vec![vec![0.0; n_nodes]; n_species];
                let mut last_fq = f_q_prev.clone();
                let mut stage_converged = false;
                let solve_thermal_this_stage = thermal_cfg.is_some_and(|tc| !tc.transient_heat || stage + 1 == n_stages);

                for iter in 0..ep.nonlinear.max_iterations {
                    fieldcraft_model::progress::check().map_err(Error::Model)?;
                    total_picard += 1;
                    let phi_old = phi_cur.clone();
                    let c_old = c_cur.clone();
                    let t_old = temp_cur.clone();
                    let mut max_dc = 0.0f64;
                    let mut max_dt = 0.0f64;

                    if solve_thermal_this_stage && let (Some(ts), Some(tc)) = (&thermal_sys, thermal_cfg) {
                        let f_q = ThermalSystem::joule_rhs(mesh, &nodal_sigma, &phi_cur)?;
                        let t_new = ts.solve(&t_inc_start, &f_q_inc_start, &f_q)?;
                        let omega = if iter == 0 { 1.0 } else { ep.nonlinear.relaxation };
                        let t_scale = tc.reference_temperature.max(1.0);
                        for ((dst, &p), &nw) in temp_cur.iter_mut().zip(&t_old).zip(&t_new) {
                            let upd = (1.0 - omega) * p + omega * nw;
                            let rel = (upd - p).abs() / t_scale;
                            if rel > max_dt {
                                max_dt = rel;
                            }
                            *dst = upd;
                        }
                        last_fq = f_q;
                    }

                    for s in 0..n_species {
                        if counter_ion_idx == Some(s) {
                            continue;
                        }
                        let alpha = buffer_eq.then(|| nodal_alpha.get(s).map(Vec::as_slice)).flatten();
                        let (m_mat, a_mat, fw) = assemble_species(s, &phi_cur, alpha, &temp_cur, &nodal_visc_factor)?;
                        let c_a = c_stage_start.get(s).map(Vec::as_slice).unwrap_or_default();
                        if let Some((w_a, w_b)) = hist_blend {
                            let c_b_vec =
                                if integrator == TimeIntegrator::TrBdf2 { c_inc_start.get(s) } else { c_prev2_step.as_ref().and_then(|v| v.get(s)) };
                            let c_b = c_b_vec.map(Vec::as_slice).unwrap_or(c_a);
                            for ((ch, &va), &vb) in c_hist.iter_mut().zip(c_a).zip(c_b) {
                                *ch = w_a * va + w_b * vb;
                            }
                            m_mat.mul(&c_hist, &mut mc_prev);
                        } else {
                            m_mat.mul(c_a, &mut mc_prev);
                        }
                        let dt_lhs_s = if integrator == TimeIntegrator::Fct { sp_fct_theta.get(s).copied().unwrap_or(0.5) * dt } else { dt_lhs };
                        let lhs = m_mat.add_scaled(dt_lhs_s, &a_mat)?;
                        let extra = explicit_rhs.get(s).map(Vec::as_slice).unwrap_or_default();
                        for (m_val, &e_val) in mc_prev.iter_mut().zip(extra) {
                            *m_val += e_val;
                        }
                        let prescribed = cur_prescribed.get(s).map(Vec::as_slice).unwrap_or_default();
                        let free_sys = FreeSystem::build(&lhs, prescribed);
                        let c_new = if integrator == TimeIntegrator::Fct {
                            let fct_cur = FctOperator::build(&m_mat, &a_mat);
                            let th_s = sp_fct_theta.get(s).copied().unwrap_or(0.5);
                            let lhs_lo = fct_cur.low_order_lhs(th_s * dt);
                            let fs_lo = FreeSystem::build(&lhs_lo, prescribed);
                            let pre_lo = if fs_lo.a_ff.n > 0 { Some(Preconditioner::ilu0(&fs_lo.a_ff)?) } else { None };
                            // Try fast Galerkin ILU(0) first; fall back to the strictly diagonally
                            // dominant M-matrix `ILU(0)(M_L + θ Δt L)` if high local Cr causes
                            // skew-advection pivot blowup.
                            let u_ho = if let Some(p_lo) = &pre_lo {
                                let b_f = free_sys.reduced_rhs(&lhs, &mc_prev, prescribed);
                                let init_x = || -> Vec<f64> {
                                    free_sys.free_to_node.iter().map(|&i| c_cur.get(s).and_then(|v| v.get(i)).copied().unwrap_or(0.0)).collect()
                                };
                                let mut x_f = init_x();
                                let stats = match Preconditioner::ilu0(&free_sys.a_ff)
                                    .and_then(|p_ho| solve_gmres(&free_sys.a_ff, &p_ho, &b_f, &mut x_f, gmres_opts))
                                {
                                    Ok(st) => st,
                                    Err(Error::NotConverged(_)) => {
                                        x_f = init_x();
                                        solve_gmres(&free_sys.a_ff, p_lo, &b_f, &mut x_f, gmres_opts)?
                                    }
                                    Err(e) => return Err(e),
                                };
                                if let Some(it) = total_gmres.get_mut(s) {
                                    *it += stats.iterations;
                                }
                                free_sys.expand(&x_f, prescribed)
                            } else {
                                free_sys.expand(&[], prescribed)
                            };
                            let fct_prev_ref = prev_fct.get(s).and_then(Option::as_ref).unwrap_or(&fct_cur);
                            let fp_s = sp_f_prev_rhs.get(s).map(Vec::as_slice).unwrap_or_default();
                            let fn_s = sp_f_next_rhs.get(s).map(Vec::as_slice).unwrap_or_default();
                            let rhs_corr = fct_limited_rhs(&fct_cur, fct_prev_ref, c_a, &u_ho, fp_s, fn_s, dt, th_s, prescribed);
                            let c_lim = if let Some(pre) = &pre_lo {
                                let b_f = fs_lo.reduced_rhs(&lhs_lo, &rhs_corr, prescribed);
                                let mut x_f: Vec<f64> =
                                    fs_lo.free_to_node.iter().map(|&i| c_cur.get(s).and_then(|v| v.get(i)).copied().unwrap_or(0.0)).collect();
                                let stats = solve_gmres(&fs_lo.a_ff, pre, &b_f, &mut x_f, gmres_opts)?;
                                if let Some(it) = total_gmres.get_mut(s) {
                                    *it += stats.iterations;
                                }
                                fs_lo.expand(&x_f, prescribed)
                            } else {
                                fs_lo.expand(&[], prescribed)
                            };
                            if let Some(slot) = last_fct.get_mut(s) {
                                *slot = Some(fct_cur);
                            }
                            c_lim
                        } else if free_sys.a_ff.n == 0 {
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

                    update_chemistry(&mut c_cur, &mut ph_cur, &nodal_e_mag, &temp_cur, &mut nodal_sigma, &mut nodal_alpha, &mut nodal_visc_factor);
                    let (phi_new, k_new, f_new, fe_new) = solve_phi(&nodal_sigma, &c_cur, &nodal_alpha, &ph_cur, &nodal_visc_factor)?;
                    let phi_scale = phi_new.iter().map(|v| v.abs()).fold(1.0e-12f64, f64::max);
                    let max_dphi = phi_new.iter().zip(&phi_old).map(|(a, b)| (a - b).abs() / phi_scale).fold(0.0f64, f64::max);
                    phi_cur = phi_new;
                    last_k = k_new;
                    last_f = f_new;
                    last_factor_entries = fe_new;
                    update_nodal_e_mag(&phi_cur, &mut nodal_e_mag)?;

                    if max_dc <= ep.nonlinear.tolerance && max_dphi <= ep.nonlinear.tolerance && max_dt <= ep.nonlinear.tolerance {
                        stage_converged = true;
                        break;
                    }
                }

                if !stage_converged {
                    nonconverged_steps += 1;
                }
                prev_a = last_a;
                if integrator == TimeIntegrator::Fct {
                    prev_fct = last_fct;
                }
                if solve_thermal_this_stage {
                    f_q_prev = last_fq;
                }

                // Accumulate eluted mass across outflow boundaries for this stage.
                let stage_dt = t_st_next - t_st_prev;
                let out_w = if integrator == TimeIntegrator::Theta { theta } else { 0.5 };
                let mut cur_flux_out = vec![0.0; n_species];
                for s in 0..n_species {
                    let flux_next = match (last_fw.get(s), c_cur.get(s)) {
                        (Some(fw), Some(cs)) => dot_slice(fw, cs),
                        _ => 0.0,
                    };
                    let flux_prev = prev_flux_out.get(s).copied().unwrap_or(0.0);
                    if let Some(te) = total_eluted.get_mut(s) {
                        *te += stage_dt * (out_w * flux_next + (1.0 - out_w) * flux_prev);
                    }
                    if let Some(cf) = cur_flux_out.get_mut(s) {
                        *cf = flux_next;
                    }
                }
                prev_flux_out = cur_flux_out;
            }

            c_prev2_step = Some(c_inc_start);

            if let Some(tc) = thermal_cfg {
                for &ti in &temp_cur {
                    let rise = ti - tc.reference_temperature;
                    if rise > max_temp_rise {
                        max_temp_rise = rise;
                    }
                }
            }

            let rec = frame_indices.get(next_frame) == Some(&step_k);
            detector_tracker.sample_all(t_next, &c_cur, rec);
            if rec {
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
                if thermal_cfg.is_some() {
                    temperature_frames.push(temp_cur.clone());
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

    let (resolutions, min_resolution) = compute_band_resolutions(&species_results, ep);
    let detectors = detector_tracker.finish();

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
        resolutions,
        min_resolution,
        detectors,
        temperature_frames,
        max_temperature_rise: max_temp_rise,
    })
}
