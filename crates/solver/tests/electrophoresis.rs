//! Verification tests for Tier 1 electric conduction and electrophoresis (2D & 3D, steady &
//! transient):
//! 1. Exact Ohm's law, uniform electric field, electrode currents, and Joule power in 2D & 3D.
//! 2. Neumann current-density boundary condition in 2D & 3D.
//! 3. Exact closed-form Gaussian band drift–diffusion (centroid, variance, amplitude, mass).
//! 4. Exact closed-form steady advection–diffusion Peclet profile.
//! 5. Full 100 bp DNA ladder separation in 1% agarose / 1× TAE (2D) and 0.5× TBE (3D),
//!    including Joule-power comparison between TAE and 0.5× TBE.
//! 6. Native PAGE DNA separation (8% PAGE / 1× TBE) and SDS-PAGE protein ladder separation
//!    (10% SDS-PAGE / 1× TGS).
//! 7. Bit-for-bit determinism across thread counts and hostile-input refusals.

use std::collections::BTreeSet;

use fieldcraft_model::{
    AcidBase, BoundaryCondition, BufferPreset, CouplingMode, DNA_FREE_MOBILITY, Detector, DetectorKind, Electric, Electrophoresis,
    ElectrophoresisNonlinear, ElectrophoresisTransient, ElementKind, FARADAY, Formulation, GAS_CONSTANT, GelKind, InitialConcentration, IonPreset,
    LadderPreset, Load, Material, MobilityLaw, Model, Procedure, REFERENCE_TEMPERATURE, Section, SectionKind, Set, Species, Step, Target,
    ThermalCoupling, TimeIntegrator, ViscosityPreset, dna_agarose_diffusivity, dna_free_diffusivity, gel_material,
};
use fieldcraft_solver::{Limits, preview_electrophoresis_initial, solve_electric, solve_electrophoresis};

/// Build a structured 2D `Quad4` rectangular channel mesh on `[0, lx] × [0, ly]` (metres) with
/// `nx × ny` elements and named boundary sets `cathode` (x = 0), `anode` (x = lx), `gel` (all
/// elements).
fn bset(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| (*s).to_string()).collect()
}

fn rect_channel_2d(lx: f64, ly: f64, thickness: f64, nx: usize, ny: usize, material: Material) -> Model {
    let mut m = Model::default();
    for iy in 0..=ny {
        let y = ly * iy as f64 / ny as f64;
        for ix in 0..=nx {
            let x = lx * ix as f64 / nx as f64;
            let label = (iy * (nx + 1) + ix + 1) as u32;
            m.set_node(label, [x, y, 0.0]).unwrap();
        }
    }
    let mut all_elems = Vec::with_capacity(nx * ny);
    let mut cathode_edges = Vec::new();
    let mut anode_edges = Vec::new();
    let mut cathode_nodes = Vec::new();
    let mut anode_nodes = Vec::new();
    for iy in 0..=ny {
        cathode_nodes.push((iy * (nx + 1) + 1) as u32);
        anode_nodes.push((iy * (nx + 1) + nx + 1) as u32);
    }
    let mut el_id = 1u32;
    for iy in 0..ny {
        for ix in 0..nx {
            let n0 = (iy * (nx + 1) + ix + 1) as u32;
            let n1 = n0 + 1;
            let n2 = ((iy + 1) * (nx + 1) + ix + 2) as u32;
            let n3 = ((iy + 1) * (nx + 1) + ix + 1) as u32;
            m.set_element(el_id, ElementKind::Quad4, vec![n0, n1, n2, n3]).unwrap();
            all_elems.push(el_id);
            if ix == 0 {
                // Edge 4 (1-based) of Quad4 is n3 -> n0 (left boundary x = 0).
                cathode_edges.push(fieldcraft_model::ElementEdge { element: el_id, edge: 4 });
            }
            if ix + 1 == nx {
                // Edge 2 (1-based) of Quad4 is n1 -> n2 (right boundary x = lx).
                anode_edges.push(fieldcraft_model::ElementEdge { element: el_id, edge: 2 });
            }
            el_id += 1;
        }
    }
    m.add_set("gel", Set { elements: all_elems, ..Set::default() }).unwrap();
    m.add_set("cathode", Set { nodes: cathode_nodes, edges: cathode_edges, ..Set::default() }).unwrap();
    m.add_set("anode", Set { nodes: anode_nodes, edges: anode_edges, ..Set::default() }).unwrap();
    m.add_material("Gel", material).unwrap();
    m.add_section(
        "GelSec",
        Section {
            set: "gel".into(),
            material: "Gel".into(),
            kind: SectionKind::PlaneStress { thickness },
            formulation: Formulation::default(),
            reference_point: None,
        },
    )
    .unwrap();
    m
}

/// Build a structured 3D `Hex8` rectangular channel mesh on `[0, lx] × [0, ly] × [0, lz]` with
/// `nx × ny × nz` elements and sets `gel`, `cathode` (x = 0), `anode` (x = lx).
fn rect_channel_3d(lx: f64, ly: f64, lz: f64, nx: usize, ny: usize, nz: usize, material: Material) -> Model {
    let mut m = Model::default();
    let node_id = |ix: usize, iy: usize, iz: usize| -> u32 { ((iz * (ny + 1) + iy) * (nx + 1) + ix + 1) as u32 };
    for iz in 0..=nz {
        let z = lz * iz as f64 / nz as f64;
        for iy in 0..=ny {
            let y = ly * iy as f64 / ny as f64;
            for ix in 0..=nx {
                let x = lx * ix as f64 / nx as f64;
                m.set_node(node_id(ix, iy, iz), [x, y, z]).unwrap();
            }
        }
    }
    let mut cathode_nodes = Vec::new();
    let mut anode_nodes = Vec::new();
    for iz in 0..=nz {
        for iy in 0..=ny {
            cathode_nodes.push(node_id(0, iy, iz));
            anode_nodes.push(node_id(nx, iy, iz));
        }
    }
    let mut all_elems = Vec::with_capacity(nx * ny * nz);
    let mut cathode_faces = Vec::new();
    let mut anode_faces = Vec::new();
    let mut el_id = 1u32;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let nodes = vec![
                    node_id(ix, iy, iz),
                    node_id(ix + 1, iy, iz),
                    node_id(ix + 1, iy + 1, iz),
                    node_id(ix, iy + 1, iz),
                    node_id(ix, iy, iz + 1),
                    node_id(ix + 1, iy, iz + 1),
                    node_id(ix + 1, iy + 1, iz + 1),
                    node_id(ix, iy + 1, iz + 1),
                ];
                m.set_element(el_id, ElementKind::Hex8, nodes).unwrap();
                all_elems.push(el_id);
                // Hex8 faces in FieldCraft (1-based): 1=-z, 2=+z, 3=-y, 4=+x, 5=+y, 6=-x.
                if ix == 0 {
                    cathode_faces.push(fieldcraft_model::ElementFace { element: el_id, face: 6 });
                }
                if ix + 1 == nx {
                    anode_faces.push(fieldcraft_model::ElementFace { element: el_id, face: 4 });
                }
                el_id += 1;
            }
        }
    }
    m.add_set("gel", Set { elements: all_elems, ..Set::default() }).unwrap();
    m.add_set("cathode", Set { nodes: cathode_nodes, faces: cathode_faces, ..Set::default() }).unwrap();
    m.add_set("anode", Set { nodes: anode_nodes, faces: anode_faces, ..Set::default() }).unwrap();
    m.add_material("Gel", material).unwrap();
    m.add_section(
        "GelSec",
        Section {
            set: "gel".into(),
            material: "Gel".into(),
            kind: SectionKind::Solid {},
            formulation: Formulation::default(),
            reference_point: None,
        },
    )
    .unwrap();
    m
}

#[test]
fn ohms_law_2d_and_3d_rectangular_channel() {
    let (lx, ly, lz) = (0.10, 0.02, 0.005); // 100 × 20 × 5 mm gel
    let voltage = 50.0; // 50 V -> 500 V/m (5 V/cm)
    let mat_tae = gel_material(GelKind::Agarose { concentration_percent: 1.0 }, BufferPreset::Tae1x).unwrap();
    let sigma = mat_tae.electric.unwrap().conductivity.axes()[0];
    let expected_i = sigma * voltage * (ly * lz) / lx;
    let expected_p = voltage * expected_i;

    // 2D check
    let mut m2 = rect_channel_2d(lx, ly, lz, 20, 4, mat_tae.clone());
    m2.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m2.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: voltage }).unwrap();
    let mut step = Step::new("Ohm2D", Procedure::ElectricConduction {});
    step.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m2.add_step(step, None).unwrap();

    let r2 = solve_electric(&m2, Some("Ohm2D"), &Limits::default()).unwrap();
    for (&label, &phi) in r2.nodes.iter().zip(&r2.potential) {
        let x = m2.node(label).unwrap().xyz[0];
        let exact = voltage * x / lx;
        assert!((phi - exact).abs() < 1e-11, "2D φ mismatch at x={x}: {phi} vs {exact}");
    }
    for e in &r2.electric_field {
        assert!((e[0] + voltage / lx).abs() < 1e-9, "2D E_x={}", e[0]);
        assert!(e[1].abs() < 1e-9);
    }
    let i_anode = r2.electrodes.iter().find(|e| e.name == "anode_v").unwrap().current;
    let i_cathode = r2.electrodes.iter().find(|e| e.name == "cathode_v").unwrap().current;
    assert!((i_anode - expected_i).abs() / expected_i < 1e-11, "2D I_anode={i_anode}, expected={expected_i}");
    assert!((i_cathode + expected_i).abs() / expected_i < 1e-11, "2D I_cathode={i_cathode}");
    assert!((r2.total_power - expected_p).abs() / expected_p < 1e-11, "2D power={}, expected={expected_p}", r2.total_power);

    // 3D check
    let mut m3 = rect_channel_3d(lx, ly, lz, 10, 2, 2, mat_tae);
    m3.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m3.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: voltage }).unwrap();
    let mut step3 = Step::new("Ohm3D", Procedure::ElectricConduction {});
    step3.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m3.add_step(step3, None).unwrap();

    let r3 = solve_electric(&m3, Some("Ohm3D"), &Limits::default()).unwrap();
    let i3 = r3.electrodes.iter().find(|e| e.name == "anode_v").unwrap().current;
    assert!((i3 - expected_i).abs() / expected_i < 1e-11, "3D I_anode={i3}, expected={expected_i}");
    assert!((r3.total_power - expected_p).abs() / expected_p < 1e-11, "3D power={}, expected={expected_p}", r3.total_power);
}

#[test]
fn current_density_neumann_bc_2d_and_3d() {
    let (lx, ly, lz) = (0.08, 0.02, 0.004);
    let sigma = 0.12;
    let j_in = 60.0; // A/m² entering at x = lx
    let mat = Material { electric: Some(Electric::isotropic(sigma)), ..Material::default() };
    let expected_v_max = j_in * lx / sigma;

    // 2D
    let mut m2 = rect_channel_2d(lx, ly, lz, 16, 2, mat.clone());
    m2.add_boundary_condition("ground", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m2.add_load("j_anode", Load::CurrentDensity { set: "anode".into(), density: j_in }).unwrap();
    let mut s2 = Step::new("Current2D", Procedure::ElectricConduction {});
    s2.boundary_conditions = bset(&["ground"]);
    s2.loads = bset(&["j_anode"]);
    m2.add_step(s2, None).unwrap();
    let r2 = solve_electric(&m2, Some("Current2D"), &Limits::default()).unwrap();
    let max_v2 = r2.potential.iter().copied().fold(0.0f64, f64::max);
    assert!((max_v2 - expected_v_max).abs() / expected_v_max < 1e-11, "2D max_v={max_v2}, expected={expected_v_max}");

    // 3D
    let mut m3 = rect_channel_3d(lx, ly, lz, 8, 2, 2, mat);
    m3.add_boundary_condition("ground", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m3.add_load("j_anode", Load::CurrentDensity { set: "anode".into(), density: j_in }).unwrap();
    let mut s3 = Step::new("Current3D", Procedure::ElectricConduction {});
    s3.boundary_conditions = bset(&["ground"]);
    s3.loads = bset(&["j_anode"]);
    m3.add_step(s3, None).unwrap();
    let r3 = solve_electric(&m3, Some("Current3D"), &Limits::default()).unwrap();
    let max_v3 = r3.potential.iter().copied().fold(0.0f64, f64::max);
    assert!((max_v3 - expected_v_max).abs() / expected_v_max < 1e-11, "3D max_v={max_v3}, expected={expected_v_max}");
}

#[test]
fn gaussian_band_drift_diffusion_matches_analytic_solution() {
    // 1D Gaussian drift-diffusion embedded in a 2D channel:
    // c(x, t) = c0 * (σ0 / σ(t)) * exp(-(x - x0 - v t)² / (2 σ(t)²)), σ(t)² = σ0² + 2 D t.
    let (lx, ly, lz) = (0.06, 0.004, 0.001);
    let voltage = 30.0; // E_x = -500 V/m
    let mu = -3.0e-8; // m²/(V·s) -> v_x = +1.5e-5 m/s
    let diff = 2.0e-9; // m²/s
    let v_x = mu * (-voltage / lx);
    let x0 = 0.010;
    let sigma0 = 0.002;
    let t_end = 1200.0; // travels 18 mm to x = 28 mm

    let mat = Material { electric: Some(Electric::isotropic(0.12)), ..Material::default() };
    let mut m = rect_channel_2d(lx, ly, lz, 120, 2, mat);
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: voltage }).unwrap();

    let sp = Species {
        name: "tracer".into(),
        valence: -1.0,
        diffusivity: diff,
        mobility: MobilityLaw::Constant { mobility: mu },
        initial: InitialConcentration::Gaussian { center: [x0, 0.0, 0.0], sigma: [sigma0, 0.0, 0.0], amplitude: 1.0, background: 0.0 },
        acid_base: AcidBase::Strong,
        viscosity: None,
    };
    let ep = Electrophoresis {
        species: vec![sp],
        transient: Some(ElectrophoresisTransient { end_time: t_end, increment: 10.0, theta: 0.5, frames: 13, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("DriftDiff", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("DriftDiff"), &Limits::default()).unwrap();
    let sr = res.species_by_name("tracer").unwrap();

    let exact_x = x0 + v_x * t_end;
    let exact_sigma = (sigma0 * sigma0 + 2.0 * diff * t_end).sqrt();
    let exact_peak = sigma0 / exact_sigma;

    let got_x = sr.centroid_history.last().unwrap()[0];
    let got_sigma = sr.spread_history.last().unwrap()[0];
    let mass0 = sr.mass_history[0];
    let mass_end = *sr.mass_history.last().unwrap();

    assert!((got_x - exact_x).abs() / exact_x < 0.005, "centroid x: got {got_x:.6}, exact {exact_x:.6}");
    assert!((got_sigma - exact_sigma).abs() / exact_sigma < 0.02, "spread σ: got {got_sigma:.6}, exact {exact_sigma:.6}");
    assert!((sr.peak_concentration - exact_peak).abs() / exact_peak < 0.02, "peak: got {:.5}, exact {exact_peak:.5}", sr.peak_concentration);
    assert!((mass_end - mass0).abs() / mass0 < 1e-4, "mass drift: {mass0:.6e} -> {mass_end:.6e}");
}

#[test]
fn steady_state_advection_diffusion_matches_peclet_closed_form() {
    // Steady 1D advection-diffusion: c(0) = 0, c(L) = 1 -> c(x) = (exp(Pe x/L) - 1) / (exp(Pe) - 1).
    let (lx, ly, lz) = (0.05, 0.005, 0.001);
    let pe_global = 8.0;
    let diff = 1.0e-8;
    let v_x = pe_global * diff / lx;
    let voltage = 5.0; // E_x = -100 V/m
    let mu = -v_x / (voltage / lx);

    let mat = Material { electric: Some(Electric::isotropic(0.1)), ..Material::default() };
    let mut m = rect_channel_2d(lx, ly, lz, 80, 2, mat);
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: voltage }).unwrap();
    m.add_boundary_condition("c_in", BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: "ion".into(), value: 0.0 })
        .unwrap();
    m.add_boundary_condition("c_out", BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: "ion".into(), value: 1.0 })
        .unwrap();

    let ep = Electrophoresis {
        species: vec![Species {
            name: "ion".into(),
            valence: -1.0,
            diffusivity: diff,
            mobility: MobilityLaw::Constant { mobility: mu },
            initial: InitialConcentration::Uniform { value: 0.0 },
            acid_base: AcidBase::Strong,
            viscosity: None,
        }],
        transient: None,
        electroosmotic: false,
        joule_heating: false,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("SteadyAD", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v", "c_in", "c_out"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("SteadyAD"), &Limits::default()).unwrap();
    let c = res.species_by_name("ion").unwrap().concentration();
    let denom = pe_global.exp() - 1.0;
    let mut max_err = 0.0f64;
    for (&label, &ci) in res.nodes.iter().zip(c) {
        let x = m.node(label).unwrap().xyz[0];
        let exact = ((pe_global * x / lx).exp() - 1.0) / denom;
        max_err = max_err.max((ci - exact).abs());
    }
    assert!(max_err < 2e-3, "steady SUPG Peclet profile max error {max_err}");
}

#[test]
fn dna_100bp_ladder_separates_in_agarose_tae_2d_and_tbe_3d() {
    // Standard 80 mm × 10 mm × 5 mm 1% agarose gel run at 5 V/cm (40 V) for 30 min (1800 s).
    let (lx, ly, lz) = (0.080, 0.010, 0.005);
    let voltage = 40.0; // 500 V/m = 5 V/cm
    let gel = GelKind::Agarose { concentration_percent: 1.0 };
    let well = InitialConcentration::Gaussian {
        center: [0.008, 0.0, 0.0],
        sigma: [0.0008, 0.0, 0.0], // ~1.9 mm FWHM sample well
        amplitude: 1.0,
        background: 0.0,
    };
    let ladder = LadderPreset::Dna100bp.species(gel, well.clone(), REFERENCE_TEMPERATURE).unwrap();

    // 2D channel in 1× TAE
    let mat_tae = gel_material(gel, BufferPreset::Tae1x).unwrap();
    let mut m_tae = rect_channel_2d(lx, ly, lz, 160, 2, mat_tae);
    m_tae.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m_tae.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: voltage }).unwrap();
    let ep_tae = Electrophoresis {
        species: ladder.clone(),
        transient: Some(ElectrophoresisTransient { end_time: 1800.0, increment: 15.0, theta: 0.5, frames: 10, integrator: TimeIntegrator::Theta }),
        electroosmotic: true,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step_tae = Step::new("LadderTAE", Procedure::Electrophoresis(ep_tae));
    step_tae.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m_tae.add_step(step_tae, None).unwrap();

    let res_tae = solve_electrophoresis(&m_tae, Some("LadderTAE"), &Limits::default()).unwrap();
    assert_eq!(res_tae.species.len(), 7);
    assert_eq!(res_tae.times.len(), 10);

    // Smaller fragments must migrate farther toward the anode (+x).
    let mut prev_x = f64::INFINITY;
    for sp in &res_tae.species {
        let x_end = sp.centroid_history.last().unwrap()[0];
        let m0 = sp.mass_history[0];
        let m_end = *sp.mass_history.last().unwrap();
        assert!(x_end > 0.015, "{} migrated only to {:.1} mm", sp.name, x_end * 1000.0);
        assert!(x_end < prev_x, "{} ({:.2} mm) must trail shorter fragment ({:.2} mm)", sp.name, x_end * 1000.0, prev_x * 1000.0);
        assert!((m_end - m0).abs() / m0 < 1e-3, "{} mass changed: {m0:.4e} -> {m_end:.4e}", sp.name);
        prev_x = x_end;
    }
    // Check band resolution between 100 bp and 1500 bp: should separate by > 10 mm in 30 min at 5 V/cm!
    let x_100 = res_tae.species_by_name("dna_100bp").unwrap().centroid_history.last().unwrap()[0];
    let x_1500 = res_tae.species_by_name("dna_1500bp").unwrap().centroid_history.last().unwrap()[0];
    assert!(x_100 - x_1500 > 0.010, "100 bp ({:.1} mm) vs 1500 bp ({:.1} mm) separation too small", x_100 * 1000.0, x_1500 * 1000.0);

    // 3D slab in 0.5× TBE: compare Joule power (0.5× TBE runs ~half the heat of 1× TAE at same V).
    let mat_tbe05 = gel_material(gel, BufferPreset::Tbe05x).unwrap();
    let mut m_tbe = rect_channel_3d(lx, ly, lz, 40, 2, 1, mat_tbe05);
    m_tbe.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m_tbe.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: voltage }).unwrap();
    let ep_tbe = Electrophoresis {
        species: vec![ladder[0].clone(), ladder[3].clone(), ladder[6].clone()], // 100, 500, 1500 bp
        transient: Some(ElectrophoresisTransient { end_time: 1800.0, increment: 30.0, theta: 0.5, frames: 5, integrator: TimeIntegrator::Theta }),
        electroosmotic: true,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step_tbe = Step::new("LadderTBE3D", Procedure::Electrophoresis(ep_tbe));
    step_tbe.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m_tbe.add_step(step_tbe, None).unwrap();

    let res_tbe = solve_electrophoresis(&m_tbe, Some("LadderTBE3D"), &Limits::default()).unwrap();
    assert!(res_tbe.electric.total_power < 0.55 * res_tae.electric.total_power, "0.5x TBE should dissipate ~half the Joule power of 1x TAE");
    let x3_100 = res_tbe.species_by_name("dna_100bp").unwrap().centroid_history.last().unwrap()[0];
    let x3_500 = res_tbe.species_by_name("dna_500bp").unwrap().centroid_history.last().unwrap()[0];
    let x3_1500 = res_tbe.species_by_name("dna_1500bp").unwrap().centroid_history.last().unwrap()[0];
    assert!(x3_100 > x3_500 && x3_500 > x3_1500);
}

#[test]
fn page_dna_and_sds_page_protein_ladder_separation() {
    let (lx, ly, lz) = (0.080, 0.010, 0.001);
    let voltage = 120.0; // 15 V/cm typical for PAGE mini-gel
    let well = InitialConcentration::Gaussian { center: [0.006, 0.0, 0.0], sigma: [0.0008, 0.0, 0.0], amplitude: 1.0, background: 0.0 };

    // 10% SDS-PAGE in 1× TGS with 7-band protein ladder (15 to 130 kDa).
    let sds_gel = GelKind::SdsPage { total_percent: 10.0, crosslinker_percent: 2.6 };
    let mat_sds = gel_material(sds_gel, BufferPreset::Tgs1x).unwrap();
    let mut m = rect_channel_2d(lx, ly, lz, 120, 2, mat_sds);
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: voltage }).unwrap();

    let prot_ladder = LadderPreset::ProteinSdsPage.species(sds_gel, well, REFERENCE_TEMPERATURE).unwrap();
    let ep = Electrophoresis {
        species: prot_ladder,
        transient: Some(ElectrophoresisTransient { end_time: 1200.0, increment: 20.0, theta: 0.5, frames: 5, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("SdsPage", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("SdsPage"), &Limits::default()).unwrap();
    let mut prev_x = f64::INFINITY;
    for sp in &res.species {
        let x = sp.centroid_history.last().unwrap()[0];
        assert!(x < prev_x, "{} ({:.2} mm) must migrate slower than smaller protein ({:.2} mm)", sp.name, x * 1000.0, prev_x * 1000.0);
        prev_x = x;
    }
    let x_15 = res.species_by_name("prot_15kDa").unwrap().centroid_history.last().unwrap()[0];
    let x_130 = res.species_by_name("prot_130kDa").unwrap().centroid_history.last().unwrap()[0];
    assert!(x_15 - x_130 > 0.015, "SDS-PAGE 15 vs 130 kDa separation {:.1} mm too small", (x_15 - x_130) * 1000.0);
}

#[test]
fn electrophoresis_is_thread_deterministic_and_refuses_hostile_inputs() {
    let gel = GelKind::Agarose { concentration_percent: 1.0 };
    let mat = gel_material(gel, BufferPreset::Tae1x).unwrap();
    let mut m = rect_channel_2d(0.04, 0.01, 0.005, 30, 2, mat);
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 20.0 }).unwrap();
    let well = InitialConcentration::Box { min: [0.004, 0.0, -1.0], max: [0.006, 0.01, 1.0], value: 1.0, background: 0.0 };
    let sp = Species {
        name: "dna_500bp".into(),
        valence: -240.0,
        diffusivity: 5e-12,
        mobility: MobilityLaw::DnaAgarose { base_pairs: 500.0, gel_percent: 1.0, mu0: -3.7e-8 },
        initial: well,
        acid_base: AcidBase::Strong,
        viscosity: None,
    };
    let ep = Electrophoresis {
        species: vec![sp.clone()],
        transient: Some(ElectrophoresisTransient { end_time: 600.0, increment: 30.0, theta: 1.0, frames: 4, integrator: TimeIntegrator::Theta }),
        electroosmotic: true,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("Det", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m.add_step(step, None).unwrap();

    let r1 = fieldcraft_parallel::with_threads(1, || solve_electrophoresis(&m, Some("Det"), &Limits::default()).unwrap());
    let r4 = fieldcraft_parallel::with_threads(4, || solve_electrophoresis(&m, Some("Det"), &Limits::default()).unwrap());
    assert_eq!(r1, r4, "electrophoresis must be bit-for-bit identical across thread counts");

    // Hostile: steady electrophoresis with no concentration BC must return an error, never panic.
    let ep_steady = Electrophoresis {
        species: vec![sp],
        transient: None,
        electroosmotic: false,
        joule_heating: false,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut bad = Step::new("BadSteady", Procedure::Electrophoresis(ep_steady));
    bad.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m.add_step(bad, None).unwrap();
    assert!(solve_electrophoresis(&m, Some("BadSteady"), &Limits::default()).is_err());

    // Hostile: electric conduction with no voltage BC must return Singular, never panic.
    m.add_step(Step::new("NoVolt", Procedure::ElectricConduction {}), None).unwrap();
    assert!(solve_electric(&m, Some("NoVolt"), &Limits::default()).is_err());
}

#[test]
fn open_outflow_2d_and_3d_elutes_band_cleanly_without_pileup() {
    // A Gaussian band launched at x0 = 15 mm in a 40 mm channel at v = 2e-5 m/s reaches the
    // exit at t = (40 - 15) mm / 0.02 mm/s = 1250 s; by t = 2200 s it should have completely
    // exited with exact mass conservation (final_mass + total_eluted == initial_mass) and zero
    // boundary pileup.
    let (lx, ly, lz) = (0.040, 0.008, 0.004);
    let voltage = 20.0; // E_x = -500 V/m
    let mu = -4.0e-8; // v_x = +2.0e-5 m/s
    let diff = 1.0e-10;
    let x0 = 0.015;
    let sigma0 = 0.0015;
    let t_end = 2200.0;

    let mat = Material { electric: Some(Electric::isotropic(0.12)), ..Material::default() };
    let sp = Species {
        name: "band".into(),
        valence: -1.0,
        diffusivity: diff,
        mobility: MobilityLaw::Constant { mobility: mu },
        initial: InitialConcentration::Gaussian { center: [x0, 0.0, 0.0], sigma: [sigma0, 0.0, 0.0], amplitude: 1.0, background: 0.0 },
        acid_base: AcidBase::Strong,
        viscosity: None,
    };

    for is_3d in [false, true] {
        let mut m = if is_3d { rect_channel_3d(lx, ly, lz, 40, 2, 1, mat.clone()) } else { rect_channel_2d(lx, ly, lz, 60, 2, mat.clone()) };
        m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
        m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: voltage }).unwrap();
        m.add_boundary_condition("exit_open", BoundaryCondition::SpeciesOutflow { target: Target::Set("anode".into()), species: None }).unwrap();

        let ep = Electrophoresis {
            species: vec![sp.clone()],
            transient: Some(ElectrophoresisTransient { end_time: t_end, increment: 20.0, theta: 0.5, frames: 23, integrator: TimeIntegrator::Theta }),
            electroosmotic: false,
            joule_heating: false,
            temperature: REFERENCE_TEMPERATURE,
            coupling: CouplingMode::Dilute,
            nonlinear: ElectrophoresisNonlinear::default(),
            thermal_coupling: None,
            detectors: Vec::new(),
        };
        let mut step = Step::new("Elute", Procedure::Electrophoresis(ep));
        step.boundary_conditions = bset(&["cathode_v", "anode_v", "exit_open"]);
        m.add_step(step, None).unwrap();

        let res = solve_electrophoresis(&m, Some("Elute"), &Limits::default()).unwrap();
        let sr = res.species_by_name("band").unwrap();
        let m0 = sr.mass_history[0];
        let m_end = *sr.mass_history.last().unwrap();
        let balance = (m_end + sr.total_eluted - m0).abs() / m0;
        assert!(m_end < 0.01 * m0, "is_3d={is_3d}: band should have exited cleanly, remaining {:.2}%", 100.0 * m_end / m0);
        assert!(sr.peak_concentration < 0.02, "is_3d={is_3d}: no boundary pileup expected, peak={}", sr.peak_concentration);
        assert!(balance < 5e-3, "is_3d={is_3d}: mass + eluted ({:.6e} + {:.6e}) != initial ({:.6e}), rel={balance:.3e}", m_end, sr.total_eluted, m0);

        // Breakthrough peak should occur near t = (lx - x0) / v = 1250 s.
        let (peak_frame, _) = sr.eluted_flux_history.iter().enumerate().fold((0, 0.0), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
        let t_peak = res.times[peak_frame];
        assert!((t_peak - 1250.0).abs() <= 150.0, "is_3d={is_3d}: breakthrough peak at t={t_peak} s, expected ~1250 s");
    }
}

#[test]
fn dna_ladder_3400s_with_outflow_elutes_fast_bands_without_pileup() {
    // Same 60 × 8 × 4 mm 1% agarose channel as dna-ladder, extended to 3400 s with open outflow
    // on the anode: 100 bp and 200 bp elute cleanly out of the channel while slower bands remain
    // cleanly separated inside, and total mass + eluted mass is conserved for every band.
    let (lx, ly, lz) = (0.060, 0.008, 0.004);
    let gel = GelKind::Agarose { concentration_percent: 1.0 };
    let mat = gel_material(gel, BufferPreset::Tae1x).unwrap();
    let mut m = rect_channel_3d(lx, ly, lz, 60, 2, 1, mat);
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 30.0 }).unwrap();
    m.add_boundary_condition("anode_out", BoundaryCondition::SpeciesOutflow { target: Target::Set("anode".into()), species: None }).unwrap();

    let well = InitialConcentration::Gaussian { center: [0.008, 0.004, 0.002], sigma: [0.0008, 0.0, 0.0], amplitude: 1.0, background: 0.0 };
    let species = LadderPreset::Dna100bp.species(gel, well, REFERENCE_TEMPERATURE).unwrap();
    let ep = Electrophoresis {
        species,
        transient: Some(ElectrophoresisTransient { end_time: 3400.0, increment: 30.0, theta: 0.5, frames: 18, integrator: TimeIntegrator::Theta }),
        electroosmotic: true,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("Run3400", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v", "anode_out"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("Run3400"), &Limits::default()).unwrap();
    let s100 = res.species_by_name("dna_100bp").unwrap();
    let s1500 = res.species_by_name("dna_1500bp").unwrap();
    // 100 bp should have fully exited by 3400 s without piling up on the anode.
    assert!(s100.mass_history.last().unwrap() / s100.mass_history[0] < 0.05, "100 bp should have eluted by 3400 s");
    assert!(s100.peak_concentration < 0.05, "100 bp piled up on anode: peak={}", s100.peak_concentration);
    // 1500 bp should still be cleanly inside the gel.
    assert!(s1500.mass_history.last().unwrap() / s1500.mass_history[0] > 0.95, "1500 bp should still be inside the gel");
    for sp in &res.species {
        let m0 = sp.mass_history[0];
        let m_end = *sp.mass_history.last().unwrap();
        let rel = (m_end + sp.total_eluted - m0).abs() / m0;
        assert!(rel < 5e-3, "{} mass+eluted drift: rel={rel:.3e}", sp.name);
    }
}

#[test]
fn planck_henderson_liquid_junction_potential_matches_closed_form() {
    // 1D 1:1 strong electrolyte (NaCl) spanning c_left = 10 mM to c_right = 50 mM with zero net
    // current (cathode grounded at 0 V, anode insulated). Closed-form Planck–Henderson potential:
    //   Δφ = (R T / F) * ((D_+ - D_-) / (D_+ + D_-)) * ln(c_left / c_right).
    // Since D_Cl > D_Na, D_+ - D_- < 0 and ln(10/50) < 0, so Δφ > 0 at the high-concentration side.
    let (lx, ly, lz) = (0.020, 0.004, 0.001);
    let c_left = 10.0;
    let c_right = 50.0;
    let t = REFERENCE_TEMPERATURE;
    let mut na = IonPreset::Sodium.species(GelKind::FreeSolution, InitialConcentration::Uniform { value: 30.0 }, t);
    let mut cl = IonPreset::Chloride.species(GelKind::FreeSolution, InitialConcentration::Uniform { value: 30.0 }, t);
    na.initial = InitialConcentration::Interface { axis: 0, position: 0.5 * lx, width: 0.002, left: c_left, right: c_right };
    cl.initial = InitialConcentration::Interface { axis: 0, position: 0.5 * lx, width: 0.002, left: c_left, right: c_right };

    let mat = Material { electric: Some(Electric::isotropic(0.1)), ..Material::default() };
    let mut m = rect_channel_2d(lx, ly, lz, 80, 1, mat);
    m.add_boundary_condition("ground", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("cl_l", BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: "Cl".into(), value: c_left })
        .unwrap();
    m.add_boundary_condition("cl_r", BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: "Cl".into(), value: c_right })
        .unwrap();

    let ep = Electrophoresis {
        species: vec![cl.clone(), na.clone()],
        transient: None,
        electroosmotic: false,
        joule_heating: false,
        temperature: t,
        coupling: CouplingMode::Electroneutral { counter_ion: Some("Na".into()), diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 40, tolerance: 1e-8, relaxation: 0.8 },
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("PlanckHenderson", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["ground", "cl_l", "cl_r"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("PlanckHenderson"), &Limits::default()).unwrap();
    let phi_right: f64 = res
        .nodes
        .iter()
        .zip(&res.electric.potential)
        .filter(|&(l, _)| (m.node(*l).unwrap().xyz[0] - lx).abs() < 1e-9)
        .map(|(_, &p)| p)
        .next()
        .unwrap();

    let expected = (GAS_CONSTANT * t / FARADAY) * ((na.diffusivity - cl.diffusivity) / (na.diffusivity + cl.diffusivity)) * (c_left / c_right).ln();
    assert!(
        (phi_right - expected).abs() / expected.abs() < 0.02,
        "Planck–Henderson Δφ: got {:.4} mV, expected {:.4} mV",
        phi_right * 1e3,
        expected * 1e3
    );
}

#[test]
fn strong_electrolyte_itp_matches_kohlrausch_regulating_function() {
    // Strong-ion anionic ITP in a 60 mm channel:
    //   LE = Cl⁻ (c_L = 20 mM, |μ_L| = 7.91e-8), x > 12 mm
    //   TE = slow strong anion (c_T0 = 20 mM, |μ_T| = 2.0e-8), x < 12 mm
    //   Counter-ion = Na⁺ (μ_C = 5.19e-8), eliminated by exact electroneutrality
    // Closed-form Kohlrausch adjusted TE concentration:
    //   c_T_adj = c_L * (|μ_T| / |μ_L|) * ((|μ_L| + μ_C) / (|μ_T| + μ_C)).
    let (lx, ly, lz) = (0.060, 0.004, 0.001);
    let c_le = 20.0;
    let c_te0 = 20.0;
    let x_init = 0.012;
    let t = REFERENCE_TEMPERATURE;

    let mut cl = IonPreset::Chloride.species(GelKind::FreeSolution, InitialConcentration::Uniform { value: 0.0 }, t);
    cl.initial = InitialConcentration::Interface { axis: 0, position: x_init, width: 0.0012, left: 0.0, right: c_le };
    let mu_te: f64 = -2.0e-8;
    let d_te = mu_te.abs() * GAS_CONSTANT * t / FARADAY;
    let te = Species {
        name: "TE".into(),
        valence: -1.0,
        diffusivity: d_te,
        mobility: MobilityLaw::Constant { mobility: mu_te },
        initial: InitialConcentration::Interface { axis: 0, position: x_init, width: 0.0012, left: c_te0, right: 0.0 },
        acid_base: AcidBase::Strong,
        viscosity: None,
    };
    let na = IonPreset::Sodium.species(GelKind::FreeSolution, InitialConcentration::Uniform { value: c_le }, t);

    let mu_l = cl.mobility.evaluate(0.0).abs();
    let mu_t = te.mobility.evaluate(0.0).abs();
    let mu_c = na.mobility.evaluate(0.0).abs();
    let krf_te = c_le * (mu_t / mu_l) * ((mu_l + mu_c) / (mu_t + mu_c));

    let mat = Material { electric: Some(Electric::isotropic(0.1)), ..Material::default() };
    let mut m = rect_channel_2d(lx, ly, lz, 120, 1, mat);
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 40.0 }).unwrap();
    m.add_boundary_condition(
        "te_cath",
        BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: "TE".into(), value: c_te0 },
    )
    .unwrap();
    m.add_boundary_condition("cl_cath", BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: "Cl".into(), value: 0.0 })
        .unwrap();
    m.add_boundary_condition("cl_an", BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: "Cl".into(), value: c_le })
        .unwrap();
    m.add_boundary_condition("te_an", BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: "TE".into(), value: 0.0 })
        .unwrap();

    let ep = Electrophoresis {
        species: vec![cl, te, na],
        transient: Some(ElectrophoresisTransient { end_time: 600.0, increment: 10.0, theta: 1.0, frames: 7, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: t,
        coupling: CouplingMode::Electroneutral { counter_ion: Some("Na".into()), diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 25, tolerance: 1e-6, relaxation: 0.8 },
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("StrongITP", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v", "te_cath", "cl_cath", "cl_an", "te_an"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("StrongITP"), &Limits::default()).unwrap();
    assert!(res.picard_iterations > 0);
    assert_eq!(res.potential_frames.len(), res.times.len());
    assert_eq!(res.conductivity_frames.len(), res.times.len());

    let cl_end = res.species_by_name("Cl").unwrap().concentration();
    let te_end = res.species_by_name("TE").unwrap().concentration();
    let mut xs_cl: Vec<(f64, f64, f64, f64)> = res
        .nodes
        .iter()
        .enumerate()
        .filter(|&(_, l)| m.node(*l).unwrap().xyz[1].abs() < 1e-9)
        .map(|(i, l)| (m.node(*l).unwrap().xyz[0], cl_end[i], te_end[i], res.electric.electric_field[i][0].abs()))
        .collect();
    xs_cl.sort_by(|a, b| a.0.total_cmp(&b.0));

    let x_front = xs_cl.iter().find(|r| r.1 >= 0.5 * c_le).map(|r| r.0).unwrap();
    assert!(x_front > x_init + 0.010, "ITP front did not advance enough: x_front = {:.1} mm", x_front * 1e3);
    assert!(x_front < lx - 0.008, "ITP front exited domain: x_front = {:.1} mm", x_front * 1e3);

    let plateau: Vec<&(f64, f64, f64, f64)> = xs_cl.iter().filter(|r| r.0 >= x_init + 0.004 && r.0 <= x_front - 0.004).collect();
    assert!(!plateau.is_empty(), "adjusted TE plateau missing (x_front={:.1} mm)", x_front * 1e3);
    let te_plateau: f64 = plateau.iter().map(|r| r.2).sum::<f64>() / plateau.len() as f64;
    let e_te: f64 = plateau.iter().map(|r| r.3).sum::<f64>() / plateau.len() as f64;
    let le_zone: Vec<&(f64, f64, f64, f64)> = xs_cl.iter().filter(|r| r.0 >= x_front + 0.005 && r.0 <= lx - 0.003).collect();
    let e_le: f64 = le_zone.iter().map(|r| r.3).sum::<f64>() / le_zone.len() as f64;

    assert!(
        (te_plateau - krf_te).abs() / krf_te < 0.05,
        "adjusted TE plateau {te_plateau:.3} mM vs Kohlrausch {krf_te:.3} mM (x_front={:.1} mm)",
        x_front * 1e3
    );
    let expected_e_ratio = mu_l / mu_t;
    let got_e_ratio = e_te / e_le;
    assert!(
        (got_e_ratio - expected_e_ratio).abs() / expected_e_ratio < 0.05,
        "E_TE/E_LE = {got_e_ratio:.3} vs expected |μ_L|/|μ_T| = {expected_e_ratio:.3}"
    );
}

#[test]
fn weak_buffer_dna_itp_stacks_three_dna_bands_in_agarose_channel() {
    // 60 × 8 × 4 mm 1% agarose channel (same geometry as dna-ladder!), running classic
    // weak-buffer anionic ITP (Tris⁺ pKa 8.06 counter-ion, Cl⁻ LE 20 mM, Glycinate⁻ pKa 9.78 TE
    // 20 mM) with three initially wide, diffuse DNA bands (100 bp, 500 bp, 1500 bp) loaded in the
    // TE/sample zone. As the ITP interface sweeps past them, the self-adjusting electric field
    // jump and pH shift compress all three DNA bands tightly onto the moving boundary, amplifying
    // their peak concentration and shrinking their spatial spread!
    let (lx, ly, lz) = (0.060, 0.008, 0.004);
    let gel = GelKind::Agarose { concentration_percent: 1.0 };
    let t = REFERENCE_TEMPERATURE;
    let x_init = 0.012;

    let mut cl = IonPreset::Chloride.species(gel, InitialConcentration::Uniform { value: 0.0 }, t);
    cl.initial = InitialConcentration::Interface { axis: 0, position: x_init, width: 0.0012, left: 0.0, right: 20.0 };

    let mut gly = IonPreset::Glycinate.species(gel, InitialConcentration::Uniform { value: 0.0 }, t);
    gly.initial = InitialConcentration::Interface { axis: 0, position: x_init, width: 0.0012, left: 20.0, right: 0.0 };

    let mut tris = IonPreset::Tris.species(gel, InitialConcentration::Uniform { value: 40.0 }, t);
    tris.initial = InitialConcentration::Interface { axis: 0, position: x_init, width: 0.0012, left: 20.0, right: 40.0 };

    let dna_well = InitialConcentration::Gaussian { center: [0.009, 0.004, 0.002], sigma: [0.0035, 0.0, 0.0], amplitude: 0.001, background: 0.0 };
    let make_dna = |bp: f64| Species {
        name: format!("dna_{}bp", bp as u32),
        valence: -1.0,
        diffusivity: dna_agarose_diffusivity(bp, 1.0, t),
        mobility: MobilityLaw::DnaAgarose { base_pairs: bp, gel_percent: 1.0, mu0: DNA_FREE_MOBILITY },
        initial: dna_well.clone(),
        acid_base: AcidBase::Strong,
        viscosity: None,
    };

    let mat = gel_material(gel, BufferPreset::Tae1x).unwrap();
    let mut m = rect_channel_3d(lx, ly, lz, 60, 1, 1, mat);
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 120.0 }).unwrap();
    m.add_boundary_condition(
        "gly_c",
        BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: "Glycinate".into(), value: 20.0 },
    )
    .unwrap();
    m.add_boundary_condition(
        "tris_c",
        BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: "Tris".into(), value: 20.0 },
    )
    .unwrap();
    m.add_boundary_condition("cl_c", BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: "Cl".into(), value: 0.0 })
        .unwrap();
    m.add_boundary_condition("cl_a", BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: "Cl".into(), value: 20.0 })
        .unwrap();
    m.add_boundary_condition("tris_a", BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: "Tris".into(), value: 40.0 })
        .unwrap();
    m.add_boundary_condition(
        "gly_a",
        BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: "Glycinate".into(), value: 0.0 },
    )
    .unwrap();
    m.add_boundary_condition("dna_exit", BoundaryCondition::SpeciesOutflow { target: Target::Set("anode".into()), species: None }).unwrap();

    let ep = Electrophoresis {
        species: vec![cl, gly, tris, make_dna(100.0), make_dna(500.0), make_dna(1500.0)],
        transient: Some(ElectrophoresisTransient { end_time: 900.0, increment: 15.0, theta: 1.0, frames: 11, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: t,
        coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 25, tolerance: 1e-6, relaxation: 0.8 },
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("DnaITP", Procedure::Electrophoresis(ep.clone()));
    step.boundary_conditions = bset(&["cathode_v", "anode_v", "gly_c", "tris_c", "cl_c", "cl_a", "tris_a", "gly_a", "dna_exit"]);
    m.add_step(step, None).unwrap();

    let res1 = solve_electrophoresis(&m, Some("DnaITP"), &Limits::default()).unwrap();

    // Check bit-for-bit thread determinism on a short 10-step coupled slice so the test stays fast.
    let mut ep_short = ep;
    ep_short.transient =
        Some(ElectrophoresisTransient { end_time: 150.0, increment: 15.0, theta: 1.0, frames: 4, integrator: TimeIntegrator::Theta });
    let mut step_short = Step::new("DnaITP_Short", Procedure::Electrophoresis(ep_short));
    step_short.boundary_conditions = bset(&["cathode_v", "anode_v", "gly_c", "tris_c", "cl_c", "cl_a", "tris_a", "gly_a", "dna_exit"]);
    m.add_step(step_short, None).unwrap();
    let det1 = fieldcraft_parallel::with_threads(1, || solve_electrophoresis(&m, Some("DnaITP_Short"), &Limits::default()).unwrap());
    let det4 = fieldcraft_parallel::with_threads(4, || solve_electrophoresis(&m, Some("DnaITP_Short"), &Limits::default()).unwrap());
    assert_eq!(det1, det4, "Tier 2 weak-buffer ITP must be bit-for-bit deterministic across thread counts");

    assert_eq!(res1.ph_frames.len(), res1.times.len());
    let ph_end = res1.ph_frames.last().unwrap();
    let ph_min = ph_end.iter().copied().fold(f64::INFINITY, f64::min);
    let ph_max = ph_end.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(ph_min < 8.25 && ph_max > 8.65, "expected Tris–HCl to Tris–Glycine pH jump, got [{ph_min:.2}, {ph_max:.2}]");

    for name in ["dna_100bp", "dna_500bp", "dna_1500bp"] {
        let sr = res1.species_by_name(name).unwrap();
        let sigma0 = sr.spread_history[0][0];
        let sigma_end = sr.spread_history.last().unwrap()[0];
        let peak0 = sr.frames[0].iter().copied().fold(0.0f64, f64::max);
        let peak_end = sr.peak_concentration;
        let x_end = sr.centroid_history.last().unwrap()[0];
        eprintln!(
            "{name}: x_end={:.1} mm, sigma {:.2} -> {:.2} mm (compression {:.2}x), peak {:.4} -> {:.4} (gain {:.2}x)",
            x_end * 1e3,
            sigma0 * 1e3,
            sigma_end * 1e3,
            sigma0 / sigma_end,
            peak0,
            peak_end,
            peak_end / peak0
        );
        assert!(sigma_end < 0.6 * sigma0, "{name} did not stack/compress: sigma {sigma0:.4} -> {sigma_end:.4}");
        assert!(peak_end > 1.5 * peak0, "{name} did not amplify peak: {peak0:.5} -> {peak_end:.5}");
        assert!(x_end > x_init + 0.005, "{name} did not advance with ITP front: x_end={:.1} mm", x_end * 1e3);
        assert!(sr.enrichment_factor > 4.0 && sr.compression_ratio > 2.2);
    }
}

#[test]
fn resolution_plate_count_and_virtual_detector_electropherogram() {
    let mat = gel_material(GelKind::Agarose { concentration_percent: 1.0 }, BufferPreset::Tae1x).unwrap();
    let mut m = rect_channel_2d(0.060, 0.006, 0.003, 100, 1, mat);
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 30.0 }).unwrap();
    m.add_boundary_condition("anode_out", BoundaryCondition::SpeciesOutflow { target: Target::Set("anode".into()), species: None }).unwrap();

    let t = REFERENCE_TEMPERATURE;
    let well = InitialConcentration::Gaussian { center: [0.008, 0.003, 0.0], sigma: [0.0008, 0.0, 0.0], amplitude: 1.0, background: 0.0 };
    let make_dna = |bp: f64| Species {
        name: format!("dna_{}bp", bp as u32),
        valence: -1.0,
        diffusivity: dna_agarose_diffusivity(bp, 1.0, t),
        mobility: MobilityLaw::DnaAgarose { base_pairs: bp, gel_percent: 1.0, mu0: DNA_FREE_MOBILITY },
        initial: well.clone(),
        acid_base: AcidBase::Strong,
        viscosity: None,
    };
    let ep = Electrophoresis {
        species: vec![make_dna(100.0), make_dna(500.0), make_dna(1500.0)],
        transient: Some(ElectrophoresisTransient { end_time: 2400.0, increment: 15.0, theta: 0.5, frames: 25, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: t,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: vec![
            Detector { name: "LIF_22mm".into(), kind: DetectorKind::Plane { axis: 0, position: 0.022, half_width: 0.0004 } },
            Detector { name: "Spot_22mm".into(), kind: DetectorKind::Point { position: [0.022, 0.003, 0.0] } },
        ],
    };
    let mut step = Step::new("DetRun", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v", "anode_out"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("DetRun"), &Limits::default()).unwrap();
    assert_eq!(res.resolutions.len(), 2);
    let min_rs = res.min_resolution.unwrap();
    assert!(min_rs > 1.5, "expected baseline spatial resolution > 1.5, got {min_rs:.2}");
    for sp in &res.species {
        assert!(sp.plate_count > 50.0, "{} plate count too low: {:.1}", sp.name, sp.plate_count);
    }

    let lif = res.detector_by_name("LIF_22mm").unwrap();
    assert_eq!(lif.species.len(), 3);
    let tr_100 = lif.species[0].retention_time.unwrap();
    let tr_500 = lif.species[1].retention_time.unwrap();
    let tr_1500 = lif.species[2].retention_time.unwrap();
    assert!(tr_100 < tr_500 && tr_500 < tr_1500, "retention times out of order: {tr_100:.0}, {tr_500:.0}, {tr_1500:.0}");
    assert_eq!(lif.temporal_resolutions.len(), 2);
    for pair in &lif.temporal_resolutions {
        assert!(pair.resolution > 0.6, "temporal resolution {}-{} = {:.2} < 0.6", pair.species_a, pair.species_b, pair.resolution);
    }
    assert!(
        lif.temporal_resolutions[1].resolution > lif.temporal_resolutions[0].resolution,
        "wider mobility gap (500–1500 bp) should resolve better than 100–500 bp: {:?}",
        lif.temporal_resolutions
    );
    let spot = res.detector_by_name("Spot_22mm").unwrap();
    assert!((spot.species[0].retention_time.unwrap() - tr_100).abs() < 30.0);
}

#[test]
fn geometry_agnostic_distance_and_potential_ics_on_l_shaped_channel() {
    let mut m = Model::default();
    let mat = gel_material(GelKind::Agarose { concentration_percent: 1.0 }, BufferPreset::Tae1x).unwrap();
    m.add_material("Gel", mat).unwrap();
    let h = 0.002;
    let mut grid = std::collections::BTreeMap::<(usize, usize), u32>::new();
    let mut next_node = 1u32;
    let is_in_l = |ix: usize, iy: usize| (ix < 14 && iy < 2) || ((12..14).contains(&ix) && iy < 14);
    for iy in 0..14 {
        for ix in 0..14 {
            if !is_in_l(ix, iy) {
                continue;
            }
            for (dx, dy) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                grid.entry((ix + dx, iy + dy)).or_insert_with(|| {
                    let l = next_node;
                    next_node += 1;
                    m.set_node(l, [(ix + dx) as f64 * h, (iy + dy) as f64 * h, 0.0]).unwrap();
                    l
                });
            }
        }
    }
    let mut next_el = 1u32;
    let mut all_el = Vec::new();
    let mut cathode = Vec::new();
    let mut anode = Vec::new();
    for iy in 0..14 {
        for ix in 0..14 {
            if !is_in_l(ix, iy) {
                continue;
            }
            let n0 = grid[&(ix, iy)];
            let n1 = grid[&(ix + 1, iy)];
            let n2 = grid[&(ix + 1, iy + 1)];
            let n3 = grid[&(ix, iy + 1)];
            m.set_element(next_el, ElementKind::Quad4, vec![n0, n1, n2, n3]).unwrap();
            all_el.push(next_el);
            next_el += 1;
        }
    }
    for (&(ix, iy), &label) in &grid {
        if ix == 0 && iy <= 2 {
            cathode.push(label);
        }
        if iy == 14 && (12..=14).contains(&ix) {
            anode.push(label);
        }
    }
    m.add_set("gel", Set { elements: all_el, ..Set::default() }).unwrap();
    m.add_set("cathode", Set { nodes: cathode, ..Set::default() }).unwrap();
    m.add_set("anode", Set { nodes: anode, ..Set::default() }).unwrap();
    m.add_section(
        "GelSec",
        Section {
            set: "gel".into(),
            material: "Gel".into(),
            kind: SectionKind::PlaneStress { thickness: 0.002 },
            formulation: Formulation::default(),
            reference_point: None,
        },
    )
    .unwrap();
    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 40.0 }).unwrap();

    let t = REFERENCE_TEMPERATURE;
    let sp_dist = Species {
        name: "band_dist".into(),
        valence: -1.0,
        diffusivity: dna_agarose_diffusivity(200.0, 1.0, t),
        mobility: MobilityLaw::DnaAgarose { base_pairs: 200.0, gel_percent: 1.0, mu0: DNA_FREE_MOBILITY },
        initial: InitialConcentration::DistanceBand { set: "cathode".into(), distance: 0.014, sigma: 0.002, amplitude: 1.0, background: 0.0 },
        acid_base: AcidBase::Strong,
        viscosity: None,
    };
    let sp_pot = Species {
        name: "band_pot".into(),
        valence: -1.0,
        diffusivity: dna_agarose_diffusivity(200.0, 1.0, t),
        mobility: MobilityLaw::DnaAgarose { base_pairs: 200.0, gel_percent: 1.0, mu0: DNA_FREE_MOBILITY },
        initial: InitialConcentration::PotentialBand { fraction: 0.30, sigma: 0.04, amplitude: 1.0, background: 0.0 },
        acid_base: AcidBase::Strong,
        viscosity: None,
    };
    let ep = Electrophoresis {
        species: vec![sp_dist, sp_pot],
        transient: Some(ElectrophoresisTransient { end_time: 1200.0, increment: 30.0, theta: 0.5, frames: 9, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: t,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("BentRun", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m.add_step(step, None).unwrap();

    let prev = preview_electrophoresis_initial(&m, Some("BentRun"), &Limits::default()).unwrap();
    assert_eq!(prev.times, vec![0.0]);
    let d0 = prev.species_by_name("band_dist").unwrap();
    assert!((d0.centroid_history[0][0] - 0.014).abs() < 0.002, "distance plug started at x={:.1} mm", d0.centroid_history[0][0] * 1e3);
    assert!(d0.peak_concentration > 0.9);

    let res = solve_electrophoresis(&m, Some("BentRun"), &Limits::default()).unwrap();
    for name in ["band_dist", "band_pot"] {
        let sr = res.species_by_name(name).unwrap();
        let c_end = sr.centroid_history.last().unwrap();
        assert!(
            c_end[0] > 0.023 && c_end[1] > 0.008,
            "{name} did not turn the 90° bend: final centroid = ({:.1}, {:.1}) mm",
            c_end[0] * 1e3,
            c_end[1] * 1e3
        );
    }
}

#[test]
fn coupled_joule_heating_matches_parabolic_temperature_and_bows_dna_band() {
    let (lx, ly, lz) = (0.040, 0.004, 0.006);
    let mat = gel_material(GelKind::Agarose { concentration_percent: 1.0 }, BufferPreset::Tae1x).unwrap();
    let sigma0 = mat.electric.unwrap().conductivity.axes()[0];
    let k_th = mat.thermal.unwrap().conductivity.unwrap().axes()[0];
    let mut m = rect_channel_3d(lx, ly, lz, 20, 1, 6, mat);

    let wall_nodes: Vec<u32> = m.nodes().iter().filter(|(_, n)| n.xyz[2].abs() < 1e-9 || (n.xyz[2] - lz).abs() < 1e-9).map(|(&l, _)| l).collect();
    m.add_set("cooling_walls", Set { nodes: wall_nodes, ..Set::default() }).unwrap();

    let v_anode = 200.0;
    let e_field = v_anode / lx;
    let q_iso = sigma0 * e_field * e_field;
    let dt_exact_iso = q_iso * lz * lz / (8.0 * k_th);

    m.add_boundary_condition("cathode_v", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_v", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: v_anode }).unwrap();
    m.add_boundary_condition(
        "wall_temp",
        BoundaryCondition::Temperature { target: Target::Set("cooling_walls".into()), value: REFERENCE_TEMPERATURE },
    )
    .unwrap();

    let dummy_sp = Species {
        name: "dna_500bp".into(),
        valence: -1.0,
        diffusivity: dna_agarose_diffusivity(500.0, 1.0, REFERENCE_TEMPERATURE),
        mobility: MobilityLaw::DnaAgarose { base_pairs: 500.0, gel_percent: 1.0, mu0: DNA_FREE_MOBILITY },
        initial: InitialConcentration::Gaussian { center: [0.008, 0.002, 0.003], sigma: [0.0012, 0.0, 0.0], amplitude: 1.0, background: 0.0 },
        acid_base: AcidBase::Strong,
        viscosity: None,
    };

    let ep_parabolic = Electrophoresis {
        species: vec![dummy_sp.clone()],
        transient: Some(ElectrophoresisTransient { end_time: 10.0, increment: 10.0, theta: 1.0, frames: 2, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear { max_iterations: 15, tolerance: 1e-6, relaxation: 1.0 },
        thermal_coupling: Some(ThermalCoupling {
            reference_temperature: REFERENCE_TEMPERATURE,
            conductivity_temp_coeff: 0.0,
            mobility_temp_coeff: 0.0,
            initial_temperature: REFERENCE_TEMPERATURE,
            transient_heat: false,
            ..ThermalCoupling::default()
        }),
        detectors: Vec::new(),
    };
    let mut step_par = Step::new("Parabolic", Procedure::Electrophoresis(ep_parabolic));
    step_par.boundary_conditions = bset(&["cathode_v", "anode_v", "wall_temp"]);
    m.add_step(step_par, None).unwrap();
    let res_par = solve_electrophoresis(&m, Some("Parabolic"), &Limits::default()).unwrap();
    assert!(
        (res_par.max_temperature_rise - dt_exact_iso).abs() / dt_exact_iso < 0.02,
        "parabolic ΔT_max = {:.3} K vs exact Q H²/(8k) = {:.3} K",
        res_par.max_temperature_rise,
        dt_exact_iso
    );

    let ep_iso = Electrophoresis {
        species: vec![dummy_sp],
        transient: Some(ElectrophoresisTransient { end_time: 120.0, increment: 10.0, theta: 0.5, frames: 5, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step_iso = Step::new("Isothermal", Procedure::Electrophoresis(ep_iso.clone()));
    step_iso.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m.add_step(step_iso, None).unwrap();
    let res_iso = solve_electrophoresis(&m, Some("Isothermal"), &Limits::default()).unwrap();

    let mut ep_th = ep_iso;
    ep_th.thermal_coupling = Some(ThermalCoupling { transient_heat: false, ..ThermalCoupling::default() });
    let mut step_th = Step::new("ThermalCoupled", Procedure::Electrophoresis(ep_th));
    step_th.boundary_conditions = bset(&["cathode_v", "anode_v", "wall_temp"]);
    m.add_step(step_th, None).unwrap();
    let res_th1 = fieldcraft_parallel::with_threads(1, || solve_electrophoresis(&m, Some("ThermalCoupled"), &Limits::default()).unwrap());
    let res_th4 = fieldcraft_parallel::with_threads(4, || solve_electrophoresis(&m, Some("ThermalCoupled"), &Limits::default()).unwrap());
    assert_eq!(res_th1, res_th4, "Tier 2c coupled Joule heating must be bit-for-bit thread deterministic");

    assert!(
        res_th1.max_temperature_rise > dt_exact_iso * 1.1,
        "Walden σ(T) positive feedback should raise ΔT_max ({:.2} K) above constant-σ ({:.2} K)",
        res_th1.max_temperature_rise,
        dt_exact_iso
    );
    assert!(
        res_th1.electric.total_power > res_iso.electric.total_power * 1.1,
        "Walden σ(T) feedback should raise Joule power ({:.3} W > {:.3} W)",
        res_th1.electric.total_power,
        res_iso.electric.total_power
    );
    let sp_iso = &res_iso.species[0];
    let sp_th = &res_th1.species[0];
    let x_iso = sp_iso.centroid_history.last().unwrap()[0];
    let x_th = sp_th.centroid_history.last().unwrap()[0];
    let sig_iso = sp_iso.spread_history.last().unwrap()[0];
    let sig_th = sp_th.spread_history.last().unwrap()[0];
    eprintln!(
        "Joule heating: ΔT_max={:.2} K (iso exact {:.2} K), power {:.2} -> {:.2} W, centroid {:.1} -> {:.1} mm, σ_x {:.2} -> {:.2} mm",
        res_th1.max_temperature_rise,
        dt_exact_iso,
        res_iso.electric.total_power,
        res_th1.electric.total_power,
        x_iso * 1e3,
        x_th * 1e3,
        sig_iso * 1e3,
        sig_th * 1e3
    );
    assert!(x_th > x_iso + 0.002, "warmer gel should migrate DNA faster: x_th={:.1} mm vs x_iso={:.1} mm", x_th * 1e3, x_iso * 1e3);
    assert!(
        sig_th > sig_iso * 1.15,
        "parabolic thermal gradient should broaden band via bowing: σ_th={:.2} mm vs σ_iso={:.2} mm",
        sig_th * 1e3,
        sig_iso * 1e3
    );
}

#[test]
fn axisymmetric_coaxial_conduction_matches_analytical_logarithmic_potential() {
    // Coaxial cylinder r in [1, 4] mm, height L = 10 mm, σ = 0.5 S/m, V(r1) = 0, V(r2) = 10 V.
    // Exact: φ(r) = V0 ln(r / r1) / ln(r2 / r1), I = 2π L σ V0 / ln(r2 / r1), P = V0 * I.
    let (r1, r2, height, sigma, v0) = (0.001, 0.004, 0.010, 0.5, 10.0);
    let (nr, nz) = (24usize, 4usize);
    let mut m = Model::default();
    let nid = |i: usize, j: usize| (j * (nr + 1) + i + 1) as u32;
    let mut inner = Vec::new();
    let mut outer = Vec::new();
    for j in 0..=nz {
        let z = height * j as f64 / nz as f64;
        for i in 0..=nr {
            let r = r1 + (r2 - r1) * i as f64 / nr as f64;
            let l = nid(i, j);
            m.set_node(l, [r, z, 0.0]).unwrap();
            if i == 0 {
                inner.push(l);
            }
            if i == nr {
                outer.push(l);
            }
        }
    }
    let mut elems = Vec::new();
    let mut eid = 0u32;
    for j in 0..nz {
        for i in 0..nr {
            eid += 1;
            m.set_element(eid, ElementKind::Quad4, vec![nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]).unwrap();
            elems.push(eid);
        }
    }
    m.add_set("all", Set { elements: elems, ..Set::default() }).unwrap();
    m.add_set("inner", Set { nodes: inner, ..Set::default() }).unwrap();
    m.add_set("outer", Set { nodes: outer, ..Set::default() }).unwrap();
    let mut mat = gel_material(GelKind::FreeSolution, BufferPreset::Tae1x).unwrap();
    mat.electric = Some(Electric::isotropic(sigma));
    m.add_material("Cyl", mat).unwrap();
    m.add_section(
        "AxiSec",
        Section {
            set: "all".into(),
            material: "Cyl".into(),
            kind: SectionKind::Axisymmetric { twist: false },
            formulation: Default::default(),
            reference_point: None,
        },
    )
    .unwrap();
    m.add_boundary_condition("in_0V", BoundaryCondition::ElectricPotential { target: Target::Set("inner".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("out_10V", BoundaryCondition::ElectricPotential { target: Target::Set("outer".into()), value: v0 }).unwrap();
    let mut step = Step::new("AxiConduction", Procedure::ElectricConduction {});
    step.boundary_conditions = bset(&["in_0V", "out_10V"]);
    m.add_step(step, None).unwrap();

    let res = solve_electric(&m, Some("AxiConduction"), &Limits::default()).unwrap();
    let i_exact = 2.0 * std::f64::consts::PI * height * sigma * v0 / (r2 / r1).ln();
    let p_exact = v0 * i_exact;
    assert!((res.total_power - p_exact).abs() / p_exact < 2e-3, "P={} vs exact={}", res.total_power, p_exact);
    let i_out = res.electrodes.iter().find(|e| e.name == "out_10V").unwrap().current;
    assert!((i_out - i_exact).abs() / i_exact < 2e-3, "I_out={} vs exact={}", i_out, i_exact);
    let max_phi_err = res
        .nodes
        .iter()
        .zip(&res.potential)
        .map(|(&lbl, &phi)| {
            let r = m.node(lbl).unwrap().xyz[0];
            let exact = v0 * (r / r1).ln() / (r2 / r1).ln();
            (phi - exact).abs()
        })
        .fold(0.0, f64::max);
    assert!(max_phi_err < 1e-2, "max |φ - φ_exact| = {max_phi_err} V");
}

#[test]
fn planar_25d_top_bottom_cooling_matches_analytical_temperature_rise() {
    // 2D planar channel L = 20 mm, W = 4 mm, finite depth d = 2 mm, uniform E = V/L = 2000 V/m,
    // σ = 0.2 S/m, insulated side edges, 2.5D top/bottom cooling h_tb = 40 W/(m²·K) ->
    // exact steady rise ΔT = Q * d / h_tb = (σ E²) * d / h_tb = 40.0 K everywhere.
    let (lx, ly, depth, sigma, v_anode, h_tb) = (0.020, 0.004, 0.002, 0.2, 40.0, 40.0);
    let (nx, ny) = (10usize, 4usize);
    let mut m = Model::default();
    let nid = |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    let mut cathode = Vec::new();
    let mut anode = Vec::new();
    for j in 0..=ny {
        let y = ly * j as f64 / ny as f64;
        for i in 0..=nx {
            let x = lx * i as f64 / nx as f64;
            let l = nid(i, j);
            m.set_node(l, [x, y, 0.0]).unwrap();
            if i == 0 {
                cathode.push(l);
            }
            if i == nx {
                anode.push(l);
            }
        }
    }
    let mut elems = Vec::new();
    let mut eid = 0u32;
    for j in 0..ny {
        for i in 0..nx {
            eid += 1;
            m.set_element(eid, ElementKind::Quad4, vec![nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]).unwrap();
            elems.push(eid);
        }
    }
    m.add_set("gel", Set { elements: elems, ..Set::default() }).unwrap();
    m.add_set("cathode", Set { nodes: cathode, ..Set::default() }).unwrap();
    m.add_set("anode", Set { nodes: anode, ..Set::default() }).unwrap();
    let mut mat = gel_material(GelKind::Agarose { concentration_percent: 1.0 }, BufferPreset::Tae1x).unwrap();
    mat.electric = Some(Electric::isotropic(sigma));
    m.add_material("Gel2D", mat).unwrap();
    m.add_section(
        "GelSec",
        Section {
            set: "gel".into(),
            material: "Gel2D".into(),
            kind: SectionKind::PlaneStress { thickness: depth },
            formulation: Default::default(),
            reference_point: None,
        },
    )
    .unwrap();
    m.add_boundary_condition("cathode_0V", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("anode_40V", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: v_anode }).unwrap();

    let sp = Species {
        name: "dna_500bp".into(),
        valence: -1.0,
        diffusivity: dna_agarose_diffusivity(500.0, 1.0, REFERENCE_TEMPERATURE),
        mobility: MobilityLaw::DnaAgarose { base_pairs: 500.0, gel_percent: 1.0, mu0: DNA_FREE_MOBILITY },
        initial: InitialConcentration::Gaussian { center: [0.005, 0.002, 0.0], sigma: [0.001, 0.0, 0.0], amplitude: 1.0, background: 0.0 },
        acid_base: AcidBase::Strong,
        viscosity: None,
    };
    let ep = Electrophoresis {
        species: vec![sp],
        transient: Some(ElectrophoresisTransient { end_time: 10.0, increment: 10.0, theta: 1.0, frames: 2, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear { max_iterations: 15, tolerance: 1e-8, relaxation: 1.0 },
        thermal_coupling: Some(ThermalCoupling {
            reference_temperature: REFERENCE_TEMPERATURE,
            conductivity_temp_coeff: 0.0,
            mobility_temp_coeff: 0.0,
            initial_temperature: REFERENCE_TEMPERATURE,
            transient_heat: false,
            surface_film: h_tb,
            surface_sink: REFERENCE_TEMPERATURE,
        }),
        detectors: Vec::new(),
    };
    let mut step = Step::new("Slab25D", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_0V", "anode_40V"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("Slab25D"), &Limits::default()).unwrap();
    let e_field = v_anode / lx;
    let dt_exact = (sigma * e_field * e_field) * depth / h_tb;
    assert!((res.max_temperature_rise - dt_exact).abs() < 1e-6, "ΔT = {} vs exact = {}", res.max_temperature_rise, dt_exact);
}

#[test]
fn weak_buffer_conductivity_is_linear_in_alpha_and_reproduces_jovin_laemmli_ph() {
    use fieldcraft_model::{FARADAY, H_PLUS_MOBILITY, OH_MINUS_MOBILITY, solve_local_ph, water_ions};

    // 1. Exact linear-in-α conductivity check for 1x Tris-Glycine (25 mM Tris, 192 mM Glycine)
    // in free solution (Saville & Palusinski 1986): σ = F Σ |z_i μ_i| α_i c_i (NOT α_i²).
    let gel = GelKind::FreeSolution;
    let t = REFERENCE_TEMPERATURE;
    let tris = IonPreset::Tris.species(gel, InitialConcentration::Uniform { value: 25.0 }, t);
    let gly = IonPreset::Glycinate.species(gel, InitialConcentration::Uniform { value: 192.0 }, t);

    let ph_exact = solve_local_ph(&[(tris.valence, tris.acid_base, 25.0), (gly.valence, gly.acid_base, 192.0)], 8.3);
    let a_tris = tris.acid_base.ionized_fraction(ph_exact);
    let a_gly = gly.acid_base.ionized_fraction(ph_exact);
    let (h, oh) = water_ions(ph_exact);
    let sigma_exact = FARADAY
        * (tris.mobility.evaluate(0.0).abs() * a_tris * 25.0
            + gly.mobility.evaluate(0.0).abs() * a_gly * 192.0
            + H_PLUS_MOBILITY * h
            + OH_MINUS_MOBILITY.abs() * oh);

    let mat = gel_material(gel, BufferPreset::Tg1x).unwrap();
    let mut m = rect_channel_3d(0.010, 0.002, 0.002, 4, 1, 1, mat);
    m.add_boundary_condition("c0", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("a1", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 10.0 }).unwrap();
    let ep = Electrophoresis {
        species: vec![tris, gly],
        transient: Some(ElectrophoresisTransient { end_time: 1.0, increment: 1.0, theta: 1.0, frames: 2, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: false,
        temperature: t,
        coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 10, tolerance: 1e-6, relaxation: 1.0 },
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("TgCond", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["c0", "a1"]);
    m.add_step(step, None).unwrap();

    let prev = preview_electrophoresis_initial(&m, Some("TgCond"), &Limits::default()).unwrap();
    let res = solve_electrophoresis(&m, Some("TgCond"), &Limits::default()).unwrap();
    let sig_prev = prev.conductivity_frames[0][0];
    let sig_solve = res.conductivity_frames[0][0];
    assert!(
        ((sig_prev - sigma_exact) / sigma_exact).abs() < 1e-4,
        "preview weak-buffer conductivity {sig_prev:.6} S/m != exact {sigma_exact:.6} S/m"
    );
    assert!(
        ((sig_solve - sigma_exact) / sigma_exact).abs() < 1e-4,
        "solver weak-buffer conductivity {sig_solve:.6} S/m != exact {sigma_exact:.6} S/m"
    );

    // 2. Classic Jovin (1973) / Laemmli (1970) discontinuous operating pH:
    // 1x Tris-Glycine (25 mM Tris / 192 mM Gly, pH 8.4) entering 375 mM Tris-HCl (57.7 mM Cl-,
    // pH 8.80) raises the Kohlrausch-adjusted Glycinate zone behind Cl- to pH ~9.3-9.5.
    let page = GelKind::Page { total_percent: 6.0, crosslinker_percent: 2.6 };
    let mat2 = gel_material(page, BufferPreset::Tg1x).unwrap();
    let mut m2 = rect_channel_3d(0.020, 0.002, 0.002, 80, 1, 1, mat2);
    m2.add_boundary_condition("c0", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m2.add_boundary_condition("a1", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 40.0 }).unwrap();
    let mut bcs = bset(&["c0", "a1"]);
    let mut sp2 = Vec::new();
    for (preset, left, right) in [(IonPreset::Chloride, 0.0, 57.7), (IonPreset::Glycinate, 192.0, 0.0), (IonPreset::Tris, 25.0, 375.0)] {
        let sp = preset.species(page, InitialConcentration::Interface { axis: 0, position: 0.003, width: 0.0003, left, right }, t);
        let cn = format!("{}_c", sp.name);
        let an = format!("{}_a", sp.name);
        m2.add_boundary_condition(
            &cn,
            BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: sp.name.clone(), value: left },
        )
        .unwrap();
        m2.add_boundary_condition(
            &an,
            BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: sp.name.clone(), value: right },
        )
        .unwrap();
        bcs.insert(cn);
        bcs.insert(an);
        sp2.push(sp);
    }
    let ep2 = Electrophoresis {
        species: sp2,
        transient: Some(ElectrophoresisTransient { end_time: 180.0, increment: 6.0, theta: 0.75, frames: 4, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: false,
        temperature: t,
        coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 12, tolerance: 1e-4, relaxation: 0.6 },
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step2 = Step::new("LaemmliPh", Procedure::Electrophoresis(ep2));
    step2.boundary_conditions = bcs;
    m2.add_step(step2, None).unwrap();

    let res2 = solve_electrophoresis(&m2, Some("LaemmliPh"), &Limits::default()).unwrap();
    let ph_end = res2.ph_frames.last().unwrap();
    let ph_max = ph_end.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(ph_max > 9.20 && ph_max < 9.70, "expected Jovin/Laemmli adjusted Glycinate zone pH in (9.20, 9.70), got {ph_max:.3}");
}

#[test]
fn tr_bdf2_and_bdf2_match_closed_form_gaussian_and_coupled_buffer_equilibrium() {
    // 1. Tier 1 closed-form Gaussian drift-diffusion at Cr = 0.9:
    //    TR-BDF2 matches exact analytical centroid x0 + v*t (< 0.02 mm) and spread
    //    sqrt(sigma0^2 + 2*D*t) (< 3% error), has >2.5x smaller trailing undershoot than
    //    Crank-Nicolson, eliminates the O(dt) artificial broadening of theta=0.6, and conserves
    //    total mass. BDF2 also conserves mass and converges.
    let lx = 0.030;
    let nx = 300; // dx = 100 um
    let v_target = 3.0e-5; // 30 um/s
    let e_field = 2000.0; // 20 V/cm -> 60 V across 30 mm
    let mu = -v_target / e_field;
    let d_phys = 2.0e-11; // 100 bp PAGE diffusivity
    let x0 = 0.005;
    let sig0 = 0.0004; // 0.4 mm initial Gaussian
    let t_end = 400.0; // moves 12 mm -> x_exact = 17 mm
    let dt = 3.0; // Cr = 0.9

    let run_tier1 = |integrator: TimeIntegrator, theta: f64| {
        let mat = gel_material(GelKind::Page { total_percent: 6.0, crosslinker_percent: 2.6 }, BufferPreset::Tg1x).unwrap();
        let mut m = rect_channel_2d(lx, 0.002, 0.002, nx, 1, mat);
        m.add_boundary_condition("c0", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
        m.add_boundary_condition("a1", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: lx * e_field }).unwrap();
        let ep = Electrophoresis {
            species: vec![Species {
                name: "dna_100bp".into(),
                valence: -1.0,
                diffusivity: d_phys,
                mobility: MobilityLaw::Constant { mobility: mu },
                initial: InitialConcentration::Gaussian { center: [x0, 0.001, 0.0], sigma: [sig0, 0.0, 0.0], amplitude: 1.0, background: 0.0 },
                acid_base: AcidBase::Strong,
                viscosity: None,
            }],
            transient: Some(ElectrophoresisTransient { end_time: t_end, increment: dt, theta, frames: 5, integrator }),
            electroosmotic: false,
            joule_heating: false,
            temperature: REFERENCE_TEMPERATURE,
            coupling: CouplingMode::Dilute,
            nonlinear: ElectrophoresisNonlinear::default(),
            thermal_coupling: None,
            detectors: Vec::new(),
        };
        let mut step = Step::new("TrBdf2Gauss", Procedure::Electrophoresis(ep));
        step.boundary_conditions = bset(&["c0", "a1"]);
        m.add_step(step, None).unwrap();
        solve_electrophoresis(&m, Some("TrBdf2Gauss"), &Limits::default()).unwrap()
    };

    let res_trbdf2 = run_tier1(TimeIntegrator::TrBdf2, 1.0);
    let res_bdf2 = run_tier1(TimeIntegrator::Bdf2, 1.0);
    let res_cn = run_tier1(TimeIntegrator::Theta, 0.5);
    let res_th06 = run_tier1(TimeIntegrator::Theta, 0.6);
    let sp_tr = &res_trbdf2.species[0];
    let sp_bdf2 = &res_bdf2.species[0];
    let sp_cn = &res_cn.species[0];
    let sp_th06 = &res_th06.species[0];

    let x_exact = x0 + v_target * t_end;
    let sig_exact = (sig0 * sig0 + 2.0 * d_phys * t_end).sqrt();
    let x_tr = sp_tr.centroid_history.last().unwrap()[0];
    let sig_tr = sp_tr.spread_history.last().unwrap()[0];
    let sig_th06 = sp_th06.spread_history.last().unwrap()[0];
    let min_tr = sp_tr.frames.last().unwrap().iter().copied().fold(f64::INFINITY, f64::min);
    let min_cn = sp_cn.frames.last().unwrap().iter().copied().fold(f64::INFINITY, f64::min);
    let m0 = sp_tr.mass_history[0];
    let m1 = *sp_tr.mass_history.last().unwrap();
    let m0_b = sp_bdf2.mass_history[0];
    let m1_b = *sp_bdf2.mass_history.last().unwrap();

    assert!((x_tr - x_exact).abs() < 2.0e-5, "TR-BDF2 centroid {x_tr:.5} != exact {x_exact:.5}");
    assert!(((m1 - m0) / m0).abs() < 1.0e-3, "TR-BDF2 mass drift: {m0:.6e} -> {m1:.6e}");
    assert!(((m1_b - m0_b) / m0_b).abs() < 1.0e-3, "BDF2 mass drift: {m0_b:.6e} -> {m1_b:.6e}");
    assert!(
        (sig_tr - sig_exact).abs() / sig_exact < 0.03,
        "TR-BDF2 spread {:.4} mm should match exact {:.4} mm within 3%",
        sig_tr * 1e3,
        sig_exact * 1e3
    );
    assert!(sig_tr < 0.75 * sig_th06, "TR-BDF2 spread {:.4} mm should be much sharper than theta=0.6 {:.4} mm", sig_tr * 1e3, sig_th06 * 1e3);
    assert!(min_tr.abs() < 0.5 * min_cn.abs(), "TR-BDF2 undershoot {min_tr:.4} should be <50% of Crank-Nicolson undershoot {min_cn:.4}");

    // 2. Tier 2 coupled BufferEquilibrium with TR-BDF2 and BDF2 reproduces Jovin/Laemmli pH 9.3-9.6.
    for integrator in [TimeIntegrator::TrBdf2, TimeIntegrator::Bdf2] {
        let page = GelKind::Page { total_percent: 6.0, crosslinker_percent: 2.6 };
        let mat2 = gel_material(page, BufferPreset::Tg1x).unwrap();
        let mut m2 = rect_channel_3d(0.020, 0.002, 0.002, 80, 1, 1, mat2);
        m2.add_boundary_condition("c0", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
        m2.add_boundary_condition("a1", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 40.0 }).unwrap();
        let mut bcs = bset(&["c0", "a1"]);
        let mut sp2 = Vec::new();
        for (preset, left, right) in [(IonPreset::Chloride, 0.0, 57.7), (IonPreset::Glycinate, 192.0, 0.0), (IonPreset::Tris, 25.0, 375.0)] {
            let sp =
                preset.species(page, InitialConcentration::Interface { axis: 0, position: 0.003, width: 0.0003, left, right }, REFERENCE_TEMPERATURE);
            let cn = format!("{}_c", sp.name);
            let an = format!("{}_a", sp.name);
            m2.add_boundary_condition(
                &cn,
                BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: sp.name.clone(), value: left },
            )
            .unwrap();
            m2.add_boundary_condition(
                &an,
                BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: sp.name.clone(), value: right },
            )
            .unwrap();
            bcs.insert(cn);
            bcs.insert(an);
            sp2.push(sp);
        }
        let ep2 = Electrophoresis {
            species: sp2,
            transient: Some(ElectrophoresisTransient { end_time: 180.0, increment: 6.0, theta: 1.0, frames: 4, integrator }),
            electroosmotic: false,
            joule_heating: false,
            temperature: REFERENCE_TEMPERATURE,
            coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
            nonlinear: ElectrophoresisNonlinear { max_iterations: 12, tolerance: 1e-4, relaxation: 0.6 },
            thermal_coupling: None,
            detectors: Vec::new(),
        };
        let mut step2 = Step::new("LaemmliInt", Procedure::Electrophoresis(ep2));
        step2.boundary_conditions = bcs;
        m2.add_step(step2, None).unwrap();

        let res2 = solve_electrophoresis(&m2, Some("LaemmliInt"), &Limits::default()).unwrap();
        let ph_end = res2.ph_frames.last().unwrap();
        let ph_max = ph_end.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(ph_max > 9.20 && ph_max < 9.70, "{integrator:?} Jovin/Laemmli pH = {ph_max:.3} out of (9.20, 9.70)");
    }
}

#[test]
fn fct_eliminates_ghost_ripples_and_preserves_positivity_and_mass() {
    // 1. Tier 1: under-resolved sharp 0.10 mm 100 bp pulse on a 100 um mesh (1 element wide!).
    //    Linear FEM + TR-BDF2 sheds a visible ~6% dispersive wake; algebraic FEM-FCT (Kuzmin
    //    2009) maintains strict positivity (c >= 0), exact mass conservation, and ZERO secondary
    //    ghost peaks.
    let lx = 0.030;
    let nx = 300;
    let v_target = 3.67e-5; // 100 bp in 6% PAGE at 20 V/cm
    let e_field = 2000.0;
    let mu = -v_target / e_field;
    let d_phys = 2.0e-11;
    let x0 = 0.0025;
    let sig0 = 0.00010; // 100 um (1 element wide!)
    let t_end = 400.0;
    let dt = 2.0;

    let mat = gel_material(GelKind::Page { total_percent: 6.0, crosslinker_percent: 2.6 }, BufferPreset::Tg1x).unwrap();
    let mut m = rect_channel_2d(lx, 0.002, 0.002, nx, 1, mat);
    m.add_boundary_condition("c0", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("a1", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: lx * e_field }).unwrap();
    let ep = Electrophoresis {
        species: vec![Species {
            name: "dna_100bp".into(),
            valence: -1.0,
            diffusivity: d_phys,
            mobility: MobilityLaw::Constant { mobility: mu },
            initial: InitialConcentration::Gaussian { center: [x0, 0.001, 0.0], sigma: [sig0, 0.0, 0.0], amplitude: 1.0, background: 0.0 },
            acid_base: AcidBase::Strong,
            viscosity: None,
        }],
        transient: Some(ElectrophoresisTransient { end_time: t_end, increment: dt, theta: 0.5, frames: 5, integrator: TimeIntegrator::Fct }),
        electroosmotic: false,
        joule_heating: false,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("FctPulse", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["c0", "a1"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("FctPulse"), &Limits::default()).unwrap();
    let sp = &res.species[0];
    let last = sp.frames.last().unwrap();
    let c_min = last.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(c_min >= -1.0e-9, "FEM-FCT must preserve positivity (within GMRES tol), got min = {c_min:.3e}");

    let m0 = sp.mass_history[0];
    let m1 = *sp.mass_history.last().unwrap();
    assert!(((m1 - m0) / m0).abs() < 1.0e-4, "FEM-FCT mass drift: {m0:.6e} -> {m1:.6e}");

    let x_exact = x0 + v_target * t_end;
    let x_fct = sp.centroid_history.last().unwrap()[0];
    assert!((x_fct - x_exact).abs() < 1.5e-4, "FEM-FCT centroid {x_fct:.5} != exact {x_exact:.5}");

    // Extract centerline (y = 0) sorted by x and assert ZERO secondary local maxima (ghost bands).
    let mut row: Vec<(f64, f64)> = res
        .nodes
        .iter()
        .zip(last)
        .filter_map(|(&lbl, &val)| {
            let p = m.node(lbl)?;
            (p.xyz[1].abs() < 1e-9).then_some((p.xyz[0], val))
        })
        .collect();
    row.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (pk_i, pk_v) = row.iter().enumerate().fold((0usize, 0.0_f64), |(bi, bv), (i, &(_, v))| if v > bv { (i, v) } else { (bi, bv) });
    let ghosts: Vec<(f64, f64)> = (1..row.len() - 1)
        .filter(|&i| i.abs_diff(pk_i) >= 3 && row[i].1 > row[i - 1].1 && row[i].1 > row[i + 1].1 && row[i].1 > 1.0e-4 * pk_v)
        .map(|i| row[i])
        .collect();
    assert!(ghosts.is_empty(), "FEM-FCT should produce zero ghost bands, found {ghosts:?} (peak {pk_v:.4})");

    // 2. Tier 2 coupled BufferEquilibrium with FEM-FCT: strict positivity + Jovin/Laemmli pH.
    let page = GelKind::Page { total_percent: 6.0, crosslinker_percent: 2.6 };
    let mat2 = gel_material(page, BufferPreset::Tg1x).unwrap();
    let mut m2 = rect_channel_3d(0.020, 0.002, 0.002, 80, 1, 1, mat2);
    m2.add_boundary_condition("c0", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m2.add_boundary_condition("a1", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 40.0 }).unwrap();
    let mut bcs = bset(&["c0", "a1"]);
    let mut sp2 = Vec::new();
    for (preset, left, right) in [(IonPreset::Chloride, 0.0, 57.7), (IonPreset::Glycinate, 192.0, 0.0), (IonPreset::Tris, 25.0, 375.0)] {
        let sp_ion =
            preset.species(page, InitialConcentration::Interface { axis: 0, position: 0.003, width: 0.0003, left, right }, REFERENCE_TEMPERATURE);
        let cn = format!("{}_c", sp_ion.name);
        let an = format!("{}_a", sp_ion.name);
        m2.add_boundary_condition(
            &cn,
            BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: sp_ion.name.clone(), value: left },
        )
        .unwrap();
        m2.add_boundary_condition(
            &an,
            BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: sp_ion.name.clone(), value: right },
        )
        .unwrap();
        bcs.insert(cn);
        bcs.insert(an);
        sp2.push(sp_ion);
    }
    let ep2 = Electrophoresis {
        species: sp2,
        transient: Some(ElectrophoresisTransient { end_time: 180.0, increment: 6.0, theta: 0.5, frames: 4, integrator: TimeIntegrator::Fct }),
        electroosmotic: false,
        joule_heating: false,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 12, tolerance: 1e-4, relaxation: 0.6 },
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step2 = Step::new("LaemmliFct", Procedure::Electrophoresis(ep2));
    step2.boundary_conditions = bcs;
    m2.add_step(step2, None).unwrap();

    let res2 = solve_electrophoresis(&m2, Some("LaemmliFct"), &Limits::default()).unwrap();
    for sr in &res2.species {
        let min_v = sr.frames.last().unwrap().iter().copied().fold(f64::INFINITY, f64::min);
        assert!(min_v >= -1.0e-10, "Tier 2 FCT species `{}` went negative: {min_v:.3e}", sr.name);
    }
    let ph_end = res2.ph_frames.last().unwrap();
    let ph_max = ph_end.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(ph_max > 9.20 && ph_max < 9.70, "FCT Jovin/Laemmli pH = {ph_max:.3} out of (9.20, 9.70)");
}

#[test]
fn multi_zone_gel_interface_stacking_and_cosolute_viscosity_walden_coupling() {
    // 1. Multi-zone channel: free-solution sample well (x < 6 mm) -> 6% PAGE resolving gel (x >= 6 mm).
    //    1517 bp dsDNA migrates at free-solution speed in the well, then decelerates ~18x upon
    //    crossing x = 6 mm, sharply compressing a 3 mm plug by >3x right at the gel interface.
    let lx = 0.018;
    let ly = 0.002;
    let nx = 180; // 100 um
    let well_nx = 60; // x = 6 mm gel interface
    let mut m = Model::default();
    let nid = |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    let mut cathode = Vec::new();
    let mut anode = Vec::new();
    for j in 0..=1 {
        let y = ly * j as f64;
        for i in 0..=nx {
            let x = lx * (i as f64 / nx as f64);
            let l = nid(i, j);
            m.set_node(l, [x, y, 0.0]).unwrap();
            if i == 0 {
                cathode.push(l);
            }
            if i == nx {
                anode.push(l);
            }
        }
    }
    let mut well_elems = Vec::new();
    let mut gel_elems = Vec::new();
    for i in 0..nx {
        let eid = (i + 1) as u32;
        m.set_element(eid, ElementKind::Quad4, vec![nid(i, 0), nid(i + 1, 0), nid(i + 1, 1), nid(i, 1)]).unwrap();
        if i < well_nx {
            well_elems.push(eid);
        } else {
            gel_elems.push(eid);
        }
    }
    m.add_set("well", Set { elements: well_elems, ..Set::default() }).unwrap();
    m.add_set("gel", Set { elements: gel_elems, ..Set::default() }).unwrap();
    m.add_set("cathode", Set { nodes: cathode, ..Set::default() }).unwrap();
    m.add_set("anode", Set { nodes: anode, ..Set::default() }).unwrap();
    m.add_material("WellMat", gel_material(GelKind::FreeSolution, BufferPreset::Tg1x).unwrap()).unwrap();
    m.add_material("GelMat", gel_material(GelKind::Page { total_percent: 6.0, crosslinker_percent: 2.6 }, BufferPreset::Tg1x).unwrap()).unwrap();
    m.add_section(
        "WellSec",
        Section {
            set: "well".into(),
            material: "WellMat".into(),
            kind: SectionKind::PlaneStress { thickness: 0.002 },
            formulation: Formulation::default(),
            reference_point: None,
        },
    )
    .unwrap();
    m.add_section(
        "GelSec",
        Section {
            set: "gel".into(),
            material: "GelMat".into(),
            kind: SectionKind::PlaneStress { thickness: 0.002 },
            formulation: Formulation::default(),
            reference_point: None,
        },
    )
    .unwrap();
    m.add_boundary_condition("c0", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m.add_boundary_condition("a1", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 36.0 }).unwrap();

    let ep = Electrophoresis {
        species: vec![Species {
            name: "dna_1517bp".into(),
            valence: -1.0,
            diffusivity: dna_free_diffusivity(1517.0, REFERENCE_TEMPERATURE),
            mobility: MobilityLaw::DnaInMedium { base_pairs: 1517.0, mu0: DNA_FREE_MOBILITY },
            initial: InitialConcentration::Box { min: [0.002, -0.001, -0.001], max: [0.005, 0.003, 0.001], value: 1.0, background: 0.0 },
            acid_base: AcidBase::Strong,
            viscosity: None,
        }],
        transient: Some(ElectrophoresisTransient { end_time: 120.0, increment: 2.0, theta: 0.5, frames: 7, integrator: TimeIntegrator::Fct }),
        electroosmotic: false,
        joule_heating: false,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::Dilute,
        nonlinear: ElectrophoresisNonlinear::default(),
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step = Step::new("GelInterfaceStack", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["c0", "a1"]);
    m.add_step(step, None).unwrap();

    let res = solve_electrophoresis(&m, Some("GelInterfaceStack"), &Limits::default()).unwrap();
    let sp = &res.species[0];
    let sig0 = sp.spread_history[0][0];
    let sig1 = sp.spread_history.last().unwrap()[0];
    assert!(
        sig0 / sig1 > 3.0,
        "1517 bp plug should compress >3x crossing liquid-well -> 6% PAGE interface (sig0={:.3}mm -> sig1={:.3}mm, ratio={:.2})",
        sig0 * 1e3,
        sig1 * 1e3,
        sig0 / sig1
    );

    // 2. Neutral cosolute viscosity coupling (Glycerol 50 wt% -> eta_rel ~ 5.62x at 25 C):
    //    local conductivity drops by 1/eta_rel identically in Tier 2 BufferEquilibrium.
    let mat_free = gel_material(GelKind::FreeSolution, BufferPreset::Tg1x).unwrap();
    let mut m_v = rect_channel_2d(0.010, 0.002, 0.002, 20, 1, mat_free);
    m_v.add_boundary_condition("c0", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 }).unwrap();
    m_v.add_boundary_condition("a1", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: 20.0 }).unwrap();
    let tris = IonPreset::Tris.species_in_medium(InitialConcentration::Uniform { value: 25.0 }, REFERENCE_TEMPERATURE);
    let gly = IonPreset::Glycinate.species_in_medium(InitialConcentration::Uniform { value: 192.0 }, REFERENCE_TEMPERATURE);
    let glycerol =
        ViscosityPreset::Glycerol.species(InitialConcentration::Interface { axis: 0, position: 0.005, width: 0.0002, left: 50.0, right: 0.0 });
    let ep_v = Electrophoresis {
        species: vec![tris, gly, glycerol],
        transient: Some(ElectrophoresisTransient { end_time: 1.0, increment: 1.0, theta: 1.0, frames: 2, integrator: TimeIntegrator::Theta }),
        electroosmotic: false,
        joule_heating: false,
        temperature: REFERENCE_TEMPERATURE,
        coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 8, tolerance: 1e-5, relaxation: 1.0 },
        thermal_coupling: None,
        detectors: Vec::new(),
    };
    let mut step_v = Step::new("ViscCheck", Procedure::Electrophoresis(ep_v));
    step_v.boundary_conditions = bset(&["c0", "a1"]);
    m_v.add_step(step_v, None).unwrap();

    let res_v = solve_electrophoresis(&m_v, Some("ViscCheck"), &Limits::default()).unwrap();
    let sig_t0 = &res_v.conductivity_frames[0];
    let mut sig_left = 0.0;
    let mut sig_right = 0.0;
    for (&lbl, &sv) in res_v.nodes.iter().zip(sig_t0) {
        let x = m_v.node(lbl).unwrap().xyz[0];
        if (x - 0.001).abs() < 1e-4 {
            sig_left = sv;
        }
        if (x - 0.009).abs() < 1e-4 {
            sig_right = sv;
        }
    }
    let ratio = sig_right / sig_left;
    // Cheng (2008) 50 wt% glycerol at 25 C -> eta_rel ~ 5.62x.
    assert!((5.4..=5.8).contains(&ratio), "expected conductivity ratio ~5.62x across 50 wt% glycerol step, got {ratio:.3}x");
}
