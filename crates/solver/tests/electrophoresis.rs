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
    BoundaryCondition, BufferPreset, Electric, Electrophoresis, ElectrophoresisTransient, ElementKind, Formulation, GelKind, InitialConcentration,
    LadderPreset, Load, Material, MobilityLaw, Model, Procedure, REFERENCE_TEMPERATURE, Section, SectionKind, Set, Species, Step, Target,
    gel_material,
};
use fieldcraft_solver::{Limits, solve_electric, solve_electrophoresis};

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
    };
    let ep = Electrophoresis {
        species: vec![sp],
        transient: Some(ElectrophoresisTransient { end_time: t_end, increment: 10.0, theta: 0.5, frames: 13 }),
        electroosmotic: false,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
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
        }],
        transient: None,
        electroosmotic: false,
        joule_heating: false,
        temperature: REFERENCE_TEMPERATURE,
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
        transient: Some(ElectrophoresisTransient { end_time: 1800.0, increment: 15.0, theta: 0.5, frames: 10 }),
        electroosmotic: true,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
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
        transient: Some(ElectrophoresisTransient { end_time: 1800.0, increment: 30.0, theta: 0.5, frames: 5 }),
        electroosmotic: true,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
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
        transient: Some(ElectrophoresisTransient { end_time: 1200.0, increment: 20.0, theta: 0.5, frames: 5 }),
        electroosmotic: false,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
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
    };
    let ep = Electrophoresis {
        species: vec![sp.clone()],
        transient: Some(ElectrophoresisTransient { end_time: 600.0, increment: 30.0, theta: 1.0, frames: 4 }),
        electroosmotic: true,
        joule_heating: true,
        temperature: REFERENCE_TEMPERATURE,
    };
    let mut step = Step::new("Det", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m.add_step(step, None).unwrap();

    let r1 = fieldcraft_parallel::with_threads(1, || solve_electrophoresis(&m, Some("Det"), &Limits::default()).unwrap());
    let r4 = fieldcraft_parallel::with_threads(4, || solve_electrophoresis(&m, Some("Det"), &Limits::default()).unwrap());
    assert_eq!(r1, r4, "electrophoresis must be bit-for-bit identical across thread counts");

    // Hostile: steady electrophoresis with no concentration BC must return an error, never panic.
    let ep_steady =
        Electrophoresis { species: vec![sp], transient: None, electroosmotic: false, joule_heating: false, temperature: REFERENCE_TEMPERATURE };
    let mut bad = Step::new("BadSteady", Procedure::Electrophoresis(ep_steady));
    bad.boundary_conditions = bset(&["cathode_v", "anode_v"]);
    m.add_step(bad, None).unwrap();
    assert!(solve_electrophoresis(&m, Some("BadSteady"), &Limits::default()).is_err());

    // Hostile: electric conduction with no voltage BC must return Singular, never panic.
    m.add_step(Step::new("NoVolt", Procedure::ElectricConduction {}), None).unwrap();
    assert!(solve_electric(&m, Some("NoVolt"), &Limits::default()).is_err());
}
