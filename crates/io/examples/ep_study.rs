//! Electrophoresis study workbench: solve, save native `.fieldcraft` files (with embedded solved
//! results so the desktop app opens every frame without re-solving), export `metrics.csv`, and
//! render side-by-side comparison PNGs or full all-components-vs-channel-length plots on demand
//! from saved `.fieldcraft` files without re-running the solver.
//!
//! Usage:
//!   cargo run -p fieldcraft-io --example ep_study -- run-spec <spec.json> [out_dir]
//!   cargo run -p fieldcraft-io --example ep_study -- buffers [out_dir]
//!   cargo run -p fieldcraft-io --example ep_study -- loading-buffers [out_dir]
//!   cargo run -p fieldcraft-io --example ep_study -- tg-depths [out_dir]
//!   cargo run -p fieldcraft-io --example ep_study -- tg-voltages [out_dir]
//!   cargo run -p fieldcraft-io --example ep_study -- plot-components <file.fieldcraft> [out_dir]
//!   cargo run -p fieldcraft-io --example ep_study -- replot-compare <study_dir> [out_dir]

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use fieldcraft_io::{Extras, Geometry, JournalHeader, View, results as io_results};
use fieldcraft_model::units::{DisplaySystem, Preset, Quantity};
use fieldcraft_model::{
    AcidBase, BoundaryCondition, BufferPreset, CouplingMode, DNA_FREE_MOBILITY, Electrophoresis, ElectrophoresisNonlinear, ElectrophoresisTransient,
    ElementEdge, ElementKind, FARADAY, GAS_CONSTANT, GelKind, InitialConcentration, IonPreset, MobilityLaw, Model, Procedure, REFERENCE_TEMPERATURE,
    Section, SectionKind, Set, Species, Step, Target, ThermalCoupling, dna_agarose_diffusivity, dna_page_diffusivity, gel_material,
};
use fieldcraft_solver::{ElectrophoresisResult, Limits, StepResult, solve_electrophoresis};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};

const CHANNEL_LEN_M: f64 = 0.030; // 30 mm
const CHANNEL_WID_M: f64 = 0.002; // 2 mm
const DEPTH_M: f64 = 0.002; // 2 mm total out-of-plane depth
const NX: usize = 300; // 100 µm axial element length across 30 mm
const NY: usize = 1;
const PAGE_PERCENT: f64 = 6.0;
const FWHM_TO_SIGMA: f64 = 1.0 / 2.354_820_045;

/// Standard 12-band 100 bp ladder (bp, relative mass/fluorescence intensity).
const LADDER_100BP: [(f64, f64); 12] = [
    (100.0, 1.0),
    (200.0, 1.0),
    (300.0, 1.0),
    (400.0, 1.0),
    (500.0, 2.2),
    (600.0, 1.0),
    (700.0, 1.0),
    (800.0, 1.0),
    (900.0, 1.0),
    (1000.0, 2.2),
    (1200.0, 1.0),
    (1517.0, 1.0),
];

fn to_mm(meters: f64) -> f64 {
    DisplaySystem::new(Preset::MmTonneS).express(Quantity::Length, meters).unwrap_or(meters)
}

fn from_mm(mm: f64) -> f64 {
    DisplaySystem::new(Preset::MmTonneS).to_si(Quantity::Length, mm).unwrap_or(mm)
}

// ---- External JSON study specification (for private R&D repos outside FieldCraft) ----

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StudySpecFile {
    title: String,
    #[serde(default)]
    equal_volt_hours: bool,
    #[serde(default = "default_true")]
    plot_all_components: bool,
    #[serde(default = "default_key_frame_count")]
    key_frame_count: usize,
    #[serde(default)]
    channel: ChannelSpecJson,
    #[serde(default)]
    gel: GelSpecJson,
    #[serde(default)]
    ladder: Option<Vec<LadderBandJson>>,
    cases: Vec<CaseSpecJson>,
}

fn default_true() -> bool {
    true
}
fn default_key_frame_count() -> usize {
    5
}
fn default_len_mm() -> f64 {
    30.0
}
fn default_wid_mm() -> f64 {
    2.0
}
fn default_depth_mm() -> f64 {
    2.0
}
fn default_nx() -> usize {
    300
}
fn default_ny() -> usize {
    1
}
fn default_gel_kind() -> String {
    "page".into()
}
fn default_gel_pct() -> f64 {
    6.0
}
fn default_crosslinker() -> f64 {
    2.6
}
fn default_theta() -> f64 {
    0.6
}
fn default_surface_film() -> f64 {
    2000.0
}
fn default_amp() -> f64 {
    1.0
}
fn default_plug_shape() -> String {
    "box".into()
}
fn default_step_x_mm() -> f64 {
    2.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ChannelSpecJson {
    #[serde(default = "default_len_mm")]
    length_mm: f64,
    #[serde(default = "default_wid_mm")]
    width_mm: f64,
    #[serde(default = "default_depth_mm")]
    depth_mm: f64,
    #[serde(default = "default_nx")]
    nx: usize,
    #[serde(default = "default_ny")]
    ny: usize,
}

impl Default for ChannelSpecJson {
    fn default() -> Self {
        ChannelSpecJson { length_mm: 30.0, width_mm: 2.0, depth_mm: 2.0, nx: 300, ny: 1 }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct GelSpecJson {
    #[serde(default = "default_gel_kind")]
    kind: String,
    #[serde(default = "default_gel_pct")]
    percent: f64,
    #[serde(default = "default_crosslinker")]
    crosslinker_percent: f64,
}

impl Default for GelSpecJson {
    fn default() -> Self {
        GelSpecJson { kind: "page".into(), percent: 6.0, crosslinker_percent: 2.6 }
    }
}

impl GelSpecJson {
    fn to_gel_kind(&self) -> Result<GelKind, Box<dyn std::error::Error>> {
        match self.kind.trim().to_ascii_lowercase().as_str() {
            "page" => Ok(GelKind::Page { total_percent: self.percent, crosslinker_percent: self.crosslinker_percent }),
            "agarose" => Ok(GelKind::Agarose { concentration_percent: self.percent }),
            "free_solution" | "free" => Ok(GelKind::FreeSolution),
            other => Err(format!("unknown gel kind `{other}` (expected page, agarose, or free_solution)").into()),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct LadderBandJson {
    bp: f64,
    #[serde(default = "default_amp")]
    amplitude: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct IonSpecJson {
    /// Built-in ion name ("Tris", "BisTris", "Cl", "Glycinate", "MOPS", "Borate", "Acetate",
    /// "HEPES", "EDTA", "Na", "K", "SDS", "BPB", "XC"). Omit when specifying a custom ion.
    #[serde(default)]
    preset: Option<String>,
    /// Custom ion name (used when `preset` is None).
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    valence: Option<f64>,
    #[serde(default)]
    mobility: Option<f64>,
    #[serde(default)]
    acid_base: Option<String>,
    #[serde(default)]
    pka: Option<f64>,
    /// `"uniform"`, `"interface"`, or `"plug"`.
    mode: String,
    #[serde(default)]
    cathode_mm: f64,
    #[serde(default)]
    gel_mm: f64,
    #[serde(default)]
    plug_mm: Option<f64>,
    #[serde(default = "default_step_x_mm")]
    step_x_mm: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CaseSpecJson {
    id: String,
    title: String,
    #[serde(default)]
    subtitle: String,
    #[serde(default)]
    discontinuous: bool,
    voltage_v: f64,
    end_time_s: f64,
    dt_s: f64,
    frames: usize,
    #[serde(default = "default_theta")]
    theta: f64,
    #[serde(default = "default_surface_film")]
    surface_film: f64,
    well_x_mm: f64,
    well_width_mm: f64,
    #[serde(default = "default_plug_shape")]
    plug_shape: String,
    ions: Vec<IonSpecJson>,
}

fn parse_ion_preset(name: &str) -> Result<IonPreset, Box<dyn std::error::Error>> {
    match name.trim().to_ascii_lowercase().as_str() {
        "tris" => Ok(IonPreset::Tris),
        "bistris" | "bis-tris" | "bis_tris" => Ok(IonPreset::BisTris),
        "borate" => Ok(IonPreset::Borate),
        "acetate" | "ac" => Ok(IonPreset::Acetate),
        "glycinate" | "glycine" | "gly" => Ok(IonPreset::Glycinate),
        "cl" | "chloride" => Ok(IonPreset::Chloride),
        "na" | "sodium" => Ok(IonPreset::Sodium),
        "k" | "potassium" => Ok(IonPreset::Potassium),
        "sds" => Ok(IonPreset::Sds),
        "edta" => Ok(IonPreset::Edta),
        "hepes" => Ok(IonPreset::Hepes),
        "mops" => Ok(IonPreset::Mops),
        "bpb" | "bromophenol_blue" => Ok(IonPreset::BromophenolBlue),
        "xc" | "xylene_cyanol" => Ok(IonPreset::XyleneCyanol),
        other => Err(format!("unknown ion preset `{other}`").into()),
    }
}

fn build_channel_from_json(ch: &ChannelSpecJson, gel: GelKind) -> Result<Model, Box<dyn std::error::Error>> {
    let mut m = Model::default();
    let len_m = from_mm(ch.length_mm);
    let wid_m = from_mm(ch.width_mm);
    let dep_m = from_mm(ch.depth_mm);
    let (nx, ny) = (ch.nx.max(2), ch.ny.max(1));
    let nid = |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    let mut cathode_nodes = Vec::new();
    let mut anode_nodes = Vec::new();
    for j in 0..=ny {
        let y = wid_m * (j as f64 / ny as f64);
        for i in 0..=nx {
            let x = len_m * (i as f64 / nx as f64);
            let l = nid(i, j);
            m.set_node(l, [x, y, 0.0])?;
            if i == 0 {
                cathode_nodes.push(l);
            }
            if i == nx {
                anode_nodes.push(l);
            }
        }
    }
    let mut elems = Vec::with_capacity(nx * ny);
    let mut anode_edges = Vec::with_capacity(ny);
    let mut eid = 0u32;
    for j in 0..ny {
        for i in 0..nx {
            eid += 1;
            m.set_element(eid, ElementKind::Quad4, vec![nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])?;
            elems.push(eid);
            if i + 1 == nx {
                anode_edges.push(ElementEdge { element: eid, edge: 2 });
            }
        }
    }
    m.add_set("gel", Set { elements: elems, ..Set::default() })?;
    m.add_set("cathode", Set { nodes: cathode_nodes, ..Set::default() })?;
    m.add_set("anode", Set { nodes: anode_nodes, edges: anode_edges, ..Set::default() })?;
    let mat = gel_material(gel, BufferPreset::Tg1x)?;
    m.add_material("GelMat", mat)?;
    m.add_section(
        "GelSec",
        Section {
            set: "gel".into(),
            material: "GelMat".into(),
            kind: SectionKind::PlaneStress { thickness: dep_m },
            formulation: Default::default(),
            reference_point: None,
        },
    )?;
    Ok(m)
}

fn solve_json_case(spec: &StudySpecFile, case: &CaseSpecJson) -> Result<(Model, ElectrophoresisResult), Box<dyn std::error::Error>> {
    let gel = spec.gel.to_gel_kind()?;
    let t = REFERENCE_TEMPERATURE;
    let mut m = build_channel_from_json(&spec.channel, gel)?;
    let len_m = from_mm(spec.channel.length_mm);
    let wid_m = from_mm(spec.channel.width_mm);

    let mut bcs = BTreeSet::new();
    m.add_boundary_condition("cathode_0V", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 })?;
    m.add_boundary_condition("anode_V", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: case.voltage_v })?;
    m.add_boundary_condition("anode_out", BoundaryCondition::SpeciesOutflow { target: Target::Set("anode".into()), species: None })?;
    bcs.insert("cathode_0V".into());
    bcs.insert("anode_V".into());
    bcs.insert("anode_out".into());

    let well_x = from_mm(case.well_x_mm);
    let well_w = from_mm(case.well_width_mm);
    let x0 = (well_x - 0.5 * well_w).max(0.0);
    let x1 = (well_x + 0.5 * well_w).min(len_m);
    let interface_w = 0.00015;
    let mut species = Vec::new();
    for ion in &case.ions {
        let initial = match ion.mode.trim().to_ascii_lowercase().as_str() {
            "uniform" => InitialConcentration::Uniform { value: ion.gel_mm },
            "interface" => {
                if (ion.cathode_mm - ion.gel_mm).abs() > 1e-9 {
                    InitialConcentration::Interface {
                        axis: 0,
                        position: from_mm(ion.step_x_mm),
                        width: interface_w,
                        left: ion.cathode_mm,
                        right: ion.gel_mm,
                    }
                } else {
                    InitialConcentration::Uniform { value: ion.gel_mm }
                }
            }
            "plug" => {
                let pv = ion.plug_mm.unwrap_or(ion.gel_mm);
                if (pv - ion.gel_mm).abs() > 1e-9 {
                    InitialConcentration::Box { min: [x0, -0.001, -0.001], max: [x1, wid_m + 0.001, 0.001], value: pv, background: ion.gel_mm }
                } else {
                    InitialConcentration::Uniform { value: ion.gel_mm }
                }
            }
            other => return Err(format!("unknown ion mode `{other}` (expected uniform, interface, or plug)").into()),
        };
        let sp = if let Some(ref pname) = ion.preset {
            parse_ion_preset(pname)?.species(gel, initial, t)
        } else {
            let name = ion.name.clone().ok_or("custom ion requires `name`")?;
            let z = ion.valence.ok_or("custom ion requires `valence`")?;
            let mu_free = ion.mobility.ok_or("custom ion requires `mobility` (m^2/(V*s))")?;
            let ab = match ion.acid_base.as_deref().unwrap_or("strong").to_ascii_lowercase().as_str() {
                "strong" => AcidBase::Strong,
                "weak_acid" => AcidBase::WeakAcid { pka: ion.pka.ok_or("weak_acid ion requires `pka`")? },
                "weak_base" => AcidBase::WeakBase { pka: ion.pka.ok_or("weak_base ion requires `pka`")? },
                other => return Err(format!("unknown acid_base `{other}`").into()),
            };
            let mu = mu_free * gel.conductivity_factor();
            let d = (mu.abs() * GAS_CONSTANT * t / (z.abs().max(1.0) * FARADAY)).max(1.0e-12);
            Species { name, valence: z, diffusivity: d, mobility: MobilityLaw::Constant { mobility: mu }, initial, acid_base: ab }
        };
        let (c_val, a_val) = if ion.mode.eq_ignore_ascii_case("interface") { (ion.cathode_mm, ion.gel_mm) } else { (ion.gel_mm, ion.gel_mm) };
        let cname = format!("{}_cathode", sp.name);
        let aname = format!("{}_anode", sp.name);
        m.add_boundary_condition(
            &cname,
            BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: sp.name.clone(), value: c_val },
        )?;
        m.add_boundary_condition(
            &aname,
            BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: sp.name.clone(), value: a_val },
        )?;
        bcs.insert(cname);
        bcs.insert(aname);
        species.push(sp);
    }

    let bands: Vec<(f64, f64)> = match &spec.ladder {
        Some(list) => list.iter().map(|b| (b.bp, b.amplitude)).collect(),
        None => LADDER_100BP.to_vec(),
    };
    let use_box = case.plug_shape.eq_ignore_ascii_case("box");
    let sigma = well_w * FWHM_TO_SIGMA;
    for (bp, rel_amp) in bands {
        let (mobility, diffusivity) = match gel {
            GelKind::Page { total_percent, .. } | GelKind::SdsPage { total_percent, .. } => {
                (MobilityLaw::DnaPage { base_pairs: bp, total_percent, mu0: DNA_FREE_MOBILITY }, dna_page_diffusivity(bp, total_percent, t))
            }
            GelKind::Agarose { concentration_percent } => (
                MobilityLaw::DnaAgarose { base_pairs: bp, gel_percent: concentration_percent, mu0: DNA_FREE_MOBILITY },
                dna_agarose_diffusivity(bp, concentration_percent, t),
            ),
            GelKind::FreeSolution => (MobilityLaw::Constant { mobility: DNA_FREE_MOBILITY }, dna_agarose_diffusivity(bp, 0.2, t)),
        };
        let initial = if use_box {
            InitialConcentration::Box { min: [x0, -0.001, -0.001], max: [x1, wid_m + 0.001, 0.001], value: 0.0005 * rel_amp, background: 0.0 }
        } else {
            InitialConcentration::Gaussian {
                center: [well_x, 0.5 * wid_m, 0.0],
                sigma: [sigma, 0.0, 0.0],
                amplitude: 0.0005 * rel_amp,
                background: 0.0,
            }
        };
        species.push(Species { name: format!("dna_{}bp", bp as u32), valence: -1.0, diffusivity, mobility, initial, acid_base: AcidBase::Strong });
    }

    let thermal_coupling = if case.surface_film > 0.0 {
        Some(ThermalCoupling { transient_heat: false, surface_film: case.surface_film, surface_sink: t, ..ThermalCoupling::default() })
    } else {
        None
    };
    let ep = Electrophoresis {
        species,
        transient: Some(ElectrophoresisTransient { end_time: case.end_time_s, increment: case.dt_s, theta: case.theta, frames: case.frames as u32 }),
        electroosmotic: false,
        joule_heating: true,
        temperature: t,
        coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 6, tolerance: 1e-3, relaxation: 0.6 },
        thermal_coupling,
        detectors: Vec::new(),
    };
    let mut step = Step::new("ElectrophoresisRun", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bcs;
    m.add_step(step, None)?;

    let res = solve_electrophoresis(&m, Some("ElectrophoresisRun"), &Limits::default())?;
    Ok((m, res))
}

fn current_git_sha() -> String {
    Command::new("git")
        .args(["-C", env!("CARGO_MANIFEST_DIR"), "rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "unknown".into(), |s| s.trim().to_string())
}

fn copy_key_frames(compare_dir: &Path, key_dir: &Path, count: usize) -> Result<(), Box<dyn std::error::Error>> {
    if count == 0 {
        return Ok(());
    }
    let mut pngs: Vec<PathBuf> = fs::read_dir(compare_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("png"))
        .collect();
    pngs.sort();
    if pngs.is_empty() {
        return Ok(());
    }
    fs::create_dir_all(key_dir)?;
    let n = pngs.len();
    let picks: Vec<usize> = if count == 1 || n == 1 { vec![n - 1] } else { (0..count).map(|k| (k * (n - 1)) / (count - 1)).collect() };
    for idx in picks {
        if let Some(src) = pngs.get(idx)
            && let Some(fname) = src.file_name()
        {
            fs::copy(src, key_dir.join(fname))?;
        }
    }
    Ok(())
}

fn run_json_study(spec_path: &Path, out_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(spec_path)?;
    let spec: StudySpecFile = serde_json::from_str(&raw)?;
    let runs_dir = out_dir.join("runs");
    fs::create_dir_all(&runs_dir)?;

    let t_total = Instant::now();
    let solved: Vec<Result<(Model, ElectrophoresisResult, f64), String>> = std::thread::scope(|s| {
        let handles: Vec<_> = spec
            .cases
            .iter()
            .map(|case| {
                s.spawn(|| {
                    let t0 = Instant::now();
                    let (m, r) = solve_json_case(&spec, case).map_err(|e| e.to_string())?;
                    Ok((m, r, t0.elapsed().as_secs_f64()))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".into()))).collect()
    });

    let mut lanes = Vec::with_capacity(spec.cases.len());
    for (case, item) in spec.cases.iter().zip(solved) {
        let (model, result, elapsed) = item?;
        let fc_path = runs_dir.join(format!("{}.fieldcraft", case.id));
        save_fieldcraft(&fc_path, &model, &result)?;
        println!(
            "{:<18} ({:.1}s, {} Picard): saved {} ({:.1} MB)",
            case.title,
            elapsed,
            result.picard_iterations,
            fc_path.display(),
            fs::metadata(&fc_path)?.len() as f64 / (1024.0 * 1024.0)
        );
        lanes.push(LaneData { title: case.title.clone(), subtitle: case.subtitle.clone(), discontinuous: case.discontinuous, model, result });
    }
    let wall_s = t_total.elapsed().as_secs_f64();
    println!("All {} cases solved and saved in {:.1} s wall-clock.", lanes.len(), wall_s);

    write_metrics_csv(&out_dir.join("metrics.csv"), &lanes)?;
    let compare_dir = out_dir.join("compare");
    render_comparison_sequence(&spec.title.to_ascii_uppercase(), &lanes, spec.equal_volt_hours, &compare_dir)?;
    copy_key_frames(&compare_dir, &out_dir.join("key_frames"), spec.key_frame_count)?;

    if spec.plot_all_components {
        for (case, lane) in spec.cases.iter().zip(&lanes) {
            if case.discontinuous || case.ions.iter().any(|i| i.mode.eq_ignore_ascii_case("plug")) {
                let cdir = out_dir.join(format!("components-{}", case.id));
                render_all_components_sequence(&case.title, &lane.model, &lane.result, &cdir)?;
            }
        }
    }

    let prov = serde_json::json!({
        "fieldcraft_git_sha": current_git_sha(),
        "spec_source": spec_path.display().to_string(),
        "wall_clock_seconds": wall_s,
        "cases": spec.cases.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
    });
    fs::write(out_dir.join("provenance.json"), serde_json::to_string_pretty(&prov)?)?;
    Ok(())
}

#[derive(Clone)]
struct IonSpec {
    preset: IonPreset,
    cathode_mm: f64,
    gel_mm: f64,
    step_x_m: f64,
    /// Optional localized concentration (mM) inside the `well_fwhm_m` sample plug (`Box` IC)
    /// embedded in a uniform continuous `gel_mm` background.
    plug_mm: Option<f64>,
}

impl IonSpec {
    fn step(preset: IonPreset, cathode_mm: f64, gel_mm: f64, step_x_m: f64) -> Self {
        IonSpec { preset, cathode_mm, gel_mm, step_x_m, plug_mm: None }
    }

    fn plug(preset: IonPreset, bg_mm: f64, plug_mm: f64) -> Self {
        IonSpec { preset, cathode_mm: bg_mm, gel_mm: bg_mm, step_x_m: 0.0, plug_mm: Some(plug_mm) }
    }
}

#[derive(Clone)]
struct RunSpec {
    file_stem: &'static str,
    title: &'static str,
    subtitle: &'static str,
    discontinuous: bool,
    voltage_v: f64,
    end_time_s: f64,
    dt_s: f64,
    frames: usize,
    well_x_m: f64,
    well_fwhm_m: f64,
    ions: Vec<IonSpec>,
}

fn build_straight_channel_2d(gel: GelKind) -> Result<Model, Box<dyn std::error::Error>> {
    let mut m = Model::default();
    let nid = |i: usize, j: usize| (j * (NX + 1) + i + 1) as u32;
    let mut cathode_nodes = Vec::new();
    let mut anode_nodes = Vec::new();
    for j in 0..=NY {
        let y = CHANNEL_WID_M * (j as f64 / NY as f64);
        for i in 0..=NX {
            let x = CHANNEL_LEN_M * (i as f64 / NX as f64);
            let l = nid(i, j);
            m.set_node(l, [x, y, 0.0])?;
            if i == 0 {
                cathode_nodes.push(l);
            }
            if i == NX {
                anode_nodes.push(l);
            }
        }
    }
    let mut elems = Vec::with_capacity(NX * NY);
    let mut anode_edges = Vec::with_capacity(NY);
    let mut eid = 0u32;
    for j in 0..NY {
        for i in 0..NX {
            eid += 1;
            m.set_element(eid, ElementKind::Quad4, vec![nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])?;
            elems.push(eid);
            if i + 1 == NX {
                anode_edges.push(ElementEdge { element: eid, edge: 2 });
            }
        }
    }
    m.add_set("gel", Set { elements: elems, ..Set::default() })?;
    m.add_set("cathode", Set { nodes: cathode_nodes, ..Set::default() })?;
    m.add_set("anode", Set { nodes: anode_nodes, edges: anode_edges, ..Set::default() })?;
    let mat = gel_material(gel, BufferPreset::Tg1x)?;
    m.add_material("Gel6pctPage", mat)?;
    m.add_section(
        "GelSec",
        Section {
            set: "gel".into(),
            material: "Gel6pctPage".into(),
            kind: SectionKind::PlaneStress { thickness: DEPTH_M },
            formulation: Default::default(),
            reference_point: None,
        },
    )?;
    Ok(m)
}

fn build_and_solve(spec: &RunSpec) -> Result<(Model, ElectrophoresisResult), Box<dyn std::error::Error>> {
    let gel = GelKind::Page { total_percent: PAGE_PERCENT, crosslinker_percent: 2.6 };
    let t = REFERENCE_TEMPERATURE;
    let mut m = build_straight_channel_2d(gel)?;

    let mut bcs = BTreeSet::new();
    m.add_boundary_condition("cathode_0V", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 })?;
    m.add_boundary_condition("anode_V", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: spec.voltage_v })?;
    m.add_boundary_condition("anode_out", BoundaryCondition::SpeciesOutflow { target: Target::Set("anode".into()), species: None })?;
    bcs.insert("cathode_0V".into());
    bcs.insert("anode_V".into());
    bcs.insert("anode_out".into());

    let interface_w = 0.00015;
    let mut species = Vec::with_capacity(spec.ions.len() + LADDER_100BP.len());
    for ion in &spec.ions {
        let initial = if let Some(plug_val) = ion.plug_mm {
            if (plug_val - ion.gel_mm).abs() > 1e-9 {
                let x0 = (spec.well_x_m - 0.5 * spec.well_fwhm_m).max(0.0);
                let x1 = (spec.well_x_m + 0.5 * spec.well_fwhm_m).min(CHANNEL_LEN_M);
                InitialConcentration::Box {
                    min: [x0, -0.001, -0.001],
                    max: [x1, CHANNEL_WID_M + 0.001, 0.001],
                    value: plug_val,
                    background: ion.gel_mm,
                }
            } else {
                InitialConcentration::Uniform { value: ion.gel_mm }
            }
        } else if spec.discontinuous && (ion.cathode_mm - ion.gel_mm).abs() > 1e-9 {
            InitialConcentration::Interface { axis: 0, position: ion.step_x_m, width: interface_w, left: ion.cathode_mm, right: ion.gel_mm }
        } else {
            InitialConcentration::Uniform { value: ion.gel_mm }
        };
        let sp = ion.preset.species(gel, initial, t);
        let cname = format!("{}_cathode", sp.name);
        let aname = format!("{}_anode", sp.name);
        m.add_boundary_condition(
            &cname,
            BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: sp.name.clone(), value: ion.cathode_mm },
        )?;
        m.add_boundary_condition(
            &aname,
            BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: sp.name.clone(), value: ion.gel_mm },
        )?;
        bcs.insert(cname);
        bcs.insert(aname);
        species.push(sp);
    }

    let is_box_plug = spec.ions.iter().any(|ion| ion.plug_mm.is_some());
    let x0 = (spec.well_x_m - 0.5 * spec.well_fwhm_m).max(0.0);
    let x1 = (spec.well_x_m + 0.5 * spec.well_fwhm_m).min(CHANNEL_LEN_M);
    let sigma = spec.well_fwhm_m * FWHM_TO_SIGMA;
    for &(bp, rel_amp) in &LADDER_100BP {
        let dna_initial = if is_box_plug {
            InitialConcentration::Box { min: [x0, -0.001, -0.001], max: [x1, CHANNEL_WID_M + 0.001, 0.001], value: 0.0005 * rel_amp, background: 0.0 }
        } else {
            InitialConcentration::Gaussian {
                center: [spec.well_x_m, 0.0010, 0.0],
                sigma: [sigma, 0.0, 0.0],
                amplitude: 0.0005 * rel_amp,
                background: 0.0,
            }
        };
        species.push(Species {
            name: format!("dna_{}bp", bp as u32),
            valence: -1.0,
            diffusivity: dna_page_diffusivity(bp, PAGE_PERCENT, t),
            mobility: MobilityLaw::DnaPage { base_pairs: bp, total_percent: PAGE_PERCENT, mu0: DNA_FREE_MOBILITY },
            initial: dna_initial,
            acid_base: AcidBase::Strong,
        });
    }

    let ep = Electrophoresis {
        species,
        transient: Some(ElectrophoresisTransient { end_time: spec.end_time_s, increment: spec.dt_s, theta: 0.6, frames: spec.frames as u32 }),
        electroosmotic: false,
        joule_heating: true,
        temperature: t,
        coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 6, tolerance: 1e-3, relaxation: 0.6 },
        thermal_coupling: Some(ThermalCoupling { transient_heat: false, surface_film: 2000.0, surface_sink: t, ..ThermalCoupling::default() }),
        detectors: Vec::new(),
    };
    let mut step = Step::new("ElectrophoresisRun", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bcs;
    m.add_step(step, None)?;

    let res = solve_electrophoresis(&m, Some("ElectrophoresisRun"), &Limits::default())?;
    Ok((m, res))
}

/// Save a native `.fieldcraft` file with embedded `results.bin` so the desktop app opens every
/// solved frame immediately without re-solving.
fn save_fieldcraft(path: &Path, model: &Model, result: &ElectrophoresisResult) -> Result<(), Box<dyn std::error::Error>> {
    let geom = Geometry::default();
    let step_name = result.step.as_str();
    let def_hash = io_results::definition_hash(model, step_name, &geom).ok_or_else(|| format!("step `{step_name}` missing from model"))?;
    let step_res = StepResult::Electrophoresis(result.clone());
    let extras = Extras {
        results: vec![(step_name, io_results::StoredRef { definition: def_hash, result: io_results::SolvedRef::Implicit(&step_res) })],
        ..Extras::default()
    };
    let bytes = fieldcraft_io::write_with(model, &geom, &[], &JournalHeader::default(), &View::default(), &extras)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Load a saved `.fieldcraft` file and extract its `Model` and `ElectrophoresisResult`.
fn load_fieldcraft(path: &Path) -> Result<(Model, ElectrophoresisResult), Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let mf = fieldcraft_io::read(&bytes)?;
    for stored in mf.results {
        if let io_results::Solved::Implicit(StepResult::Electrophoresis(ep)) = stored.result {
            return Ok((mf.model, ep));
        }
    }
    Err(format!("{} contains no solved electrophoresis result", path.display()).into())
}

// ---- Axial profile extraction & isotach-region analysis (works on ANY saved 2D straight channel) ----

struct AxialGrid {
    /// Sorted axial node indices (from x = 0 to x = L) along the channel centerline.
    node_indices: Vec<usize>,
    /// Axial coordinates in mm.
    x_mm: Vec<f64>,
    len_mm: f64,
    gel_start_mm: Option<f64>,
    well_x_mm: Option<f64>,
    voltage_v: f64,
}

impl AxialGrid {
    fn from_model_and_result(model: &Model, res: &ElectrophoresisResult) -> Result<Self, Box<dyn std::error::Error>> {
        // Group nodes by y and pick the row closest to mid-width, sorted ascending by x.
        let mut pts: Vec<(usize, f64, f64)> = Vec::with_capacity(res.nodes.len());
        let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for (idx, &label) in res.nodes.iter().enumerate() {
            if let Some(p) = model.node(label) {
                y_min = y_min.min(p.xyz[1]);
                y_max = y_max.max(p.xyz[1]);
                pts.push((idx, p.xyz[0], p.xyz[1]));
            }
        }
        let y_mid = 0.5 * (y_min + y_max);
        // Pick the unique y-value closest to y_mid (on NY=1 that's y=0).
        let target_y = pts.iter().map(|&(_, _, y)| y).min_by(|a, b| (a - y_mid).abs().total_cmp(&(b - y_mid).abs())).unwrap_or(0.0);
        let mut row: Vec<(usize, f64)> = pts.into_iter().filter(|&(_, _, y)| (y - target_y).abs() < 1e-9).map(|(i, x, _)| (i, x)).collect();
        row.sort_by(|a, b| a.1.total_cmp(&b.1));
        if row.len() < 2 {
            return Err("saved model has fewer than 2 axial centerline nodes".into());
        }
        let node_indices: Vec<usize> = row.iter().map(|&(i, _)| i).collect();
        let x_mm: Vec<f64> = row.iter().map(|&(_, x)| to_mm(x)).collect();
        let len_mm = x_mm.last().copied().unwrap_or(30.0).max(1e-6);

        let mut gel_start_mm = None;
        let mut well_x_mm = None;
        if let Some(step) = model.step(&res.step)
            && let Procedure::Electrophoresis(ep) = &step.procedure
        {
            for sp in &ep.species {
                if let InitialConcentration::Interface { position, .. } = sp.initial {
                    gel_start_mm = Some(to_mm(position));
                }
                if sp.name.starts_with("dna_") {
                    match sp.initial {
                        InitialConcentration::Gaussian { center, .. } => {
                            well_x_mm = Some(to_mm(center[0]));
                        }
                        InitialConcentration::Box { min, max, .. } => {
                            well_x_mm = Some(to_mm(0.5 * (min[0] + max[0])));
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut v_lo = f64::INFINITY;
        let mut v_hi = f64::NEG_INFINITY;
        for &p in res.potential_at_frame(0) {
            v_lo = v_lo.min(p);
            v_hi = v_hi.max(p);
        }
        let voltage_v = if v_hi > v_lo { v_hi - v_lo } else { 60.0 };

        Ok(AxialGrid { node_indices, x_mm, len_mm, gel_start_mm, well_x_mm, voltage_v })
    }

    fn sample_nodal(&self, values: &[f64]) -> Vec<f64> {
        self.node_indices.iter().map(|&i| values.get(i).copied().unwrap_or(0.0)).collect()
    }

    fn e_field_v_cm(&self, phi_all: &[f64]) -> Vec<f64> {
        let phi = self.sample_nodal(phi_all);
        let n = phi.len();
        let mut out = vec![0.0; n];
        for (i, slot) in out.iter_mut().enumerate() {
            let (a, b) = if i == 0 {
                (0, 1)
            } else if i + 1 == n {
                (n - 2, n - 1)
            } else {
                (i - 1, i + 1)
            };
            let dx_cm = ((self.x_mm[b] - self.x_mm[a]) * 0.1).abs().max(1e-9);
            *slot = ((phi[b] - phi[a]) / dx_cm).abs();
        }
        out
    }
}

/// Isotach front geometry measured directly from the leading-anion (`Cl-`) `10%–90%` transition
/// (where `Cl-` rises from 10% to 90% of its resolving-gel concentration, coinciding with the
/// trailing-anion drop, pH jump, and electric-field cliff).
#[derive(Clone, Copy, Debug)]
struct IsotachMetrics {
    /// Leading-ion front left edge `x_10` (mm, 10% of resolving-gel `Cl-`).
    x10_mm: f64,
    /// Leading-ion front center `x_50` (mm, 50% of resolving-gel `Cl-`).
    x50_mm: f64,
    /// Leading-ion front right edge `x_90` (mm, 90% of resolving-gel `Cl-`).
    x90_mm: f64,
    /// Isotach transition / front width `x_90 - x_10` (mm).
    front_width_mm: f64,
    /// Swept Kohlrausch trailing-ion zone length `x_50 - x_gel_start` (mm).
    trailing_zone_mm: f64,
    /// Stacked DNA peak FWHM right around `x_50` (mm), if a localized stacked peak exists there.
    stacked_dna_fwhm_mm: Option<f64>,
}

fn interp_crossing_asc(x: &[f64], y: &[f64], level: f64) -> Option<f64> {
    for i in 0..x.len().saturating_sub(1) {
        if y[i] <= level && y[i + 1] >= level && (y[i + 1] - y[i]).abs() > 1e-12 {
            let f = (level - y[i]) / (y[i + 1] - y[i]);
            return Some(x[i] + f * (x[i + 1] - x[i]));
        }
    }
    None
}

fn measure_isotach(grid: &AxialGrid, res: &ElectrophoresisResult, fi: usize, total_dna: &[f64]) -> Option<IsotachMetrics> {
    let measure_dna_fwhm = |x_center: f64| -> Option<f64> {
        let mut peak_val = 0.0_f64;
        let mut peak_idx = 0usize;
        for (i, (&xm, &dv)) in grid.x_mm.iter().zip(total_dna).enumerate() {
            if (xm - x_center).abs() <= 2.0 && dv > peak_val {
                peak_val = dv;
                peak_idx = i;
            }
        }
        if peak_val <= 0.0004 {
            return None;
        }
        let half = 0.5 * peak_val;
        let mut xl = grid.x_mm[peak_idx];
        for i in (0..peak_idx).rev() {
            if total_dna[i] <= half {
                let f = (half - total_dna[i]) / (total_dna[i + 1] - total_dna[i]).max(1e-12);
                xl = grid.x_mm[i] + f * (grid.x_mm[i + 1] - grid.x_mm[i]);
                break;
            }
        }
        let mut xr = grid.x_mm[peak_idx];
        for i in peak_idx..grid.x_mm.len().saturating_sub(1) {
            if total_dna[i + 1] <= half {
                let f = (half - total_dna[i + 1]) / (total_dna[i] - total_dna[i + 1]).max(1e-12);
                xr = grid.x_mm[i + 1] - f * (grid.x_mm[i + 1] - grid.x_mm[i]);
                break;
            }
        }
        let w = (xr - xl).max(0.0);
        if w > 0.0 && w < 4.0 { Some(w) } else { None }
    };

    // Case 1: Classical discontinuous gel with semi-infinite Cl- resolving gel plateau.
    if let Some(cl_sp) = res.species.iter().find(|s| s.name == "Cl")
        && let Some(cl0_raw) = cl_sp.frames.first()
    {
        let cl0 = grid.sample_nodal(cl0_raw);
        let cl_plateau = cl0.last().copied().unwrap_or(0.0);
        if cl_plateau >= 1.0 {
            let cl = grid.sample_nodal(cl_sp.frames.get(fi)?);
            let x10 = interp_crossing_asc(&grid.x_mm, &cl, 0.10 * cl_plateau)?;
            let x50 = interp_crossing_asc(&grid.x_mm, &cl, 0.50 * cl_plateau)?;
            let x90 = interp_crossing_asc(&grid.x_mm, &cl, 0.90 * cl_plateau)?;
            return Some(IsotachMetrics {
                x10_mm: x10,
                x50_mm: x50,
                x90_mm: x90,
                front_width_mm: (x90 - x10).max(0.0),
                trailing_zone_mm: (x50 - grid.gel_start_mm.unwrap_or(0.0)).max(0.0),
                stacked_dna_fwhm_mm: measure_dna_fwhm(x50),
            });
        }
    }

    // Case 2: Transient ITP (tITP) from a finite loading-buffer plug of fast leading anions
    // (Cl-, EDTA, Acetate) inside a slower continuous buffer (e.g. 1x TG): track the FWHM of the
    // moving fast-anion zone while its peak exceeds 0.5 mM.
    let mut lead = vec![0.0; grid.x_mm.len()];
    let mut has_plug_lead = false;
    for sp in &res.species {
        if matches!(sp.name.as_str(), "Cl" | "EDTA" | "Acetate")
            && let Some(f0) = sp.frames.first()
            && grid.sample_nodal(f0).last().copied().unwrap_or(0.0) < 0.1
            && let Some(fr) = sp.frames.get(fi)
        {
            has_plug_lead = true;
            for (dst, v) in lead.iter_mut().zip(grid.sample_nodal(fr)) {
                *dst += v.max(0.0);
            }
        }
    }
    if !has_plug_lead {
        return None;
    }
    let (mut pk_i, mut pk_v) = (0usize, 0.0_f64);
    for (i, &v) in lead.iter().enumerate() {
        if v > pk_v {
            pk_v = v;
            pk_i = i;
        }
    }
    if pk_v < 0.5 {
        return None;
    }
    let half = 0.5 * pk_v;
    let mut xl = grid.x_mm[pk_i];
    for i in (0..pk_i).rev() {
        if lead[i] <= half {
            let f = (half - lead[i]) / (lead[i + 1] - lead[i]).max(1e-12);
            xl = grid.x_mm[i] + f * (grid.x_mm[i + 1] - grid.x_mm[i]);
            break;
        }
    }
    let mut xr = grid.x_mm[pk_i];
    for i in pk_i..grid.x_mm.len().saturating_sub(1) {
        if lead[i + 1] <= half {
            let f = (half - lead[i + 1]) / (lead[i] - lead[i + 1]).max(1e-12);
            xr = grid.x_mm[i + 1] - f * (grid.x_mm[i + 1] - grid.x_mm[i]);
            break;
        }
    }
    let xc = grid.x_mm[pk_i];
    Some(IsotachMetrics {
        x10_mm: xl,
        x50_mm: xc,
        x90_mm: xr,
        front_width_mm: (xr - xl).max(0.0),
        trailing_zone_mm: (xl - grid.well_x_mm.unwrap_or(0.0)).max(0.0),
        stacked_dna_fwhm_mm: measure_dna_fwhm(xl),
    })
}

fn is_dna(name: &str) -> bool {
    name.starts_with("dna_")
}

fn trailing_anion_name(res: &ElectrophoresisResult) -> Option<&'static str> {
    ["Glycinate", "MOPS", "Borate", "Acetate", "HEPES"].into_iter().find(|&cand| res.species.iter().any(|s| s.name == cand))
}

fn ion_color(name: &str) -> [u8; 3] {
    match name {
        "Cl" => [72, 224, 138],        // bright emerald green (leading anion)
        "Glycinate" => [246, 114, 96], // bright coral (running buffer anion)
        "MOPS" => [246, 114, 96],      // bright coral (running buffer anion)
        "Borate" => [246, 114, 96],    // bright coral
        "Acetate" => [146, 232, 92],   // lime green (Acetate leading anion in TG)
        "Tris" => [168, 136, 245],     // soft violet (counter-ion)
        "BisTris" => [118, 174, 248],  // sky blue (gel counter-ion)
        "EDTA" => [82, 206, 206],      // cyan (EDTA leading/spacer anion)
        "Na" => [225, 165, 230],       // soft pink (Na+ counter-ion)
        "SDS" => [245, 188, 112],      // warm peach (SDS surfactant anion)
        _ => [200, 200, 200],
    }
}

fn dna_band_color(idx: usize, total: usize) -> [u8; 3] {
    // Smooth perceptual palette from bright cyan-white (100 bp) -> aqua -> lime -> gold -> magenta (1517 bp).
    let u = if total <= 1 { 0.0 } else { idx as f64 / (total - 1) as f64 };
    let stops: [(f64, [f64; 3]); 5] = [
        (0.00, [110, 238, 255].map(f64::from)),
        (0.25, [80, 228, 165].map(f64::from)),
        (0.50, [242, 226, 92].map(f64::from)),
        (0.75, [248, 148, 82].map(f64::from)),
        (1.00, [238, 108, 186].map(f64::from)),
    ];
    for w in stops.windows(2) {
        if u <= w[1].0 {
            let f = ((u - w[0].0) / (w[1].0 - w[0].0).max(1e-9)).clamp(0.0, 1.0);
            return [
                (w[0].1[0] + f * (w[1].1[0] - w[0].1[0])).round() as u8,
                (w[0].1[1] + f * (w[1].1[1] - w[0].1[1])).round() as u8,
                (w[0].1[2] + f * (w[1].1[2] - w[0].1[2])).round() as u8,
            ];
        }
    }
    [238, 108, 186]
}

// ---- Full All-Components vs Channel Length Plot (1500 x 940 PNG per time snapshot) ----

fn render_all_components_sequence(title: &str, model: &Model, res: &ElectrophoresisResult, out_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let grid = AxialGrid::from_model_and_result(model, res)?;

    let ion_indices: Vec<usize> = res.species.iter().enumerate().filter(|(_, s)| !is_dna(&s.name)).map(|(i, _)| i).collect();
    let dna_indices: Vec<usize> = res.species.iter().enumerate().filter(|(_, s)| is_dna(&s.name)).map(|(i, _)| i).collect();

    // Fixed global scales across all timepoints so animations never jump vertically.
    let mut max_ion_mm = 10.0_f64;
    for &si in &ion_indices {
        for fr in &res.species[si].frames {
            for &v in fr {
                max_ion_mm = max_ion_mm.max(v);
            }
        }
    }
    let ion_y_max = (max_ion_mm * 1.08).ceil();

    let dna_y_max = 0.0022_f64; // ~4.4x a single 1x ladder band; stacked peaks clip cleanly at top
    let gel_color_cap = 0.0014_f64;
    let e_avg_v_cm = grid.voltage_v / (grid.len_mm * 0.1).max(1e-6);
    let e_y_max = (e_avg_v_cm * 3.5).max(60.0);

    let (img_w, img_h) = (1500usize, 940usize);
    let plot_x0 = 96i32;
    let plot_w = 1280i32;
    let strip_y0 = 100i32;
    let strip_h = 64i32;
    let mid_y0 = 196i32;
    let mid_h = 320i32;
    let bot_y0 = 562i32;
    let bot_h = 316i32;

    let x_to_px = |xmm: f64| -> i32 { plot_x0 + ((xmm / grid.len_mm).clamp(0.0, 1.0) * (plot_w - 1) as f64).round() as i32 };

    let n_frames = res.times.len();
    for fi in 0..n_frames {
        let time_s = res.times.get(fi).copied().unwrap_or(0.0);
        let time_min = time_s / 60.0;
        let end_s = res.times.last().copied().unwrap_or(1.0);

        let mut total_dna = vec![0.0; grid.x_mm.len()];
        let mut dna_curves: Vec<(&str, Vec<f64>)> = Vec::with_capacity(dna_indices.len());
        for &si in &dna_indices {
            let sp = &res.species[si];
            let vals = sp.frames.get(fi).map_or_else(|| vec![0.0; grid.x_mm.len()], |f| grid.sample_nodal(f));
            for (dst, &v) in total_dna.iter_mut().zip(&vals) {
                *dst += v.max(0.0);
            }
            dna_curves.push((sp.name.as_str(), vals));
        }

        let e_v_cm = grid.e_field_v_cm(res.potential_at_frame(fi));
        let ph_vals = res.ph_at_frame(fi).map_or_else(|| vec![7.0; grid.x_mm.len()], |f| grid.sample_nodal(f));
        let ph_min = ph_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let ph_max = ph_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e_max = e_v_cm.iter().copied().fold(0.0_f64, f64::max);
        let itp = measure_isotach(&grid, res, fi, &total_dna);

        let mut c = Canvas::new(img_w, img_h, [15, 19, 28]);

        // Header + Isotach region readout.
        c.text(28, 16, 2, &format!("ALL COMPONENTS VS CHANNEL LENGTH - {}", title.to_ascii_uppercase()), [235, 240, 248]);
        c.text(
            28,
            40,
            2,
            &format!("TIME: {time_s:6.0} S ({time_min:5.1} MIN) / {end_s:.0} S  (FRAME {fi:02}/{})", n_frames.saturating_sub(1)),
            [92, 214, 203],
        );
        let itp_banner = if let Some(m) = itp {
            let dna_note = m.stacked_dna_fwhm_mm.map_or_else(String::new, |w| format!(" | STACKED DNA FWHM: {w:.2}MM"));
            format!(
                "ISOTACH FRONT WIDTH (10-90% CL-): {:.2} MM  (X={:.1}..{:.1}MM) | SWEPT ZONE: {:.1} MM{}",
                m.front_width_mm, m.x10_mm, m.x90_mm, m.trailing_zone_mm, dna_note
            )
        } else {
            format!("NO ACTIVE CL- ISOTACH FRONT IN CHANNEL  |  PH: {ph_min:.2}-{ph_max:.2}  |  EMAX: {e_max:.0} V/CM")
        };
        let itp_col = if itp.is_some() { [248, 212, 92] } else { [165, 178, 196] };
        c.text(28, 66, 1, &itp_banner, itp_col);

        // ---- Top Panel: Horizontal 2D Gel Strip (0 -> 30 mm left to right) ----
        c.text(14, strip_y0 + 26, 1, "2D GEL", [165, 178, 196]);
        let nx = grid.x_mm.len().saturating_sub(1).max(1);
        for px in 0..plot_w {
            let fx = (px as f64 / (plot_w - 1).max(1) as f64) * nx as f64;
            let i0 = (fx.floor() as usize).min(nx);
            let i1 = (i0 + 1).min(nx);
            let w = fx - i0 as f64;
            let v = total_dna[i0] * (1.0 - w) + total_dna[i1] * w;
            let col = gel_color(v / gel_color_cap);
            c.rect(plot_x0 + px, strip_y0, 1, strip_h, col);
        }
        c.rect_outline(plot_x0, strip_y0, plot_w, strip_h, [75, 88, 108]);
        if let Some(gs) = grid.gel_start_mm {
            let gx = x_to_px(gs);
            c.dashed_vline(gx, strip_y0, strip_y0 + strip_h, [185, 156, 84]);
        }
        if let Some(wx) = grid.well_x_mm {
            let xpx = x_to_px(wx);
            c.line(xpx, strip_y0 - 5, xpx, strip_y0, [220, 100, 100]);
        }
        // Highlight isotach front bracket above gel strip.
        if let Some(m) = itp {
            let x1 = x_to_px(m.x10_mm);
            let x2 = x_to_px(m.x90_mm).max(x1 + 2);
            c.rect(x1, strip_y0 - 6, x2 - x1 + 1, 4, [248, 212, 92]);
        }

        // ---- Middle Panel: Buffer Ions (mM) + Local E-field (V/cm) + pH ----
        c.rect(plot_x0, mid_y0, plot_w, mid_h, [20, 26, 38]);
        // Shaded isotach transition region across both middle and bottom plots.
        if let Some(m) = itp {
            let x1 = x_to_px(m.x10_mm);
            let x2 = x_to_px(m.x90_mm).max(x1 + 3);
            c.rect(x1, mid_y0, x2 - x1 + 1, mid_h, [42, 39, 28]);
            c.line(x1, mid_y0, x1, mid_y0 + mid_h, [130, 112, 54]);
            c.line(x2, mid_y0, x2, mid_y0 + mid_h, [130, 112, 54]);
        }
        // Horizontal grid lines & left Y-axis ticks (mM).
        for step_k in 0..=4 {
            let frac = step_k as f64 / 4.0;
            let y = mid_y0 + mid_h - 1 - (frac * (mid_h - 1) as f64).round() as i32;
            c.line(plot_x0, y, plot_x0 + plot_w, y, [32, 40, 56]);
            let val_mm = frac * ion_y_max;
            c.text(plot_x0 - 56, y - 3, 1, &format!("{val_mm:5.0}MM"), [160, 174, 192]);
            let val_e = frac * e_y_max;
            c.text(plot_x0 + plot_w + 8, y - 3, 1, &format!("{val_e:3.0}V/CM"), [235, 168, 60]);
        }
        // Vertical grid lines (every 5 mm).
        for mm in (0..=(grid.len_mm.round() as i32)).step_by(5) {
            let gx = x_to_px(mm as f64);
            c.line(gx, mid_y0, gx, mid_y0 + mid_h, [30, 38, 52]);
        }
        if let Some(gs) = grid.gel_start_mm {
            c.dashed_vline(x_to_px(gs), mid_y0, mid_y0 + mid_h, [110, 96, 54]);
        }

        // Plot each buffer ion concentration curve (mM).
        for &si in &ion_indices {
            let sp = &res.species[si];
            let vals = sp.frames.get(fi).map_or_else(|| vec![0.0; grid.x_mm.len()], |f| grid.sample_nodal(f));
            let col = ion_color(&sp.name);
            c.polyline_thick(&grid.x_mm, &vals, grid.len_mm, ion_y_max, plot_x0, mid_y0, plot_w, mid_h, col);
        }
        // Overlay local E-field (amber) and pH (gold, mapped cleanly over pH 6.0..10.0).
        c.polyline_dashed(&grid.x_mm, &e_v_cm, grid.len_mm, e_y_max, plot_x0, mid_y0, plot_w, mid_h, [235, 168, 60]);
        let ph_shifted: Vec<f64> = ph_vals.iter().map(|&p| (p - 6.0).clamp(0.0, 4.0)).collect();
        c.polyline(&grid.x_mm, &ph_shifted, grid.len_mm, 4.0, plot_x0, mid_y0, plot_w, mid_h, [244, 218, 96]);
        c.rect_outline(plot_x0, mid_y0, plot_w, mid_h, [75, 88, 108]);

        // Legend bar above middle panel.
        let mut lx = plot_x0;
        c.text(lx, mid_y0 - 14, 1, "BUFFER IONS (MM):", [175, 188, 204]);
        lx += 116;
        for &si in &ion_indices {
            let name = &res.species[si].name;
            let col = ion_color(name);
            c.rect(lx, mid_y0 - 11, 10, 4, col);
            c.text(lx + 14, mid_y0 - 14, 1, name, col);
            lx += 14 + (name.len() as i32) * 6 + 14;
        }
        c.rect(lx, mid_y0 - 11, 10, 4, [235, 168, 60]);
        c.text(lx + 14, mid_y0 - 14, 1, "E(X) V/CM", [235, 168, 60]);
        lx += 84;
        c.rect(lx, mid_y0 - 11, 10, 4, [244, 218, 96]);
        c.text(lx + 14, mid_y0 - 14, 1, &format!("PH(6-10: {ph_min:.2}-{ph_max:.2})"), [244, 218, 96]);

        // ---- Bottom Panel: All 12 Individual DNA Bands + Total DNA Envelope ----
        c.rect(plot_x0, bot_y0, plot_w, bot_h, [20, 26, 38]);
        if let Some(m) = itp {
            let x1 = x_to_px(m.x10_mm);
            let x2 = x_to_px(m.x90_mm).max(x1 + 3);
            c.rect(x1, bot_y0, x2 - x1 + 1, bot_h, [42, 39, 28]);
            c.line(x1, bot_y0, x1, bot_y0 + bot_h, [130, 112, 54]);
            c.line(x2, bot_y0, x2, bot_y0 + bot_h, [130, 112, 54]);
        }
        for step_k in 0..=4 {
            let frac = step_k as f64 / 4.0;
            let y = bot_y0 + bot_h - 1 - (frac * (bot_h - 1) as f64).round() as i32;
            c.line(plot_x0, y, plot_x0 + plot_w, y, [32, 40, 56]);
            let val_um = frac * dna_y_max * 1000.0; // mM -> µM display label (SI mol/m³ == mM)
            c.text(plot_x0 - 56, y - 3, 1, &format!("{val_um:4.1}UM"), [160, 174, 192]);
        }
        for mm in (0..=(grid.len_mm.round() as i32)).step_by(2) {
            let gx = x_to_px(mm as f64);
            if mm % 5 == 0 {
                c.line(gx, bot_y0, gx, bot_y0 + bot_h, [30, 38, 52]);
            }
            c.line(gx, bot_y0 + bot_h, gx, bot_y0 + bot_h + 5, [130, 144, 162]);
            c.text_centered(gx, bot_y0 + bot_h + 10, 1, &format!("{mm}"), [180, 192, 208]);
        }
        c.text_centered(plot_x0 + plot_w / 2, bot_y0 + bot_h + 26, 1, "CHANNEL AXIAL POSITION X (MM)  :  CATHODE (-) -> ANODE (+)", [175, 188, 204]);
        if let Some(gs) = grid.gel_start_mm {
            c.dashed_vline(x_to_px(gs), bot_y0, bot_y0 + bot_h, [110, 96, 54]);
        }

        // Plot total DNA envelope (subtle white-cyan) + each individual DNA species curve.
        c.polyline(&grid.x_mm, &total_dna, grid.len_mm, dna_y_max, plot_x0, bot_y0, plot_w, bot_h, [115, 130, 150]);
        for (bi, (_, vals)) in dna_curves.iter().enumerate() {
            let col = dna_band_color(bi, dna_curves.len());
            c.polyline_thick(&grid.x_mm, vals, grid.len_mm, dna_y_max, plot_x0, bot_y0, plot_w, bot_h, col);
        }
        // Label prominent peaks (100, 200, 300, 500*, 1000*, 1517 bp) when still in the channel.
        let mut last_lx = -1000i32;
        for (bi, (name, vals)) in dna_curves.iter().enumerate().rev() {
            let (mut pk_i, mut pk_v) = (0usize, 0.0_f64);
            for (i, &v) in vals.iter().enumerate() {
                if v > pk_v {
                    pk_v = v;
                    pk_i = i;
                }
            }
            if pk_v > 0.00004 {
                let px = x_to_px(grid.x_mm[pk_i]);
                let py = bot_y0 + bot_h - 1 - ((pk_v / dna_y_max).clamp(0.0, 1.0) * (bot_h - 1) as f64).round() as i32;
                let tag = name.trim_start_matches("dna_").trim_end_matches("bp");
                let keep = matches!(tag, "100" | "200" | "300" | "500" | "700" | "1000" | "1200" | "1517");
                if keep && (px - last_lx).abs() >= 28 {
                    let col = dna_band_color(bi, dna_curves.len());
                    c.text_centered(px, (py - 12).max(bot_y0 + 4), 1, tag, col);
                    last_lx = px;
                }
            }
        }
        c.rect_outline(plot_x0, bot_y0, plot_w, bot_h, [75, 88, 108]);

        // Legend bar above bottom panel.
        c.text(plot_x0, bot_y0 - 14, 1, "DNA LADDER COMPONENTS (BP):", [175, 188, 204]);
        let mut dlx = plot_x0 + 178;
        for (bi, (name, _)) in dna_curves.iter().enumerate() {
            let tag = name.trim_start_matches("dna_").trim_end_matches("bp");
            let col = dna_band_color(bi, dna_curves.len());
            c.rect(dlx, bot_y0 - 11, 8, 4, col);
            c.text(dlx + 11, bot_y0 - 14, 1, tag, col);
            dlx += 11 + (tag.len() as i32) * 6 + 10;
        }
        c.text(dlx + 6, bot_y0 - 14, 1, "| GREY = TOTAL DNA", [130, 144, 162]);

        let file = out_dir.join(format!("frame_{fi:05}.png"));
        c.write_png(&file)?;
    }
    println!("Wrote {n_frames} all-components PNG frames to {}", out_dir.display());
    Ok(())
}

// ---- Multi-lane Side-by-Side Comparison Renderer (now including Cl-, trailing anion, & ITP width!) ----

struct LaneData {
    title: String,
    subtitle: String,
    discontinuous: bool,
    model: Model,
    result: ElectrophoresisResult,
}

fn render_comparison_sequence(banner: &str, lanes: &[LaneData], equal_volt_hours: bool, out_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    if lanes.is_empty() {
        return Ok(());
    }
    let grids: Vec<AxialGrid> = lanes.iter().map(|l| AxialGrid::from_model_and_result(&l.model, &l.result)).collect::<Result<_, _>>()?;
    let n_lanes = lanes.len();
    let n_frames = lanes[0].result.times.len();
    let len_mm = grids[0].len_mm;

    let lane_w = if n_lanes <= 4 { 100i32 } else { 86i32 };
    let plot_w = if n_lanes <= 4 { 154i32 } else { 134i32 };
    let col_stride = lane_w + plot_w + 46;
    let x_start = 90i32;
    let img_w = (x_start + n_lanes as i32 * col_stride + 24) as usize;
    let img_h = 880usize;
    let gel_top = 116i32;
    let gel_h = 620i32;
    let dna_cap = 0.0014_f64;

    // Per-lane ion max concentration for Cl- and trailing anion trace normalization.
    let ion_caps: Vec<f64> = lanes
        .iter()
        .map(|l| {
            let mut mx = 10.0_f64;
            for sp in &l.result.species {
                if sp.name == "Cl" || Some(sp.name.as_str()) == trailing_anion_name(&l.result) {
                    for fr in &sp.frames {
                        for &v in fr {
                            mx = mx.max(v);
                        }
                    }
                }
            }
            mx
        })
        .collect();

    for fi in 0..n_frames {
        let mut c = Canvas::new(img_w, img_h, [15, 19, 28]);
        c.text(28, 16, 2, banner, [235, 240, 248]);
        if equal_volt_hours {
            let pct = 100.0 * fi as f64 / (n_frames.saturating_sub(1)).max(1) as f64;
            c.text(28, 40, 2, &format!("EQUAL VOLT-HOURS PROGRESS: {pct:5.1}%  (FRAME {fi:02}/{})", n_frames.saturating_sub(1)), [92, 214, 203]);
        } else {
            let time_s = lanes[0].result.times.get(fi).copied().unwrap_or(0.0);
            let end_s = lanes[0].result.times.last().copied().unwrap_or(1.0);
            c.text(
                28,
                40,
                2,
                &format!("TIME: {time_s:6.0} S ({:5.1} MIN) / {end_s:.0} S  (FRAME {fi:02}/{})", time_s / 60.0, n_frames.saturating_sub(1)),
                [92, 214, 203],
            );
        }
        c.text(
            28,
            62,
            1,
            "TRACE RIGHT OF EACH LANE: CYAN = DNA | AMBER = |E| | GREEN = CL- | CORAL = RUNNING ANION (GLY/MOPS/BOR/AC)",
            [165, 178, 196],
        );

        // Millimeter ruler along left edge.
        c.text(14, gel_top - 16, 1, "MM (-)", [165, 178, 196]);
        for mm in (0..=(len_mm.round() as i32)).step_by(2) {
            let y = gel_top + (mm as f64 / len_mm * gel_h as f64).round() as i32;
            c.line(62, y, 74, y, [120, 132, 150]);
            c.text(24, y - 4, 1, &format!("{mm:2}"), [180, 192, 208]);
        }
        c.text(14, gel_top + gel_h + 10, 1, "ANODE (+)", [165, 178, 196]);

        for (ci, (lane, grid)) in lanes.iter().zip(&grids).enumerate() {
            let res = &lane.result;
            let nx = grid.x_mm.len().saturating_sub(1).max(1);
            let mut total_dna = vec![0.0; grid.x_mm.len()];
            for sp in &res.species {
                if is_dna(&sp.name)
                    && let Some(fr) = sp.frames.get(fi)
                {
                    let vals = grid.sample_nodal(fr);
                    for (d, &v) in total_dna.iter_mut().zip(&vals) {
                        *d += v.max(0.0);
                    }
                }
            }
            let e_v_cm = grid.e_field_v_cm(res.potential_at_frame(fi));
            let ph_vals = res.ph_at_frame(fi).map_or_else(|| vec![7.0; grid.x_mm.len()], |f| grid.sample_nodal(f));
            let cl_vals = res.species.iter().find(|s| s.name == "Cl").and_then(|s| s.frames.get(fi)).map(|f| grid.sample_nodal(f));
            let te_name = trailing_anion_name(res);
            let te_vals =
                te_name.and_then(|tn| res.species.iter().find(|s| s.name == tn)).and_then(|s| s.frames.get(fi)).map(|f| grid.sample_nodal(f));
            let itp = measure_isotach(grid, res, fi, &total_dna);

            let x0 = x_start + ci as i32 * col_stride;
            let header_col = if lane.discontinuous { [248, 210, 96] } else { [145, 215, 235] };
            c.text_centered(x0 + (lane_w + plot_w) / 2, 80, 2, &lane.title, header_col);
            let sub = if equal_volt_hours {
                let tm = res.times.get(fi).copied().unwrap_or(0.0) / 60.0;
                if tm >= 120.0 { format!("ELAPSED: {:.1} HR", tm / 60.0) } else { format!("ELAPSED: {tm:.1} MIN") }
            } else {
                lane.subtitle.clone()
            };
            c.text_centered(x0 + (lane_w + plot_w) / 2, 99, 1, &sub, [175, 186, 200]);

            // 2D gel fluorescence lane.
            for py in 0..gel_h {
                let fx = (py as f64 / (gel_h - 1).max(1) as f64) * nx as f64;
                let i0 = (fx.floor() as usize).min(nx);
                let i1 = (i0 + 1).min(nx);
                let w = fx - i0 as f64;
                let v = total_dna[i0] * (1.0 - w) + total_dna[i1] * w;
                c.rect(x0, gel_top + py, lane_w, 1, gel_color(v / dna_cap));
            }
            if let Some(wx) = grid.well_x_mm {
                let yw = gel_top + (wx / len_mm * gel_h as f64).round() as i32;
                c.line(x0 - 4, yw, x0, yw, [220, 100, 100]);
            }
            if lane.discontinuous
                && let Some(gs) = grid.gel_start_mm
            {
                let yg = gel_top + (gs / len_mm * gel_h as f64).round() as i32;
                let mut dx = 0;
                while dx < lane_w {
                    c.line(x0 + dx, yg, (x0 + dx + 4).min(x0 + lane_w), yg, [150, 128, 70]);
                    dx += 8;
                }
            }
            c.rect_outline(x0, gel_top, lane_w, gel_h, [75, 88, 108]);

            // Companion axial trace box: DNA (cyan), |E| (amber), Cl- (green), trailing anion (coral).
            let px0 = x0 + lane_w + 8;
            c.rect(px0, gel_top, plot_w, gel_h, [20, 26, 38]);
            if let Some(m) = itp {
                let y1 = gel_top + ((m.x10_mm / len_mm).clamp(0.0, 1.0) * (gel_h - 1) as f64).round() as i32;
                let y2 = gel_top + ((m.x90_mm / len_mm).clamp(0.0, 1.0) * (gel_h - 1) as f64).round() as i32;
                c.rect(px0 + 1, y1, plot_w - 2, (y2 - y1).max(2), [42, 39, 28]);
            }
            c.rect_outline(px0, gel_top, plot_w, gel_h, [55, 66, 84]);

            let e_scale = if equal_volt_hours { (grid.voltage_v / (len_mm * 0.1)) * 5.0 } else { 100.0 };
            let icap = ion_caps[ci];
            let draw_vertical_trace = |canvas: &mut Canvas, vals: &[f64], cap: f64, col: [u8; 3], thick: bool| {
                let mut prev: Option<(i32, i32)> = None;
                for (i, &v) in vals.iter().enumerate() {
                    let y = gel_top + (i as f64 / nx as f64 * (gel_h - 1) as f64).round() as i32;
                    let x = px0 + 2 + ((v / cap).clamp(0.0, 1.0) * (plot_w - 4) as f64).round() as i32;
                    if let Some((lx, ly)) = prev {
                        canvas.line(lx, ly, x, y, col);
                        if thick {
                            canvas.line(lx + 1, ly, x + 1, y, col);
                        }
                    }
                    prev = Some((x, y));
                }
            };
            if let Some(ref cl) = cl_vals {
                draw_vertical_trace(&mut c, cl, icap, [72, 224, 138], false);
            }
            if let Some(ref te) = te_vals {
                draw_vertical_trace(&mut c, te, icap, [246, 114, 96], false);
            }
            draw_vertical_trace(&mut c, &e_v_cm, e_scale, [235, 168, 60], false);
            draw_vertical_trace(&mut c, &total_dna, dna_cap, [88, 224, 232], true);

            // Live band labels.
            if fi >= 1 {
                let label_tags = ["1517", "1000", "500", "300", "200", "100"];
                let mut last_ly = -1000i32;
                for tag in label_tags {
                    let sp_name = format!("dna_{tag}bp");
                    if let Some(sp) = res.species.iter().find(|s| s.name == sp_name)
                        && let Some(cent) = sp.centroid_history.get(fi)
                    {
                        let m0 = sp.mass_history.first().copied().unwrap_or(1.0).max(1e-30);
                        let mf = sp.mass_history.get(fi).copied().unwrap_or(0.0);
                        let xm = to_mm(cent[0]);
                        if mf / m0 > 0.08 && (0.5..=(len_mm - 0.5)).contains(&xm) {
                            let y = gel_top + (xm / len_mm * (gel_h - 1) as f64).round() as i32;
                            if y - last_ly >= 10 {
                                c.text(px0 + plot_w - 30, y - 3, 1, tag, [160, 175, 195]);
                                last_ly = y;
                            }
                        }
                    }
                }
            }

            // Per-lane footer readouts including Isotach front width!
            let y_info = gel_top + gel_h + 14;
            let ph_min = ph_vals.iter().copied().fold(f64::INFINITY, f64::min);
            let ph_max = ph_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e_max = e_v_cm.iter().copied().fold(0.0_f64, f64::max);
            let itp_line = if let Some(m) = itp {
                format!("ITP WIDTH: {:.2}MM (X={:.1}MM)", m.front_width_mm, m.x50_mm)
            } else if lane.discontinuous {
                "ITP FRONT: EXITED CHANNEL".into()
            } else {
                "CONTINUOUS (NO ITP FRONT)".into()
            };
            let itp_c = if itp.is_some() { [248, 212, 92] } else { [155, 168, 186] };
            c.text(x0, y_info, 1, &itp_line, itp_c);
            let s500 = res.species.iter().find(|s| s.name == "dna_500bp").and_then(|s| s.spread_history.get(fi)).map_or(0.0, |v| to_mm(v[0]));
            let s1000 = res.species.iter().find(|s| s.name == "dna_1000bp").and_then(|s| s.spread_history.get(fi)).map_or(0.0, |v| to_mm(v[0]));
            c.text(x0, y_info + 14, 1, &format!("500BP:{s500:.2}MM  1000BP:{s1000:.2}MM"), [185, 196, 212]);
            c.text(x0, y_info + 28, 1, &format!("PH:{ph_min:.1}-{ph_max:.1} E:{e_max:.0}V/CM DT:+{:.1}C", res.max_temperature_rise), [155, 168, 186]);
            if let Some(m) = itp
                && let Some(dw) = m.stacked_dna_fwhm_mm
            {
                c.text(x0, y_info + 44, 1, &format!("STACKED DNA FWHM: {dw:.2}MM"), [108, 230, 145]);
            }
        }

        // Bottom colorbar legend.
        let cb_x = x_start;
        let cb_y = img_h as i32 - 34;
        c.text(cb_x, cb_y + 2, 1, "DNA:", [175, 186, 200]);
        for i in 0..140 {
            c.rect(cb_x + 34 + i, cb_y, 1, 12, gel_color(i as f64 / 139.0));
        }
        c.rect_outline(cb_x + 34, cb_y, 140, 12, [90, 102, 120]);
        c.text(
            cb_x + 186,
            cb_y + 2,
            1,
            "SHADED YELLOW BAND = 10%-90% CL- ISOTACH TRANSITION REGION | SAVED AS .FIELDCRAFT FOR DESKTOP APP",
            [165, 178, 196],
        );

        c.write_png(&out_dir.join(format!("frame_{fi:05}.png")))?;
    }
    println!("Wrote {n_frames} comparison PNG frames to {}", out_dir.display());
    Ok(())
}

fn write_metrics_csv(path: &Path, lanes: &[LaneData]) -> Result<(), Box<dyn std::error::Error>> {
    let mut csv = String::from(
        "case,frame,time_s,ph_min,ph_max,e_max_v_cm,dt_max_k,itp_x10_mm,itp_x50_mm,itp_x90_mm,itp_width_mm,trailing_zone_mm,stacked_dna_fwhm_mm,x500_mm,sigma500_mm,x1000_mm,sigma1000_mm,x1517_mm,sigma1517_mm\n",
    );
    for lane in lanes {
        let grid = AxialGrid::from_model_and_result(&lane.model, &lane.result)?;
        let res = &lane.result;
        for (fi, &time_s) in res.times.iter().enumerate() {
            let mut total_dna = vec![0.0; grid.x_mm.len()];
            for sp in &res.species {
                if is_dna(&sp.name)
                    && let Some(fr) = sp.frames.get(fi)
                {
                    for (d, v) in total_dna.iter_mut().zip(grid.sample_nodal(fr)) {
                        *d += v.max(0.0);
                    }
                }
            }
            let e_v_cm = grid.e_field_v_cm(res.potential_at_frame(fi));
            let e_max = e_v_cm.iter().copied().fold(0.0_f64, f64::max);
            let ph_vals = res.ph_at_frame(fi).map_or_else(|| vec![7.0], |f| grid.sample_nodal(f));
            let ph_min = ph_vals.iter().copied().fold(f64::INFINITY, f64::min);
            let ph_max = ph_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let itp = measure_isotach(&grid, res, fi, &total_dna);
            let band = |name: &str| -> (f64, f64) {
                res.species.iter().find(|s| s.name == name).map_or((0.0, 0.0), |sp| {
                    let x = sp.centroid_history.get(fi).map_or(0.0, |c| to_mm(c[0]));
                    let s = sp.spread_history.get(fi).map_or(0.0, |v| to_mm(v[0]));
                    (x, s)
                })
            };
            let (x500, s500) = band("dna_500bp");
            let (x1000, s1000) = band("dna_1000bp");
            let (x1517, s1517) = band("dna_1517bp");
            let opt = |v: Option<f64>| v.map_or_else(String::new, |x| format!("{x:.4}"));
            csv.push_str(&format!(
                "{},{},{:.2},{:.3},{:.3},{:.2},{:.2},{},{},{},{},{},{},{:.3},{:.4},{:.3},{:.4},{:.3},{:.4}\n",
                lane.title,
                fi,
                time_s,
                ph_min,
                ph_max,
                e_max,
                res.max_temperature_rise,
                opt(itp.map(|m| m.x10_mm)),
                opt(itp.map(|m| m.x50_mm)),
                opt(itp.map(|m| m.x90_mm)),
                opt(itp.map(|m| m.front_width_mm)),
                opt(itp.map(|m| m.trailing_zone_mm)),
                opt(itp.and_then(|m| m.stacked_dna_fwhm_mm)),
                x500,
                s500,
                x1000,
                s1000,
                x1517,
                s1517
            ));
        }
    }
    fs::write(path, csv)?;
    Ok(())
}

// ---- Compressed PNG + 5x7 Bitmap Font Canvas (using flate2, already a fieldcraft-io dep) ----

struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.as_chunks_mut::<3>().0 {
            *px = bg;
        }
        Canvas { w, h, rgb }
    }

    fn put(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x < 0 || y < 0 {
            return;
        }
        let (ux, uy) = (x as usize, y as usize);
        if ux >= self.w || uy >= self.h {
            return;
        }
        let off = (uy * self.w + ux) * 3;
        self.rgb[off] = c[0];
        self.rgb[off + 1] = c[1];
        self.rgb[off + 2] = c[2];
    }

    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: [u8; 3]) {
        for py in y..(y + h) {
            for px in x..(x + w) {
                self.put(px, py, c);
            }
        }
    }

    fn rect_outline(&mut self, x: i32, y: i32, w: i32, h: i32, c: [u8; 3]) {
        self.rect(x, y, w, 1, c);
        self.rect(x, y + h - 1, w, 1, c);
        self.rect(x, y, 1, h, c);
        self.rect(x + w - 1, y, 1, h, c);
    }

    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]) {
        let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
        let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
        let (mut x, mut y, mut err) = (x0, y0, dx + dy);
        loop {
            self.put(x, y, c);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn dashed_vline(&mut self, x: i32, y0: i32, y1: i32, c: [u8; 3]) {
        let mut y = y0;
        while y < y1 {
            self.line(x, y, x, (y + 4).min(y1), c);
            y += 8;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn polyline(&mut self, xs: &[f64], ys: &[f64], x_max: f64, y_max: f64, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 3]) {
        let mut prev: Option<(i32, i32)> = None;
        for (&xv, &yv) in xs.iter().zip(ys) {
            let px = x0 + ((xv / x_max).clamp(0.0, 1.0) * (w - 1) as f64).round() as i32;
            let py = y0 + h - 1 - ((yv / y_max).clamp(0.0, 1.0) * (h - 1) as f64).round() as i32;
            if let Some((lx, ly)) = prev {
                self.line(lx, ly, px, py, c);
            }
            prev = Some((px, py));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn polyline_thick(&mut self, xs: &[f64], ys: &[f64], x_max: f64, y_max: f64, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 3]) {
        let mut prev: Option<(i32, i32)> = None;
        for (&xv, &yv) in xs.iter().zip(ys) {
            let px = x0 + ((xv / x_max).clamp(0.0, 1.0) * (w - 1) as f64).round() as i32;
            let py = y0 + h - 1 - ((yv / y_max).clamp(0.0, 1.0) * (h - 1) as f64).round() as i32;
            if let Some((lx, ly)) = prev {
                self.line(lx, ly, px, py, c);
                self.line(lx, ly.saturating_sub(1), px, py.saturating_sub(1), c);
            }
            prev = Some((px, py));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn polyline_dashed(&mut self, xs: &[f64], ys: &[f64], x_max: f64, y_max: f64, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 3]) {
        let mut prev: Option<(i32, i32)> = None;
        for (idx, (&xv, &yv)) in xs.iter().zip(ys).enumerate() {
            let px = x0 + ((xv / x_max).clamp(0.0, 1.0) * (w - 1) as f64).round() as i32;
            let py = y0 + h - 1 - ((yv / y_max).clamp(0.0, 1.0) * (h - 1) as f64).round() as i32;
            if let Some((lx, ly)) = prev
                && (idx % 3 != 2)
            {
                self.line(lx, ly, px, py, c);
            }
            prev = Some((px, py));
        }
    }

    fn text(&mut self, mut x: i32, y: i32, scale: i32, s: &str, c: [u8; 3]) {
        for ch in s.chars() {
            let g = glyph_5x7(ch);
            for (row, &bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.rect(x + col * scale, y + row as i32 * scale, scale, scale, c);
                    }
                }
            }
            x += 6 * scale;
        }
    }

    fn text_centered(&mut self, cx: i32, y: i32, scale: i32, s: &str, c: [u8; 3]) {
        let width = (s.chars().count() as i32) * 6 * scale - scale;
        self.text(cx - width / 2, y, scale, s, c);
    }

    fn write_png(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let mut raw = Vec::with_capacity(self.h * (1 + self.w * 3));
        for y in 0..self.h {
            raw.push(0);
            let row = y * self.w * 3;
            raw.extend_from_slice(&self.rgb[row..row + self.w * 3]);
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw)?;
        let z = enc.finish()?;
        let mut out = Vec::with_capacity(z.len() + 64);
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(self.w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(self.h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_png_chunk(&mut out, b"IHDR", &ihdr);
        push_png_chunk(&mut out, b"IDAT", &z);
        push_png_chunk(&mut out, b"IEND", &[]);
        fs::write(path, out)?;
        Ok(())
    }
}

fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let mut crc = 0xffff_ffffu32;
    for &b in kind.iter().chain(payload.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn gel_color(norm: f64) -> [u8; 3] {
    let t = norm.clamp(0.0, 1.0);
    // sqrt gamma lift (deterministic hardware sqrt, no libm dep needed).
    let g = t.sqrt();
    let stops: [(f64, [f64; 3]); 5] = [
        (0.00, [14.0, 20.0, 34.0]),
        (0.25, [18.0, 78.0, 130.0]),
        (0.55, [38.0, 186.0, 198.0]),
        (0.82, [242.0, 220.0, 88.0]),
        (1.00, [255.0, 255.0, 255.0]),
    ];
    for w in stops.windows(2) {
        if g <= w[1].0 {
            let f = ((g - w[0].0) / (w[1].0 - w[0].0).max(1e-9)).clamp(0.0, 1.0);
            return [
                (w[0].1[0] + f * (w[1].1[0] - w[0].1[0])).round() as u8,
                (w[0].1[1] + f * (w[1].1[1] - w[0].1[1])).round() as u8,
                (w[0].1[2] + f * (w[1].1[2] - w[0].1[2])).round() as u8,
            ];
        }
    }
    [255, 255, 255]
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'B' => [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
        'C' => [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
        'D' => [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
        'E' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
        'F' => [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
        'G' => [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
        'H' => [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
        'I' => [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0c],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
        'M' => [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'P' => [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
        'Q' => [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
        'R' => [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
        'S' => [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
        'T' => [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11],
        'X' => [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1f],
        '3' => [0x1e, 0x01, 0x01, 0x0e, 0x01, 0x01, 0x1e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '=' => [0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '&' => [0x0c, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0d],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f],
        '*' => [0x00, 0x04, 0x15, 0x0e, 0x15, 0x04, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}

// ---- Study definitions & parallel execution ----

fn run_study(
    specs: &[RunSpec],
    banner: &str,
    equal_volt_hours: bool,
    out_dir: &Path,
    plot_all_discontinuous: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let t_total = Instant::now();
    let solved: Vec<Result<(Model, ElectrophoresisResult, f64), String>> = std::thread::scope(|s| {
        let handles: Vec<_> = specs
            .iter()
            .map(|spec| {
                s.spawn(move || {
                    let t0 = Instant::now();
                    let (m, r) = build_and_solve(spec).map_err(|e| e.to_string())?;
                    Ok((m, r, t0.elapsed().as_secs_f64()))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".into()))).collect()
    });

    let mut lanes = Vec::with_capacity(specs.len());
    for (spec, item) in specs.iter().zip(solved) {
        let (model, result, elapsed) = item?;
        let fc_path = out_dir.join(format!("{}.fieldcraft", spec.file_stem));
        save_fieldcraft(&fc_path, &model, &result)?;
        println!(
            "{:<18} ({:.1}s, {} Picard): saved {} ({:.1} MB)",
            spec.title,
            elapsed,
            result.picard_iterations,
            fc_path.display(),
            fs::metadata(&fc_path)?.len() as f64 / (1024.0 * 1024.0)
        );
        lanes.push(LaneData { title: spec.title.into(), subtitle: spec.subtitle.into(), discontinuous: spec.discontinuous, model, result });
    }
    println!("All {} cases solved and saved in {:.1} s wall-clock.", lanes.len(), t_total.elapsed().as_secs_f64());

    write_metrics_csv(&out_dir.join("metrics.csv"), &lanes)?;
    render_comparison_sequence(banner, &lanes, equal_volt_hours, &out_dir.join("compare"))?;

    if plot_all_discontinuous {
        for (spec, lane) in specs.iter().zip(&lanes) {
            if spec.discontinuous {
                let cdir = out_dir.join(format!("components-{}", spec.file_stem));
                render_all_components_sequence(spec.title, &lane.model, &lane.result, &cdir)?;
            }
        }
    }
    Ok(())
}

fn buffer_specs() -> Vec<RunSpec> {
    let gs = 0.0020;
    let base = |stem, title, sub, disc, ions| RunSpec {
        file_stem: stem,
        title,
        subtitle: sub,
        discontinuous: disc,
        voltage_v: 60.0,
        end_time_s: 8400.0,
        dt_s: 6.0,
        frames: 71,
        well_x_m: 0.0015,
        well_fwhm_m: 0.0002,
        ions,
    };
    vec![
        base(
            "0.5x_tbe",
            "0.5X TBE",
            "CONTINUOUS (PH 8.6)",
            false,
            vec![IonSpec::step(IonPreset::Tris, 44.5, 44.5, gs), IonSpec::step(IonPreset::Borate, 44.5, 44.5, gs)],
        ),
        base(
            "1x_tae",
            "1X TAE",
            "CONTINUOUS (PH 8.1)",
            false,
            vec![IonSpec::step(IonPreset::Tris, 40.0, 40.0, gs), IonSpec::step(IonPreset::Acetate, 20.0, 20.0, gs)],
        ),
        base(
            "1x_tg",
            "1X TG",
            "CONTINUOUS (PH 8.4)",
            false,
            vec![IonSpec::step(IonPreset::Tris, 25.0, 25.0, gs), IonSpec::step(IonPreset::Glycinate, 192.0, 192.0, gs)],
        ),
        base(
            "mops_bis_tris",
            "MOPS / BIS-TRIS",
            "1X MOPS -> 357MM BT PH 6.45",
            true,
            vec![
                IonSpec::step(IonPreset::Chloride, 0.0, 180.5, gs),
                IonSpec::step(IonPreset::Mops, 50.0, 0.0, gs),
                IonSpec::step(IonPreset::Tris, 50.0, 0.0, gs),
                IonSpec::step(IonPreset::Edta, 1.0, 0.0, gs),
                IonSpec::step(IonPreset::BisTris, 0.0, 357.0, gs),
            ],
        ),
        base(
            "tg_tris_hcl",
            "1X TG / TRIS-HCL",
            "1X TG -> 375MM TRIS PH 8.8",
            true,
            vec![
                IonSpec::step(IonPreset::Chloride, 0.0, 57.7, gs),
                IonSpec::step(IonPreset::Glycinate, 192.0, 0.0, gs),
                IonSpec::step(IonPreset::Tris, 25.0, 375.0, gs),
            ],
        ),
    ]
}

fn loading_buffer_specs() -> Vec<RunSpec> {
    // All 5 lanes run in an identical continuous 1x Tris-Glycine gel (25 mM Tris / 192 mM Glycine,
    // pH 8.41, 2 x 30 x 2 mm, 6% PAGE, 60 V = 20 V/cm, 60 min / 3600 s, 1 min/frame), differing
    // ONLY in the ionic composition of the 1.0 mm sample loading plug (x = 2.0..3.0 mm).
    let mk = |stem, title, sub, has_titp, ions| RunSpec {
        file_stem: stem,
        title,
        subtitle: sub,
        discontinuous: has_titp,
        voltage_v: 60.0,
        end_time_s: 3600.0,
        dt_s: 6.0,
        frames: 61, // 0, 1, 2, ..., 60 min
        well_x_m: 0.0025,
        well_fwhm_m: 0.0010, // 1.0 mm loading plug
        ions,
    };
    vec![
        // 1. Matched 1x TG baseline (no plug/buffer mismatch -> pure continuous zone electrophoresis).
        mk(
            "01_matched_tg",
            "1X TG (CONTROL)",
            "MATCHED TO GEL (NO TITP)",
            false,
            vec![IonSpec::plug(IonPreset::Tris, 25.0, 25.0), IonSpec::plug(IonPreset::Glycinate, 192.0, 192.0)],
        ),
        // 2. Classic 1x TE-glycerol loading buffer (Sambrook Type III: 10 mM Tris-HCl pH 8.0, 1 mM Na2EDTA).
        mk(
            "02_te_glycerol",
            "1X TE + GLYC",
            "10MM TRIS-HCL / 1MM EDTA",
            true,
            vec![
                IonSpec::plug(IonPreset::Tris, 25.0, 10.0),
                IonSpec::plug(IonPreset::Glycinate, 192.0, 0.0),
                IonSpec::plug(IonPreset::Chloride, 0.0, 5.3),
                IonSpec::plug(IonPreset::Edta, 0.0, 1.0),
                IonSpec::plug(IonPreset::Sodium, 0.0, 2.0),
            ],
        ),
        // 3. Standard 1x high-EDTA/SDS loading dye (typical 6x Purple/Ficoll dye diluted to 1x:
        //    10 mM Tris-HCl pH 8.0, 10 mM Na2EDTA, 0.013% / ~0.5 mM SDS).
        mk(
            "03_purple_edta_sds",
            "1X PURPLE (EDTA)",
            "10MM TRIS-HCL / 10MM EDTA",
            true,
            vec![
                IonSpec::plug(IonPreset::Tris, 25.0, 10.0),
                IonSpec::plug(IonPreset::Glycinate, 192.0, 0.0),
                IonSpec::plug(IonPreset::Chloride, 0.0, 5.3),
                IonSpec::plug(IonPreset::Edta, 0.0, 10.0),
                IonSpec::plug(IonPreset::Sodium, 0.0, 20.5),
                IonSpec::plug(IonPreset::Sds, 0.0, 0.5),
            ],
        ),
        // 4. 1x TAE loading buffer (40 mM Tris / 20 mM Acetate / 1 mM Na2EDTA — common PCR/TAE sample load).
        mk(
            "04_tae_loading",
            "1X TAE LOADING",
            "40MM TRIS / 20MM ACETATE",
            true,
            vec![
                IonSpec::plug(IonPreset::Tris, 25.0, 40.0),
                IonSpec::plug(IonPreset::Glycinate, 192.0, 0.0),
                IonSpec::plug(IonPreset::Acetate, 0.0, 20.0),
                IonSpec::plug(IonPreset::Edta, 0.0, 1.0),
                IonSpec::plug(IonPreset::Sodium, 0.0, 2.0),
            ],
        ),
        // 5. Ready-to-run 100 bp ladder (3.3 mM Tris-HCl, 11 mM Na2EDTA, 0.017% SDS) diluted 1:1 (2x)
        //    into 50% glycerol in water -> 1.65 mM Tris, 0.9 mM Cl-, 5.5 mM EDTA, 11.3 mM Na+, 0.3 mM SDS.
        mk(
            "05_50pct_glycerol_2x",
            "50% GLYC (2X)",
            "1:1 LADDER IN 50% GLYC/H2O",
            true,
            vec![
                IonSpec::plug(IonPreset::Tris, 25.0, 1.65),
                IonSpec::plug(IonPreset::Glycinate, 192.0, 0.0),
                IonSpec::plug(IonPreset::Chloride, 0.0, 0.9),
                IonSpec::plug(IonPreset::Edta, 0.0, 5.5),
                IonSpec::plug(IonPreset::Sodium, 0.0, 11.3),
                IonSpec::plug(IonPreset::Sds, 0.0, 0.3),
            ],
        ),
    ]
}

fn tg_depth_specs() -> Vec<RunSpec> {
    let gs = 0.0040;
    let lead = 0.0038;
    let ions = vec![
        IonSpec::step(IonPreset::Chloride, 0.0, 57.7, gs),
        IonSpec::step(IonPreset::Glycinate, 192.0, 0.0, gs),
        IonSpec::step(IonPreset::Tris, 25.0, 375.0, gs),
    ];
    [
        ("depth_0.2mm", "0.2 MM PLUG", "FWHM 0.2MM", 0.0002),
        ("depth_0.5mm", "0.5 MM PLUG", "FWHM 0.5MM", 0.0005),
        ("depth_1.0mm", "1.0 MM PLUG", "FWHM 1.0MM", 0.0010),
        ("depth_2.0mm", "2.0 MM PLUG", "FWHM 2.0MM", 0.0020),
    ]
    .into_iter()
    .map(|(stem, title, sub, fwhm)| RunSpec {
        file_stem: stem,
        title,
        subtitle: sub,
        discontinuous: true,
        voltage_v: 60.0,
        end_time_s: 5400.0,
        dt_s: 6.0,
        frames: 61,
        well_x_m: lead - 0.5 * fwhm,
        well_fwhm_m: fwhm,
        ions: ions.clone(),
    })
    .collect()
}

fn tg_voltage_specs() -> Vec<RunSpec> {
    let gs = 0.0020;
    let ions = vec![
        IonSpec::step(IonPreset::Chloride, 0.0, 57.7, gs),
        IonSpec::step(IonPreset::Glycinate, 192.0, 0.0, gs),
        IonSpec::step(IonPreset::Tris, 25.0, 375.0, gs),
    ];
    [("1v_cm", "1 V/CM (3V)", 1.0), ("5v_cm", "5 V/CM (15V)", 5.0), ("10v_cm", "10 V/CM (30V)", 10.0), ("20v_cm", "20 V/CM (60V)", 20.0)]
        .into_iter()
        .map(|(stem, title, e_v_cm)| {
            let scale = 20.0 / e_v_cm;
            RunSpec {
                file_stem: stem,
                title,
                subtitle: "",
                discontinuous: true,
                voltage_v: e_v_cm * 3.0,
                end_time_s: 5400.0 * scale,
                dt_s: 6.0 * scale,
                frames: 61,
                well_x_m: 0.0015,
                well_fwhm_m: 0.0002,
                ions: ions.clone(),
            }
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    match cmd {
        "run-spec" => {
            let spec_path = args.get(1).map(PathBuf::from).ok_or("usage: ep_study run-spec <spec.json> [out_dir]")?;
            let out = args.get(2).map(PathBuf::from).unwrap_or_else(|| spec_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf());
            run_json_study(&spec_path, &out)?;
        }
        "buffers" => {
            let out = args.get(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("previews/study-buffers"));
            run_study(&buffer_specs(), "2D BUFFER SYSTEM COMPARISON - 100BP LADDER (2X30X2MM, 6% PAGE, 60V, 0.2MM PLUG)", false, &out, true)?;
        }
        "loading-buffers" => {
            let out = args.get(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("previews/study-loading-buffers"));
            run_study(
                &loading_buffer_specs(),
                "DNA LOADING BUFFER COMPARISON IN 1X TG CONTINUOUS (1.0MM PLUG, 2X30X2MM, 6% PAGE, 60V)",
                false,
                &out,
                true,
            )?;
        }
        "tg-depths" => {
            let out = args.get(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("previews/study-tg-depths"));
            run_study(&tg_depth_specs(), "1X TG / 375MM TRIS-HCL PH 8.8 - INJECTION DEPTH SWEEP (2X30X2MM, 6% PAGE, 60V)", false, &out, true)?;
        }
        "tg-voltages" => {
            let out = args.get(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("previews/study-tg-voltages"));
            run_study(&tg_voltage_specs(), "1X TG / 375MM TRIS-HCL PH 8.8 - VOLTAGE SWEEP (2X30X2MM, 6% PAGE, 0.2MM PLUG)", true, &out, false)?;
        }
        "plot-components" => {
            let file = args.get(1).map(PathBuf::from).ok_or("usage: ep_study plot-components <file.fieldcraft> [out_dir]")?;
            let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("run");
            let out =
                args.get(2).map(PathBuf::from).unwrap_or_else(|| file.parent().unwrap_or_else(|| Path::new(".")).join(format!("components-{stem}")));
            let (model, result) = load_fieldcraft(&file)?;
            render_all_components_sequence(stem, &model, &result, &out)?;
        }
        "replot-compare" => {
            let dir = args.get(1).map(PathBuf::from).ok_or("usage: ep_study replot-compare <study_dir> [out_dir]")?;
            let out = args.get(2).map(PathBuf::from).unwrap_or_else(|| dir.join("compare"));
            let scan_dir = if dir.join("runs").is_dir() { dir.join("runs") } else { dir.clone() };
            let mut fc_files: Vec<PathBuf> = fs::read_dir(&scan_dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("fieldcraft"))
                .collect();
            fc_files.sort();
            let mut lanes = Vec::new();
            for p in fc_files {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("lane").to_ascii_uppercase();
                let (model, result) = load_fieldcraft(&p)?;
                let disc = result.species.iter().any(|s| matches!(s.name.as_str(), "Cl" | "EDTA" | "Acetate"));
                lanes.push(LaneData { title: stem, subtitle: String::new(), discontinuous: disc, model, result });
            }
            render_comparison_sequence("SAVED .FIELDCRAFT COMPARISON (REPLOTTED WITHOUT RE-SOLVING)", &lanes, false, &out)?;
        }
        _ => {
            eprintln!("Usage:");
            eprintln!("  ep_study run-spec <spec.json> [out_dir]");
            eprintln!("  ep_study buffers [out_dir]");
            eprintln!("  ep_study loading-buffers [out_dir]");
            eprintln!("  ep_study tg-depths [out_dir]");
            eprintln!("  ep_study tg-voltages [out_dir]");
            eprintln!("  ep_study plot-components <file.fieldcraft> [out_dir]");
            eprintln!("  ep_study replot-compare <study_dir> [out_dir]");
        }
    }
    Ok(())
}
