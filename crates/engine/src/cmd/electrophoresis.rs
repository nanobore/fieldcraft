//! Electrophoresis convenience commands: creating buffer+gel materials (`model.material.gel`),
//! listing built-in buffers/ions/ladders (`model.electrophoresis.buffers`), and creating a
//! ready-to-solve ladder separation step (`model.electrophoresis.ladder`).

use std::path::Path;

use fieldcraft_io::roots::Access;
use fieldcraft_model::{
    AssayReservoirBc, AssayTemplate, BoundaryCondition, BufferPreset, CouplingMode, Detector, Directional, Electrophoresis, ElectrophoresisNonlinear,
    ElectrophoresisTransient, Formulation, GelKind, InitialConcentration, IonPreset, LadderPreset, Procedure, REFERENCE_TEMPERATURE, Section,
    SectionKind, Step, Target, ThermalCoupling, gel_material,
};
use fieldcraft_solver::{Limits as SolverLimits, StepResult as ImplicitResult, preview_electrophoresis_initial};
use serde_json::{Value, json};

use crate::{CommandKind, CommandSpec, EngineError, Result, Session, StepResult};

use super::{file_param, opt, req};

pub const GEL_MATERIAL: CommandSpec = CommandSpec {
    id: "model.material.gel",
    label: "Create Gel/Buffer Material",
    params: r#"{"name": "Agarose1pct_TAE", "buffer": "1x-TAE|1x-TBE|0.5x-TBE|1x-TG|1x-TGS|1x-SB|1x-PBS", "gel": {"type": "agarose", "concentration_percent": 1.0} | {"type": "page", "total_percent": 8.0} | {"type": "sds_page", "total_percent": 10.0} | {"type": "free_solution"}, "electroosmotic_mobility"?: 1e-9, "conductivity"?: 0.12} — create an electrophoresis medium material from a standard buffer and gel matrix"#,
    form: Some(super::forms::GEL_MATERIAL),
    kind: CommandKind::Model,
    requires: &[],
    run: create_gel_material,
};

pub const BUFFERS: CommandSpec = CommandSpec {
    id: "model.electrophoresis.buffers",
    label: "List Electrophoresis Buffers, Ions & Ladders",
    params: r#"{} — list built-in running buffers (TAE, TBE, TG, TGS/SDS-PAGE, SB, PBS), common electrolyte ions and tracking dyes, and standard DNA/protein ladders"#,
    form: Some(super::forms::BUFFERS),
    kind: CommandKind::Session,
    requires: &[],
    run: list_buffers,
};

pub const LADDER_STEP: CommandSpec = CommandSpec {
    id: "model.electrophoresis.ladder",
    label: "Create Electrophoresis Ladder Step",
    params: r#"{"name": "Separate", "ladder": "dna-100bp|dna-1kb|protein-sds-page", "gel": {"type": "agarose", "concentration_percent": 1.0}, "well": {"type": "gaussian"|"box"|"set"|"uniform"|"distance_band"|"potential_band", ...}, "transient"?: {"end_time": 1800, "increment": 15, "theta": 0.5, "frames": 20}, "boundary_conditions"?: ["cathode_v", "anode_v"], "loads"?: [], "electroosmotic"?: true, "joule_heating"?: true, "temperature"?: 298.15, "thermal_coupling"?: {...}, "detectors"?: [...]} — create an electrophoresis step populated with a standard DNA or SDS-PAGE protein ladder"#,
    form: Some(super::forms::LADDER_STEP),
    kind: CommandKind::Model,
    requires: &[],
    run: create_ladder_step,
};

pub const PREVIEW: CommandSpec = CommandSpec {
    id: "model.electrophoresis.preview",
    label: "Preview Electrophoresis Initial State",
    params: r#"{"step"?: "DNA_ITP_Stack"} — evaluate t = 0 species initial concentrations (including distance_band, distance_interface, potential_band, and potential_interface), initial potential, and Tier 2 pH/conductivity/temperature on the current mesh without running time steps, and display the preview contour"#,
    form: Some(super::forms::ELECTROPHORESIS_PREVIEW),
    kind: CommandKind::Session,
    requires: &[],
    run: preview_initial,
};

pub const ASSAY_EXPORT: CommandSpec = CommandSpec {
    id: "model.electrophoresis.assay.export",
    label: "Export Electrophoresis Assay Template",
    params: r#"{"step"?: "DNA_100bp_Run", "name"?: "MyAssay", "description"?: "...", "path"?: "assay.json"} — extract a reusable, geometry-independent AssayTemplate JSON (buffer, gel, species, coupling, thermal_coupling, detectors, voltage, reservoir BCs) from the current electrophoresis step"#,
    form: Some(super::forms::ASSAY_EXPORT),
    kind: CommandKind::Session,
    requires: &[],
    run: export_assay,
};

pub const ASSAY_APPLY: CommandSpec = CommandSpec {
    id: "model.electrophoresis.assay.apply",
    label: "Apply Electrophoresis Assay Template",
    params: r#"{"assay"?: {...}, "path"?: "assay.json", "step"?: "AssayRun", "gel_set": "gel", "cathode_set": "cathode", "anode_set": "anode", "voltage"?: 30.0, "material_name"?: "AssayGel"} — apply a reusable AssayTemplate to any imported/meshed geometry by binding only gel, cathode, and anode sets"#,
    form: Some(super::forms::ASSAY_APPLY),
    kind: CommandKind::Model,
    requires: &[],
    run: apply_assay,
};

fn create_gel_material(s: &mut Session, p: &Value) -> Result<Value> {
    let name: String = req(p, "name")?;
    let buf_id: String = req(p, "buffer")?;
    let buffer = BufferPreset::from_id(&buf_id).ok_or_else(|| {
        let valid: Vec<&str> = BufferPreset::ALL.iter().map(|b| b.info().id).collect();
        EngineError::invalid("buffer", format!("unknown buffer `{buf_id}`; choose one of {}", valid.join(", ")))
    })?;
    let gel: GelKind = opt(p, "gel")?.unwrap_or(GelKind::FreeSolution);
    let mut mat = gel_material(gel, buffer)?;
    if let Some(el) = mat.electric.as_mut() {
        if let Some(eof) = opt::<f64>(p, "electroosmotic_mobility")? {
            el.electroosmotic_mobility = eof;
        }
        if let Some(sigma) = opt::<f64>(p, "conductivity")? {
            el.conductivity = Directional::Isotropic(sigma);
        }
    }
    let sigma_eff = mat.electric.map_or(0.0, |e| e.conductivity.axes()[0]);
    let eof = mat.electric.map_or(0.0, |e| e.electroosmotic_mobility);
    s.model.add_material(&name, mat)?;
    let info = buffer.info();
    Ok(json!({
        "name": name,
        "buffer": info.id,
        "composition": info.composition,
        "ph": info.ph,
        "gel": gel,
        "conductivity": sigma_eff,
        "electroosmotic_mobility": eof,
        "source": info.source,
    }))
}

fn list_buffers(_: &mut Session, _: &Value) -> Result<Value> {
    let buffers: Vec<Value> = BufferPreset::ALL
        .iter()
        .map(|b| {
            let i = b.info();
            json!({
                "id": i.id,
                "label": i.label,
                "composition": i.composition,
                "ph": i.ph,
                "conductivity_s_per_m": i.conductivity,
                "ionic_strength_mm": i.ionic_strength_mm,
                "source": i.source,
            })
        })
        .collect();
    let ions: Vec<Value> = IonPreset::ALL
        .iter()
        .map(|ion| {
            let (name, z, mu) = ion.data();
            let sp = ion.species(GelKind::FreeSolution, InitialConcentration::Uniform { value: 0.0 }, REFERENCE_TEMPERATURE);
            json!({
                "name": name,
                "valence": z,
                "mobility_m2_per_vs": mu,
                "diffusivity_m2_per_s": sp.diffusivity,
                "acid_base": sp.acid_base,
            })
        })
        .collect();
    let ladders = json!([
        {"id": "dna-100bp", "fragments_bp": [100, 200, 300, 500, 700, 1000, 1500]},
        {"id": "dna-1kb", "fragments_bp": [250, 500, 1000, 2000, 3000, 5000, 10000]},
        {"id": "protein-sds-page", "fragments_kda": [15, 25, 35, 55, 70, 100, 130]},
    ]);
    Ok(json!({"buffers": buffers, "ions": ions, "ladders": ladders}))
}

fn create_ladder_step(s: &mut Session, p: &Value) -> Result<Value> {
    let name: String = req(p, "name")?;
    let ladder_id: String = req(p, "ladder")?;
    let ladder = LadderPreset::from_id(&ladder_id)
        .ok_or_else(|| EngineError::invalid("ladder", format!("unknown ladder `{ladder_id}`; choose dna-100bp, dna-1kb or protein-sds-page")))?;
    let gel: GelKind = req(p, "gel")?;
    let well: InitialConcentration = req(p, "well")?;
    let transient: Option<ElectrophoresisTransient> = opt(p, "transient")?;
    let electroosmotic = opt::<bool>(p, "electroosmotic")?.unwrap_or(true);
    let joule_heating = opt::<bool>(p, "joule_heating")?.unwrap_or(true);
    let temperature = opt::<f64>(p, "temperature")?.unwrap_or(REFERENCE_TEMPERATURE);
    let coupling: CouplingMode = opt(p, "coupling")?.unwrap_or_default();
    let nonlinear: ElectrophoresisNonlinear = opt(p, "nonlinear")?.unwrap_or_default();
    let thermal_coupling: Option<ThermalCoupling> = opt(p, "thermal_coupling")?;
    let detectors: Vec<Detector> = opt(p, "detectors")?.unwrap_or_default();
    let species = ladder.species(gel, well, temperature)?;
    let species_names: Vec<String> = species.iter().map(|sp| sp.name.clone()).collect();
    let ep = Electrophoresis { species, transient, electroosmotic, joule_heating, temperature, coupling, nonlinear, thermal_coupling, detectors };
    let mut step = Step::new(&name, Procedure::Electrophoresis(ep));
    if let Some(bcs) = opt::<Vec<String>>(p, "boundary_conditions")? {
        step.boundary_conditions = bcs.into_iter().collect();
    }
    if let Some(loads) = opt::<Vec<String>>(p, "loads")? {
        step.loads = loads.into_iter().collect();
    }
    s.model.add_step(step, None)?;
    Ok(json!({"step": name, "ladder": ladder_id, "species": species_names}))
}

fn preview_initial(s: &mut Session, p: &Value) -> Result<Value> {
    let step = opt::<String>(p, "step")?;
    let limits = SolverLimits::default();
    let r = preview_electrophoresis_initial(&s.model, step.as_deref(), &limits)?;
    let species: Vec<Value> = r
        .species
        .iter()
        .map(|sp| {
            json!({
                "name": sp.name,
                "initial_centroid": sp.centroid_history.first(),
                "initial_spread": sp.spread_history.first(),
                "peak_concentration": sp.peak_concentration,
                "initial_mass": sp.mass_history.first(),
            })
        })
        .collect();
    let ph_range = r.ph_frames.first().filter(|f| !f.is_empty()).map(|f| {
        let lo = f.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        [lo, hi]
    });
    let summary = json!({
        "step": r.step,
        "preview": true,
        "species": species,
        "ph_range": ph_range,
        "warnings": r.warnings,
    });
    s.store_result(StepResult::Implicit(ImplicitResult::Electrophoresis(r)));
    Ok(summary)
}

fn export_assay(s: &mut Session, p: &Value) -> Result<Value> {
    let step_name = opt::<String>(p, "step")?;
    let step = match step_name.as_deref() {
        Some(n) => s.model.step(n).ok_or_else(|| EngineError::Params(format!("step `{n}` does not exist")))?,
        None => s
            .model
            .steps()
            .iter()
            .find(|st| matches!(st.procedure, Procedure::Electrophoresis(_)))
            .ok_or_else(|| EngineError::Params("model has no electrophoresis step to export".into()))?,
    };
    let Procedure::Electrophoresis(ep) = &step.procedure else {
        return Err(EngineError::Params(format!("step `{}` is not an electrophoresis step", step.name)));
    };
    let name = opt::<String>(p, "name")?.unwrap_or_else(|| step.name.clone());
    let description = opt::<String>(p, "description")?.unwrap_or_default();

    // Infer gel/conductivity/EOF from the first material with `gel` or `electric`.
    let mat = s.model.materials().values().find(|m| m.gel.is_some() || m.electric.is_some());
    let gel = mat.and_then(|m| m.gel).unwrap_or(GelKind::Agarose { concentration_percent: 1.0 });
    let conductivity = mat.and_then(|m| m.electric).map(|e| e.conductivity.axes()[0]);
    let electroosmotic_mobility = mat.and_then(|m| m.electric).map(|e| e.electroosmotic_mobility);

    // Infer cathode/anode voltage span and reservoir concentration BCs.
    let mut potentials: Vec<(f64, String)> = Vec::new();
    let mut anode_outflow = false;
    for bc_name in &step.boundary_conditions {
        let Some(bc) = s.model.boundary_condition(bc_name) else { continue };
        match bc {
            BoundaryCondition::ElectricPotential { target: Target::Set(set), value } => potentials.push((*value, set.clone())),
            BoundaryCondition::SpeciesOutflow { .. } => anode_outflow = true,
            _ => {}
        }
    }
    potentials.sort_by(|a, b| a.0.total_cmp(&b.0));
    let cathode_set = potentials.first().map(|(_, s)| s.clone());
    let anode_set = potentials.last().map(|(_, s)| s.clone());
    let voltage = match (potentials.first(), potentials.last()) {
        (Some((lo, _)), Some((hi, _))) => hi - lo,
        _ => 30.0,
    };

    let mut reservoir_bcs = Vec::new();
    for bc_name in &step.boundary_conditions {
        let Some(BoundaryCondition::Concentration { target: Target::Set(set), species, value }) = s.model.boundary_condition(bc_name) else {
            continue;
        };
        let role = if cathode_set.as_deref() == Some(set.as_str()) {
            "cathode"
        } else if anode_set.as_deref() == Some(set.as_str()) {
            "anode"
        } else {
            continue;
        };
        reservoir_bcs.push(AssayReservoirBc { electrode: role.into(), species: species.clone(), value: *value });
    }

    let assay = AssayTemplate {
        name,
        description,
        buffer: BufferPreset::Tae1x,
        gel,
        conductivity,
        electroosmotic_mobility,
        voltage,
        anode_outflow,
        species: ep.species.clone(),
        reservoir_bcs,
        transient: ep.transient,
        electroosmotic: ep.electroosmotic,
        joule_heating: ep.joule_heating,
        temperature: ep.temperature,
        coupling: ep.coupling.clone(),
        nonlinear: ep.nonlinear,
        thermal_coupling: ep.thermal_coupling,
        detectors: ep.detectors.clone(),
    };
    assay.validate()?;
    let assay_val = serde_json::to_value(&assay).map_err(|e| EngineError::Params(format!("failed to serialize assay: {e}")))?;
    let mut reply = json!({"assay": assay_val});
    if opt::<String>(p, "path")?.is_some() {
        let path = file_param(s, p, "path", Access::Write)?;
        let pretty = serde_json::to_string_pretty(&assay).map_err(|e| EngineError::Params(format!("failed to format assay JSON: {e}")))?;
        fieldcraft_io::fs::write_output(Path::new(&path), pretty.as_bytes())?;
        reply["path"] = json!(path);
    }
    Ok(reply)
}

fn apply_assay(s: &mut Session, p: &Value) -> Result<Value> {
    let mut assay: AssayTemplate = if let Some(inline) = opt::<AssayTemplate>(p, "assay")? {
        inline
    } else if opt::<String>(p, "path")?.is_some() {
        let path = file_param(s, p, "path", Access::Read)?;
        let bytes = super::file::read_file(&path, 16 * 1024 * 1024)?;
        serde_json::from_slice(&bytes).map_err(|e| EngineError::invalid("path", format!("invalid assay JSON: {e}")))?
    } else {
        return Err(EngineError::Params("provide either `assay` (object) or `path` (JSON file)".into()));
    };
    assay.validate()?;

    let gel_set: String = req(p, "gel_set")?;
    let cathode_set: String = req(p, "cathode_set")?;
    let anode_set: String = req(p, "anode_set")?;
    let step_name = opt::<String>(p, "step")?.unwrap_or_else(|| assay.name.clone());
    let mat_name = opt::<String>(p, "material_name")?.unwrap_or_else(|| format!("{}_Gel", assay.name));
    let voltage = opt::<f64>(p, "voltage")?.unwrap_or(assay.voltage);

    // 1. Material + section on `gel_set`.
    let mut mat = gel_material(assay.gel, assay.buffer)?;
    if let Some(el) = mat.electric.as_mut() {
        if let Some(sig) = assay.conductivity {
            el.conductivity = Directional::Isotropic(sig);
        }
        if let Some(eof) = assay.electroosmotic_mobility {
            el.electroosmotic_mobility = eof;
        }
    }
    if s.model.material(&mat_name).is_some() {
        s.model.replace_material(&mat_name, mat)?;
    } else {
        s.model.add_material(&mat_name, mat)?;
    }
    let sec_name = format!("{step_name}_Section");
    // Choose solid for 3D meshes and plane stress for 2D planar meshes.
    let is_2d = s.model.elements().values().next().is_some_and(|e| {
        matches!(
            e.kind,
            fieldcraft_model::ElementKind::Tri3
                | fieldcraft_model::ElementKind::Tri6
                | fieldcraft_model::ElementKind::Quad4
                | fieldcraft_model::ElementKind::Quad8
        )
    });
    let kind = if is_2d { SectionKind::PlaneStress { thickness: 0.002 } } else { SectionKind::Solid {} };
    let section = Section { set: gel_set.clone(), material: mat_name.clone(), kind, formulation: Formulation::default(), reference_point: None };
    if s.model.section(&sec_name).is_some() {
        s.model.replace_section(&sec_name, section)?;
    } else {
        s.model.add_section(&sec_name, section)?;
    }

    // 2. Electrode BCs, optional anode outflow, and any LE/TE reservoir concentration BCs.
    let mut active_bcs = Vec::new();
    let upsert_bc = |s: &mut Session, name: &str, bc: BoundaryCondition| -> Result<()> {
        if s.model.boundary_condition(name).is_some() {
            s.model.replace_boundary_condition(name, bc)?;
        } else {
            s.model.add_boundary_condition(name, bc)?;
        }
        Ok(())
    };
    let bc_cath = format!("{step_name}_cathode_0V");
    upsert_bc(s, &bc_cath, BoundaryCondition::ElectricPotential { target: Target::Set(cathode_set.clone()), value: 0.0 })?;
    active_bcs.push(bc_cath);
    let bc_an = format!("{step_name}_anode_V");
    upsert_bc(s, &bc_an, BoundaryCondition::ElectricPotential { target: Target::Set(anode_set.clone()), value: voltage })?;
    active_bcs.push(bc_an);
    if assay.anode_outflow {
        let bc_out = format!("{step_name}_anode_out");
        upsert_bc(s, &bc_out, BoundaryCondition::SpeciesOutflow { target: Target::Set(anode_set.clone()), species: None })?;
        active_bcs.push(bc_out);
    }
    for (idx, r) in assay.reservoir_bcs.iter().enumerate() {
        let target_set = if r.electrode == "cathode" { cathode_set.clone() } else { anode_set.clone() };
        let bc_name = format!("{step_name}_res_{}_{}_{}", r.electrode, r.species, idx);
        upsert_bc(s, &bc_name, BoundaryCondition::Concentration { target: Target::Set(target_set), species: r.species.clone(), value: r.value })?;
        active_bcs.push(bc_name);
    }

    // Rebind DistanceBand / DistanceInterface ICs referencing `"cathode"` or `"anode"` to the target sets.
    for sp in &mut assay.species {
        match &mut sp.initial {
            InitialConcentration::DistanceBand { set, .. } | InitialConcentration::DistanceInterface { set, .. } => {
                if set == "cathode" {
                    *set = cathode_set.clone();
                } else if set == "anode" {
                    *set = anode_set.clone();
                }
            }
            _ => {}
        }
    }

    let species_names: Vec<String> = assay.species.iter().map(|sp| sp.name.clone()).collect();
    let ep = Electrophoresis {
        species: assay.species,
        transient: assay.transient,
        electroosmotic: assay.electroosmotic,
        joule_heating: assay.joule_heating,
        temperature: assay.temperature,
        coupling: assay.coupling,
        nonlinear: assay.nonlinear,
        thermal_coupling: assay.thermal_coupling,
        detectors: assay.detectors,
    };
    let mut step = Step::new(&step_name, Procedure::Electrophoresis(ep));
    step.boundary_conditions = active_bcs.into_iter().collect();
    if s.model.step(&step_name).is_some() {
        s.model.replace_step(step)?;
    } else {
        s.model.add_step(step, None)?;
    }
    Ok(json!({
        "step": step_name,
        "material": mat_name,
        "section": sec_name,
        "voltage": voltage,
        "species": species_names,
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::Session;

    #[test]
    fn list_buffers_reports_tae_tbe_tg_tgs_ions_and_ladders() {
        let mut s = Session::default();
        let reply = s.execute("model.electrophoresis.buffers", &json!({})).unwrap();
        let buffers = reply["buffers"].as_array().unwrap();
        let ids: Vec<&str> = buffers.iter().filter_map(|b| b["id"].as_str()).collect();
        for expected in ["1x-TAE", "1x-TBE", "0.5x-TBE", "1x-TG", "1x-TGS", "1x-SB", "1x-PBS"] {
            assert!(ids.contains(&expected), "missing buffer {expected} in {ids:?}");
        }
        assert!(reply["ions"].as_array().unwrap().len() >= 10);
        assert_eq!(reply["ladders"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn dna_100bp_ladder_end_to_end_in_rectangular_agarose_channel_via_commands() {
        let mut s = Session::default();
        // Work in SI (m, kg, s) for explicit metres; also test default mm-t-s in a separate test.
        s.execute("model.units", &json!({"system": "m-kg-s-N-Pa"})).unwrap();
        // 50 mm long x 6 mm wide x 3 mm thick linear gel channel meshed with 3D hex8 elements.
        s.execute(
            "mesh.block",
            &json!({
                "body": "Gel",
                "kind": "hex8",
                "corners": [
                    [0.0, 0.0, 0.0],
                    [0.05, 0.0, 0.0],
                    [0.05, 0.006, 0.0],
                    [0.0, 0.006, 0.0],
                    [0.0, 0.0, 0.003],
                    [0.05, 0.0, 0.003],
                    [0.05, 0.006, 0.003],
                    [0.0, 0.006, 0.003]
                ],
                "divisions": [25, 2, 1],
                "faces": {"6": "cathode", "4": "anode"}
            }),
        )
        .unwrap();
        s.execute(
            "model.material.gel",
            &json!({"name": "Agarose1pct_TAE", "buffer": "1x-TAE", "gel": {"type": "agarose", "concentration_percent": 1.0}}),
        )
        .unwrap();
        s.execute("model.set.create", &json!({"name": "gel_all", "geometry": [{"body": "Gel"}]})).unwrap();
        s.execute("model.section.create", &json!({"name": "GelSec", "set": "gel_all", "material": "Agarose1pct_TAE", "kind": {"type": "solid"}}))
            .unwrap();
        s.execute("model.set.create", &json!({"name": "cathode", "geometry": [{"body": "Gel", "face": "cathode"}]})).unwrap();
        s.execute("model.set.create", &json!({"name": "anode", "geometry": [{"body": "Gel", "face": "anode"}]})).unwrap();
        let anode_node = s.model.resolve_set("anode").unwrap().nodes[0];
        s.execute(
            "model.boundary_condition.create",
            &json!({"name": "v_cathode", "type": "electric_potential", "target": {"set": "cathode"}, "value": 0.0}),
        )
        .unwrap();
        s.execute(
            "model.boundary_condition.create",
            &json!({"name": "v_anode", "type": "electric_potential", "target": {"set": "anode"}, "value": 25.0}),
        )
        .unwrap();
        s.execute(
            "model.electrophoresis.ladder",
            &json!({
                "name": "Run100bp",
                "ladder": "dna-100bp",
                "gel": {"type": "agarose", "concentration_percent": 1.0},
                "well": {"type": "gaussian", "center": [0.006, 0.003, 0.0015], "sigma": [0.002, 0.0, 0.0], "amplitude": 1.0},
                "transient": {"end_time": 600.0, "increment": 30.0, "theta": 0.5, "frames": 6},
                "boundary_conditions": ["v_cathode", "v_anode"]
            }),
        )
        .unwrap();

        let out = s.execute("solve.electrophoresis", &json!({"step": "Run100bp"})).unwrap();
        assert_eq!(out["frames"].as_u64(), Some(6));
        let species = out["species"].as_array().unwrap();
        assert_eq!(species.len(), 7);
        // Verify strictly monotonic migration and exact discrete mass conservation:
        // 100 bp travels farthest toward anode (x = 0.05 m), 1500 bp travels the least.
        let mut prev_x = f64::INFINITY;
        for sp in species {
            let x = sp["final_centroid"][0].as_f64().unwrap();
            let m0 = sp["initial_mass"].as_f64().unwrap();
            let m1 = sp["final_mass"].as_f64().unwrap();
            assert!((m1 - m0).abs() / m0 < 1e-6, "{} mass drift: {m0:.6e} -> {m1:.6e}", sp["name"]);
            assert!(x > 0.006, "{} did not migrate toward anode: x={x}", sp["name"]);
            assert!(x < prev_x, "{} ({x}) should lag shorter fragment ({prev_x})", sp["name"]);
            prev_x = x;
        }

        // Probe a node and verify potential & concentrations are reported.
        let probe = s.execute("solve.probe", &json!({"step": "Run100bp", "nodes": [anode_node]})).unwrap();
        let v_anode = probe["nodes"][0]["potential"].as_f64().unwrap();
        assert!((v_anode - 25.0).abs() < 1e-6);
        assert!(probe["nodes"][0]["concentrations"]["dna_100bp"].is_number());

        // Frame scrubbing (by index and by time) and animation playback work on transient electrophoresis.
        s.execute("results.contour", &json!({"step": "Run100bp", "field": "concentration"})).unwrap();
        let f0 = s.execute("results.frame", &json!({"step": "Run100bp", "frame": 0})).unwrap();
        assert_eq!(f0["view"]["frame"], 0);
        assert_eq!(f0["time"], 0.0);
        let fmid = s.execute("results.frame", &json!({"step": "Run100bp", "time": 300.0})).unwrap();
        assert!(fmid["view"]["frame"].as_u64().unwrap() > 0);
        let anim = s.execute("results.animate", &json!({"on": true})).unwrap();
        assert_eq!(anim["view"]["animate"], true);
        assert_eq!(anim["view"]["deformed"], false);
    }

    #[test]
    fn gel_material_and_ladder_convert_display_units_in_mm_preset() {
        let mut s = Session::default();
        // Default display system is mm-t-s (lengths in mm, temperatures in degC).
        let mat = s
            .execute("model.material.gel", &json!({"name": "Page10_TGS", "buffer": "1x-TGS", "gel": {"type": "sds_page", "total_percent": 10.0}}))
            .unwrap();
        assert_eq!(mat["buffer"], "1x-TGS");
        // Stored model is always SI: 10% SDS-PAGE in 1x TGS (0.14 S/m) has conductivity 0.14 * (1 - 0.18) = 0.1148 S/m.
        let stored_sigma = s.model.material("Page10_TGS").unwrap().electric.unwrap().conductivity.axes()[0];
        assert!((stored_sigma - 0.1148).abs() < 1e-6, "stored SI conductivity was {stored_sigma}");

        // Create a ladder step with well center at 10 mm and temperature 25 degC.
        s.execute(
            "model.electrophoresis.ladder",
            &json!({
                "name": "ProteinRun",
                "ladder": "protein-sds-page",
                "gel": {"type": "sds_page", "total_percent": 10.0},
                "well": {"type": "gaussian", "center": [10.0, 0.0, 0.0], "sigma": [1.0, 0.0, 0.0], "amplitude": 1.0},
                "temperature": 25.0
            }),
        )
        .unwrap();
        let step = s.model.step("ProteinRun").unwrap();
        let fieldcraft_model::Procedure::Electrophoresis(ep) = &step.procedure else {
            panic!("expected electrophoresis procedure");
        };
        assert!((ep.temperature - 298.15).abs() < 1e-9, "25 degC must convert to 298.15 K, got {}", ep.temperature);
        let fieldcraft_model::InitialConcentration::Gaussian { center, sigma, .. } = ep.species[0].initial else {
            panic!("expected Gaussian well");
        };
        assert!((center[0] - 0.01).abs() < 1e-12, "10 mm must convert to 0.01 m, got {}", center[0]);
        assert!((sigma[0] - 0.001).abs() < 1e-12, "1 mm must convert to 0.001 m, got {}", sigma[0]);
    }

    #[test]
    fn hostile_electrophoresis_params_never_panic() {
        let mut s = Session::default();
        for bad in [
            json!({}),
            json!({"name": "M", "buffer": "unknown-buffer"}),
            json!({"name": "M", "buffer": "1x-TAE", "gel": {"type": "agarose", "concentration_percent": -1.0}}),
            json!({"name": "M", "buffer": "1x-TAE", "conductivity": -1.0}),
            json!({"name": "M", "buffer": "1x-TAE", "conductivity": 0.0}),
        ] {
            assert!(s.execute("model.material.gel", &bad).is_err());
        }
        for bad in [
            json!({}),
            json!({"name": "S", "ladder": "nope", "gel": {"type": "agarose", "concentration_percent": 1.0}, "well": {"type": "uniform", "value": 1.0}}),
            json!({"name": "S", "ladder": "protein-sds-page", "gel": {"type": "agarose", "concentration_percent": 1.0}, "well": {"type": "uniform", "value": 1.0}}),
        ] {
            assert!(s.execute("model.electrophoresis.ladder", &bad).is_err());
        }
    }

    fn channel_block_session(length_mm: f64, nx: u32) -> Session {
        let mut s = Session::default();
        s.execute("model.units", &json!({"system": "mm-t-s-N-MPa"})).unwrap();
        s.execute(
            "mesh.block",
            &json!({
                "body": "Gel",
                "kind": "hex8",
                "corners": [
                    [0.0, 0.0, 0.0],
                    [length_mm, 0.0, 0.0],
                    [length_mm, 6.0, 0.0],
                    [0.0, 6.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [length_mm, 0.0, 3.0],
                    [length_mm, 6.0, 3.0],
                    [0.0, 6.0, 3.0]
                ],
                "divisions": [nx, 2, 2],
                "faces": {"6": "cathode", "4": "anode", "1": "bottom", "2": "top"}
            }),
        )
        .unwrap();
        s.execute("model.set.create", &json!({"name": "gel", "geometry": [{"body": "Gel"}]})).unwrap();
        s.execute("model.set.create", &json!({"name": "cathode", "geometry": [{"body": "Gel", "face": "cathode"}]})).unwrap();
        s.execute("model.set.create", &json!({"name": "anode", "geometry": [{"body": "Gel", "face": "anode"}]})).unwrap();
        s.execute("model.set.create", &json!({"name": "bottom", "geometry": [{"body": "Gel", "face": "bottom"}]})).unwrap();
        s.execute("model.set.create", &json!({"name": "top", "geometry": [{"body": "Gel", "face": "top"}]})).unwrap();
        s
    }

    #[test]
    fn preview_and_geometry_agnostic_ics_work_via_commands() {
        let mut s = channel_block_session(40.0, 20);
        s.execute("model.material.gel", &json!({"name": "GelMat", "buffer": "1x-TAE", "gel": {"type": "agarose", "concentration_percent": 1.0}}))
            .unwrap();
        s.execute("model.section.create", &json!({"name": "GelSec", "set": "gel", "material": "GelMat", "kind": {"type": "solid"}})).unwrap();
        s.execute(
            "model.boundary_condition.create",
            &json!({"name": "v0", "type": "electric_potential", "target": {"set": "cathode"}, "value": 0.0}),
        )
        .unwrap();
        s.execute(
            "model.boundary_condition.create",
            &json!({"name": "v20", "type": "electric_potential", "target": {"set": "anode"}, "value": 20.0}),
        )
        .unwrap();
        s.execute(
            "model.electrophoresis.ladder",
            &json!({
                "name": "GeoRun",
                "ladder": "dna-100bp",
                "gel": {"type": "agarose", "concentration_percent": 1.0},
                "well": {"type": "distance_band", "set": "cathode", "distance": 8.0, "sigma": 1.5, "amplitude": 1.0},
                "transient": {"end_time": 120.0, "increment": 30.0, "theta": 0.5, "frames": 4},
                "boundary_conditions": ["v0", "v20"]
            }),
        )
        .unwrap();

        let prev = s.execute("model.electrophoresis.preview", &json!({"step": "GeoRun"})).unwrap();
        assert_eq!(prev["preview"], true);
        let species = prev["species"].as_array().unwrap();
        assert_eq!(species.len(), 7);
        let x0 = species[0]["initial_centroid"][0].as_f64().unwrap();
        assert!((x0 - 8.0).abs() < 0.8, "expected distance_band centroid near 8 mm, got {x0:.2} mm");
        let peak = species[0]["peak_concentration"].as_f64().unwrap();
        assert!(peak > 0.9, "expected peak near 1.0, got {peak:.3}");
    }

    #[test]
    fn assay_export_and_apply_transfers_chemistry_and_detectors_to_new_geometry() {
        let mut s1 = channel_block_session(40.0, 20);
        s1.execute("model.material.gel", &json!({"name": "GelMat", "buffer": "1x-TAE", "gel": {"type": "agarose", "concentration_percent": 1.0}}))
            .unwrap();
        s1.execute("model.section.create", &json!({"name": "GelSec", "set": "gel", "material": "GelMat", "kind": {"type": "solid"}})).unwrap();
        s1.execute(
            "model.boundary_condition.create",
            &json!({"name": "v0", "type": "electric_potential", "target": {"set": "cathode"}, "value": 0.0}),
        )
        .unwrap();
        s1.execute(
            "model.boundary_condition.create",
            &json!({"name": "v25", "type": "electric_potential", "target": {"set": "anode"}, "value": 25.0}),
        )
        .unwrap();
        s1.execute(
            "model.electrophoresis.ladder",
            &json!({
                "name": "SourceAssay",
                "ladder": "dna-100bp",
                "gel": {"type": "agarose", "concentration_percent": 1.0},
                "well": {"type": "distance_band", "set": "cathode", "distance": 6.0, "sigma": 1.2, "amplitude": 1.0},
                "transient": {"end_time": 600.0, "increment": 30.0, "theta": 0.5, "frames": 6},
                "detectors": [{"name": "uv_mid", "kind": {"type": "plane", "axis": 0, "position": 18.0, "half_width": 1.5}}],
                "boundary_conditions": ["v0", "v25"]
            }),
        )
        .unwrap();

        let exported = s1.execute("model.electrophoresis.assay.export", &json!({"step": "SourceAssay", "name": "DNA_100bp_Assay"})).unwrap();
        let assay = exported["assay"].clone();
        assert_eq!(assay["name"], "DNA_100bp_Assay");

        // Apply the exact same assay onto a brand-new, longer 50 mm channel without re-entering chemistry or BCs.
        let mut s2 = channel_block_session(50.0, 25);
        let applied = s2
            .execute(
                "model.electrophoresis.assay.apply",
                &json!({"assay": assay, "gel_set": "gel", "cathode_set": "cathode", "anode_set": "anode", "step": "TargetRun"}),
            )
            .unwrap();
        assert_eq!(applied["step"], "TargetRun");

        let out = s2.execute("solve.electrophoresis", &json!({"step": "TargetRun"})).unwrap();
        assert!(out["min_resolution"].as_f64().is_some_and(|r| r > 0.0), "expected positive min_resolution: {out}");
        let detectors = out["detectors"].as_array().unwrap();
        assert_eq!(detectors.len(), 1);
        assert_eq!(detectors[0]["name"], "uv_mid");
        let sp0 = &out["species"][0];
        assert!(sp0["plate_count"].as_f64().is_some_and(|n| n > 10.0), "expected plate_count > 10: {sp0}");
    }

    #[test]
    fn sweep_command_produces_deterministic_trend_table_and_csv() {
        let mut s = channel_block_session(30.0, 15);
        s.execute("model.material.gel", &json!({"name": "GelMat", "buffer": "1x-TAE", "gel": {"type": "agarose", "concentration_percent": 1.0}}))
            .unwrap();
        s.execute("model.section.create", &json!({"name": "GelSec", "set": "gel", "material": "GelMat", "kind": {"type": "solid"}})).unwrap();
        s.execute(
            "model.boundary_condition.create",
            &json!({"name": "v0", "type": "electric_potential", "target": {"set": "cathode"}, "value": 0.0}),
        )
        .unwrap();
        s.execute(
            "model.boundary_condition.create",
            &json!({"name": "v_anode", "type": "electric_potential", "target": {"set": "anode"}, "value": 15.0}),
        )
        .unwrap();
        s.execute(
            "model.electrophoresis.ladder",
            &json!({
                "name": "SweepStep",
                "ladder": "dna-100bp",
                "gel": {"type": "agarose", "concentration_percent": 1.0},
                "well": {"type": "gaussian", "center": [5.0, 3.0, 1.5], "sigma": [1.5, 0.0, 0.0], "amplitude": 1.0},
                "transient": {"end_time": 240.0, "increment": 40.0, "theta": 0.5, "frames": 4},
                "boundary_conditions": ["v0", "v_anode"]
            }),
        )
        .unwrap();

        let reply = s
            .execute(
                "solve.sweep",
                &json!({
                    "step": "SweepStep",
                    "grid": {
                        "voltages": {"bc": "v_anode", "values": [15.0, 30.0]},
                        "gel_percents": [0.8, 1.2]
                    }
                }),
            )
            .unwrap();
        assert_eq!(reply["cases"], 4);
        assert_eq!(reply["succeeded"], 4);
        assert_eq!(reply["failed"], 0);
        let rows = reply["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        // At fixed 0.8% gel (rows 0 and 2), doubling voltage from 15 V to 30 V quadruples Joule power (P = V^2 / R).
        let p_15v = rows[0]["total_power"].as_f64().unwrap();
        let p_30v = rows[2]["total_power"].as_f64().unwrap();
        assert!((p_30v / p_15v - 4.0).abs() < 1e-3, "expected 4x Joule power scaling: {p_15v} -> {p_30v}");
        let csv = reply["csv"].as_str().unwrap();
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 5, "expected header + 4 rows, got:\n{csv}");
        assert!(lines[0].contains("min_resolution") && lines[0].contains("total_power"));
    }

    #[test]
    fn coupled_joule_heating_command_reports_temperature_field_and_probe() {
        let mut s = channel_block_session(30.0, 15);
        s.execute("model.material.gel", &json!({"name": "GelMat", "buffer": "1x-TAE", "gel": {"type": "agarose", "concentration_percent": 1.0}}))
            .unwrap();
        s.execute("model.section.create", &json!({"name": "GelSec", "set": "gel", "material": "GelMat", "kind": {"type": "solid"}})).unwrap();
        s.execute(
            "model.boundary_condition.create",
            &json!({"name": "v0", "type": "electric_potential", "target": {"set": "cathode"}, "value": 0.0}),
        )
        .unwrap();
        s.execute(
            "model.boundary_condition.create",
            &json!({"name": "v120", "type": "electric_potential", "target": {"set": "anode"}, "value": 120.0}),
        )
        .unwrap();
        s.execute("model.boundary_condition.create", &json!({"name": "t_bot", "type": "temperature", "target": {"set": "bottom"}, "value": 25.0}))
            .unwrap();
        s.execute("model.boundary_condition.create", &json!({"name": "t_top", "type": "temperature", "target": {"set": "top"}, "value": 25.0}))
            .unwrap();
        s.execute(
            "model.electrophoresis.ladder",
            &json!({
                "name": "HotRun",
                "ladder": "dna-100bp",
                "gel": {"type": "agarose", "concentration_percent": 1.0},
                "well": {"type": "gaussian", "center": [5.0, 3.0, 1.5], "sigma": [1.5, 0.0, 0.0], "amplitude": 1.0},
                "transient": {"end_time": 120.0, "increment": 30.0, "theta": 0.5, "frames": 3},
                "temperature": 25.0,
                "thermal_coupling": {
                    "conductivity_temp_coeff": 0.02,
                    "mobility_temp_coeff": 0.02,
                    "reference_temperature": 25.0,
                    "transient_heat": false
                },
                "boundary_conditions": ["v0", "v120", "t_bot", "t_top"]
            }),
        )
        .unwrap();

        let out = s.execute("solve.electrophoresis", &json!({"step": "HotRun"})).unwrap();
        let dt_max = out["max_temperature_rise"].as_f64().unwrap();
        assert!(dt_max > 1.0, "expected measurable Joule heating rise, got {dt_max:.3} K");
        s.execute("results.contour", &json!({"step": "HotRun", "field": "temperature"})).unwrap();
        let mid_node = s
            .model
            .nodes()
            .keys()
            .copied()
            .find(|&id| {
                let p = s.model.node(id).unwrap().xyz;
                (p[2] - 0.0015).abs() < 1e-4
            })
            .unwrap();
        let probe = s.execute("solve.probe", &json!({"step": "HotRun", "nodes": [mid_node]})).unwrap();
        let t_mid = probe["nodes"][0]["temperature"].as_f64().unwrap();
        assert!(t_mid > 26.0, "expected midplane probe temperature > 26 degC, got {t_mid:.2}");
    }
}
