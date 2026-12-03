//! Electrophoresis convenience commands: creating buffer+gel materials (`model.material.gel`),
//! listing built-in buffers/ions/ladders (`model.electrophoresis.buffers`), and creating a
//! ready-to-solve ladder separation step (`model.electrophoresis.ladder`).

use fieldcraft_model::{
    BufferPreset, CouplingMode, Directional, Electrophoresis, ElectrophoresisNonlinear, ElectrophoresisTransient, GelKind, InitialConcentration,
    IonPreset, LadderPreset, Procedure, REFERENCE_TEMPERATURE, Step, gel_material,
};
use serde_json::{Value, json};

use crate::{CommandKind, CommandSpec, EngineError, Result, Session};

use super::{opt, req};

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
    params: r#"{"name": "Separate", "ladder": "dna-100bp|dna-1kb|protein-sds-page", "gel": {"type": "agarose", "concentration_percent": 1.0}, "well": {"type": "gaussian"|"box"|"set"|"uniform", ...}, "transient"?: {"end_time": 1800, "increment": 15, "theta": 0.5, "frames": 20}, "boundary_conditions"?: ["cathode_v", "anode_v"], "loads"?: [], "electroosmotic"?: true, "joule_heating"?: true, "temperature"?: 298.15} — create an electrophoresis step populated with a standard DNA or SDS-PAGE protein ladder"#,
    form: Some(super::forms::LADDER_STEP),
    kind: CommandKind::Model,
    requires: &[],
    run: create_ladder_step,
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
    let species = ladder.species(gel, well, temperature)?;
    let species_names: Vec<String> = species.iter().map(|sp| sp.name.clone()).collect();
    let ep = Electrophoresis { species, transient, electroosmotic, joule_heating, temperature, coupling, nonlinear };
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
}
