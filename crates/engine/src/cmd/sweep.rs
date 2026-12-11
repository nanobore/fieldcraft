//! Batch parameter and geometry sweep runner (`solve.sweep`, also invoked by `fieldcraft-cli sweep`):
//! evaluates a base electrophoresis model across a Cartesian grid or explicit list of geometries,
//! voltages, gel percentages, temperatures, end times, and boundary condition values, reporting a
//! deterministic trend table in both JSON and RFC-4180 CSV.

use std::collections::BTreeMap;
use std::path::Path;

use fieldcraft_io::roots::Access;
use fieldcraft_model::{BoundaryCondition, BufferPreset, GelKind, MobilityLaw, Procedure, gel_material};
use fieldcraft_solver::{ElectrophoresisResult, Limits as SolverLimits, solve_electrophoresis};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{file_param, opt};
use crate::{CommandKind, CommandSpec, EngineError, Result, Session};

/// Hard cap on cases in one sweep so hostile input cannot hang a session.
pub const MAX_SWEEP_CASES: usize = 200;

pub const SWEEP: CommandSpec = CommandSpec {
    id: "solve.sweep",
    label: "Run Electrophoresis Parameter/Geometry Sweep",
    params: r#"{"base_sample"?: "dna-ladder", "base_script"?: [...], "step"?: "DNA_100bp_Run", "max_cases"?: 50, "grid"?: {"geometries"?: [{"label": "chipA", "sample"?: "dna-ladder", "script"?: [...]}], "voltages"?: {"bc": "anode_30V", "values": [20, 30, 50]}, "gel_percents"?: [0.8, 1.0, 1.5], "temperatures"?: [25, 35], "end_times"?: [1800, 2400], "bc_values"?: [{"bc": "cl_anode", "values": [10, 20]}]}, "cases"?: [...], "csv_path"?: "sweep.csv"} — run a deterministic batch sweep over geometries and/or parameters and return JSON + CSV trend metrics (min_resolution, pairwise R_s, Joule power, max_temperature_rise, enrichment, compression, plate_count, total_eluted, detector retention times)"#,
    form: Some(super::forms::SWEEP),
    kind: CommandKind::Session,
    requires: &[],
    run: run_sweep_cmd,
};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepSpec {
    /// Optional built-in sample name to start each case from (when omitted, clones the active session's model).
    #[serde(default)]
    pub base_sample: Option<String>,
    /// Optional command script (JSON array of `{"command", "params"}`) to build the base model.
    #[serde(default)]
    pub base_script: Option<Vec<Value>>,
    /// Optional electrophoresis step name (auto-selects the model's electrophoresis step when omitted).
    #[serde(default)]
    pub step: Option<String>,
    /// Maximum cases allowed (capped at [`MAX_SWEEP_CASES`]).
    #[serde(default = "default_max_cases")]
    pub max_cases: usize,
    /// Cartesian product sweep definition.
    #[serde(default)]
    pub grid: Option<SweepGrid>,
    /// Explicit list of sweep cases (merged after any `grid` cases).
    #[serde(default)]
    pub cases: Vec<SweepCase>,
    /// Optional output CSV path (validated against `Session::file_access`).
    #[serde(default)]
    pub csv_path: Option<String>,
}

fn default_max_cases() -> usize {
    MAX_SWEEP_CASES
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepGrid {
    #[serde(default)]
    pub geometries: Vec<SweepGeometry>,
    #[serde(default)]
    pub voltages: Option<NamedValues>,
    #[serde(default)]
    pub gel_percents: Vec<f64>,
    #[serde(default)]
    pub temperatures: Vec<f64>,
    #[serde(default)]
    pub end_times: Vec<f64>,
    #[serde(default)]
    pub bc_values: Vec<NamedValues>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepGeometry {
    pub label: String,
    #[serde(default)]
    pub sample: Option<String>,
    #[serde(default)]
    pub script: Option<Vec<Value>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedValues {
    pub bc: String,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepCase {
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub geometry: Option<SweepGeometry>,
    #[serde(default)]
    pub voltage: Option<NamedValue>,
    #[serde(default)]
    pub gel_percent: Option<f64>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub end_time: Option<f64>,
    #[serde(default)]
    pub bc_values: Vec<NamedValue>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedValue {
    pub bc: String,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SweepRow {
    pub case: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub params: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_resolution: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_power: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_temperature_rise: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ph_min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ph_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resolutions: Vec<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub species: Vec<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub detectors: Vec<Value>,
}

fn expand_cases(spec: &SweepSpec) -> Result<Vec<SweepCase>> {
    let cap = spec.max_cases.clamp(1, MAX_SWEEP_CASES);
    let mut all = Vec::new();
    if let Some(g) = &spec.grid {
        let mut cur = vec![SweepCase::default()];
        let push_dim = |cur: Vec<SweepCase>, choices: usize| -> Result<Vec<SweepCase>> {
            if cur.len().saturating_mul(choices) > cap {
                return Err(EngineError::Params(format!(
                    "sweep grid produces more than {cap} cases (cap is {MAX_SWEEP_CASES}); narrow the grid or raise `max_cases`"
                )));
            }
            Ok(cur)
        };
        if !g.geometries.is_empty() {
            cur = push_dim(cur, g.geometries.len())?;
            let mut next = Vec::with_capacity(cur.len() * g.geometries.len());
            for c in cur {
                for geom in &g.geometries {
                    let mut c2 = c.clone();
                    c2.geometry = Some(geom.clone());
                    next.push(c2);
                }
            }
            cur = next;
        }
        if let Some(vs) = &g.voltages
            && !vs.values.is_empty()
        {
            cur = push_dim(cur, vs.values.len())?;
            let mut next = Vec::with_capacity(cur.len() * vs.values.len());
            for c in cur {
                for &v in &vs.values {
                    let mut c2 = c.clone();
                    c2.voltage = Some(NamedValue { bc: vs.bc.clone(), value: v });
                    next.push(c2);
                }
            }
            cur = next;
        }
        if !g.gel_percents.is_empty() {
            cur = push_dim(cur, g.gel_percents.len())?;
            let mut next = Vec::with_capacity(cur.len() * g.gel_percents.len());
            for c in cur {
                for &gp in &g.gel_percents {
                    let mut c2 = c.clone();
                    c2.gel_percent = Some(gp);
                    next.push(c2);
                }
            }
            cur = next;
        }
        if !g.temperatures.is_empty() {
            cur = push_dim(cur, g.temperatures.len())?;
            let mut next = Vec::with_capacity(cur.len() * g.temperatures.len());
            for c in cur {
                for &t in &g.temperatures {
                    let mut c2 = c.clone();
                    c2.temperature = Some(t);
                    next.push(c2);
                }
            }
            cur = next;
        }
        if !g.end_times.is_empty() {
            cur = push_dim(cur, g.end_times.len())?;
            let mut next = Vec::with_capacity(cur.len() * g.end_times.len());
            for c in cur {
                for &et in &g.end_times {
                    let mut c2 = c.clone();
                    c2.end_time = Some(et);
                    next.push(c2);
                }
            }
            cur = next;
        }
        for nv in &g.bc_values {
            if nv.values.is_empty() {
                continue;
            }
            cur = push_dim(cur, nv.values.len())?;
            let mut next = Vec::with_capacity(cur.len() * nv.values.len());
            for c in cur {
                for &val in &nv.values {
                    let mut c2 = c.clone();
                    c2.bc_values.push(NamedValue { bc: nv.bc.clone(), value: val });
                    next.push(c2);
                }
            }
            cur = next;
        }
        all.extend(cur);
    }
    if all.len().saturating_add(spec.cases.len()) > cap {
        return Err(EngineError::Params(format!("sweep has {} cases; cap is {cap}", all.len() + spec.cases.len())));
    }
    all.extend(spec.cases.iter().cloned());
    if all.is_empty() {
        return Err(EngineError::Params("sweep needs at least one case in `grid` or `cases`".into()));
    }
    for (idx, c) in all.iter_mut().enumerate() {
        if c.label.is_empty() {
            c.label = auto_case_label(idx, c);
        }
    }
    Ok(all)
}

fn auto_case_label(idx: usize, c: &SweepCase) -> String {
    let mut parts = Vec::new();
    if let Some(g) = &c.geometry {
        parts.push(g.label.clone());
    }
    if let Some(v) = &c.voltage {
        parts.push(format!("{}={}V", v.bc, v.value));
    }
    if let Some(gp) = c.gel_percent {
        parts.push(format!("gel={gp}%"));
    }
    if let Some(t) = c.temperature {
        parts.push(format!("T={t}"));
    }
    if let Some(et) = c.end_time {
        parts.push(format!("t={et}s"));
    }
    for nv in &c.bc_values {
        parts.push(format!("{}={}", nv.bc, nv.value));
    }
    if parts.is_empty() { format!("case_{}", idx + 1) } else { parts.join("_") }
}

fn build_case_session(base: Option<&Session>, spec: &SweepSpec, case: &SweepCase) -> Result<Session> {
    let mut s = Session::default();
    if let Some(b) = base {
        s.default_units = b.default_units.clone();
        s.limits = b.limits;
        s.file_access = b.file_access.clone();
    }
    if let Some(geom) = &case.geometry {
        if let Some(sample) = &geom.sample {
            s.execute("file.sample", &json!({"name": sample}))?;
        } else if let Some(script) = &geom.script {
            s.run_script(&Value::Array(script.clone()))?;
        } else {
            return Err(EngineError::Params(format!("sweep geometry `{}` needs `sample` or `script`", geom.label)));
        }
    } else if let Some(sample) = &spec.base_sample {
        s.execute("file.sample", &json!({"name": sample}))?;
    } else if let Some(script) = &spec.base_script {
        s.run_script(&Value::Array(script.clone()))?;
    } else if let Some(b) = base {
        s.model = b.model.clone();
        s.design = b.design.clone();
        s.surfaces = b.surfaces.clone();
    } else {
        return Err(EngineError::Params("sweep needs `base_sample`, `base_script`, per-case `geometry`, or an active model".into()));
    }
    Ok(s)
}

fn apply_bc_value(s: &mut Session, bc_name: &str, value: f64) -> Result<()> {
    let mut bc = s
        .model
        .boundary_condition(bc_name)
        .ok_or_else(|| EngineError::Params(format!("sweep boundary condition `{bc_name}` does not exist")))?
        .clone();
    match &mut bc {
        BoundaryCondition::ElectricPotential { value: v, .. }
        | BoundaryCondition::Concentration { value: v, .. }
        | BoundaryCondition::Temperature { value: v, .. } => {
            *v = value;
        }
        _ => {
            return Err(EngineError::Params(format!("boundary condition `{bc_name}` does not carry a scalar value to sweep")));
        }
    }
    s.model.replace_boundary_condition(bc_name, bc)?;
    Ok(())
}

fn apply_case_overrides(s: &mut Session, step_name: &str, case: &SweepCase) -> Result<BTreeMap<String, Value>> {
    let mut params = BTreeMap::new();
    if let Some(g) = &case.geometry {
        params.insert("geometry".into(), json!(g.label));
    }
    if let Some(v) = &case.voltage {
        apply_bc_value(s, &v.bc, v.value)?;
        params.insert(format!("voltage:{}", v.bc), json!(v.value));
    }
    for nv in &case.bc_values {
        apply_bc_value(s, &nv.bc, nv.value)?;
        params.insert(format!("bc:{}", nv.bc), json!(nv.value));
    }
    if let Some(gp) = case.gel_percent {
        params.insert("gel_percent".into(), json!(gp));
        // Update gel materials' conductivity scaling while preserving buffer preset conductivity ratio.
        let mat_names: Vec<String> = s.model.materials().keys().cloned().collect();
        for name in mat_names {
            let Some(mut mat) = s.model.material(&name).cloned() else { continue };
            if let Some(old_gel) = mat.gel {
                let new_gel = match old_gel {
                    GelKind::Agarose { .. } => GelKind::Agarose { concentration_percent: gp },
                    GelKind::Page { crosslinker_percent, .. } => GelKind::Page { total_percent: gp, crosslinker_percent },
                    GelKind::SdsPage { crosslinker_percent, .. } => GelKind::SdsPage { total_percent: gp, crosslinker_percent },
                    GelKind::FreeSolution => GelKind::FreeSolution,
                };
                if let Some(el) = mat.electric.as_mut() {
                    let old_f = old_gel.conductivity_factor().max(1.0e-6);
                    let new_f = new_gel.conductivity_factor();
                    let ratio = new_f / old_f;
                    let axes = el.conductivity.axes();
                    el.conductivity = fieldcraft_model::Directional::Isotropic(axes[0] * ratio);
                }
                mat.gel = Some(new_gel);
                let _ = gel_material(new_gel, BufferPreset::Tae1x)?; // validate new_gel
                s.model.replace_material(&name, mat)?;
            }
        }
    }

    let mut step = s.model.step(step_name).ok_or_else(|| EngineError::Params(format!("step `{step_name}` is missing")))?.clone();
    if let Procedure::Electrophoresis(ep) = &mut step.procedure {
        if let Some(t_disp) = case.temperature {
            // Convert temperature from session display units to SI kelvin.
            let t_si = s
                .units()
                .to_si(fieldcraft_model::units::Quantity::Temperature, t_disp)
                .map_err(|e| EngineError::invalid("temperature", e.to_string()))?;
            ep.temperature = t_si;
            if let Some(tc) = ep.thermal_coupling.as_mut() {
                tc.initial_temperature = t_si;
            }
            params.insert("temperature".into(), json!(t_disp));
        }
        if let Some(et_disp) = case.end_time {
            let et_si =
                s.units().to_si(fieldcraft_model::units::Quantity::Time, et_disp).map_err(|e| EngineError::invalid("end_time", e.to_string()))?;
            if let Some(tr) = ep.transient.as_mut() {
                tr.end_time = et_si;
            }
            params.insert("end_time".into(), json!(et_disp));
        }
        if let Some(gp) = case.gel_percent {
            for sp in &mut ep.species {
                match &mut sp.mobility {
                    MobilityLaw::DnaAgarose { base_pairs, gel_percent, .. } => {
                        *gel_percent = gp;
                        sp.diffusivity = fieldcraft_model::dna_agarose_diffusivity(*base_pairs, gp, ep.temperature);
                    }
                    MobilityLaw::DnaPage { base_pairs, total_percent, .. } => {
                        *total_percent = gp;
                        sp.diffusivity = fieldcraft_model::dna_page_diffusivity(*base_pairs, gp, ep.temperature);
                    }
                    MobilityLaw::SdsPageProtein { kda, total_percent, .. } => {
                        *total_percent = gp;
                        sp.diffusivity = fieldcraft_model::sds_protein_diffusivity(*kda, gp, ep.temperature);
                    }
                    MobilityLaw::FergusonOgston { gel_percent, .. } => {
                        *gel_percent = gp;
                    }
                    MobilityLaw::Constant { .. } | MobilityLaw::DnaInMedium { .. } | MobilityLaw::IonInMedium { .. } => {}
                }
            }
        }
    }
    s.model.replace_step(step)?;
    Ok(params)
}

fn summarize_result(case: &str, params: BTreeMap<String, Value>, r: &ElectrophoresisResult, s: &Session) -> SweepRow {
    use fieldcraft_model::units::Quantity as Q;
    let disp = s.units();
    let len = |v: f64| disp.express(Q::Length, v).unwrap_or(v);
    let time = |v: f64| disp.express(Q::Time, v).unwrap_or(v);
    let power = disp.express(Q::Power, r.electric.total_power).unwrap_or(r.electric.total_power);
    let dt_rise = disp.express(Q::TemperatureDifference, r.max_temperature_rise).unwrap_or(r.max_temperature_rise);
    let (ph_min, ph_max) = match r.ph_frames.last().filter(|f| !f.is_empty()) {
        Some(f) => {
            let lo = f.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (Some(lo), Some(hi))
        }
        None => (None, None),
    };
    let resolutions: Vec<Value> = r
        .resolutions
        .iter()
        .map(|br| json!({"species_a": br.species_a, "species_b": br.species_b, "separation": len(br.separation), "resolution": br.resolution}))
        .collect();
    let species: Vec<Value> = r
        .species
        .iter()
        .map(|sp| {
            let cx = sp.centroid_history.last().map_or(0.0, |c| len(c[0]));
            let sx = sp.spread_history.last().map_or(0.0, |c| len(c[0]));
            json!({
                "name": sp.name,
                "final_centroid_x": cx,
                "final_spread_x": sx,
                "peak_concentration": sp.peak_concentration,
                "enrichment_factor": sp.enrichment_factor,
                "compression_ratio": sp.compression_ratio,
                "plate_count": sp.plate_count,
                "total_eluted": sp.total_eluted,
            })
        })
        .collect();
    let detectors: Vec<Value> = r
        .detectors
        .iter()
        .map(|d| {
            json!({
                "name": d.name,
                "species": d.species.iter().map(|sp| json!({
                    "name": sp.name,
                    "retention_time": sp.retention_time.map(time),
                    "temporal_spread": sp.temporal_spread.map(time),
                    "peak_signal": sp.peak_signal,
                    "peak_time": sp.peak_time.map(time),
                })).collect::<Vec<_>>(),
                "temporal_resolutions": d.temporal_resolutions.iter().map(|tr| json!({
                    "species_a": tr.species_a,
                    "species_b": tr.species_b,
                    "resolution": tr.resolution,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    SweepRow {
        case: case.to_string(),
        status: "ok".into(),
        error: None,
        params,
        min_resolution: r.min_resolution,
        total_power: Some(power),
        max_temperature_rise: (!r.temperature_frames.is_empty()).then_some(dt_rise),
        ph_min,
        ph_max,
        resolutions,
        species,
        detectors,
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
}

fn render_csv(rows: &[SweepRow]) -> String {
    let mut param_keys = std::collections::BTreeSet::<String>::new();
    let mut sp_names = Vec::<String>::new();
    let mut sp_seen = std::collections::BTreeSet::<String>::new();
    for row in rows {
        for k in row.params.keys() {
            param_keys.insert(k.clone());
        }
        for sp in &row.species {
            if let Some(name) = sp["name"].as_str()
                && sp_seen.insert(name.to_string())
            {
                sp_names.push(name.to_string());
            }
        }
    }
    let mut headers = vec!["case".to_string(), "status".to_string()];
    headers.extend(param_keys.iter().cloned());
    headers.extend(["min_resolution", "total_power", "max_temperature_rise", "ph_min", "ph_max"].into_iter().map(String::from));
    for name in &sp_names {
        headers.push(format!("{name}_x"));
        headers.push(format!("{name}_sigma"));
        headers.push(format!("{name}_peak"));
        headers.push(format!("{name}_enrichment"));
        headers.push(format!("{name}_compression"));
        headers.push(format!("{name}_plates"));
        headers.push(format!("{name}_eluted"));
    }
    headers.push("error".to_string());

    let mut out = String::new();
    out.push_str(&headers.iter().map(|h| csv_escape(h)).collect::<Vec<_>>().join(","));
    out.push('\n');

    let fmt_opt = |v: Option<f64>| {
        v.map(|x| if x != 0.0 && (x.abs() < 1.0e-3 || x.abs() >= 1.0e6) { format!("{x:.6e}") } else { format!("{x:.6}") }).unwrap_or_default()
    };
    let fmt_val = |v: &Value| match v {
        Value::String(s) => csv_escape(s),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => String::new(),
        other => csv_escape(&other.to_string()),
    };

    for row in rows {
        let mut cells = vec![csv_escape(&row.case), csv_escape(&row.status)];
        for k in &param_keys {
            cells.push(row.params.get(k).map_or_else(String::new, fmt_val));
        }
        cells.push(fmt_opt(row.min_resolution));
        cells.push(fmt_opt(row.total_power));
        cells.push(fmt_opt(row.max_temperature_rise));
        cells.push(fmt_opt(row.ph_min));
        cells.push(fmt_opt(row.ph_max));
        for name in &sp_names {
            if let Some(sp) = row.species.iter().find(|v| v["name"].as_str() == Some(name.as_str())) {
                for key in [
                    "final_centroid_x",
                    "final_spread_x",
                    "peak_concentration",
                    "enrichment_factor",
                    "compression_ratio",
                    "plate_count",
                    "total_eluted",
                ] {
                    cells.push(fmt_opt(sp[key].as_f64()));
                }
            } else {
                for _ in 0..7 {
                    cells.push(String::new());
                }
            }
        }
        cells.push(row.error.as_deref().map(csv_escape).unwrap_or_default());
        out.push_str(&cells.join(","));
        out.push('\n');
    }
    out
}

/// Run a sweep specification directly (used by both `solve.sweep` and `fieldcraft-cli sweep`).
pub fn run_sweep_spec(spec: &SweepSpec, base: Option<&Session>) -> Result<Value> {
    let cases = expand_cases(spec)?;
    let mut rows = Vec::with_capacity(cases.len());
    let mut ok_count = 0usize;
    let mut err_count = 0usize;

    for case in &cases {
        fieldcraft_model::progress::check().map_err(EngineError::Model)?;
        let run_one = || -> Result<(BTreeMap<String, Value>, ElectrophoresisResult, Session)> {
            let mut s = build_case_session(base, spec, case)?;
            let step_name = match &spec.step {
                Some(name) => name.clone(),
                None => s
                    .model
                    .steps()
                    .iter()
                    .find(|st| matches!(st.procedure, Procedure::Electrophoresis(_)))
                    .map(|st| st.name.clone())
                    .ok_or_else(|| EngineError::Params("base model has no electrophoresis step".into()))?,
            };
            let params = apply_case_overrides(&mut s, &step_name, case)?;
            let limits = SolverLimits::default();
            let r = solve_electrophoresis(&s.model, Some(&step_name), &limits)?;
            Ok((params, r, s))
        };
        match run_one() {
            Ok((params, r, s)) => {
                ok_count += 1;
                rows.push(summarize_result(&case.label, params, &r, &s));
            }
            Err(e) => {
                err_count += 1;
                rows.push(SweepRow {
                    case: case.label.clone(),
                    status: "error".into(),
                    error: Some(e.to_string()),
                    params: BTreeMap::new(),
                    min_resolution: None,
                    total_power: None,
                    max_temperature_rise: None,
                    ph_min: None,
                    ph_max: None,
                    resolutions: Vec::new(),
                    species: Vec::new(),
                    detectors: Vec::new(),
                });
            }
        }
    }

    let csv = render_csv(&rows);
    Ok(json!({
        "cases": rows.len(),
        "succeeded": ok_count,
        "failed": err_count,
        "rows": rows,
        "csv": csv,
    }))
}

fn run_sweep_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let spec: SweepSpec = serde_json::from_value(p.clone()).map_err(|e| EngineError::Params(format!("invalid sweep specification: {e}")))?;
    let csv_out = if opt::<String>(p, "csv_path")?.is_some() { Some(file_param(s, p, "csv_path", Access::Write)?) } else { None };
    let mut reply = run_sweep_spec(&spec, Some(s))?;
    if let Some(path) = csv_out
        && let Some(csv) = reply["csv"].as_str()
    {
        fieldcraft_io::fs::write_output(Path::new(&path), csv.as_bytes())?;
        reply["csv_path"] = json!(path);
    }
    Ok(reply)
}
