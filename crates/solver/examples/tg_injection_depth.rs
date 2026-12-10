//! Side-by-side 2D comparison of sample injection depth (0.2, 0.5, 1.0, 2.0 mm FWHM)
//! in the discontinuous 1x Tris-Glycine / 375 mM Tris-HCl (pH 8.8) buffer system
//! separating a 12-band 100 bp dsDNA ladder (100–1517 bp; 500 & 1000 bp at 2.2x intensity)
//! in a straight 2 mm × 30 mm 6% native PAGE channel (2 mm out-of-plane depth, 60 V = 20 V/cm).
//!
//! All 4 lanes share the exact same buffer chemistry, gel, voltage, and mesh; only the initial
//! sample plug depth resting in the loading well just above the gel surface (x = 4.0 mm) varies:
//!   1. 0.2 mm FWHM (σ₀ = 0.085 mm, x = 3.6–3.8 mm)
//!   2. 0.5 mm FWHM (σ₀ = 0.212 mm, x = 3.3–3.8 mm)
//!   3. 1.0 mm FWHM (σ₀ = 0.425 mm, x = 2.8–3.8 mm)
//!   4. 2.0 mm FWHM (σ₀ = 0.849 mm, x = 1.8–3.8 mm)
//!
//! Run:
//!   cargo run -p fieldcraft-solver --example tg_injection_depth -- [out_dir]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use fieldcraft_model::units::{DisplaySystem, Preset, Quantity};
use fieldcraft_model::{
    AcidBase, BoundaryCondition, BufferPreset, CouplingMode, DNA_FREE_MOBILITY, Electrophoresis, ElectrophoresisNonlinear, ElectrophoresisTransient,
    ElementEdge, ElementKind, GelKind, InitialConcentration, IonPreset, MobilityLaw, Model, Procedure, REFERENCE_TEMPERATURE, Section, SectionKind,
    Set, Species, Step, Target, ThermalCoupling, dna_page_diffusivity, gel_material,
};
use fieldcraft_solver::{ElectrophoresisResult, Limits, solve_electrophoresis};

const CHANNEL_LEN_M: f64 = 0.030; // 30 mm
const CHANNEL_WID_M: f64 = 0.002; // 2 mm
const DEPTH_M: f64 = 0.002; // 2 mm out-of-plane
const NX: usize = 300; // 100 µm axial element length across 30 mm
const NY: usize = 1;
const PAGE_PERCENT: f64 = 6.0;
const VOLTAGE_V: f64 = 60.0; // 20 V/cm
const END_TIME_S: f64 = 5400.0; // 90 min (runs 1517 bp completely off the 30 mm gel)
const DT_S: f64 = 6.0; // 900 time steps
const FRAMES: usize = 61; // t = 0, 90, 180, ..., 5400 s (1.5 min/frame)
const GEL_START_X_M: f64 = 0.0040; // 4.0 mm running-buffer -> resolving-gel interface
const PLUG_LEAD_X_M: f64 = 0.0038; // leading half-max edge of every plug sits 0.2 mm above gel surface
const FWHM_TO_SIGMA: f64 = 1.0 / 2.354_820_045;

fn to_mm(meters: f64) -> f64 {
    DisplaySystem::new(Preset::MmTonneS).express(Quantity::Length, meters).unwrap_or(meters)
}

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

struct InjectionCase {
    title: &'static str,
    subtitle: &'static str,
    fwhm_m: f64,
}

impl InjectionCase {
    fn sigma_m(&self) -> f64 {
        self.fwhm_m * FWHM_TO_SIGMA
    }

    fn center_x_m(&self) -> f64 {
        PLUG_LEAD_X_M - 0.5 * self.fwhm_m
    }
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

const N_BUFFER_IONS: usize = 3;

fn run_injection_case(case: &InjectionCase) -> Result<ElectrophoresisResult, Box<dyn std::error::Error>> {
    let gel = GelKind::Page { total_percent: PAGE_PERCENT, crosslinker_percent: 2.6 };
    let t = REFERENCE_TEMPERATURE;
    let mut m = build_straight_channel_2d(gel)?;

    let mut bcs = BTreeSet::new();
    m.add_boundary_condition("cathode_0V", BoundaryCondition::ElectricPotential { target: Target::Set("cathode".into()), value: 0.0 })?;
    m.add_boundary_condition("anode_V", BoundaryCondition::ElectricPotential { target: Target::Set("anode".into()), value: VOLTAGE_V })?;
    m.add_boundary_condition("anode_out", BoundaryCondition::SpeciesOutflow { target: Target::Set("anode".into()), species: None })?;
    bcs.insert("cathode_0V".into());
    bcs.insert("anode_V".into());
    bcs.insert("anode_out".into());

    // Exact discontinuous 1x Tris-Glycine (25 mM Tris / 192 mM Glycine, pH ~8.4) running buffer
    // into 375 mM Tris-HCl (375 mM Tris / 57.7 mM Cl-, pH 8.80) resolving gel at x = 4.0 mm.
    let ions = [(IonPreset::Chloride, 0.0, 57.7), (IonPreset::Glycinate, 192.0, 0.0), (IonPreset::Tris, 25.0, 375.0)];
    let interface_w = 0.00015; // 0.15 mm smooth running-buffer -> gel transition
    let mut species = Vec::with_capacity(N_BUFFER_IONS + LADDER_100BP.len());
    for (preset, cathode_mm, gel_mm) in ions {
        let initial = InitialConcentration::Interface { axis: 0, position: GEL_START_X_M, width: interface_w, left: cathode_mm, right: gel_mm };
        let sp = preset.species(gel, initial, t);
        let cname = format!("{}_cathode", sp.name);
        let aname = format!("{}_anode", sp.name);
        m.add_boundary_condition(
            &cname,
            BoundaryCondition::Concentration { target: Target::Set("cathode".into()), species: sp.name.clone(), value: cathode_mm },
        )?;
        m.add_boundary_condition(
            &aname,
            BoundaryCondition::Concentration { target: Target::Set("anode".into()), species: sp.name.clone(), value: gel_mm },
        )?;
        bcs.insert(cname);
        bcs.insert(aname);
        species.push(sp);
    }

    // 12-band 100 bp ladder at equal initial concentration, varying only the loading-well fill depth.
    let cx = case.center_x_m();
    let sx = case.sigma_m();
    for &(bp, rel_amp) in &LADDER_100BP {
        species.push(Species {
            name: format!("dna_{}bp", bp as u32),
            valence: -1.0,
            diffusivity: dna_page_diffusivity(bp, PAGE_PERCENT, t),
            mobility: MobilityLaw::DnaPage { base_pairs: bp, total_percent: PAGE_PERCENT, mu0: DNA_FREE_MOBILITY },
            initial: InitialConcentration::Gaussian {
                center: [cx, 0.0010, 0.0],
                sigma: [sx, 0.0, 0.0],
                amplitude: 0.0005 * rel_amp,
                background: 0.0,
            },
            acid_base: AcidBase::Strong,
        });
    }

    let ep = Electrophoresis {
        species,
        transient: Some(ElectrophoresisTransient { end_time: END_TIME_S, increment: DT_S, theta: 0.6, frames: FRAMES as u32 }),
        electroosmotic: false,
        joule_heating: true,
        temperature: t,
        coupling: CouplingMode::BufferEquilibrium { diffusion_potential: true, background_conductivity: false },
        nonlinear: ElectrophoresisNonlinear { max_iterations: 6, tolerance: 1e-3, relaxation: 0.6 },
        thermal_coupling: Some(ThermalCoupling { transient_heat: false, surface_film: 2000.0, surface_sink: t, ..ThermalCoupling::default() }),
        detectors: Vec::new(),
    };
    let mut step = Step::new("TgDepthRun", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bcs;
    m.add_step(step, None)?;

    Ok(solve_electrophoresis(&m, Some("TgDepthRun"), &Limits::default())?)
}

struct FrameProfiles {
    dna: Vec<f64>,
    ph: Vec<f64>,
    e_v_cm: Vec<f64>,
}

fn extract_profiles(res: &ElectrophoresisResult, fi: usize) -> FrameProfiles {
    let nx1 = NX + 1;
    let mut dna = vec![0.0; nx1];
    let mut ph = vec![7.0; nx1];
    let mut phi = vec![0.0; nx1];
    let row_off = (NY / 2) * (NX + 1);
    for i in 0..nx1 {
        let idx = row_off + i;
        for sp in res.species.iter().skip(N_BUFFER_IONS) {
            if let Some(frame) = sp.frames.get(fi)
                && let Some(&v) = frame.get(idx)
            {
                dna[i] += v.max(0.0);
            }
        }
        if let Some(pf) = res.ph_at_frame(fi)
            && let Some(&v) = pf.get(idx)
        {
            ph[i] = v;
        }
        let pot = res.potential_at_frame(fi);
        if let Some(&v) = pot.get(idx) {
            phi[i] = v;
        }
    }
    let dx_cm = (to_mm(CHANNEL_LEN_M) * 0.1) / NX as f64;
    let mut e_v_cm = vec![0.0; nx1];
    for (i, slot) in e_v_cm.iter_mut().enumerate() {
        let (a, b, span) = if i == 0 {
            (0, 1, dx_cm)
        } else if i + 1 == nx1 {
            (nx1 - 2, nx1 - 1, dx_cm)
        } else {
            (i - 1, i + 1, 2.0 * dx_cm)
        };
        *slot = ((phi[b] - phi[a]) / span).abs();
    }
    FrameProfiles { dna, ph, e_v_cm }
}

// ---- Lightweight crisp pure-Rust PNG + bitmap font renderer (zero external deps) ----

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

    fn write_png(&self, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
        let mut raw = Vec::with_capacity(self.h * (1 + self.w * 3));
        for y in 0..self.h {
            raw.push(0);
            let row = y * self.w * 3;
            raw.extend_from_slice(&self.rgb[row..row + self.w * 3]);
        }
        let z = zlib_store(&raw);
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

fn zlib_store(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + (data.len() / 65_535 + 1) * 5 + 6);
    out.push(0x78);
    out.push(0x01);
    let mut pos = 0;
    while pos < data.len() {
        let end = (pos + 65_535).min(data.len());
        let last = u8::from(end == data.len());
        let len = (end - pos) as u16;
        out.push(last);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(&data[pos..end]);
        pos = end;
    }
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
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
    let g = libm::pow(t, 0.58);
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("previews/tg-injection-depth"));
    fs::create_dir_all(&out_dir)?;

    let cases = [
        InjectionCase { title: "0.2 MM PLUG", subtitle: "SIGMA0 = 0.085MM", fwhm_m: 0.0002 },
        InjectionCase { title: "0.5 MM PLUG", subtitle: "SIGMA0 = 0.212MM", fwhm_m: 0.0005 },
        InjectionCase { title: "1.0 MM PLUG", subtitle: "SIGMA0 = 0.425MM", fwhm_m: 0.0010 },
        InjectionCase { title: "2.0 MM PLUG", subtitle: "SIGMA0 = 0.849MM", fwhm_m: 0.0020 },
    ];

    let t_total = Instant::now();
    // Solve all 4 injection depths concurrently across CPU threads (deterministic per-case results).
    let solved: Vec<Result<(ElectrophoresisResult, f64), String>> = std::thread::scope(|s| {
        let handles: Vec<_> = cases
            .iter()
            .map(|case| {
                s.spawn(move || {
                    let t0 = Instant::now();
                    let r = run_injection_case(case).map_err(|e| e.to_string())?;
                    Ok((r, t0.elapsed().as_secs_f64()))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".into()))).collect()
    });

    let mut results = Vec::with_capacity(cases.len());
    // Report mid-run (~15 min, frame 10) stacking metrics + end-of-run (90 min) 1517 bp elution.
    let mid_fi = 10usize.min(FRAMES - 1);
    for (case, item) in cases.iter().zip(solved) {
        let (r, elapsed) = item?;
        let mid_stats = |bi: usize| -> (f64, f64, f64) {
            r.species.get(N_BUFFER_IONS + bi).map_or((0.0, 0.0, 1.0), |sp| {
                let s0 = sp.spread_history.first().map_or(case.sigma_m(), |s| s[0]);
                let sf = sp.spread_history.get(mid_fi).map_or(s0, |s| s[0]);
                let xf = sp.centroid_history.get(mid_fi).map_or(0.0, |c| to_mm(c[0]));
                (xf, to_mm(sf), if sf > 1e-9 { s0 / sf } else { 1.0 })
            })
        };
        let (x500, s500, c500) = mid_stats(4);
        let (x1000, s1000, c1000) = mid_stats(9);
        let (x1517, s1517, c1517) = mid_stats(11);
        let e1517 = r.species.get(N_BUFFER_IONS + 11).map_or(0.0, |sp| {
            let init = sp.mass_history.first().copied().unwrap_or(1.0).max(1e-30);
            let rem = sp.mass_history.last().copied().unwrap_or(0.0);
            (1.0 - rem / init).clamp(0.0, 1.0) * 100.0
        });
        let ph_mid = r.ph_at_frame(mid_fi).map_or((8.4, 8.8), |pf| {
            let lo = pf.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = pf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (lo, hi)
        });
        println!(
            "{:<12} ({:.2}s, {} Picard): pH [{:.2}..{:.2}] ΔT={:+.1}K | @15m: 500bp x={:.1}mm σ={:.2}mm ({:.1}x) | 1000bp x={:.1}mm σ={:.2}mm ({:.1}x) | 1517bp x={:.1}mm σ={:.2}mm ({:.1}x) | @90m 1517bp {:.0}% eluted",
            case.title,
            elapsed,
            r.picard_iterations,
            ph_mid.0,
            ph_mid.1,
            r.max_temperature_rise,
            x500,
            s500,
            c500,
            x1000,
            s1000,
            c1000,
            x1517,
            s1517,
            c1517,
            e1517
        );
        results.push(r);
    }
    println!("All 4 injection depths solved in {:.2} s wall-clock total (parallel).", t_total.elapsed().as_secs_f64());

    // Shared fluorescence color cap across all 4 lanes so peak enrichment from wider plugs visibly glows brighter.
    let color_cap = 0.0020_f64;

    let (img_w, img_h) = (1320usize, 860usize);
    let gel_top = 115i32;
    let gel_h = 620i32; // 30 mm -> ~20.7 px/mm
    let lane_w = 104i32;
    let plot_w = 152i32;
    let col_stride = 298i32;
    let x_start = 94i32;
    let len_mm = to_mm(CHANNEL_LEN_M);

    let n_frames = results.first().map_or(0, |r| r.times.len());
    for fi in 0..n_frames {
        let time_s = results.first().and_then(|r| r.times.get(fi)).copied().unwrap_or(0.0);
        let time_min = time_s / 60.0;
        let mut c = Canvas::new(img_w, img_h, [15, 19, 28]);

        c.text(28, 18, 2, "1X TG / 375MM TRIS-HCL PH 8.8 - INJECTION DEPTH SWEEP (2X30MM, 6% PAGE, 60V)", [235, 240, 248]);
        c.text(
            28,
            42,
            2,
            &format!("TIME: {time_s:6.0} S ({time_min:5.1} MIN) / {END_TIME_S:.0} S  (FRAME {fi:02}/{})", n_frames.saturating_sub(1)),
            [92, 214, 203],
        );
        c.text(740, 42, 1, "TRACE RIGHT OF EACH LANE: CYAN = DNA FLUORESCENCE, AMBER = LOCAL E-FIELD (0-120V/CM)", [165, 178, 196]);

        // Left millimeter ruler (0 -> 30 mm).
        c.text(14, gel_top - 16, 1, "MM (-)", [165, 178, 196]);
        for mm in (0..=30).step_by(2) {
            let y = gel_top + (mm as f64 / len_mm * gel_h as f64).round() as i32;
            c.line(66, y, 78, y, [120, 132, 150]);
            c.text(26, y - 4, 1, &format!("{mm:2}"), [180, 192, 208]);
        }
        c.text(14, gel_top + gel_h + 10, 1, "ANODE (+)", [165, 178, 196]);

        for (ci, (case, res)) in cases.iter().zip(&results).enumerate() {
            let prof = extract_profiles(res, fi);
            let x0 = x_start + ci as i32 * col_stride;
            c.text_centered(x0 + (lane_w + plot_w) / 2, 72, 2, case.title, [248, 210, 96]);
            c.text_centered(x0 + (lane_w + plot_w) / 2, 92, 1, case.subtitle, [175, 186, 200]);

            // Draw the 2 mm × 30 mm 2D gel lane.
            for py in 0..gel_h {
                let frac = py as f64 / (gel_h - 1).max(1) as f64;
                let fx = frac * NX as f64;
                let i0 = (fx.floor() as usize).min(NX);
                let i1 = (i0 + 1).min(NX);
                let w = fx - i0 as f64;
                let v = prof.dna[i0] * (1.0 - w) + prof.dna[i1] * w;
                let col = gel_color(v / color_cap);
                c.rect(x0, gel_top + py, lane_w, 1, col);
            }
            // Red bracket on left of lane showing the initial FWHM sample plug span.
            let y_p0 = gel_top + (to_mm(PLUG_LEAD_X_M - case.fwhm_m) / len_mm * gel_h as f64).round() as i32;
            let y_p1 = gel_top + (to_mm(PLUG_LEAD_X_M) / len_mm * gel_h as f64).round() as i32;
            c.line(x0 - 5, y_p0, x0 - 5, y_p1, [220, 100, 100]);
            c.line(x0 - 5, y_p0, x0 - 1, y_p0, [220, 100, 100]);
            c.line(x0 - 5, y_p1, x0 - 1, y_p1, [220, 100, 100]);
            // Dashed running-buffer -> resolving-gel interface at x = 4.0 mm.
            let y_gel = gel_top + (to_mm(GEL_START_X_M) / len_mm * gel_h as f64).round() as i32;
            let mut dx = 0;
            while dx < lane_w {
                c.line(x0 + dx, y_gel, (x0 + dx + 4).min(x0 + lane_w), y_gel, [150, 128, 70]);
                dx += 8;
            }
            c.rect_outline(x0, gel_top, lane_w, gel_h, [75, 88, 108]);

            // Companion trace box: DNA fluorescence (cyan) + local E-field (amber, 0..120 V/cm).
            let px0 = x0 + lane_w + 8;
            c.rect(px0, gel_top, plot_w, gel_h, [20, 26, 38]);
            c.rect_outline(px0, gel_top, plot_w, gel_h, [55, 66, 84]);
            let mut prev_dna: Option<(i32, i32)> = None;
            let mut prev_e: Option<(i32, i32)> = None;
            for i in 0..=NX {
                let y = gel_top + (i as f64 / NX as f64 * (gel_h - 1) as f64).round() as i32;
                let ex = px0 + 2 + ((prof.e_v_cm[i] / 120.0).clamp(0.0, 1.0) * (plot_w - 4) as f64).round() as i32;
                let dx = px0 + 2 + ((prof.dna[i] / color_cap).clamp(0.0, 1.0) * (plot_w - 4) as f64).round() as i32;
                if let Some((lx, ly)) = prev_e {
                    c.line(lx, ly, ex, y, [235, 168, 60]);
                }
                if let Some((lx, ly)) = prev_dna {
                    c.line(lx, ly, dx, y, [88, 224, 232]);
                    c.line(lx + 1, ly, dx + 1, y, [88, 224, 232]);
                }
                prev_e = Some((ex, y));
                prev_dna = Some((dx, y));
            }

            // Live band labels for bands still inside the 30 mm channel.
            if fi >= 1 {
                let label_bands: [(usize, &str); 6] = [(0, "100"), (1, "200"), (2, "300"), (4, "500*"), (9, "1000*"), (11, "1517")];
                let mut last_ly = -1000i32;
                for &(bi, tag) in label_bands.iter().rev() {
                    if let Some(sp) = res.species.get(N_BUFFER_IONS + bi)
                        && let Some(cent) = sp.centroid_history.get(fi)
                    {
                        let m0 = sp.mass_history.first().copied().unwrap_or(1.0).max(1e-30);
                        let mf = sp.mass_history.get(fi).copied().unwrap_or(0.0);
                        let x_mm = to_mm(cent[0]);
                        if mf / m0 > 0.08 && (0.5..=(len_mm - 0.5)).contains(&x_mm) {
                            let y = gel_top + (x_mm / len_mm * (gel_h - 1) as f64).round() as i32;
                            if y - last_ly >= 10 {
                                c.text(px0 + plot_w - 32, y - 3, 1, tag, [160, 175, 195]);
                                last_ly = y;
                            }
                        }
                    }
                }
            }

            // Live per-lane readouts beneath the gel: 500bp, 1000bp, and 1517bp σ & compression σ₀/σ.
            let band_width = |bi: usize| -> (f64, f64, bool) {
                res.species.get(N_BUFFER_IONS + bi).map_or((to_mm(case.sigma_m()), 1.0, false), |sp| {
                    let m0 = sp.mass_history.first().copied().unwrap_or(1.0).max(1e-30);
                    let mf = sp.mass_history.get(fi).copied().unwrap_or(0.0);
                    let eluted = mf / m0 < 0.08;
                    let s0 = sp.spread_history.first().map_or(case.sigma_m(), |s| s[0]);
                    let sf = sp.spread_history.get(fi).map_or(s0, |s| s[0]);
                    (to_mm(sf), if sf > 1e-9 { s0 / sf } else { 1.0 }, eluted)
                })
            };
            let (s500, c500, el500) = band_width(4);
            let (s1000, c1000, el1000) = band_width(9);
            let (s1517, c1517, el1517) = band_width(11);
            let y_info = gel_top + gel_h + 14;
            let row500 = if el500 { "500BP:  ELUTED".into() } else { format!("500BP:  {s500:.2}MM ({c500:.1}X COMP)") };
            let row1000 = if el1000 { "1000BP: ELUTED".into() } else { format!("1000BP: {s1000:.2}MM ({c1000:.1}X COMP)") };
            let row1517 = if el1517 { "1517BP: ELUTED".into() } else { format!("1517BP: {s1517:.2}MM ({c1517:.1}X COMP)") };
            let col500 = if !el500 && c500 > 1.5 { [108, 230, 145] } else { [185, 196, 212] };
            let col1517 = if !el1517 && c1517 > 1.5 { [108, 230, 145] } else { [185, 196, 212] };
            c.text(x0, y_info, 1, &row500, col500);
            c.text(x0, y_info + 14, 1, &row1000, col500);
            c.text(x0, y_info + 28, 1, &row1517, col1517);
            let ph_min = prof.ph.iter().copied().fold(f64::INFINITY, f64::min);
            let ph_max = prof.ph.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e_max = prof.e_v_cm.iter().copied().fold(0.0_f64, f64::max);
            c.text(x0, y_info + 44, 1, &format!("PH:{ph_min:.1}-{ph_max:.1} E:{e_max:.0}V/CM DT:+{:.1}C", res.max_temperature_rise), [155, 168, 186]);
        }

        // Colorbar legend at bottom.
        let cb_x = 94;
        let cb_y = img_h as i32 - 34;
        c.text(cb_x, cb_y + 2, 1, "DNA INTENSITY:", [175, 186, 200]);
        for i in 0..160 {
            let col = gel_color(i as f64 / 159.0);
            c.rect(cb_x + 92 + i, cb_y, 1, 12, col);
        }
        c.rect_outline(cb_x + 92, cb_y, 160, 12, [90, 102, 120]);
        c.text(cb_x + 262, cb_y + 2, 1, "0 -> 4X SINGLE BAND | RED BRACKET: INITIAL PLUG DEPTH | DASHED: GEL START (4MM)", [165, 178, 196]);

        let file = out_dir.join(format!("frame_{fi:05}.png"));
        c.write_png(&file)?;
    }
    println!("Wrote {n_frames} PNG frames to {}", out_dir.display());
    Ok(())
}
