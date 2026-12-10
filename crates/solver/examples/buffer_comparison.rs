//! Side-by-side 2D comparison of 5 continuous and discontinuous electrophoresis buffer systems
//! separating a 12-band 100 bp dsDNA ladder (100–1517 bp; 500 & 1000 bp at 2.2x reference intensity)
//! in a straight 2 mm × 30 mm 6% native PAGE channel (`2 mm` out-of-plane depth, 60 V = 20 V/cm,
//! 0.20 mm FWHM initial sample plug loaded at x = 1.5 mm just ahead of the 2.0 mm gel boundary,
//! simulated through 7500 s / 125 min until even the slowest 1517 bp fragment elutes off 30 mm).
//!
//! Buffer systems compared (all solved with full Tier 2b weak-acid/weak-base Nernst–Planck
//! `CouplingMode::BufferEquilibrium` + 2.5D plate-cooled Joule heating `ThermalCoupling`):
//!   1. 0.5x TBE (continuous): 44.5 mM Tris / 44.5 mM Borate (pH 8.65)
//!   2. 1x TAE (continuous): 40 mM Tris / 20 mM Acetate (pH 8.06)
//!   3. 1x TG (continuous): 25 mM Tris / 192 mM Glycine (pH 8.41)
//!   4. MOPS / Bis-Tris (discontinuous): 1x MOPS running buffer (50 mM MOPS / 50 mM Tris / 1 mM EDTA, pH ~7.6)
//!      into Bis-Tris resolving gel (357 mM Bis-Tris / 180.5 mM HCl, pH 6.45)
//!   5. 1x TG / Tris-HCl (discontinuous): 1x Tris-Glycine running buffer (25 mM Tris / 192 mM Glycine, pH ~8.4)
//!      into Tris-HCl resolving gel (375 mM Tris / 57.7 mM HCl, pH 8.80)
//!
//! Run:
//!   cargo run -p fieldcraft-solver --example buffer_comparison -- [out_dir]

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
const VOLTAGE_V: f64 = 60.0; // 20 V/cm (standard 200 V / 10 cm mini-gel field)
const END_TIME_S: f64 = 8400.0; // 140 min (runs even 1517 bp 100% off all 5 gels)
const DT_S: f64 = 6.0; // 1400 steps (keeps Acetate Courant number ~5.1 so 1x TAE stays flat)
const FRAMES: usize = 71; // t = 0, 120, 240, ..., 8400 s (exactly 2.0 min/frame)
const WELL_X_M: f64 = 0.0015; // 1.5 mm sample plug inside running-buffer loading zone
const WELL_SIGMA_M: f64 = 0.000085; // 0.085 mm sigma (FWHM = 0.20 mm narrow injection)
const GEL_START_X_M: f64 = 0.0020; // 2.0 mm running-buffer -> resolving-gel interface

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

struct BufferIonSpec {
    preset: IonPreset,
    /// Cathode reservoir BC and left-of-step concentration (mM).
    cathode_mm: f64,
    /// Right-of-step (resolving gel) and anode reservoir BC concentration (mM).
    gel_mm: f64,
    /// Position of the initial tanh step (m): `0.8 mm` for LE/TE boundary, `5.0 mm` for
    /// stacking-gel -> resolving-gel counter-ion pH jump.
    step_x_m: f64,
}

struct BufferCase {
    short_title: &'static str,
    subtitle: &'static str,
    discontinuous: bool,
    ions: Vec<BufferIonSpec>,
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
    let mat = gel_material(gel, BufferPreset::Tae1x)?;
    m.add_material("Gel15pct", mat)?;
    m.add_section(
        "GelSec",
        Section {
            set: "gel".into(),
            material: "Gel15pct".into(),
            kind: SectionKind::PlaneStress { thickness: DEPTH_M },
            formulation: Default::default(),
            reference_point: None,
        },
    )?;
    Ok(m)
}

fn run_buffer_case(case: &BufferCase) -> Result<ElectrophoresisResult, Box<dyn std::error::Error>> {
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

    let mut species = Vec::new();
    let interface_w = 0.00015; // 0.15 mm smooth running-buffer -> gel transition
    for ion in &case.ions {
        let initial = if case.discontinuous && (ion.cathode_mm - ion.gel_mm).abs() > 1e-9 {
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

    // 12-band 100 bp ladder injected as a 0.94 mm FWHM (sigma = 0.40 mm) loading well at x = 2.2 mm.
    for &(bp, rel_amp) in &LADDER_100BP {
        species.push(Species {
            name: format!("dna_{}bp", bp as u32),
            valence: -1.0,
            diffusivity: dna_page_diffusivity(bp, PAGE_PERCENT, t),
            mobility: MobilityLaw::DnaPage { base_pairs: bp, total_percent: PAGE_PERCENT, mu0: DNA_FREE_MOBILITY },
            initial: InitialConcentration::Gaussian {
                center: [WELL_X_M, 0.0010, 0.0],
                sigma: [WELL_SIGMA_M, 0.0, 0.0],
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
    let mut step = Step::new("BufferRun", Procedure::Electrophoresis(ep));
    step.boundary_conditions = bcs;
    m.add_step(step, None)?;

    Ok(solve_electrophoresis(&m, Some("BufferRun"), &Limits::default())?)
}

/// Extract axial 1D profiles (length NX + 1, along x ∈ [0, 20] mm) for total DNA fluorescence,
/// pH, and electric field |E(x)| (V/cm) at frame `fi`.
struct FrameProfiles {
    dna: Vec<f64>,
    ph: Vec<f64>,
    e_v_cm: Vec<f64>,
}

fn extract_profiles(res: &ElectrophoresisResult, n_ions: usize, fi: usize) -> FrameProfiles {
    let nx1 = NX + 1;
    let mut dna = vec![0.0; nx1];
    let mut ph = vec![7.0; nx1];
    let mut phi = vec![0.0; nx1];

    // Row j = NY/2 has node indices j*(NX+1) + i in sorted label order.
    let row_off = (NY / 2) * (NX + 1);
    for i in 0..nx1 {
        let idx = row_off + i;
        for sp in res.species.iter().skip(n_ions) {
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
        if let Some(dst) = self.rgb.get_mut(off..off + 3) {
            dst.copy_from_slice(&c);
        }
    }

    fn rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 3]) {
        for y in y0.max(0)..(y0 + h).min(self.h as i32) {
            for x in x0.max(0)..(x0 + w).min(self.w as i32) {
                self.put(x, y, c);
            }
        }
    }

    fn rect_outline(&mut self, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 3]) {
        self.rect(x0, y0, w, 1, c);
        self.rect(x0, y0 + h - 1, w, 1, c);
        self.rect(x0, y0, 1, h, c);
        self.rect(x0 + w - 1, y0, 1, h, c);
    }

    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]) {
        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let steps = dx.max(dy).max(1);
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let x = (x0 as f64 + (x1 - x0) as f64 * t).round() as i32;
            let y = (y0 as f64 + (y1 - y0) as f64 * t).round() as i32;
            self.put(x, y, c);
        }
    }

    fn text(&mut self, mut x: i32, y: i32, scale: i32, s: &str, c: [u8; 3]) {
        for ch in s.chars() {
            let glyph = glyph_5x7(ch);
            for (row, bits) in glyph.iter().enumerate() {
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

    /// Encode as a valid uncompressed (zlib stored-block) 24-bit RGB PNG.
    fn write_png(&self, path: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
        let mut raw = Vec::with_capacity(self.h * (1 + self.w * 3));
        for y in 0..self.h {
            raw.push(0u8); // filter type 0 (None)
            let row = &self.rgb[y * self.w * 3..(y + 1) * self.w * 3];
            raw.extend_from_slice(row);
        }
        let zlib = zlib_stored(&raw);
        let mut out = Vec::with_capacity(zlib.len() + 128);
        out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(self.w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(self.h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        push_png_chunk(&mut out, b"IHDR", &ihdr);
        push_png_chunk(&mut out, b"IDAT", &zlib);
        push_png_chunk(&mut out, b"IEND", &[]);
        fs::write(path, out)?;
        Ok(())
    }
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + (data.len() / 65_535 + 1) * 5 + 6);
    out.push(0x78);
    out.push(0x01);
    let mut pos = 0;
    while pos < data.len() {
        let end = (pos + 65_535).min(data.len());
        let len = (end - pos) as u16;
        let is_final = end == data.len();
        out.push(u8::from(is_final));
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

/// Gel-fluorescence colormap (deep navy background -> teal -> bright cyan -> yellow -> white peak).
fn gel_color(norm: f64) -> [u8; 3] {
    let t = norm.clamp(0.0, 1.0);
    // Gentle gamma lift so faint 1x bands and bright 2.2x / stacked peaks are both clearly visible.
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
    let out_dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("previews/buffer-systems"));
    fs::create_dir_all(&out_dir)?;

    let cases = vec![
        BufferCase {
            short_title: "0.5X TBE",
            subtitle: "CONTINUOUS (PH 8.6)",
            discontinuous: false,
            ions: vec![
                BufferIonSpec { preset: IonPreset::Tris, cathode_mm: 44.5, gel_mm: 44.5, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::Borate, cathode_mm: 44.5, gel_mm: 44.5, step_x_m: GEL_START_X_M },
            ],
        },
        BufferCase {
            short_title: "1X TAE",
            subtitle: "CONTINUOUS (PH 8.1)",
            discontinuous: false,
            ions: vec![
                BufferIonSpec { preset: IonPreset::Tris, cathode_mm: 40.0, gel_mm: 40.0, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::Acetate, cathode_mm: 20.0, gel_mm: 20.0, step_x_m: GEL_START_X_M },
            ],
        },
        BufferCase {
            short_title: "1X TG",
            subtitle: "CONTINUOUS (PH 8.4)",
            discontinuous: false,
            ions: vec![
                BufferIonSpec { preset: IonPreset::Tris, cathode_mm: 25.0, gel_mm: 25.0, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::Glycinate, cathode_mm: 192.0, gel_mm: 192.0, step_x_m: GEL_START_X_M },
            ],
        },
        BufferCase {
            short_title: "MOPS / BIS-TRIS",
            subtitle: "1X MOPS -> 357MM BT PH 6.45",
            discontinuous: true,
            ions: vec![
                BufferIonSpec { preset: IonPreset::Chloride, cathode_mm: 0.0, gel_mm: 180.5, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::Mops, cathode_mm: 50.0, gel_mm: 0.0, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::Tris, cathode_mm: 50.0, gel_mm: 0.0, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::Edta, cathode_mm: 1.0, gel_mm: 0.0, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::BisTris, cathode_mm: 0.0, gel_mm: 357.0, step_x_m: GEL_START_X_M },
            ],
        },
        BufferCase {
            short_title: "1X TG / TRIS-HCL",
            subtitle: "1X TG -> 375MM TRIS PH 8.8",
            discontinuous: true,
            ions: vec![
                BufferIonSpec { preset: IonPreset::Chloride, cathode_mm: 0.0, gel_mm: 57.7, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::Glycinate, cathode_mm: 192.0, gel_mm: 0.0, step_x_m: GEL_START_X_M },
                BufferIonSpec { preset: IonPreset::Tris, cathode_mm: 25.0, gel_mm: 375.0, step_x_m: GEL_START_X_M },
            ],
        },
    ];

    let t_total = Instant::now();
    // Solve all 5 buffer systems concurrently across CPU threads (deterministic per-case results).
    let solved: Vec<Result<(ElectrophoresisResult, f64), String>> = std::thread::scope(|s| {
        let handles: Vec<_> = cases
            .iter()
            .map(|case| {
                s.spawn(move || {
                    let t0 = Instant::now();
                    let r = run_buffer_case(case).map_err(|e| e.to_string())?;
                    Ok((r, t0.elapsed().as_secs_f64()))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".into()))).collect()
    });
    let mut results = Vec::with_capacity(cases.len());
    for (case, item) in cases.iter().zip(solved) {
        let (r, elapsed) = item?;
        let n_ions = case.ions.len();
        let dna_500 = r.species.get(n_ions + 4);
        let dna_1000 = r.species.get(n_ions + 9);
        let dna_1517 = r.species.get(n_ions + 11);
        let band_info = |sp: Option<&fieldcraft_solver::SpeciesResult>| -> (f64, f64) {
            sp.map_or((0.0, 0.0), |s| {
                let x_mm = s.centroid_history.last().map_or(0.0, |c| to_mm(c[0]));
                let rem = s.mass_history.last().copied().unwrap_or(0.0);
                let init = s.mass_history.first().copied().unwrap_or(1.0).max(1e-30);
                (x_mm, (1.0 - rem / init).clamp(0.0, 1.0) * 100.0)
            })
        };
        let (c500, e500) = band_info(dna_500);
        let (c1000, e1000) = band_info(dna_1000);
        let (c1517, e1517) = band_info(dna_1517);
        let ph_last = r.ph_frames.last().map_or((7.0, 7.0), |pf| {
            let lo = pf.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = pf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (lo, hi)
        });
        let dt_k = r.max_temperature_rise;
        println!(
            "{:<18} ({:.2}s, {} Picard): pH [{:.2}..{:.2}] ΔT={:+.1}K | 500bp x={:.1}mm ({:.0}% eluted) | 1000bp x={:.1}mm ({:.0}% eluted) | 1517bp x={:.1}mm ({:.0}% eluted)",
            case.short_title, elapsed, r.picard_iterations, ph_last.0, ph_last.1, dt_k, c500, e500, c1000, e1000, c1517, e1517
        );
        results.push(r);
    }
    println!("All 5 buffer systems solved in {:.2} s wall-clock total (parallel).", t_total.elapsed().as_secs_f64());

    // Reference color scale: calibrated to 2.8x a single 1x ladder band (0.0005 * 2.8 = 0.0014)
    // so separated late-time bands stay vividly visible while stacked fronts blaze white-gold.
    let color_cap = 0.0014_f64;

    let (img_w, img_h) = (1500usize, 860usize);
    let gel_top = 115i32;
    let gel_h = 620i32; // 30 mm -> ~20.7 px/mm
    let lane_w = 88i32; // 2 mm channel drawn clearly at 88 px wide
    let plot_w = 132i32; // companion axial trace (DNA profile + E-field) beside each lane
    let col_stride = 274i32;
    let x_start = 88i32;
    let len_mm = to_mm(CHANNEL_LEN_M);

    let n_frames = results.first().map_or(0, |r| r.times.len());
    for fi in 0..n_frames {
        let time_s = results.first().and_then(|r| r.times.get(fi)).copied().unwrap_or(0.0);
        let time_min = time_s / 60.0;
        let mut c = Canvas::new(img_w, img_h, [15, 19, 28]);

        // Title bar + timestamp.
        c.text(28, 18, 2, "2D BUFFER SYSTEM COMPARISON - 100BP LADDER (2X30MM, 6% PAGE, 60V, 0.2MM PLUG)", [235, 240, 248]);
        c.text(
            28,
            42,
            2,
            &format!("TIME: {time_s:6.0} S ({time_min:5.1} MIN) / {END_TIME_S:.0} S  (FRAME {fi:02}/{})", n_frames.saturating_sub(1)),
            [92, 214, 203],
        );
        c.text(840, 42, 1, "TRACE RIGHT OF EACH LANE: CYAN = DNA FLUORESCENCE, AMBER = LOCAL E-FIELD (0-120V/CM)", [165, 178, 196]);

        // Millimeter ruler along the left edge (0 mm cathode at top -> 30 mm anode at bottom).
        c.text(14, gel_top - 16, 1, "MM (-)", [165, 178, 196]);
        for mm in (0..=30).step_by(2) {
            let y = gel_top + (mm as f64 / len_mm * gel_h as f64).round() as i32;
            c.line(62, y, 74, y, [120, 132, 150]);
            c.text(24, y - 4, 1, &format!("{mm:2}"), [180, 192, 208]);
        }
        c.text(14, gel_top + gel_h + 10, 1, "ANODE (+)", [165, 178, 196]);

        for (ci, (case, res)) in cases.iter().zip(&results).enumerate() {
            let prof = extract_profiles(res, case.ions.len(), fi);
            let x0 = x_start + ci as i32 * col_stride;
            let header_col = if case.discontinuous { [248, 210, 96] } else { [145, 215, 235] };
            c.text_centered(x0 + (lane_w + plot_w) / 2, 72, 2, case.short_title, header_col);
            c.text_centered(x0 + (lane_w + plot_w) / 2, 92, 1, case.subtitle, [175, 186, 200]);

            // Draw the 2 mm × 30 mm 2D gel lane (vertical top-to-bottom).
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
            // Subtle well marker at x = 1.5 mm; dashed running-buffer -> resolving-gel boundary at x = 2.0 mm on discontinuous lanes.
            let y_well = gel_top + (to_mm(WELL_X_M) / len_mm * gel_h as f64).round() as i32;
            c.line(x0 - 4, y_well, x0, y_well, [210, 100, 100]);
            if case.discontinuous {
                let y_sr = gel_top + (to_mm(GEL_START_X_M) / len_mm * gel_h as f64).round() as i32;
                let mut dx = 0;
                while dx < lane_w {
                    c.line(x0 + dx, y_sr, (x0 + dx + 4).min(x0 + lane_w), y_sr, [150, 128, 70]);
                    dx += 8;
                }
            }
            c.rect_outline(x0, gel_top, lane_w, gel_h, [75, 88, 108]);

            // Companion trace box: DNA axial fluorescence (cyan) + local E-field (amber, 0..120 V/cm).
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

            // Live band labels (100, 200, 300, 500*, 1000*, 1517 bp) for bands still inside the 30 mm gel.
            if fi >= 1 {
                let label_bands: [(usize, &str); 6] = [(0, "100"), (1, "200"), (2, "300"), (4, "500*"), (9, "1000*"), (11, "1517")];
                let mut last_ly = -1000i32;
                for &(bi, tag) in label_bands.iter().rev() {
                    if let Some(sp) = res.species.get(case.ions.len() + bi)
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

            // Live per-lane readouts under the gel: 500 bp & 1000 bp width σ, compression σ0/σ, pH, ΔT.
            let n_ions = case.ions.len();
            let (s500, comp500) = res.species.get(n_ions + 4).map_or((to_mm(WELL_SIGMA_M), 1.0), |sp| {
                let s0 = sp.spread_history.first().map_or(WELL_SIGMA_M, |s| s[0]);
                let sf = sp.spread_history.get(fi).map_or(s0, |s| s[0]);
                (to_mm(sf), if sf > 1e-9 { s0 / sf } else { 1.0 })
            });
            let (s1000, comp1000) = res.species.get(n_ions + 9).map_or((to_mm(WELL_SIGMA_M), 1.0), |sp| {
                let s0 = sp.spread_history.first().map_or(WELL_SIGMA_M, |s| s[0]);
                let sf = sp.spread_history.get(fi).map_or(s0, |s| s[0]);
                (to_mm(sf), if sf > 1e-9 { s0 / sf } else { 1.0 })
            });
            let ph_min = prof.ph.iter().copied().fold(f64::INFINITY, f64::min);
            let ph_max = prof.ph.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e_max = prof.e_v_cm.iter().copied().fold(0.0_f64, f64::max);
            let dt_k = res.max_temperature_rise;
            let y_info = gel_top + gel_h + 14;
            let comp_col = if comp500 > 1.5 { [108, 230, 145] } else { [185, 196, 212] };
            c.text(x0, y_info, 1, &format!("500BP SIGMA: {s500:.2}MM ({comp500:.1}X)"), comp_col);
            c.text(x0, y_info + 14, 1, &format!("1000BP SIGMA:{s1000:.2}MM ({comp1000:.1}X)"), comp_col);
            c.text(x0, y_info + 28, 1, &format!("PH:{ph_min:.1}-{ph_max:.1} E:{e_max:.0}V/CM DT:+{dt_k:.1}C"), [165, 178, 196]);
            if fi == n_frames - 1 {
                c.text(x0, y_info + 44, 1, &format!("MIN R_S: {:.2}", res.min_resolution.unwrap_or(0.0)), header_col);
            }
        }

        // Colorbar legend at bottom.
        let cb_x = 88;
        let cb_y = img_h as i32 - 34;
        c.text(cb_x, cb_y + 2, 1, "DNA INTENSITY:", [175, 186, 200]);
        for i in 0..160 {
            let col = gel_color(i as f64 / 159.0);
            c.rect(cb_x + 92 + i, cb_y, 1, 12, col);
        }
        c.rect_outline(cb_x + 92, cb_y, 160, 12, [90, 102, 120]);
        c.text(cb_x + 262, cb_y + 2, 1, "0 -> 2.8X SINGLE BAND | RED: 0.2MM PLUG (1.5MM) | DASHED: GEL START (2MM) | 100-1517BP", [165, 178, 196]);

        let file = out_dir.join(format!("frame_{fi:05}.png"));
        c.write_png(&file)?;
    }
    println!("Wrote {n_frames} PNG frames to {}", out_dir.display());
    Ok(())
}
