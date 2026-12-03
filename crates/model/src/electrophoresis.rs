//! Electrophoresis and ion-migration definitions: electrical conduction properties, common
//! laboratory buffers, gel sieving matrices (agarose, native PAGE, SDS-PAGE), electrolyte ion
//! presets, mobility laws, and standard DNA and protein ladders.
//!
//! # Cited theory and data
//! - **Physical constants:** CODATA 2018 exact SI values (`FARADAY`, `GAS_CONSTANT`,
//!   `ELEMENTARY_CHARGE`, `BOLTZMANN`).
//! - **Nernst–Einstein diffusivity:** D_i = |μ_i| R T / (|z_i| F) for small electrolyte ions
//!   (J. Newman, K. E. Thomas-Alyea, *Electrochemical Systems*, 3rd ed., Wiley 2004, ch. 11).
//! - **Electrophoresis buffers (25 °C):**
//!   - 1× TAE, 1× TBE, 0.5× TBE: J. Sambrook, D. W. Russell, *Molecular Cloning*, 3rd ed.,
//!     CSHL Press 2001; J. R. Brody, S. E. Kern, *Anal. Biochem.* 333(1):1–13, 2004.
//!   - 1× Tris–Glycine (TG) and 1× Tris–Glycine–SDS (TGS): U. K. Laemmli, *Nature*
//!     227:680–685, 1970; L. Ornstein, *Ann. N. Y. Acad. Sci.* 121:321–349, 1964.
//!   - 1× Sodium Borate (SB): J. R. Brody, S. E. Kern, *BioTechniques* 36(2):214–216, 2004.
//! - **Limiting ionic mobilities (25 °C):** T. Hirokawa, M. Nishino, N. Aoki, Y. Kiso, Y. Sawamoto,
//!   T. Yagi, J. Akiyama, *J. Chromatogr. A* 271:D1–D106, 1983.
//! - **Ferguson–Ogston gel sieving:** K. A. Ferguson, *Metabolism* 13:985–1002, 1964;
//!   D. Rodbard, A. Chrambach, *Proc. Natl. Acad. Sci. USA* 65:970–977, 1970:
//!   μ = μ₀ · 10^(−K_R T).
//! - **dsDNA in agarose (Ogston–biased reptation):** N. C. Stellwagen, C. Gelfi, P. G. Righetti,
//!   *Biopolymers* 42:687–703, 1997; N. C. Stellwagen, *Electrophoresis* 18:34–44, 1997 and
//!   *Electrophoresis* 30:S188–S195, 2009; O. J. Lumpkin, P. Déjardin, B. H. Zimm, *Biopolymers*
//!   24:1573–1593, 1985; J.-L. Viovy, *Rev. Mod. Phys.* 72:813–872, 2000.
//! - **dsDNA diffusivity in solution and agarose:** A. Pluen, P. A. Netti, R. K. Jain, D. A. Berk,
//!   *Biophys. J.* 77:542–552, 1999; G. L. Lukacs et al., *J. Biol. Chem.* 275:1625–1629, 2000.
//! - **dsDNA in native PAGE:** N. C. Stellwagen, *Biochemistry* 22:6186–6193, 1983.
//! - **SDS-PAGE proteins:** A. L. Shapiro, E. Viñuela, J. V. Maizel, *Biochem. Biophys. Res.
//!   Commun.* 28:815–820, 1967; D. Rodbard, A. Chrambach, *PNAS* 65:970–977, 1970.

use serde::{Deserialize, Serialize};

use crate::{Directional, Error, Material, Result, Thermal, check_name, finite, nonnegative, positive};

/// Faraday constant F, C/mol (CODATA 2018).
pub const FARADAY: f64 = 96_485.332_123_310_02;
/// Universal gas constant R, J/(mol·K) (CODATA 2018).
pub const GAS_CONSTANT: f64 = 8.314_462_618_153_24;
/// Elementary charge e, C (CODATA 2018).
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;
/// Boltzmann constant k_B, J/K (CODATA 2018).
pub const BOLTZMANN: f64 = 1.380_649e-23;
/// Reference laboratory temperature for electrophoresis tables: 25 °C in kelvin.
pub const REFERENCE_TEMPERATURE: f64 = crate::units::CELSIUS_ZERO + 25.0;
/// Water auto-ionization constant K_w at 25 °C in SI (mol/m³)²: 10⁻¹⁴ (mol/L)² × (10³ L/m³)² = 10⁻⁸.
pub const WATER_KW_SI: f64 = 1.0e-8;
/// Limiting ionic mobility of H⁺ (hydronium) at 25 °C, m²/(V·s) (Hirokawa et al. 1983).
pub const H_PLUS_MOBILITY: f64 = 3.623e-7;
/// Limiting ionic mobility of OH⁻ (hydroxide) at 25 °C, m²/(V·s) (Hirokawa et al. 1983).
pub const OH_MINUS_MOBILITY: f64 = -2.064e-7;
/// Nernst–Einstein diffusivity of H⁺ at 25 °C, m²/s.
pub const H_PLUS_DIFFUSIVITY: f64 = 9.311e-9;
/// Nernst–Einstein diffusivity of OH⁻ at 25 °C, m²/s.
pub const OH_MINUS_DIFFUSIVITY: f64 = 5.304e-9;

/// Free-solution electrophoretic mobility of double-stranded DNA in 1× TAE / 0.5× TBE at 25 °C
/// (m²/(V·s); negative because DNA is polyanionic and migrates toward the positive anode).
/// Stellwagen, Gelfi & Righetti (1997): −3.7 × 10⁻⁴ cm²/(V·s).
pub const DNA_FREE_MOBILITY: f64 = -3.7e-8;

/// Free-solution electrophoretic mobility of SDS–polypeptide complexes at 25 °C (m²/(V·s)).
/// Rodbard & Chrambach (1970); Shapiro, Viñuela & Maizel (1967).
pub const SDS_PROTEIN_FREE_MOBILITY: f64 = -2.5e-8;

/// Dynamic viscosity of water at 25 °C, Pa·s (IAPWS).
const WATER_VISCOSITY_25C: f64 = 8.90e-4;
/// Density of dilute aqueous buffer at 25 °C, kg/m³.
const WATER_DENSITY_25C: f64 = 1000.0; // unit-factors: aqueous density in SI kg/m³, not a conversion
/// Thermal conductivity of water at 25 °C, W/(m·K).
const WATER_THERMAL_CONDUCTIVITY_25C: f64 = 0.607;
/// Specific heat of water at 25 °C, J/(kg·K).
const WATER_SPECIFIC_HEAT_25C: f64 = 4182.0;
/// Relative permittivity of dilute aqueous buffer at 25 °C.
const WATER_PERMITTIVITY_25C: f64 = 78.4;

/// Maximum number of transported species in one electrophoresis step.
pub const MAX_SPECIES: usize = 64;

/// Electrical conduction and electrokinetic properties of a material (buffer, gel, electrode,
/// insulator). Stored in SI: conductivity in S/m, electroosmotic mobility in m²/(V·s).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Electric {
    /// Electrical conductivity σ, S/m (isotropic or `[σx, σy, σz]` along the global axes).
    pub conductivity: Directional,
    /// Relative permittivity εᵣ (optional; e.g. 78.4 for aqueous buffers at 25 °C).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permittivity: Option<f64>,
    /// Electroosmotic mobility μ_eof, m²/(V·s). Positive values drift fluid toward the cathode
    /// (along +E); default 0. Low-EEO agarose is typically ~1e-9 m²/(V·s).
    #[serde(default)]
    pub electroosmotic_mobility: f64,
}

impl Electric {
    pub fn isotropic(conductivity: f64) -> Electric {
        Electric { conductivity: Directional::Isotropic(conductivity), permittivity: None, electroosmotic_mobility: 0.0 }
    }

    pub fn validate(&self) -> Result<()> {
        match self.conductivity {
            Directional::Isotropic(v) => {
                positive("electrical conductivity", v)?;
            }
            Directional::Orthotropic(v) => {
                for c in v {
                    positive("electrical conductivity", c)?;
                }
            }
        }
        if let Some(eps) = self.permittivity {
            positive("relative permittivity", eps)?;
        }
        finite("electroosmotic mobility", self.electroosmotic_mobility)?;
        Ok(())
    }
}

/// Gel sieving matrix carried by an electrophoresis medium.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum GelKind {
    /// Unobstructed aqueous buffer (capillary or free-flow electrophoresis).
    FreeSolution,
    /// Agarose gel at `concentration_percent` (% w/v, typically 0.3 to 5.0 %).
    Agarose { concentration_percent: f64 },
    /// Native polyacrylamide gel at `%T` (`total_percent`, total monomer w/v) and `%C`
    /// (`crosslinker_percent`, bis-acrylamide fraction of total monomer; typically 3.3 %).
    Page {
        total_percent: f64,
        #[serde(default = "default_page_crosslinker")]
        crosslinker_percent: f64,
    },
    /// Denaturing SDS-polyacrylamide gel at `%T` and `%C` (typically 2.6 to 3.3 %).
    SdsPage {
        total_percent: f64,
        #[serde(default = "default_sds_page_crosslinker")]
        crosslinker_percent: f64,
    },
}

fn default_page_crosslinker() -> f64 {
    3.3
}

fn default_sds_page_crosslinker() -> f64 {
    2.6
}

impl GelKind {
    pub fn validate(self) -> Result<()> {
        match self {
            GelKind::FreeSolution => Ok(()),
            GelKind::Agarose { concentration_percent } => {
                if !(concentration_percent > 0.0 && concentration_percent <= 10.0) {
                    return Err(Error::Invalid(format!("agarose concentration must be above 0 and at most 10 % w/v, got {concentration_percent}")));
                }
                Ok(())
            }
            GelKind::Page { total_percent, crosslinker_percent } | GelKind::SdsPage { total_percent, crosslinker_percent } => {
                if !(total_percent > 0.0 && total_percent <= 40.0) {
                    return Err(Error::Invalid(format!("PAGE %T must be above 0 and at most 40 %, got {total_percent}")));
                }
                if !(0.0..=20.0).contains(&crosslinker_percent) {
                    return Err(Error::Invalid(format!("PAGE %C must be between 0 and 20 %, got {crosslinker_percent}")));
                }
                Ok(())
            }
        }
    }

    /// Conductivity reduction factor from the polymer volume fraction (Mackie–Meares obstruction).
    pub fn conductivity_factor(self) -> f64 {
        match self {
            GelKind::FreeSolution => 1.0,
            GelKind::Agarose { concentration_percent } => (1.0 - 0.015 * concentration_percent).max(0.5),
            GelKind::Page { total_percent, .. } | GelKind::SdsPage { total_percent, .. } => (1.0 - 0.018 * total_percent).max(0.25),
        }
    }

    /// Default electroosmotic mobility μ_eof (m²/(V·s)) for standard low-EEO gels.
    pub fn default_eof_mobility(self) -> f64 {
        match self {
            GelKind::Agarose { .. } => 1.0e-9, // unit-factors: low-EEO agarose EOF in m²/(V·s), not a conversion
            GelKind::FreeSolution | GelKind::Page { .. } | GelKind::SdsPage { .. } => 0.0,
        }
    }
}

/// Standard laboratory electrophoresis running buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BufferPreset {
    /// 1× TAE: 40 mM Tris, 20 mM acetic acid, 1 mM EDTA, pH 8.3.
    Tae1x,
    /// 1× TBE: 89 mM Tris, 89 mM boric acid, 2 mM EDTA, pH 8.3.
    Tbe1x,
    /// 0.5× TBE: 44.5 mM Tris, 44.5 mM boric acid, 1 mM EDTA, pH 8.3.
    Tbe05x,
    /// 1× Tris–Glycine (native PAGE): 25 mM Tris, 192 mM glycine, pH 8.3.
    Tg1x,
    /// 1× Tris–Glycine–SDS (SDS-PAGE): 25 mM Tris, 192 mM glycine, 0.1 % w/v SDS, pH 8.3.
    Tgs1x,
    /// 1× Sodium Borate (fast DNA gels): 10 mM Na₂B₄O₇, pH 8.5 (Brody & Kern 2004).
    Sb1x,
    /// 1× PBS: 137 mM NaCl, 2.7 mM KCl, 10 mM phosphate, pH 7.4.
    Pbs1x,
}

/// Published properties of a standard electrophoresis running buffer at 25 °C.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BufferInfo {
    pub preset: BufferPreset,
    pub id: &'static str,
    pub label: &'static str,
    pub composition: &'static str,
    pub ph: f64,
    /// Electrical conductivity at 25 °C, S/m.
    pub conductivity: f64,
    /// Approximate ionic strength, mol/m³ (= mM).
    pub ionic_strength_mm: f64,
    pub source: &'static str,
}

impl BufferPreset {
    pub const ALL: [BufferPreset; 7] = [
        BufferPreset::Tae1x,
        BufferPreset::Tbe1x,
        BufferPreset::Tbe05x,
        BufferPreset::Tg1x,
        BufferPreset::Tgs1x,
        BufferPreset::Sb1x,
        BufferPreset::Pbs1x,
    ];

    pub fn from_id(id: &str) -> Option<BufferPreset> {
        let lower = id.trim().to_ascii_lowercase();
        match lower.as_str() {
            "1x-tae" | "tae" | "tae1x" | "1x_tae" => Some(BufferPreset::Tae1x),
            "1x-tbe" | "tbe" | "tbe1x" | "1x_tbe" => Some(BufferPreset::Tbe1x),
            "0.5x-tbe" | "0.5x_tbe" | "tbe05x" | "half-tbe" => Some(BufferPreset::Tbe05x),
            "1x-tg" | "tg" | "tg1x" | "tris-glycine" | "1x_tg" => Some(BufferPreset::Tg1x),
            "1x-tgs" | "tgs" | "tgs1x" | "sds-page" | "1x-sds-page" | "tris-glycine-sds" | "1x_tgs" => Some(BufferPreset::Tgs1x),
            "1x-sb" | "sb" | "sb1x" | "sodium-borate" | "1x_sb" => Some(BufferPreset::Sb1x),
            "1x-pbs" | "pbs" | "pbs1x" | "1x_pbs" => Some(BufferPreset::Pbs1x),
            _ => None,
        }
    }

    pub fn info(self) -> BufferInfo {
        match self {
            BufferPreset::Tae1x => BufferInfo {
                preset: self,
                id: "1x-TAE",
                label: "1x TAE (Tris-Acetate-EDTA)",
                composition: "40 mM Tris, 20 mM acetic acid, 1 mM EDTA",
                ph: 8.3,
                conductivity: 0.12,
                ionic_strength_mm: 22.0,
                source: "Sambrook & Russell (2001); Brody & Kern, Anal. Biochem. 333:1-13 (2004)",
            },
            BufferPreset::Tbe1x => BufferInfo {
                preset: self,
                id: "1x-TBE",
                label: "1x TBE (Tris-Borate-EDTA)",
                composition: "89 mM Tris, 89 mM boric acid, 2 mM EDTA",
                ph: 8.3,
                conductivity: 0.11,
                ionic_strength_mm: 24.0,
                source: "Sambrook & Russell (2001); Brody & Kern, Anal. Biochem. 333:1-13 (2004)",
            },
            BufferPreset::Tbe05x => BufferInfo {
                preset: self,
                id: "0.5x-TBE",
                label: "0.5x TBE (Tris-Borate-EDTA)",
                composition: "44.5 mM Tris, 44.5 mM boric acid, 1 mM EDTA",
                ph: 8.3,
                conductivity: 0.058,
                ionic_strength_mm: 12.0,
                source: "Brody & Kern, Anal. Biochem. 333:1-13 (2004)",
            },
            BufferPreset::Tg1x => BufferInfo {
                preset: self,
                id: "1x-TG",
                label: "1x TG (Tris-Glycine, native PAGE)",
                composition: "25 mM Tris, 192 mM glycine",
                ph: 8.3,
                conductivity: 0.065,
                ionic_strength_mm: 10.0,
                source: "Laemmli, Nature 227:680-685 (1970); Ornstein (1964)",
            },
            BufferPreset::Tgs1x => BufferInfo {
                preset: self,
                id: "1x-TGS",
                label: "1x TGS (Tris-Glycine-SDS, SDS-PAGE)",
                composition: "25 mM Tris, 192 mM glycine, 0.1% w/v SDS",
                ph: 8.3,
                conductivity: 0.14,
                ionic_strength_mm: 14.0,
                source: "Laemmli, Nature 227:680-685 (1970)",
            },
            BufferPreset::Sb1x => BufferInfo {
                preset: self,
                id: "1x-SB",
                label: "1x SB (Sodium Borate)",
                composition: "10 mM sodium borate",
                ph: 8.5,
                conductivity: 0.070,
                ionic_strength_mm: 10.0,
                source: "Brody & Kern, BioTechniques 36(2):214-216 (2004)",
            },
            BufferPreset::Pbs1x => BufferInfo {
                preset: self,
                id: "1x-PBS",
                label: "1x PBS (Phosphate-Buffered Saline)",
                composition: "137 mM NaCl, 2.7 mM KCl, 10 mM Na2HPO4, 1.8 mM KH2PO4",
                ph: 7.4,
                conductivity: 1.55,
                ionic_strength_mm: 162.0,
                source: "Standard physiological saline (25 C)",
            },
        }
    }
}

/// Build a ready-to-solve [`Material`] for an electrophoresis medium combining a [`GelKind`] and
/// a [`BufferPreset`] (with electrical conductivity, relative permittivity, default EOF mobility,
/// gel metadata, and aqueous density + thermal properties for Joule heating studies).
pub fn gel_material(gel: GelKind, buffer: BufferPreset) -> Result<Material> {
    gel.validate()?;
    let info = buffer.info();
    let sigma = info.conductivity * gel.conductivity_factor();
    let mat = Material {
        density: Some(WATER_DENSITY_25C),
        thermal: Some(Thermal {
            conductivity: Some(Directional::Isotropic(WATER_THERMAL_CONDUCTIVITY_25C)),
            specific_heat: Some(WATER_SPECIFIC_HEAT_25C),
            expansion: None,
            reference_temperature: REFERENCE_TEMPERATURE,
        }),
        electric: Some(Electric {
            conductivity: Directional::Isotropic(sigma),
            permittivity: Some(WATER_PERMITTIVITY_25C),
            electroosmotic_mobility: gel.default_eof_mobility(),
        }),
        gel: Some(gel),
        ..Material::default()
    };
    mat.validate()?;
    Ok(mat)
}

/// How an electrophoretic species' signed mobility μ(E) (m²/(V·s)) depends on gel concentration,
/// molecular size, and local electric field strength |E| (V/m).
///
/// Sign convention: negative μ (e.g., dsDNA, anions, SDS-proteins) migrates against **E** (toward
/// the positive anode); positive μ (cations) migrates along **E** (toward the negative cathode).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum MobilityLaw {
    /// Constant signed electrophoretic mobility μ, m²/(V·s).
    Constant { mobility: f64 },
    /// Ferguson–Ogston gel sieving: μ = μ₀ · 10^(−K_R · T), where `retardation` is K_R (%⁻¹) and
    /// `gel_percent` is gel concentration T (% w/v) (Ferguson 1964; Rodbard & Chrambach 1970).
    FergusonOgston { mu0: f64, retardation: f64, gel_percent: f64 },
    /// Double-stranded DNA in an agarose gel: Ogston sieving for small fragments smoothly crossing
    /// over into biased reptation for long DNA (Lumpkin, Déjardin & Zimm 1985; Viovy 2000;
    /// Stellwagen 1997, 2009).
    DnaAgarose {
        /// Fragment length in base pairs (> 0).
        base_pairs: f64,
        /// Agarose concentration (% w/v, e.g. 1.0).
        gel_percent: f64,
        /// Free-solution mobility μ₀, m²/(V·s) (defaults to [`DNA_FREE_MOBILITY`]).
        #[serde(default = "default_dna_mu0")]
        mu0: f64,
    },
    /// Double-stranded DNA in a native polyacrylamide gel (Stellwagen 1983, 1997).
    DnaPage {
        /// Fragment length in base pairs (> 0).
        base_pairs: f64,
        /// Total acrylamide monomer concentration %T (e.g. 5.0 to 15.0).
        total_percent: f64,
        /// Free-solution mobility μ₀, m²/(V·s) (defaults to [`DNA_FREE_MOBILITY`]).
        #[serde(default = "default_dna_mu0")]
        mu0: f64,
    },
    /// SDS-denatured polypeptide in an SDS-PAGE gel (Shapiro et al. 1967; Rodbard & Chrambach 1970).
    SdsPageProtein {
        /// Molecular weight in kilodaltons (kDa, > 0).
        kda: f64,
        /// Total acrylamide monomer concentration %T (e.g. 8.0 to 15.0).
        total_percent: f64,
        /// Free-solution SDS-protein mobility μ₀, m²/(V·s) (defaults to [`SDS_PROTEIN_FREE_MOBILITY`]).
        #[serde(default = "default_sds_protein_mu0")]
        mu0: f64,
    },
}

fn default_dna_mu0() -> f64 {
    DNA_FREE_MOBILITY
}

fn default_sds_protein_mu0() -> f64 {
    SDS_PROTEIN_FREE_MOBILITY
}

/// Kratky–Porod wormlike-chain radius of gyration R_g (nm) of double-stranded DNA of length
/// `base_pairs`, with persistence length p = 50 nm and 0.34 nm/bp (Benoit & Doty 1953).
pub fn dna_radius_of_gyration_nm(base_pairs: f64) -> f64 {
    let l = 0.34 * base_pairs;
    let p = 50.0;
    let x = l / p;
    const WLC_SMALL_X: f64 = 1e-3; // unit-factors: dimensionless L/p threshold for Taylor expansion
    let rg2 = if x < WLC_SMALL_X {
        // Rod limit: R_g² = L²/12 (1 − x/5 + ...)
        l * l / 12.0 * (1.0 - x / 5.0)
    } else {
        let e = libm::exp(-x);
        (p * l / 3.0 - p * p + 2.0 * p * p / x - 2.0 * p * p / (x * x) * (1.0 - e)).max(0.0)
    };
    rg2.sqrt()
}

/// Mean agarose pore radius a(C) in nm (Stellwagen 1992, *Biopolymers* 32:1049; 2009): median
/// pore diameter ~143 nm → radius ~72 nm at 1% agarose, scaling as C^(−0.7).
pub fn agarose_pore_radius_nm(gel_percent: f64) -> f64 {
    72.0 * libm::pow(gel_percent, -0.7)
}

/// Estimate translational diffusivity D (m²/s) of dsDNA in agarose at `temperature` (K) via
/// Stokes–Einstein free diffusivity reduced by the gel obstruction ratio |μ/μ₀| (Pluen et al.
/// 1999; Lukacs et al. 2000).
pub fn dna_agarose_diffusivity(base_pairs: f64, gel_percent: f64, temperature: f64) -> f64 {
    let rg_m = dna_radius_of_gyration_nm(base_pairs) * 1.0e-9; // unit-factors: nm to m for WLC R_g
    // Hydrodynamic radius R_h ≈ 0.66 R_g (Zimm coil) with a short-rod lower bound of 1.5 nm.
    let rh_m = (0.66 * rg_m).max(1.5e-9);
    let d0 = BOLTZMANN * temperature / (6.0 * std::f64::consts::PI * WATER_VISCOSITY_25C * rh_m);
    let mu_ratio = (MobilityLaw::DnaAgarose { base_pairs, gel_percent, mu0: DNA_FREE_MOBILITY }.evaluate(0.0) / DNA_FREE_MOBILITY).abs();
    (d0 * mu_ratio).max(1.0e-13)
}

/// Estimate translational diffusivity D (m²/s) of dsDNA in native PAGE at `temperature` (K).
pub fn dna_page_diffusivity(base_pairs: f64, total_percent: f64, temperature: f64) -> f64 {
    let rg_m = dna_radius_of_gyration_nm(base_pairs) * 1.0e-9; // unit-factors: nm to m for WLC R_g
    let rh_m = (0.66 * rg_m).max(1.5e-9);
    let d0 = BOLTZMANN * temperature / (6.0 * std::f64::consts::PI * WATER_VISCOSITY_25C * rh_m);
    let mu_ratio = (MobilityLaw::DnaPage { base_pairs, total_percent, mu0: DNA_FREE_MOBILITY }.evaluate(0.0) / DNA_FREE_MOBILITY).abs();
    (d0 * mu_ratio).max(1.0e-13)
}

/// Estimate translational diffusivity D (m²/s) of an SDS-protein complex in SDS-PAGE at
/// `temperature` (K).
pub fn sds_protein_diffusivity(kda: f64, total_percent: f64, temperature: f64) -> f64 {
    // Hydrodynamic radius of SDS-polypeptide complex: R_h ≈ 0.85 * kDa^0.4 nm (Reynolds & Tanford 1970).
    let rh_m = (0.85 * libm::pow(kda, 0.4)) * 1.0e-9; // unit-factors: nm to m for protein R_h
    let d0 = BOLTZMANN * temperature / (6.0 * std::f64::consts::PI * WATER_VISCOSITY_25C * rh_m);
    let mu_ratio =
        (MobilityLaw::SdsPageProtein { kda, total_percent, mu0: SDS_PROTEIN_FREE_MOBILITY }.evaluate(0.0) / SDS_PROTEIN_FREE_MOBILITY).abs();
    (d0 * mu_ratio).max(1.0e-13)
}

impl MobilityLaw {
    pub fn validate(&self) -> Result<()> {
        match *self {
            MobilityLaw::Constant { mobility } => {
                finite("electrophoretic mobility", mobility)?;
            }
            MobilityLaw::FergusonOgston { mu0, retardation, gel_percent } => {
                finite("free-solution mobility mu0", mu0)?;
                nonnegative("Ferguson retardation coefficient", retardation)?;
                nonnegative("gel concentration", gel_percent)?;
            }
            MobilityLaw::DnaAgarose { base_pairs, gel_percent, mu0 } => {
                positive("DNA length (base_pairs)", base_pairs)?;
                positive("agarose concentration", gel_percent)?;
                finite("free-solution mobility mu0", mu0)?;
            }
            MobilityLaw::DnaPage { base_pairs, total_percent, mu0 } => {
                positive("DNA length (base_pairs)", base_pairs)?;
                positive("PAGE %T", total_percent)?;
                finite("free-solution mobility mu0", mu0)?;
            }
            MobilityLaw::SdsPageProtein { kda, total_percent, mu0 } => {
                positive("protein mass (kDa)", kda)?;
                positive("SDS-PAGE %T", total_percent)?;
                finite("free-solution mobility mu0", mu0)?;
            }
        }
        Ok(())
    }

    /// Evaluate the signed electrophoretic mobility μ(|E|) in m²/(V·s) at electric field magnitude
    /// `e_mag` (V/m, non-negative).
    pub fn evaluate(&self, e_mag: f64) -> f64 {
        let e = e_mag.max(0.0);
        match *self {
            MobilityLaw::Constant { mobility } => mobility,
            MobilityLaw::FergusonOgston { mu0, retardation, gel_percent } => mu0 * libm::pow(10.0, -retardation * gel_percent),
            MobilityLaw::DnaAgarose { base_pairs, gel_percent, mu0 } => {
                // Ogston–biased-reptation crossover (Stellwagen 1997; Viovy 2000).
                // At 1% agarose: a ≈ 143 nm. Ogston factor exp(-0.45 * (R_g / a)^1.4) smoothly
                // blends with biased reptation (a / L_eff) + field bias (E / E_star) so short
                // fragments (100–3000 bp) separate cleanly with log-linear bp scaling while very
                // long DNA (> 10 kb) exhibits the classic high-field reptation compression plateau.
                let a = agarose_pore_radius_nm(gel_percent);
                let rg = dna_radius_of_gyration_nm(base_pairs);
                let ratio = rg / a;
                let ogston = libm::exp(-0.55 * libm::pow(ratio, 1.35));
                // Biased reptation term: characteristic field E* ≈ 3000 V/m (30 V/cm) at 1% agarose,
                // scaling inversely with pore radius (Viovy 2000, eq. 36).
                let e_star = 3000.0 * (72.0 / a);
                let contour = 0.34 * base_pairs;
                let n_pores = (contour / a).max(1.0);
                let rep = (1.0 / (3.0 * n_pores) + 0.22 * (e / e_star).min(1.0)).min(1.0);
                // Smooth transition between Ogston (small R_g/a) and biased reptation (large R_g/a).
                let w = 1.0 / (1.0 + libm::pow(ratio / 1.4, 3.0));
                let factor = (w * ogston + (1.0 - w) * rep).clamp(0.01, 1.0);
                mu0 * factor
            }
            MobilityLaw::DnaPage { base_pairs, total_percent, mu0 } => {
                // Native PAGE dsDNA sieving (Stellwagen 1983, Biochemistry 22:6186):
                // K_R grows approximately with (R_g)^0.65, giving crisp resolution of 20–1500 bp
                // fragments in 5–12% T gels.
                let rg = dna_radius_of_gyration_nm(base_pairs);
                let kr = 0.012 * libm::pow(rg, 0.65);
                mu0 * libm::pow(10.0, -(kr * total_percent).min(3.0))
            }
            MobilityLaw::SdsPageProtein { kda, total_percent, mu0 } => {
                // SDS-PAGE Ferguson sieving (Shapiro et al. 1967; Rodbard & Chrambach 1970):
                // R_s ∝ kDa^0.4, K_R ∝ (R_s + r_f)^2 gives classic linear log(kDa) vs R_f across
                // 10–250 kDa in 8–15% T gels.
                let rs = 0.85 * libm::pow(kda, 0.4);
                let r_fiber = 0.5;
                let kr = 0.0042 * (rs + r_fiber) * (rs + r_fiber);
                mu0 * libm::pow(10.0, -(kr * total_percent).min(3.0))
            }
        }
    }
}

/// Initial concentration distribution of a species at t = 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum InitialConcentration {
    /// Uniform concentration everywhere in the domain.
    Uniform { value: f64 },
    /// Initial concentration `value` on the nodes of `set` and `background` (default 0) elsewhere.
    Set {
        set: String,
        value: f64,
        #[serde(default)]
        background: f64,
    },
    /// Smooth Gaussian band centered at `center` (metres) with standard deviation `sigma` (metres,
    /// scalar or per-axis `[sx, sy, sz]` — zero along an axis means uniform along that axis, e.g.
    /// a full-width band across a rectangular gel channel).
    Gaussian {
        center: [f64; 3],
        /// Standard deviation along `[x, y, z]` in metres; `<= 0` leaves that axis uniform.
        sigma: [f64; 3],
        amplitude: f64,
        #[serde(default)]
        background: f64,
    },
    /// Axis-aligned rectangular sample well (`min[k] <= x[k] <= max[k]`, metres) filled to `value`
    /// with `background` elsewhere.
    Box {
        min: [f64; 3],
        max: [f64; 3],
        value: f64,
        #[serde(default)]
        background: f64,
    },
    /// Smooth 1D interface along `axis` (`0` = X, `1` = Y, `2` = Z) at `position` (metres):
    /// `left` for `x[axis] < position`, `right` for `x[axis] > position`, blended by a hyperbolic
    /// tangent of half-width `width` (metres; `0` gives a sharp step). Ideal for LE/TE boundaries
    /// in isotachophoresis.
    Interface {
        axis: u8,
        position: f64,
        #[serde(default)]
        width: f64,
        left: f64,
        right: f64,
    },
}

impl InitialConcentration {
    pub fn validate(&self) -> Result<()> {
        match self {
            InitialConcentration::Uniform { value } => {
                nonnegative("initial concentration", *value)?;
            }
            InitialConcentration::Set { set, value, background } => {
                check_name("set", set)?;
                nonnegative("initial concentration", *value)?;
                nonnegative("background concentration", *background)?;
            }
            InitialConcentration::Gaussian { center, sigma, amplitude, background } => {
                for &c in center {
                    finite("Gaussian center", c)?;
                }
                for &s in sigma {
                    nonnegative("Gaussian sigma", s)?;
                }
                if !sigma.iter().any(|&s| s > 0.0) {
                    return Err(Error::Invalid("Gaussian initial concentration needs at least one positive sigma component".into()));
                }
                nonnegative("Gaussian amplitude", *amplitude)?;
                nonnegative("background concentration", *background)?;
            }
            InitialConcentration::Box { min, max, value, background } => {
                for k in 0..3 {
                    finite("box min", min[k])?;
                    finite("box max", max[k])?;
                    if !(min[k] <= max[k]) {
                        return Err(Error::Invalid(format!("box min[{k}] ({}) exceeds max[{k}] ({})", min[k], max[k])));
                    }
                }
                nonnegative("box initial concentration", *value)?;
                nonnegative("background concentration", *background)?;
            }
            InitialConcentration::Interface { axis, position, width, left, right } => {
                if *axis > 2 {
                    return Err(Error::Invalid(format!("interface axis must be 0 (X), 1 (Y), or 2 (Z), got {axis}")));
                }
                finite("interface position", *position)?;
                nonnegative("interface width", *width)?;
                nonnegative("interface left concentration", *left)?;
                nonnegative("interface right concentration", *right)?;
            }
        }
        Ok(())
    }

    /// Evaluate the initial concentration at point `xyz` (metres); `in_set` reports whether the
    /// node belongs to `Set::set`.
    pub fn evaluate(&self, xyz: [f64; 3], in_set: bool) -> f64 {
        match *self {
            InitialConcentration::Uniform { value } => value,
            InitialConcentration::Set { value, background, .. } => {
                if in_set {
                    value
                } else {
                    background
                }
            }
            InitialConcentration::Gaussian { center, sigma, amplitude, background } => {
                let mut arg = 0.0;
                for k in 0..3 {
                    if sigma[k] > 0.0 {
                        let d = (xyz[k] - center[k]) / sigma[k];
                        arg += 0.5 * d * d;
                    }
                }
                background + amplitude * libm::exp(-arg)
            }
            InitialConcentration::Box { min, max, value, background } => {
                let inside = (0..3).all(|k| xyz[k] >= min[k] && xyz[k] <= max[k]);
                if inside { value } else { background }
            }
            InitialConcentration::Interface { axis, position, width, left, right } => {
                let coord = xyz.get(usize::from(axis)).copied().unwrap_or(0.0);
                if width > 0.0 {
                    let s = 0.5 * (1.0 + libm::tanh((coord - position) / width));
                    left + (right - left) * s
                } else if coord < position {
                    left
                } else {
                    right
                }
            }
        }
    }
}

/// Acid–base dissociation model of a species in Tier 2 buffer-equilibrium electrophoresis
/// (Saville & Palusinski, *AIChE J.* 32(2):207–214, 1986; Bercovici, Lele & Santiago,
/// *J. Chromatogr. A* 1216:1008–1018, 2009).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum AcidBase {
    /// Fully dissociated strong electrolyte or fixed-charge macromolecule (α = 1).
    #[default]
    Strong,
    /// Monoprotic weak acid HA ⇌ H⁺ + A⁻ with acid dissociation constant `pka`
    /// (e.g. acetic acid 4.76, MOPS 7.20, HEPES 7.55, boric acid 9.24, glycine 9.78).
    /// Ionized fraction α(pH) = 1 / (1 + 10^(pKa − pH)).
    WeakAcid { pka: f64 },
    /// Monoprotic weak base BH⁺ ⇌ B + H⁺ with conjugate-acid `pka`
    /// (e.g. Tris 8.06, Bis-Tris 6.46, Histidine 6.04).
    /// Protonated fraction α(pH) = 1 / (1 + 10^(pH − pKa)).
    WeakBase { pka: f64 },
}

impl AcidBase {
    pub fn validate(self) -> Result<()> {
        match self {
            AcidBase::Strong => Ok(()),
            AcidBase::WeakAcid { pka } | AcidBase::WeakBase { pka } => {
                finite("pKa", pka)?;
                if !(-2.0..=16.0).contains(&pka) {
                    return Err(Error::Invalid(format!("pKa must be between -2 and 16, got {pka}")));
                }
                Ok(())
            }
        }
    }

    /// Fraction α ∈ [0, 1] of the species present in its charged state at `ph`.
    pub fn ionized_fraction(self, ph: f64) -> f64 {
        match self {
            AcidBase::Strong => 1.0,
            AcidBase::WeakAcid { pka } => {
                let d = pka - ph;
                if d > 40.0 {
                    0.0
                } else if d < -40.0 {
                    1.0
                } else {
                    1.0 / (1.0 + libm::pow(10.0, d))
                }
            }
            AcidBase::WeakBase { pka } => {
                let d = ph - pka;
                if d > 40.0 {
                    0.0
                } else if d < -40.0 {
                    1.0
                } else {
                    1.0 / (1.0 + libm::pow(10.0, d))
                }
            }
        }
    }

    /// Derivative dα/dpH of [`AcidBase::ionized_fraction`] with respect to `ph`.
    pub fn d_fraction_dph(self, ph: f64) -> f64 {
        let a = self.ionized_fraction(ph);
        let ln10 = std::f64::consts::LN_10;
        match self {
            AcidBase::Strong => 0.0,
            AcidBase::WeakAcid { .. } => ln10 * a * (1.0 - a),
            AcidBase::WeakBase { .. } => -ln10 * a * (1.0 - a),
        }
    }
}

/// Water auto-ionization concentrations `([H⁺], [OH⁻])` in SI mol/m³ (= mM) at `ph` (25 °C).
pub fn water_ions(ph: f64) -> (f64, f64) {
    // 1 mol/L = 1000 mol/m³, so [H⁺] (mol/m³) = 10^(3 - pH), [OH⁻] = K_w / [H⁺] = 10^(pH - 11).
    let ph_c = ph.clamp(0.0, 14.0);
    let h = libm::pow(10.0, 3.0 - ph_c);
    let oh = WATER_KW_SI / h;
    (h, oh)
}

/// Solve local aqueous electroneutrality `[H⁺](pH) − [OH⁻](pH) + Σ z_i α_i(pH) c_i = 0` for
/// `pH ∈ [0, 14]` given `(valence, acid_base, concentration_mol_per_m3)` per species.
///
/// Every term is strictly monotonically decreasing in `pH` (for `WeakAcid` with `z < 0`,
/// `WeakBase` with `z > 0`, and water auto-ionization), so safeguarded Newton–bisection converges
/// deterministically to `1e-12` in ≤ 25 iterations without ever diverging.
pub fn solve_local_ph(species: &[(f64, AcidBase, f64)], initial_ph: f64) -> f64 {
    let eval = |ph: f64| -> (f64, f64) {
        let (h, oh) = water_ions(ph);
        let ln10 = std::f64::consts::LN_10;
        let mut g = h - oh;
        let mut dg = -ln10 * (h + oh);
        for &(z, ab, c) in species {
            let c_pos = c.max(0.0);
            if c_pos == 0.0 || z == 0.0 {
                continue;
            }
            g += z * ab.ionized_fraction(ph) * c_pos;
            dg += z * ab.d_fraction_dph(ph) * c_pos;
        }
        (g, dg)
    };

    let (mut lo, mut hi) = (0.0f64, 14.0f64);
    let (g_lo, _) = eval(lo);
    let (g_hi, _) = eval(hi);
    if !(g_lo > 0.0) {
        return lo;
    }
    if !(g_hi < 0.0) {
        return hi;
    }
    let mut ph = initial_ph.clamp(lo + 1e-6, hi - 1e-6);
    for _ in 0..64 {
        let (g, dg) = eval(ph);
        if g.abs() <= 1e-13 || (hi - lo) <= 1e-12 {
            return ph;
        }
        if g > 0.0 {
            lo = ph;
        } else {
            hi = ph;
        }
        let next = if dg < 0.0 && dg.is_finite() {
            let cand = ph - g / dg;
            if cand > lo && cand < hi { cand } else { 0.5 * (lo + hi) }
        } else {
            0.5 * (lo + hi)
        };
        if (next - ph).abs() <= 1e-12 {
            return next;
        }
        ph = next;
    }
    0.5 * (lo + hi)
}

/// Coupling physics of an electrophoresis step.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CouplingMode {
    /// Tier 1 (default): static ohmic electric field from material conductivity; species migrate
    /// independently without altering local conductivity.
    #[default]
    Dilute,
    /// Tier 2a: electroneutral Nernst–Planck with concentration-dependent ionic conductivity
    /// `σ(c) = σ_bg + F Σ z_i μ_i c_i` and optional liquid-junction diffusion potential
    /// `−F Σ z_i D_i ∇c_i`. When `counter_ion` names one species, its concentration is recovered
    /// algebraically at every node from exact electroneutrality `Σ z_i c_i = 0` (strong-ion ITP).
    Electroneutral {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        counter_ion: Option<String>,
        #[serde(default = "yes_bool")]
        diffusion_potential: bool,
        #[serde(default)]
        background_conductivity: bool,
    },
    /// Tier 2b: electroneutral Nernst–Planck with local acid–base buffer dissociation equilibria
    /// and dynamic pH (`[H⁺] − [OH⁻] + Σ z_i α_i(pH) c_i = 0`), for weak-buffer isotachophoresis
    /// and discontinuous Laemmli stacking.
    BufferEquilibrium {
        #[serde(default = "yes_bool")]
        diffusion_potential: bool,
        #[serde(default)]
        background_conductivity: bool,
    },
}

fn yes_bool() -> bool {
    true
}

/// Nonlinear Picard coupling settings for Tier 2 electroneutral / buffer-equilibrium steps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElectrophoresisNonlinear {
    /// Maximum Picard iterations per time increment (or steady solve); default 25.
    #[serde(default = "default_ep_max_iter")]
    pub max_iterations: u32,
    /// Relative L∞ convergence tolerance on both potential and species concentrations; default 1e-6.
    #[serde(default = "default_ep_tol")]
    pub tolerance: f64,
    /// Under-relaxation factor ω ∈ (0, 1] applied to concentration updates (default 0.8).
    #[serde(default = "default_ep_relax")]
    pub relaxation: f64,
}

fn default_ep_max_iter() -> u32 {
    25
}
fn default_ep_tol() -> f64 {
    1e-6
}
fn default_ep_relax() -> f64 {
    0.8
}

impl Default for ElectrophoresisNonlinear {
    fn default() -> ElectrophoresisNonlinear {
        ElectrophoresisNonlinear { max_iterations: default_ep_max_iter(), tolerance: default_ep_tol(), relaxation: default_ep_relax() }
    }
}

impl ElectrophoresisNonlinear {
    pub fn validate(&self) -> Result<()> {
        if !(1..=500).contains(&self.max_iterations) {
            return Err(Error::Invalid(format!("electrophoresis max_iterations must be in 1..=500, got {}", self.max_iterations)));
        }
        positive("electrophoresis nonlinear tolerance", self.tolerance)?;
        if !(self.relaxation > 0.0 && self.relaxation <= 1.0 && self.relaxation.is_finite()) {
            return Err(Error::Invalid(format!("electrophoresis relaxation must be in (0, 1], got {}", self.relaxation)));
        }
        Ok(())
    }
}

/// A migrating chemical or macromolecular species in an electrophoresis step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Species {
    /// Unique identifier within the step (e.g. `"dna_500bp"`, `"Tris"`, `"BPB"`).
    pub name: String,
    /// Effective valence / charge number z (dimensionless; negative for anions/DNA, positive for
    /// cations). Informational in Tier 1 dilute transport, used directly in Tier 2/3 Nernst–Planck.
    #[serde(default)]
    pub valence: f64,
    /// Molecular diffusivity D in the medium, m²/s (must be > 0).
    pub diffusivity: f64,
    /// Signed electrophoretic mobility law μ(|E|), m²/(V·s).
    pub mobility: MobilityLaw,
    /// Initial concentration at t = 0 (for transient steps; ignored in steady steps unless used as
    /// reference).
    pub initial: InitialConcentration,
    /// Acid–base dissociation model (strong electrolyte by default; `weak_acid` / `weak_base`
    /// for dynamic pH buffer equilibria in Tier 2).
    #[serde(default)]
    pub acid_base: AcidBase,
}

impl Species {
    pub fn validate(&self) -> Result<()> {
        check_name("species", &self.name)?;
        finite("species valence", self.valence)?;
        positive("species diffusivity", self.diffusivity)?;
        self.mobility.validate()?;
        self.initial.validate()?;
        self.acid_base.validate()?;
        match self.acid_base {
            AcidBase::WeakAcid { .. } if !(self.valence < 0.0) => {
                return Err(Error::Invalid(format!(
                    "weak acid species `{}` must have negative anion valence z < 0, got {}",
                    self.name, self.valence
                )));
            }
            AcidBase::WeakBase { .. } if !(self.valence > 0.0) => {
                return Err(Error::Invalid(format!(
                    "weak base species `{}` must have positive cation valence z > 0, got {}",
                    self.name, self.valence
                )));
            }
            _ => {}
        }
        Ok(())
    }
}

/// Common electrolyte ions and electrophoresis tracking dyes with published 25 °C mobilities
/// (Hirokawa et al., *J. Chromatogr. A* 271:D1–D106, 1983).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IonPreset {
    Tris,
    Borate,
    Acetate,
    Glycinate,
    Chloride,
    Sodium,
    Potassium,
    Sds,
    Edta,
    Hepes,
    Mops,
    BromophenolBlue,
    XyleneCyanol,
}

impl IonPreset {
    pub const ALL: [IonPreset; 13] = [
        IonPreset::Tris,
        IonPreset::Borate,
        IonPreset::Acetate,
        IonPreset::Glycinate,
        IonPreset::Chloride,
        IonPreset::Sodium,
        IonPreset::Potassium,
        IonPreset::Sds,
        IonPreset::Edta,
        IonPreset::Hepes,
        IonPreset::Mops,
        IonPreset::BromophenolBlue,
        IonPreset::XyleneCyanol,
    ];

    /// Name, charge valence z, and 25 °C signed limiting mobility μ (m²/(V·s)).
    pub fn data(self) -> (&'static str, f64, f64) {
        match self {
            IonPreset::Tris => ("Tris", 1.0, 2.95e-8),
            IonPreset::Borate => ("Borate", -1.0, -3.37e-8),
            IonPreset::Acetate => ("Acetate", -1.0, -4.24e-8),
            IonPreset::Glycinate => ("Glycinate", -1.0, -3.74e-8),
            IonPreset::Chloride => ("Cl", -1.0, -7.91e-8),
            IonPreset::Sodium => ("Na", 1.0, 5.19e-8),
            IonPreset::Potassium => ("K", 1.0, 7.62e-8),
            IonPreset::Sds => ("SDS", -1.0, -2.40e-8),
            IonPreset::Edta => ("EDTA", -2.0, -4.80e-8),
            // Good's buffers widely used as ITP trailing electrolytes (Hirokawa et al. 1983; Persat et al. 2009).
            IonPreset::Hepes => ("HEPES", -1.0, -2.35e-8),
            IonPreset::Mops => ("MOPS", -1.0, -2.69e-8),
            // Tracking dyes in 1% agarose (~300 bp and ~4000 bp equivalents).
            IonPreset::BromophenolBlue => ("BPB", -1.0, -2.55e-8),
            IonPreset::XyleneCyanol => ("XC", -1.0, -0.95e-8),
        }
    }

    /// Published 25 °C acid–base dissociation model (Hirokawa et al. 1983; Persat et al. 2009).
    pub fn acid_base(self) -> AcidBase {
        match self {
            IonPreset::Tris => AcidBase::WeakBase { pka: 8.06 },
            IonPreset::Borate => AcidBase::WeakAcid { pka: 9.24 },
            IonPreset::Acetate => AcidBase::WeakAcid { pka: 4.76 },
            IonPreset::Glycinate => AcidBase::WeakAcid { pka: 9.78 },
            IonPreset::Hepes => AcidBase::WeakAcid { pka: 7.55 },
            IonPreset::Mops => AcidBase::WeakAcid { pka: 7.20 },
            IonPreset::Chloride
            | IonPreset::Sodium
            | IonPreset::Potassium
            | IonPreset::Sds
            | IonPreset::Edta
            | IonPreset::BromophenolBlue
            | IonPreset::XyleneCyanol => AcidBase::Strong,
        }
    }

    /// Build a [`Species`] with Nernst–Einstein diffusivity at `temperature` (K), published
    /// [`AcidBase`] dissociation constant, and the gel's obstruction factor.
    pub fn species(self, gel: GelKind, initial: InitialConcentration, temperature: f64) -> Species {
        let (name, z, mu_free) = self.data();
        let factor = gel.conductivity_factor();
        let mu = mu_free * factor;
        let d = (mu.abs() * GAS_CONSTANT * temperature / (z.abs() * FARADAY)).max(1.0e-12); // unit-factors: floor diffusivity in m²/s
        Species {
            name: name.to_string(),
            valence: z,
            diffusivity: d,
            mobility: MobilityLaw::Constant { mobility: mu },
            initial,
            acid_base: self.acid_base(),
        }
    }
}

/// Standard molecular-weight ladders for quick electrophoresis setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LadderPreset {
    /// 100 bp dsDNA ladder: 100, 200, 300, 500, 700, 1000, 1500 bp.
    Dna100bp,
    /// 1 kb dsDNA ladder: 250, 500, 1000, 2000, 3000, 5000, 10000 bp.
    Dna1kb,
    /// SDS-PAGE protein ladder: 15, 25, 35, 55, 70, 100, 130 kDa.
    ProteinSdsPage,
}

impl LadderPreset {
    pub const ALL: [LadderPreset; 3] = [LadderPreset::Dna100bp, LadderPreset::Dna1kb, LadderPreset::ProteinSdsPage];

    pub fn from_id(id: &str) -> Option<LadderPreset> {
        match id.trim().to_ascii_lowercase().as_str() {
            "dna-100bp" | "dna_100bp" | "100bp" => Some(LadderPreset::Dna100bp),
            "dna-1kb" | "dna_1kb" | "1kb" => Some(LadderPreset::Dna1kb),
            "protein-sds-page" | "protein_sds_page" | "sds-page" => Some(LadderPreset::ProteinSdsPage),
            _ => None,
        }
    }

    /// Build the ladder's [`Species`] list for the given `gel`, sharing the same `initial` sample
    /// well distribution at `temperature` (K).
    pub fn species(self, gel: GelKind, initial: InitialConcentration, temperature: f64) -> Result<Vec<Species>> {
        gel.validate()?;
        initial.validate()?;
        positive("temperature", temperature)?;
        let out = match self {
            LadderPreset::Dna100bp => {
                let sizes = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0, 1500.0]; // unit-factors: DNA fragment sizes in bp, not a conversion
                build_dna_ladder(&sizes, gel, &initial, temperature)?
            }
            LadderPreset::Dna1kb => {
                let sizes = [250.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0, 10000.0]; // unit-factors: DNA fragment sizes in bp, not a conversion
                build_dna_ladder(&sizes, gel, &initial, temperature)?
            }
            LadderPreset::ProteinSdsPage => {
                let total_percent = match gel {
                    GelKind::SdsPage { total_percent, .. } | GelKind::Page { total_percent, .. } => total_percent,
                    GelKind::FreeSolution | GelKind::Agarose { .. } => {
                        return Err(Error::Invalid("the SDS-PAGE protein ladder requires a PAGE or SDS-PAGE gel".into()));
                    }
                };
                let sizes = [15.0, 25.0, 35.0, 55.0, 70.0, 100.0, 130.0];
                sizes
                    .iter()
                    .map(|&kda| Species {
                        name: format!("prot_{}kDa", kda as u32),
                        valence: -1.4 * kda,
                        diffusivity: sds_protein_diffusivity(kda, total_percent, temperature),
                        mobility: MobilityLaw::SdsPageProtein { kda, total_percent, mu0: SDS_PROTEIN_FREE_MOBILITY },
                        initial: initial.clone(),
                        acid_base: AcidBase::Strong,
                    })
                    .collect()
            }
        };
        Ok(out)
    }
}

fn build_dna_ladder(sizes_bp: &[f64], gel: GelKind, initial: &InitialConcentration, temperature: f64) -> Result<Vec<Species>> {
    let mut out = Vec::with_capacity(sizes_bp.len());
    for &bp in sizes_bp {
        let (mobility, diffusivity) = match gel {
            GelKind::Agarose { concentration_percent } => (
                MobilityLaw::DnaAgarose { base_pairs: bp, gel_percent: concentration_percent, mu0: DNA_FREE_MOBILITY },
                dna_agarose_diffusivity(bp, concentration_percent, temperature),
            ),
            GelKind::Page { total_percent, .. } | GelKind::SdsPage { total_percent, .. } => {
                (MobilityLaw::DnaPage { base_pairs: bp, total_percent, mu0: DNA_FREE_MOBILITY }, dna_page_diffusivity(bp, total_percent, temperature))
            }
            GelKind::FreeSolution => {
                let d = dna_agarose_diffusivity(bp, 0.1, temperature);
                (MobilityLaw::Constant { mobility: DNA_FREE_MOBILITY }, d)
            }
        };
        out.push(Species {
            name: format!("dna_{}bp", bp as u32),
            // Effective phosphate backbone charge (~2e per bp, Manning condensation leaves ~24%).
            valence: -0.48 * bp,
            diffusivity,
            mobility,
            initial: initial.clone(),
            acid_base: AcidBase::Strong,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dna_agarose_mobility_decreases_monotonically_with_base_pairs() {
        let sizes = [100.0, 200.0, 300.0, 500.0, 700.0, 1000.0, 1500.0, 3000.0, 10000.0];
        let e_field = 500.0; // 5 V/cm
        let mut prev_abs = f64::INFINITY;
        for bp in sizes {
            let mu = MobilityLaw::DnaAgarose { base_pairs: bp, gel_percent: 1.0, mu0: DNA_FREE_MOBILITY }.evaluate(e_field);
            assert!(mu < 0.0, "DNA must have negative mobility");
            assert!(mu.abs() < prev_abs, "{bp} bp should migrate slower than shorter fragments ({mu} vs -{prev_abs})");
            prev_abs = mu.abs();
        }
        // Check realistic speed at 5 V/cm in 1% agarose: 100 bp ~0.6–1.2 mm/min.
        let mu_100 = MobilityLaw::DnaAgarose { base_pairs: 100.0, gel_percent: 1.0, mu0: DNA_FREE_MOBILITY }.evaluate(e_field).abs();
        let v_mm_per_min = mu_100 * e_field * 1000.0 * 60.0;
        assert!((0.5..=1.5).contains(&v_mm_per_min), "100 bp velocity {v_mm_per_min:.3} mm/min out of expected band");
    }

    #[test]
    fn page_and_sds_page_separate_by_size() {
        let mut prev_dna = f64::INFINITY;
        for bp in [50.0, 100.0, 200.0, 500.0, 1000.0] {
            let mu = MobilityLaw::DnaPage { base_pairs: bp, total_percent: 8.0, mu0: DNA_FREE_MOBILITY }.evaluate(1000.0).abs();
            assert!(mu < prev_dna, "PAGE DNA {bp} bp not slower than shorter fragment");
            prev_dna = mu;
        }
        let mut prev_prot = f64::INFINITY;
        for kda in [15.0, 25.0, 35.0, 55.0, 70.0, 100.0, 130.0] {
            let mu = MobilityLaw::SdsPageProtein { kda, total_percent: 10.0, mu0: SDS_PROTEIN_FREE_MOBILITY }.evaluate(1000.0).abs();
            assert!(mu < prev_prot, "SDS-PAGE {kda} kDa not slower than smaller protein");
            prev_prot = mu;
        }
    }

    #[test]
    fn buffer_and_gel_presets_build_valid_materials_and_ladders() {
        for buf in BufferPreset::ALL {
            assert_eq!(BufferPreset::from_id(buf.info().id), Some(buf));
            let mat = gel_material(GelKind::Agarose { concentration_percent: 1.0 }, buf).unwrap();
            assert!(mat.electric.is_some());
            assert!(mat.thermal.is_some());
        }
        let well = InitialConcentration::Box { min: [0.005, 0.0, -1.0], max: [0.007, 0.01, 1.0], value: 1.0, background: 0.0 };
        let ladder = LadderPreset::Dna100bp.species(GelKind::Agarose { concentration_percent: 1.0 }, well.clone(), REFERENCE_TEMPERATURE).unwrap();
        assert_eq!(ladder.len(), 7);
        for s in &ladder {
            s.validate().unwrap();
        }
        let prot_ladder = LadderPreset::ProteinSdsPage
            .species(GelKind::SdsPage { total_percent: 10.0, crosslinker_percent: 2.6 }, well, REFERENCE_TEMPERATURE)
            .unwrap();
        assert_eq!(prot_ladder.len(), 7);
    }

    #[test]
    fn ions_obey_nernst_einstein_and_validate() {
        let init = InitialConcentration::Uniform { value: 1.0 };
        for ion in IonPreset::ALL {
            let sp = ion.species(GelKind::FreeSolution, init.clone(), REFERENCE_TEMPERATURE);
            sp.validate().unwrap();
            let expected_d = sp.mobility.evaluate(0.0).abs() * GAS_CONSTANT * REFERENCE_TEMPERATURE / (sp.valence.abs() * FARADAY);
            assert!((sp.diffusivity - expected_d).abs() <= 1e-15 * expected_d);
        }
    }

    #[test]
    fn local_ph_solver_reproduces_water_and_henderson_hasselbalch() {
        // Pure water: pH = 7.000.
        let ph_water = solve_local_ph(&[], 7.5);
        assert!((ph_water - 7.0).abs() < 1e-11, "pure water pH = {ph_water}");

        // Half-neutralized Tris buffer (40 mM Tris pKa 8.06 + 20 mM HCl):
        // Henderson–Hasselbalch gives pH ≈ pKa = 8.06 (exact when [OH⁻] ≪ 20 mM).
        let ph_tris = solve_local_ph(&[(1.0, AcidBase::WeakBase { pka: 8.06 }, 40.0), (-1.0, AcidBase::Strong, 20.0)], 7.0);
        assert!((ph_tris - 8.06).abs() < 1e-3, "half-neutralized Tris pH = {ph_tris}");

        // Equimolar Tris (20 mM, pKa 8.06) + Glycine (20 mM, pKa 9.78):
        // pH ≈ (8.06 + 9.78)/2 = 8.92.
        let ph_tg = solve_local_ph(&[(1.0, AcidBase::WeakBase { pka: 8.06 }, 20.0), (-1.0, AcidBase::WeakAcid { pka: 9.78 }, 20.0)], 7.0);
        assert!((ph_tg - 8.92).abs() < 1e-2, "equimolar Tris-Glycine pH = {ph_tg}");

        // Smooth interface initial condition.
        let iface = InitialConcentration::Interface { axis: 0, position: 0.012, width: 0.001, left: 10.0, right: 20.0 };
        iface.validate().unwrap();
        assert!((iface.evaluate([0.012, 0.0, 0.0], false) - 15.0).abs() < 1e-12);
        assert!((iface.evaluate([0.0, 0.0, 0.0], false) - 10.0).abs() < 1e-8);
        assert!((iface.evaluate([0.06, 0.0, 0.0], false) - 20.0).abs() < 1e-8);
    }
}
