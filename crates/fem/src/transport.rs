//! Scalar conduction and SUPG-stabilized advection–diffusion kernels in 2D and 3D for electric
//! potential conduction and electrophoretic ion/macromolecule migration.
//!
//! Supports both 2D planar elements (`tri3`, `tri6`, `quad4`, `quad8` in the XY plane with
//! out-of-plane thickness `thickness`) and 3D solid elements (`tet4`, `tet10`, `wedge6`, `pyramid5`,
//! `hex8`, `hex20`).
//!
//! # Theory
//! - **Ohmic electric conduction:** −∇·(σ ∇φ) = 0 with diagonal conductivity σ = [σₓ, σᵧ, σ_z]
//!   gives the symmetric stiffness K_φ = ∫ ∇Nᵀ σ ∇N dΩ, electric field **E** = −∇φ, current
//!   density **J** = σ **E**, and volumetric Joule heating Q = **J** · **E**.
//! - **Electrophoretic drift–diffusion (SUPG):**
//!   ∂c/∂t + ∇·(−D ∇c + **v** c) = 0 with **v** = (μ(|**E**|) + μ_eof) **E** (divergenceless in
//!   uniform-conductivity media; for general ∇·**v** ≠ 0 the conservative form integrates −∫ (∇N ·
//!   **v**) c dΩ by parts + boundary flux, whereas the advective form with SUPG stabilization adds
//!   the Petrov–Galerkin test function W_a = N_a + τ (**v** · ∇N_a) to the element residual
//!   (A. N. Brooks, T. J. R. Hughes, *Streamline upwind/Petrov–Galerkin formulations for
//!   convection dominated flows with particular emphasis on the incompressible Navier–Stokes
//!   equations*, Comput. Methods Appl. Mech. Eng. 32(1–3):199–259, 1982).
//! - **Stabilization parameter τ:** element length along the velocity direction
//!   h_v = 2 / Σ_a |**s** · ∇N_a| (**s** = **v**/|**v**|; T. E. Tezduyar, Y. J. Park, *Comput.
//!   Methods Appl. Mech. Eng.* 59:307–325, 1986), element Péclet number Pe = |**v**| h_v / (2 D),
//!   and optimal 1D upwind factor ξ(Pe) = coth(Pe) − 1/Pe, giving τ = (h_v / (2 |**v**|)) ξ(Pe).
//!   For quadratic elements (`tri6`, `quad8`, `tet10`, `hex20`), the consistent diffusive second
//!   derivative −τ (**v** · ∇N_a) D ΔN_b uses the exact physical Laplacian from [`Basis::hessians`]
//!   (including the curved-map term).

use fieldcraft_model::ElementKind;

use crate::basis::Basis;
use crate::dense::Matrix;
use crate::dof::{DofSet, ElementDofs};
use crate::heat::face_weights;
use crate::quadrature::{Rule, gauss_legendre};
use crate::{Error, Result};

/// What an electric conduction element carries: one potential φ per node.
pub const ELECTRIC_DOFS: ElementDofs = ElementDofs::new(DofSet::ELECTRIC_POTENTIAL);

/// What a single-species transport element carries: one concentration c per node.
pub const CONCENTRATION_DOFS: ElementDofs = ElementDofs::new(DofSet::CONCENTRATION);

/// Electric field, current density, and Joule power density at one integration point.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ElectricPoint {
    pub xyz: [f64; 3],
    /// Electric field E = −∇φ, V/m.
    pub field: [f64; 3],
    /// Current density J = σ E, A/m².
    pub current_density: [f64; 3],
    /// Volumetric Joule heating Q = J · E, W/m³.
    pub joule_heating: f64,
    /// Quadrature volume (or thickness × area in 2D), m³.
    pub volume: f64,
}

/// Quadrature rules for scalar conduction and transport on 2D and 3D elements.
fn rules(kind: ElementKind) -> Result<(Rule, Rule)> {
    match kind {
        ElementKind::Tri3 => Ok((Rule::Tri3, Rule::Tri3)),
        ElementKind::Tri6 => Ok((Rule::TriConical(3), Rule::TriConical(3))),
        ElementKind::Quad4 => Ok((Rule::Quad(2), Rule::Quad(2))),
        ElementKind::Quad8 => Ok((Rule::Quad(3), Rule::Quad(3))),
        ElementKind::Tet4 => Ok((Rule::Tet4, Rule::Tet4)),
        ElementKind::Tet10 => Ok((Rule::TetConical(3), Rule::TetConical(3))),
        ElementKind::Wedge6 => Ok((Rule::Wedge, Rule::Wedge)),
        ElementKind::Pyramid5 => Ok((Rule::Hex(2), Rule::Hex(2))),
        ElementKind::Hex8 => Ok((Rule::Hex(2), Rule::Hex(2))),
        ElementKind::Hex20 => Ok((Rule::Hex(3), Rule::Hex(3))),
        ElementKind::Rod2 | ElementKind::Rod3 | ElementKind::Beam2 | ElementKind::Beam3 => {
            Err(Error::NotSupported(format!("1D element `{}` is not supported for 2D/3D transport", kind.name())))
        }
    }
}

/// Optimal 1D SUPG upwind function ξ(Pe) = coth(Pe) − 1/Pe, overflow-safe for all Pe ≥ 0.
pub fn supg_upwind(pe: f64) -> f64 {
    if !(pe > 0.0) {
        return 0.0;
    }
    const PE_SMALL: f64 = 1e-3; // unit-factors: dimensionless Péclet threshold for Taylor series
    if pe < PE_SMALL {
        // coth(x) − 1/x = x/3 − x³/45 + 2 x⁵/945
        let pe2 = pe * pe;
        return pe / 3.0 - pe * pe2 / 45.0;
    }
    if pe > 30.0 {
        return 1.0 - 1.0 / pe;
    }
    let e2 = libm::exp(-2.0 * pe);
    let coth = (1.0 + e2) / (1.0 - e2);
    (coth - 1.0 / pe).clamp(0.0, 1.0)
}

/// A 2D planar, 2D axisymmetric (`x = r >= 0`, `y = z`, weight `2πr`), or 3D solid element for
/// ohmic electric conduction and SUPG species transport.
#[derive(Debug, Clone, Copy)]
pub struct TransportElement<'a> {
    pub kind: ElementKind,
    basis: Basis,
    xyz: &'a [[f64; 3]],
    /// Out-of-plane thickness in 2D planar (metres); 1.0 in 3D or axisymmetric.
    thickness: f64,
    /// Cylindrical axisymmetry about the Y axis (`x = r >= 0`, `dΩ = 2π r dr dz`).
    axisymmetric: bool,
    full: Rule,
    mass: Rule,
}

impl<'a> TransportElement<'a> {
    pub fn new(kind: ElementKind, xyz: &'a [[f64; 3]], thickness: f64) -> Result<TransportElement<'a>> {
        let (full, mass) = rules(kind)?;
        let basis = Basis::of(kind);
        if xyz.len() != basis.count() {
            return Err(Error::Invalid(format!("a {} element has {} nodes, got {}", kind.name(), basis.count(), xyz.len())));
        }
        if !(thickness > 0.0 && thickness.is_finite()) {
            return Err(Error::Invalid(format!("element thickness must be positive and finite, got {thickness}")));
        }
        fieldcraft_model::check_coordinates(xyz.as_flattened()).map_err(|e| Error::Invalid(e.to_string()))?;
        let scale = if basis.dim() == 2 { thickness } else { 1.0 };
        Ok(TransportElement { kind, basis, xyz, thickness: scale, axisymmetric: false, full, mass })
    }

    /// Construct a 2D axisymmetric transport element in the `(r, z) = (x, y)` half-plane (`x >= 0`).
    pub fn new_axisymmetric(kind: ElementKind, xyz: &'a [[f64; 3]]) -> Result<TransportElement<'a>> {
        let (full, mass) = rules(kind)?;
        let basis = Basis::of(kind);
        if basis.dim() != 2 {
            return Err(Error::NotSupported(format!("axisymmetric transport requires 2D elements, got `{}`", kind.name())));
        }
        if xyz.len() != basis.count() {
            return Err(Error::Invalid(format!("a {} element has {} nodes, got {}", kind.name(), basis.count(), xyz.len())));
        }
        fieldcraft_model::check_coordinates(xyz.as_flattened()).map_err(|e| Error::Invalid(e.to_string()))?;
        const NEG_RADIUS_TOL: f64 = -1e-12; // unit-factors: round-off tolerance on r = 0 axis
        if xyz.iter().any(|p| p[0] < NEG_RADIUS_TOL) {
            return Err(Error::Invalid("axisymmetric element nodes must have non-negative radial coordinate x >= 0".into()));
        }
        Ok(TransportElement { kind, basis, xyz, thickness: 1.0, axisymmetric: true, full, mass })
    }

    /// Radial coordinate `r = Σ N_a x_a` at a quadrature point (non-negative).
    fn radius_at(&self, vals: &[f64]) -> f64 {
        vals.iter().zip(self.xyz).map(|(&ni, x)| ni * x[0]).sum::<f64>().max(0.0)
    }

    /// Out-of-plane quadrature factor: `2πr` for axisymmetric, `thickness` for 2D planar, `1.0` for 3D.
    fn weight_scale(&self, vals: &[f64]) -> f64 {
        if self.axisymmetric { 2.0 * std::f64::consts::PI * self.radius_at(vals) } else { self.thickness }
    }

    pub fn nodes(&self) -> usize {
        self.basis.count()
    }

    pub fn dim(&self) -> usize {
        self.basis.dim()
    }

    /// Conduction stiffness K = ∫ ∇Nᵀ σ ∇N dΩ, n × n (symmetric positive semi-definite).
    pub fn conduction(&self, sigma: [f64; 3]) -> Result<Matrix> {
        let n = self.nodes();
        let mut m = Matrix::zeros(n);
        for p in self.full.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let w = g.det * p.weight * self.weight_scale(s.values());
            let grads = g.gradients();
            for (i, gi) in grads.iter().enumerate() {
                for (j, gj) in grads.iter().enumerate() {
                    m.add(i, j, w * (sigma[0] * gi[0] * gj[0] + sigma[1] * gi[1] * gj[1] + sigma[2] * gi[2] * gj[2]));
                }
            }
        }
        Ok(m)
    }

    /// Standard Galerkin consistent mass matrix M = ∫ N Nᵀ dΩ, n × n.
    pub fn mass(&self) -> Result<Matrix> {
        let n = self.nodes();
        let mut m = Matrix::zeros(n);
        for p in self.mass.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let w = g.det * p.weight * self.weight_scale(s.values());
            let vals = s.values();
            for (i, &a) in vals.iter().enumerate() {
                for (j, &b) in vals.iter().enumerate() {
                    m.add(i, j, w * a * b);
                }
            }
        }
        Ok(m)
    }

    /// Nodal integration weights w_a = ∫ N_a dΩ (exact volume/area shares; Σ w_a c_a = ∫ c dΩ).
    pub fn nodal_weights(&self) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.nodes()];
        for p in self.mass.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let w = g.det * p.weight * self.weight_scale(s.values());
            for (slot, &na) in out.iter_mut().zip(s.values()) {
                *slot += w * na;
            }
        }
        Ok(out)
    }

    /// 2.5D top/bottom surface convective cooling matrix `H_ab = ∫ h_tb N_a N_b dA` and linear
    /// load weights `f_a = ∫ h_tb N_a dA` over a 2D planar element's in-plane area `dA` (without
    /// multiplying by `thickness`, because `h_tb = h_top + h_bottom` acts on the top and bottom
    /// faces of the finite-depth channel).
    pub fn planar_surface_convection(&self, film: f64) -> Result<(Matrix, Vec<f64>)> {
        if self.dim() != 2 || self.axisymmetric {
            return Err(Error::NotSupported("2.5D top/bottom surface convection applies only to 2D planar sections".into()));
        }
        if !(film >= 0.0 && film.is_finite()) {
            return Err(Error::Invalid(format!("surface film coefficient must be non-negative and finite, got {film}")));
        }
        let n = self.nodes();
        let mut mat = Matrix::zeros(n);
        let mut weights = vec![0.0; n];
        if film == 0.0 {
            return Ok((mat, weights));
        }
        for p in self.mass.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let w = g.det * p.weight * film;
            let vals = s.values();
            for (i, &a) in vals.iter().enumerate() {
                if let Some(slot) = weights.get_mut(i) {
                    *slot += w * a;
                }
                for (j, &b) in vals.iter().enumerate() {
                    mat.add(i, j, w * a * b);
                }
            }
        }
        Ok((mat, weights))
    }

    /// Conduction stiffness K = ∫ ∇Nᵀ σ(x) ∇N dΩ for spatially varying isotropic nodal
    /// conductivity `nodal_sigma` (S/m, length `self.nodes()`), interpolated via shape functions.
    pub fn conduction_nodal(&self, nodal_sigma: &[f64]) -> Result<Matrix> {
        let n = self.nodes();
        if nodal_sigma.len() != n {
            return Err(Error::Invalid(format!("{} conductivities for a {n}-node element", nodal_sigma.len())));
        }
        let mut m = Matrix::zeros(n);
        for p in self.full.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let sigma: f64 = s.values().iter().zip(nodal_sigma).map(|(&ni, &si)| ni * si).sum();
            if !(sigma > 0.0 && sigma.is_finite()) {
                return Err(Error::Invalid(format!("interpolated conductivity must be positive and finite, got {sigma}")));
            }
            let w = g.det * p.weight * self.weight_scale(s.values()) * sigma;
            let grads = g.gradients();
            for (i, gi) in grads.iter().enumerate() {
                for (j, gj) in grads.iter().enumerate() {
                    m.add(i, j, w * (gi[0] * gj[0] + gi[1] * gj[1] + gi[2] * gj[2]));
                }
            }
        }
        Ok(m)
    }

    /// Volumetric Joule heating source vector `f_a = ∫ N_a σ(x) |∇φ(x)|² dΩ` (W) integrated
    /// directly at every quadrature point for spatially varying nodal conductivity `nodal_sigma`
    /// and nodal potential `phi` (used by Tier 2c electro-thermal Joule heating coupling).
    pub fn joule_source_nodal(&self, nodal_sigma: &[f64], phi: &[f64]) -> Result<Vec<f64>> {
        let n = self.nodes();
        if nodal_sigma.len() != n || phi.len() != n {
            return Err(Error::Invalid(format!("expected {n} nodal values for Joule source, got sigma={} and phi={}", nodal_sigma.len(), phi.len())));
        }
        let mut rhs = vec![0.0; n];
        for p in self.full.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let sigma: f64 = s.values().iter().zip(nodal_sigma).map(|(&ni, &si)| ni * si).sum::<f64>().max(0.0);
            let mut e = [0.0; 3];
            for (gi, &ph) in g.gradients().iter().zip(phi) {
                e[0] -= gi[0] * ph;
                e[1] -= gi[1] * ph;
                e[2] -= gi[2] * ph;
            }
            let q = sigma * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            let w = g.det * p.weight * self.weight_scale(s.values()) * q;
            for (slot, &ni) in rhs.iter_mut().zip(s.values()) {
                *slot += w * ni;
            }
        }
        Ok(rhs)
    }

    /// Liquid-junction diffusion current RHS contribution for one species:
    /// `f_a = −∫ (F D_i z_eff(x) ∇c_i(x)) · ∇N_a dΩ`, where `faraday_d = F * D_i`,
    /// `nodal_z_eff` is the effective valence `z_i α_i(pH)` at each element node, and `nodal_c`
    /// is the species concentration (mol/m³) at each element node.
    pub fn diffusion_current_rhs(&self, faraday_d: f64, nodal_z_eff: &[f64], nodal_c: &[f64]) -> Result<Vec<f64>> {
        let n = self.nodes();
        if nodal_z_eff.len() != n || nodal_c.len() != n {
            return Err(Error::Invalid(format!(
                "expected {n} nodal values for diffusion current, got z={} and c={}",
                nodal_z_eff.len(),
                nodal_c.len()
            )));
        }
        let mut rhs = vec![0.0; n];
        for p in self.full.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let w = g.det * p.weight * self.weight_scale(s.values());
            let z_eff: f64 = s.values().iter().zip(nodal_z_eff).map(|(&ni, &zi)| ni * zi).sum();
            let grads = g.gradients();
            let mut grad_c = [0.0; 3];
            for (gi, &ci) in grads.iter().zip(nodal_c) {
                grad_c[0] += gi[0] * ci;
                grad_c[1] += gi[1] * ci;
                grad_c[2] += gi[2] * ci;
            }
            let scale = -w * faraday_d * z_eff;
            for (slot, gi) in rhs.iter_mut().zip(grads) {
                *slot += scale * (grad_c[0] * gi[0] + grad_c[1] * gi[1] + grad_c[2] * gi[2]);
            }
        }
        Ok(rhs)
    }

    /// Volume-averaged electric field **E** = −∇φ across the element (V/m).
    pub fn mean_electric_field(&self, phi: &[f64]) -> Result<[f64; 3]> {
        let n = self.nodes();
        if phi.len() != n {
            return Err(Error::Invalid(format!("{} potentials for a {n}-node element", phi.len())));
        }
        let mut e_sum = [0.0; 3];
        let mut vol = 0.0;
        for p in self.full.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let w = g.det * p.weight * self.weight_scale(s.values());
            let mut e = [0.0; 3];
            for (gi, &ph) in g.gradients().iter().zip(phi) {
                e[0] -= gi[0] * ph;
                e[1] -= gi[1] * ph;
                e[2] -= gi[2] * ph;
            }
            vol += w;
            for c in 0..3 {
                e_sum[c] += w * e[c];
            }
        }
        if !(vol > 0.0) {
            return Err(Error::Degenerate("element has non-positive volume".into()));
        }
        Ok(e_sum.map(|v| v / vol))
    }

    /// Electric field E = −∇φ, current density J = σ(x) E, and Joule power density Q = J · E at
    /// the element's integration points for spatially varying isotropic nodal conductivity.
    pub fn field_and_current_nodal(&self, nodal_sigma: &[f64], phi: &[f64]) -> Result<Vec<ElectricPoint>> {
        let n = self.nodes();
        if phi.len() != n || nodal_sigma.len() != n {
            return Err(Error::Invalid(format!("expected {n} nodal values, got {} conductivities and {} potentials", nodal_sigma.len(), phi.len())));
        }
        let mut out = Vec::new();
        for p in self.full.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let w = g.det * p.weight * self.weight_scale(s.values());
            let sigma: f64 = s.values().iter().zip(nodal_sigma).map(|(&ni, &si)| ni * si).sum();
            let (mut grad, mut xyz) = ([0.0; 3], [0.0; 3]);
            for ((gi, &ph), (&ni, xi)) in g.gradients().iter().zip(phi).zip(s.values().iter().zip(self.xyz)) {
                for c in 0..3 {
                    grad[c] += gi[c] * ph;
                    xyz[c] += ni * xi[c];
                }
            }
            let field = [-grad[0], -grad[1], -grad[2]];
            let current_density = [sigma * field[0], sigma * field[1], sigma * field[2]];
            let joule_heating = field[0] * current_density[0] + field[1] * current_density[1] + field[2] * current_density[2];
            out.push(ElectricPoint { xyz, field, current_density, joule_heating, volume: w });
        }
        Ok(out)
    }

    /// Electric field E = −∇φ, current density J = σ E, and Joule power density Q = J · E at the
    /// element's integration points for nodal potentials `phi`.
    pub fn field_and_current(&self, sigma: [f64; 3], phi: &[f64]) -> Result<Vec<ElectricPoint>> {
        let n = self.nodes();
        if phi.len() != n {
            return Err(Error::Invalid(format!("{} potentials for a {n}-node element", phi.len())));
        }
        let mut out = Vec::new();
        for p in self.full.points() {
            let s = self.basis.eval(p.xi);
            let g = self.basis.gradients(&s, self.xyz)?;
            let w = g.det * p.weight * self.weight_scale(s.values());
            let (mut grad, mut xyz) = ([0.0; 3], [0.0; 3]);
            for ((gi, &ph), (&ni, xi)) in g.gradients().iter().zip(phi).zip(s.values().iter().zip(self.xyz)) {
                for c in 0..3 {
                    grad[c] += gi[c] * ph;
                    xyz[c] += ni * xi[c];
                }
            }
            let field = [-grad[0], -grad[1], -grad[2]];
            let current_density = [sigma[0] * field[0], sigma[1] * field[1], sigma[2] * field[2]];
            let joule_heating = field[0] * current_density[0] + field[1] * current_density[1] + field[2] * current_density[2];
            out.push(ElectricPoint { xyz, field, current_density, joule_heating, volume: w });
        }
        Ok(out)
    }

    /// SUPG-stabilized mass matrix M and advection–diffusion operator A for one species migrating
    /// in the electric field E = −∇φ of nodal potentials `phi`, with isotropic diffusivity
    /// `diffusivity` (m²/s) and effective signed mobility `mobility(|E|)` = μ(|E|) + μ_eof
    /// (m²/(V·s)).
    ///
    /// Both matrices are n × n (in general **nonsymmetric** due to advection and SUPG weighting),
    /// using the conservative divergence form for the Galerkin advective flux so sealed boundaries
    /// enforce zero total flux `(v c − D ∇c) · n = 0` naturally and discrete mass `∫ c dΩ` is
    /// conserved to machine precision:
    /// - M_ab = ∫ (N_a + τ (v · ∇N_a)) N_b dΩ
    /// - A_ab = ∫ D (∇N_a · ∇N_b) dΩ − ∫ (v · ∇N_a) N_b dΩ
    ///   + ∫ τ (v · ∇N_a) (v · ∇N_b − D ΔN_b) dΩ
    ///
    /// Returns `(M, A)`.
    pub fn advection_diffusion_supg(&self, diffusivity: f64, phi: &[f64], mobility: impl Fn(f64) -> f64) -> Result<(Matrix, Matrix)> {
        self.advection_diffusion_supg_with_alpha(diffusivity, phi, None, mobility, 0.0)
    }

    /// SUPG-stabilized mass matrix `M` and advection–diffusion operator `A` with optional spatially
    /// varying nodal ionization fraction `nodal_alpha` (for Tier 2 weak-acid/weak-base buffer
    /// equilibria, where `v = (α(pH) μ(|E|) + μ_eof) E`). When `nodal_alpha` is `None` and
    /// `eof == 0`, produces results bit-for-bit identical to [`Self::advection_diffusion_supg`].
    pub fn advection_diffusion_supg_with_alpha(
        &self,
        diffusivity: f64,
        phi: &[f64],
        nodal_alpha: Option<&[f64]>,
        mobility: impl Fn(f64) -> f64,
        eof: f64,
    ) -> Result<(Matrix, Matrix)> {
        self.advection_diffusion_inner(diffusivity, phi, nodal_alpha, mobility, eof, true)
    }

    /// Pure Galerkin consistent mass matrix `M_C` (symmetric) and advection–diffusion operator `A`
    /// without SUPG streamline perturbation (`τ = 0`), used by algebraic Flux-Corrected Transport
    /// (FEM-FCT, Kuzmin 2009).
    pub fn advection_diffusion_galerkin_with_alpha(
        &self,
        diffusivity: f64,
        phi: &[f64],
        nodal_alpha: Option<&[f64]>,
        mobility: impl Fn(f64) -> f64,
        eof: f64,
    ) -> Result<(Matrix, Matrix)> {
        self.advection_diffusion_inner(diffusivity, phi, nodal_alpha, mobility, eof, false)
    }

    fn advection_diffusion_inner(
        &self,
        diffusivity: f64,
        phi: &[f64],
        nodal_alpha: Option<&[f64]>,
        mobility: impl Fn(f64) -> f64,
        eof: f64,
        use_supg: bool,
    ) -> Result<(Matrix, Matrix)> {
        let n = self.nodes();
        if phi.len() != n {
            return Err(Error::Invalid(format!("{} potentials for a {n}-node element", phi.len())));
        }
        if let Some(alpha) = nodal_alpha
            && alpha.len() != n
        {
            return Err(Error::Invalid(format!("{} ionization fractions for a {n}-node element", alpha.len())));
        }
        if !(diffusivity > 0.0 && diffusivity.is_finite()) {
            return Err(Error::Invalid(format!("species diffusivity must be positive and finite, got {diffusivity}")));
        }
        let mut mass = Matrix::zeros(n);
        let mut op = Matrix::zeros(n);
        let needs_laplacian = use_supg && self.basis.degree() >= 2;
        for p in self.mass.points() {
            let (vals, grads, laps, w) = if needs_laplacian {
                let s2 = self.basis.eval2(p.xi);
                let h = self.basis.hessians(&s2, self.xyz)?;
                let w = h.gradients.det * p.weight * self.weight_scale(s2.shape.values());
                let r = if self.axisymmetric { self.radius_at(s2.shape.values()) } else { 0.0 };
                let mut l = [0.0; crate::shape::MAX_NODES];
                for ((slot, hess), gi) in l.iter_mut().zip(h.hessians()).zip(h.gradients.gradients()) {
                    let cyl = if self.axisymmetric && r > 1e-12 { gi[0] / r } else { 0.0 };
                    *slot = hess[0][0] + hess[1][1] + hess[2][2] + cyl;
                }
                (s2.shape, h.gradients, l, w)
            } else {
                let s = self.basis.eval(p.xi);
                let g = self.basis.gradients(&s, self.xyz)?;
                let w = g.det * p.weight * self.weight_scale(s.values());
                (s, g, [0.0; crate::shape::MAX_NODES], w)
            };
            let n_vals = vals.values();
            let g_vals = grads.gradients();
            // Electric field E = -∇φ at this quadrature point.
            let mut e = [0.0; 3];
            for (gi, &ph) in g_vals.iter().zip(phi) {
                e[0] -= gi[0] * ph;
                e[1] -= gi[1] * ph;
                e[2] -= gi[2] * ph;
            }
            let e_mag = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
            let mu_base = mobility(e_mag);
            if !mu_base.is_finite() {
                return Err(Error::Invalid(format!("mobility law evaluated to non-finite value {mu_base}")));
            }
            let alpha_q = if let Some(alpha) = nodal_alpha { n_vals.iter().zip(alpha).map(|(&ni, &ai)| ni * ai).sum() } else { 1.0 };
            let mu = mu_base * alpha_q + eof;
            let v = [mu * e[0], mu * e[1], mu * e[2]];
            let v_mag = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let tau = if use_supg && v_mag > 0.0 {
                let s_dir = [v[0] / v_mag, v[1] / v_mag, v[2] / v_mag];
                let sum_abs: f64 = g_vals.iter().map(|gi| (s_dir[0] * gi[0] + s_dir[1] * gi[1] + s_dir[2] * gi[2]).abs()).sum();
                if sum_abs > 0.0 {
                    let h_v = 2.0 / sum_abs;
                    let pe = v_mag * h_v / (2.0 * diffusivity);
                    (h_v / (2.0 * v_mag)) * supg_upwind(pe)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            for i in 0..n {
                let Some(&ni) = n_vals.get(i) else { continue };
                let Some(gi) = g_vals.get(i) else { continue };
                let v_dot_gi = v[0] * gi[0] + v[1] * gi[1] + v[2] * gi[2];
                let supg_i = tau * v_dot_gi;
                let test_i = ni + supg_i;
                for j in 0..n {
                    let Some(&nj) = n_vals.get(j) else { continue };
                    let Some(gj) = g_vals.get(j) else { continue };
                    let v_dot_gj = v[0] * gj[0] + v[1] * gj[1] + v[2] * gj[2];
                    let g_dot_g = gi[0] * gj[0] + gi[1] * gj[1] + gi[2] * gj[2];
                    let lap_j = laps.get(j).copied().unwrap_or(0.0);
                    mass.add(i, j, w * test_i * nj);
                    op.add(i, j, w * (diffusivity * g_dot_g - v_dot_gi * nj + supg_i * (v_dot_gj - diffusivity * lap_j)));
                }
            }
        }
        Ok((mass, op))
    }
}

/// Boundary nodal integration weights ∫ N dΓ on a 2D element edge (`Line2` or `Line3`) with
/// out-of-plane `thickness` (metres).
pub fn edge_weights(xyz: &[[f64; 3]], thickness: f64) -> Result<Vec<f64>> {
    edge_weights_scaled(xyz, thickness, false)
}

/// Boundary nodal integration weights ∫ N (2π r) ds on a 2D axisymmetric element edge (`Line2` or `Line3`).
pub fn edge_weights_axisymmetric(xyz: &[[f64; 3]]) -> Result<Vec<f64>> {
    edge_weights_scaled(xyz, 1.0, true)
}

fn edge_weights_scaled(xyz: &[[f64; 3]], thickness: f64, axisymmetric: bool) -> Result<Vec<f64>> {
    if !(thickness > 0.0 && thickness.is_finite()) {
        return Err(Error::Invalid(format!("edge thickness must be positive and finite, got {thickness}")));
    }
    let (basis, n_pts) = match xyz.len() {
        2 => (Basis::Line2, 2),
        3 => (Basis::Line3, 3),
        k => return Err(Error::Invalid(format!("a 2D boundary edge has 2 or 3 nodes, got {k}"))),
    };
    let mut f = vec![0.0; xyz.len()];
    for &(xi, weight) in gauss_legendre(n_pts) {
        let s = basis.eval([xi, 0.0, 0.0]);
        let mut tang = [0.0; 3];
        for (d, x) in s.derivatives().iter().zip(xyz) {
            tang[0] += d[0] * x[0];
            tang[1] += d[0] * x[1];
            tang[2] += d[0] * x[2];
        }
        let ds = (tang[0] * tang[0] + tang[1] * tang[1] + tang[2] * tang[2]).sqrt();
        if !(ds > 0.0 && ds.is_finite()) {
            return Err(Error::Degenerate("a boundary edge is collapsed (zero length)".into()));
        }
        let scale = if axisymmetric {
            let r = s.values().iter().zip(xyz).map(|(&ni, x)| ni * x[0]).sum::<f64>().max(0.0);
            2.0 * std::f64::consts::PI * r
        } else {
            thickness
        };
        let w = ds * weight * scale;
        for (fi, &ni) in f.iter_mut().zip(s.values()) {
            *fi += w * ni;
        }
    }
    Ok(f)
}

/// Boundary nodal integration weights ∫ N dA on a 3D element face (`tri3`, `tri6`, `quad4`,
/// `quad8`), delegating to [`crate::heat::face_weights`].
pub fn boundary_face_weights(xyz: &[[f64; 3]]) -> Result<Vec<f64>> {
    face_weights(xyz)
}

/// Upwinded open advective outflow boundary matrix `B_ab = ∫ max(v · n, 0) N_a N_b dA` and linear
/// elution flux weights `w_a = ∫ max(v · n, 0) N_a dA` on a 3D element face (`tri3`, `tri6`,
/// `quad4`, `quad8`), where `vel` holds the nodal drift velocity vector `[vx, vy, vz]` at each
/// face node and `elem_centroid` orients the outward unit normal away from the parent element.
pub fn outflow_face_matrix(xyz: &[[f64; 3]], vel: &[[f64; 3]], elem_centroid: [f64; 3]) -> Result<(Matrix, Vec<f64>)> {
    let n = xyz.len();
    if vel.len() != n {
        return Err(Error::Invalid(format!("outflow face has {n} nodes but {} velocities", vel.len())));
    }
    let mut mat = Matrix::zeros(n);
    let mut flux_w = vec![0.0; n];
    let mut collapsed = false;
    fieldcraft_model::nodal::integrate_face(xyz, |nv, nda| {
        let area = (nda[0] * nda[0] + nda[1] * nda[1] + nda[2] * nda[2]).sqrt();
        if !(area > 0.0 && area.is_finite()) {
            collapsed = true;
            return;
        }
        let mut xq = [0.0; 3];
        let mut vq = [0.0; 3];
        for ((&ni, xi), vi) in nv.iter().zip(xyz).zip(vel) {
            for c in 0..3 {
                xq[c] += ni * xi[c];
                vq[c] += ni * vi[c];
            }
        }
        let mut normal = [nda[0] / area, nda[1] / area, nda[2] / area];
        let out_dot = (xq[0] - elem_centroid[0]) * normal[0] + (xq[1] - elem_centroid[1]) * normal[1] + (xq[2] - elem_centroid[2]) * normal[2];
        if out_dot < 0.0 {
            normal = [-normal[0], -normal[1], -normal[2]];
        }
        let vn = (vq[0] * normal[0] + vq[1] * normal[1] + vq[2] * normal[2]).max(0.0);
        if vn == 0.0 {
            return;
        }
        let w = area * vn;
        for (i, &a) in nv.iter().enumerate() {
            if let Some(slot) = flux_w.get_mut(i) {
                *slot += w * a;
            }
            for (j, &b) in nv.iter().enumerate() {
                mat.add(i, j, w * a * b);
            }
        }
    })
    .map_err(|e| Error::Invalid(e.to_string()))?;
    if collapsed {
        return Err(Error::Degenerate("an outflow face is collapsed (zero area)".into()));
    }
    Ok((mat, flux_w))
}

/// Upwinded open advective outflow boundary matrix `B_ab = ∫ max(v · n, 0) N_a N_b t ds` and
/// elution flux weights `w_a = ∫ max(v · n, 0) N_a t ds` on a 2D element edge (`Line2` or `Line3`)
/// in the XY plane with out-of-plane `thickness` (metres), oriented away from `elem_centroid`.
pub fn outflow_edge_matrix(xyz: &[[f64; 3]], vel: &[[f64; 3]], thickness: f64, elem_centroid: [f64; 3]) -> Result<(Matrix, Vec<f64>)> {
    outflow_edge_matrix_scaled(xyz, vel, thickness, false, elem_centroid)
}

/// Axisymmetric open advective outflow boundary matrix (`2πr` radial weight) on a 2D boundary edge.
pub fn outflow_edge_matrix_axisymmetric(xyz: &[[f64; 3]], vel: &[[f64; 3]], elem_centroid: [f64; 3]) -> Result<(Matrix, Vec<f64>)> {
    outflow_edge_matrix_scaled(xyz, vel, 1.0, true, elem_centroid)
}

fn outflow_edge_matrix_scaled(
    xyz: &[[f64; 3]],
    vel: &[[f64; 3]],
    thickness: f64,
    axisymmetric: bool,
    elem_centroid: [f64; 3],
) -> Result<(Matrix, Vec<f64>)> {
    let n = xyz.len();
    if vel.len() != n {
        return Err(Error::Invalid(format!("outflow edge has {n} nodes but {} velocities", vel.len())));
    }
    if !(thickness > 0.0 && thickness.is_finite()) {
        return Err(Error::Invalid(format!("edge thickness must be positive and finite, got {thickness}")));
    }
    let (basis, n_pts) = match n {
        2 => (Basis::Line2, 2),
        3 => (Basis::Line3, 3),
        k => return Err(Error::Invalid(format!("a 2D boundary edge has 2 or 3 nodes, got {k}"))),
    };
    let mut mat = Matrix::zeros(n);
    let mut flux_w = vec![0.0; n];
    for &(xi, weight) in gauss_legendre(n_pts) {
        let s = basis.eval([xi, 0.0, 0.0]);
        let mut tang = [0.0; 3];
        for (d, x) in s.derivatives().iter().zip(xyz) {
            tang[0] += d[0] * x[0];
            tang[1] += d[0] * x[1];
            tang[2] += d[0] * x[2];
        }
        let ds = libm::hypot(tang[0], tang[1]);
        if !(ds > 0.0 && ds.is_finite()) {
            return Err(Error::Degenerate("an outflow edge is collapsed (zero length)".into()));
        }
        let nv = s.values();
        let mut xq = [0.0; 3];
        let mut vq = [0.0; 3];
        for ((&ni, xi_p), vi) in nv.iter().zip(xyz).zip(vel) {
            for c in 0..3 {
                xq[c] += ni * xi_p[c];
                vq[c] += ni * vi[c];
            }
        }
        let mut normal = [tang[1] / ds, -tang[0] / ds, 0.0];
        let out_dot = (xq[0] - elem_centroid[0]) * normal[0] + (xq[1] - elem_centroid[1]) * normal[1];
        if out_dot < 0.0 {
            normal = [-normal[0], -normal[1], 0.0];
        }
        let vn = (vq[0] * normal[0] + vq[1] * normal[1]).max(0.0);
        if vn == 0.0 {
            continue;
        }
        let scale = if axisymmetric { 2.0 * std::f64::consts::PI * xq[0].max(0.0) } else { thickness };
        let w = ds * weight * scale * vn;
        for (i, &a) in nv.iter().enumerate() {
            if let Some(slot) = flux_w.get_mut(i) {
                *slot += w * a;
            }
            for (j, &b) in nv.iter().enumerate() {
                mat.add(i, j, w * a * b);
            }
        }
    }
    Ok((mat, flux_w))
}

/// 2D convection film matrix `H_ab = h ∫ N_a N_b t ds` on a 2D boundary edge (`Line2` or `Line3`)
/// in the XY plane with out-of-plane `thickness` (m) and film coefficient `film` (W/(m²·K)).
pub fn edge_film(xyz: &[[f64; 3]], thickness: f64, film: f64) -> Result<Matrix> {
    edge_film_scaled(xyz, thickness, false, film)
}

/// 2D axisymmetric convection film matrix `H_ab = h ∫ N_a N_b (2π r) ds` on a boundary edge.
pub fn edge_film_axisymmetric(xyz: &[[f64; 3]], film: f64) -> Result<Matrix> {
    edge_film_scaled(xyz, 1.0, true, film)
}

fn edge_film_scaled(xyz: &[[f64; 3]], thickness: f64, axisymmetric: bool, film: f64) -> Result<Matrix> {
    let n = xyz.len();
    if !(thickness > 0.0 && thickness.is_finite()) {
        return Err(Error::Invalid(format!("edge thickness must be positive and finite, got {thickness}")));
    }
    let (basis, n_pts) = match n {
        2 => (Basis::Line2, 2),
        3 => (Basis::Line3, 3),
        k => return Err(Error::Invalid(format!("a 2D boundary edge has 2 or 3 nodes, got {k}"))),
    };
    let mut mat = Matrix::zeros(n);
    for &(xi, weight) in gauss_legendre(n_pts) {
        let s = basis.eval([xi, 0.0, 0.0]);
        let mut tang = [0.0; 3];
        for (d, x) in s.derivatives().iter().zip(xyz) {
            tang[0] += d[0] * x[0];
            tang[1] += d[0] * x[1];
            tang[2] += d[0] * x[2];
        }
        let ds = libm::hypot(tang[0], tang[1]);
        if !(ds > 0.0 && ds.is_finite()) {
            return Err(Error::Degenerate("a convection edge is collapsed (zero length)".into()));
        }
        let nv = s.values();
        let scale = if axisymmetric {
            let r = nv.iter().zip(xyz).map(|(&ni, x)| ni * x[0]).sum::<f64>().max(0.0);
            2.0 * std::f64::consts::PI * r
        } else {
            thickness
        };
        let w = weight * ds * scale * film;
        for (i, &a) in nv.iter().enumerate() {
            for (j, &b) in nv.iter().enumerate() {
                mat.add(i, j, w * a * b);
            }
        }
    }
    Ok(mat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conduction_2d_and_3d_reproduce_linear_potential_and_current() {
        // Unit square Quad4 of thickness 0.005 m, σ = 0.12 S/m, φ(x) = 100 - 1000 x.
        let quad = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.02, 0.0], [0.0, 0.02, 0.0]];
        let el = TransportElement::new(ElementKind::Quad4, &quad, 0.005).unwrap();
        let k = el.conduction([0.12; 3]).unwrap();
        // Constant potential is in the nullspace.
        let ones = vec![1.0; 4];
        let ku = k.mul_vec(&ones);
        assert!(ku.iter().all(|v| v.abs() < 1e-15));
        // Linear potential φ = 100 - 1000 x -> E = (1000, 0, 0) V/m, J = (120, 0, 0) A/m².
        let phi: Vec<f64> = quad.iter().map(|p| 100.0 - 1000.0 * p[0]).collect();
        let pts = el.field_and_current([0.12; 3], &phi).unwrap();
        let vol: f64 = pts.iter().map(|p| p.volume).sum();
        assert!((vol - 0.1 * 0.02 * 0.005).abs() < 1e-16);
        for p in &pts {
            assert!((p.field[0] - 1000.0).abs() < 1e-10);
            assert!(p.field[1].abs() < 1e-10);
            assert!((p.current_density[0] - 120.0).abs() < 1e-10);
            assert!((p.joule_heating - 120_000.0).abs() < 1e-7);
        }
        // 3D Hex8 check.
        let hex = [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.1, 0.02, 0.0],
            [0.0, 0.02, 0.0],
            [0.0, 0.0, 0.005],
            [0.1, 0.0, 0.005],
            [0.1, 0.02, 0.005],
            [0.0, 0.02, 0.005],
        ];
        let hel = TransportElement::new(ElementKind::Hex8, &hex, 1.0).unwrap();
        let hphi: Vec<f64> = hex.iter().map(|p| 100.0 - 1000.0 * p[0]).collect();
        let hpts = hel.field_and_current([0.12; 3], &hphi).unwrap();
        let hvol: f64 = hpts.iter().map(|p| p.volume).sum();
        assert!((hvol - 0.1 * 0.02 * 0.005).abs() < 1e-16);
        assert!((hpts[0].field[0] - 1000.0).abs() < 1e-10);
    }

    #[test]
    fn supg_preserves_constant_concentration_and_positive_upwind_limit() {
        let quad = [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.01, 0.01, 0.0], [0.0, 0.01, 0.0]];
        let el = TransportElement::new(ElementKind::Quad4, &quad, 1.0).unwrap();
        let phi: Vec<f64> = quad.iter().map(|p| -500.0 * p[0]).collect(); // E_x = +500 V/m
        let (m, a) = el.advection_diffusion_supg(1e-11, &phi, |_| 3e-8).unwrap();
        let ones = vec![1.0; 4];
        // Exact discrete mass conservation: column sums 1^T A == 0 (zero net flux across sealed boundary).
        for j in 0..4 {
            let col_sum: f64 = (0..4).map(|i| a.get(i, j)).sum();
            assert!(col_sum.abs() < 1e-18, "column {j} sum = {col_sum}");
        }
        // Mass row sum equals area.
        let m1 = m.mul_vec(&ones);
        let total_area: f64 = m1.iter().sum();
        assert!((total_area - 1e-4).abs() < 1e-16);
        // Upwind function bounds.
        assert!((supg_upwind(0.0)).abs() < 1e-15);
        assert!((supg_upwind(1e-5) - 1e-5 / 3.0).abs() < 1e-14);
        assert!((supg_upwind(100.0) - 0.99).abs() < 1e-12);
    }

    #[test]
    fn edge_weights_integrate_linear_and_quadratic_edges() {
        let w2 = edge_weights(&[[0.0, 0.0, 0.0], [0.0, 0.02, 0.0]], 0.005).unwrap();
        assert!((w2[0] - 5e-5).abs() < 1e-16);
        assert!((w2[1] - 5e-5).abs() < 1e-16);
        // Line3 Simpson weights: 1/6, 1/6, 4/6 of area.
        let w3 = edge_weights(&[[0.0, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.01, 0.0]], 0.005).unwrap();
        let area = 0.02 * 0.005;
        assert!((w3[0] - area / 6.0).abs() < 1e-16);
        assert!((w3[1] - area / 6.0).abs() < 1e-16);
        assert!((w3[2] - 4.0 * area / 6.0).abs() < 1e-16);
    }

    #[test]
    fn axisymmetric_volume_and_25d_surface_convection_match_exact_integrals() {
        // Annular cylinder r in [1, 2] mm, z in [0, 3] mm -> exact volume π (2² - 1²) * 3 = 9π mm³.
        let quad = [[0.001, 0.0, 0.0], [0.002, 0.0, 0.0], [0.002, 0.003, 0.0], [0.001, 0.003, 0.0]];
        let axi = TransportElement::new_axisymmetric(ElementKind::Quad4, &quad).unwrap();
        let vol: f64 = axi.nodal_weights().unwrap().into_iter().sum();
        let exact_vol = std::f64::consts::PI * (0.002_f64.powi(2) - 0.001_f64.powi(2)) * 0.003;
        assert!((vol - exact_vol).abs() < 1e-18, "vol={vol}, exact={exact_vol}");
        // Negative radius rejected.
        let bad = [[-0.001, 0.0, 0.0], [0.001, 0.0, 0.0], [0.001, 0.001, 0.0], [-0.001, 0.001, 0.0]];
        assert!(TransportElement::new_axisymmetric(ElementKind::Quad4, &bad).is_err());
        // Outer cylindrical wall edge at r = 2 mm, height 3 mm -> area 2π (0.002)(0.003).
        let ew = edge_weights_axisymmetric(&[[0.002, 0.0, 0.0], [0.002, 0.003, 0.0]]).unwrap();
        let exact_wall = 2.0 * std::f64::consts::PI * 0.002 * 0.003;
        assert!(((ew[0] + ew[1]) - exact_wall).abs() < 1e-18);
        // 2.5D top/bottom surface convection integrates h_tb over in-plane area (independent of thickness).
        let planar = TransportElement::new(ElementKind::Quad4, &quad, 0.005).unwrap();
        let (h_mat, fw) = planar.planar_surface_convection(50.0).unwrap();
        let area = 0.001 * 0.003;
        let fw_sum: f64 = fw.iter().sum();
        assert!((fw_sum - 50.0 * area).abs() < 1e-18);
        let h_sum: f64 = h_mat.mul_vec(&[1.0; 4]).into_iter().sum();
        assert!((h_sum - 50.0 * area).abs() < 1e-18);
    }
}
