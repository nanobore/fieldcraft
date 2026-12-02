//! Deterministic right-preconditioned restarted GMRES(m) with ILU(0) preconditioning for
//! general nonsymmetric sparse linear systems A x = b.
//!
//! # Theory
//! - **GMRES(m):** Y. Saad, M. H. Schultz, *GMRES: A generalized minimal residual algorithm for
//!   solving nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput. 7(3):856–869, 1986; Y. Saad,
//!   *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM 2003, §6.5 and §9.3.
//! - **Reorthogonalization:** Modified Gram–Schmidt applied twice (J. W. Daniel, W. B. Gragg,
//!   L. Kaufman, G. W. Stewart, *Math. Comp.* 30:772–795, 1976) to preserve Krylov basis
//!   orthogonality on stiff advection–diffusion systems.
//! - **Preconditioner:** Level-0 incomplete LU factorization ILU(0) on the matrix's own CSR
//!   sparsity pattern (Saad 2003, Algorithm 10.4), falling back to diagonal (Jacobi) scaling if
//!   an incomplete pivot vanishes. Because the factor depends only on A, transient time stepping
//!   with constant Δt builds the preconditioner once per species and reuses it on every increment.
//!
//! # Determinism
//! Inner products sum in index order, triangular solves run sequentially in row order, and
//! sparse matrix–vector products use [`Csr::mul`], so every iteration is bit-for-bit identical on
//! any number of threads.

use crate::sparse::Csr;
use crate::{Error, Result};

/// Settings for restarted GMRES.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GmresOptions {
    /// Krylov subspace size per restart cycle (typical 30–80).
    pub restart: usize,
    /// Maximum total matrix–vector iterations before returning [`Error::NotConverged`].
    pub max_iterations: usize,
    /// Relative residual norm ||b − A x||₂ / ||b||₂ stopping tolerance.
    pub tolerance: f64,
}

impl Default for GmresOptions {
    fn default() -> GmresOptions {
        GmresOptions { restart: 50, max_iterations: 2_000, tolerance: 1e-10 }
    }
}

/// Convergence report of one GMRES solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GmresStats {
    pub iterations: usize,
    pub relative_residual: f64,
}

/// Preconditioner for a square nonsymmetric [`Csr`] matrix.
#[derive(Debug, Clone)]
pub enum Preconditioner {
    /// Level-0 incomplete LU stored in-place on A's CSR sparsity pattern (strictly lower triangle
    /// holds L with unit diagonal; upper triangle including diagonal holds U).
    Ilu0 { n: usize, ptr: Vec<usize>, idx: Vec<usize>, val: Vec<f64>, diag: Vec<usize> },
    /// Diagonal (Jacobi) inverse fallback when ILU(0) encounters a near-zero pivot.
    Jacobi { inv_diag: Vec<f64> },
}

/// Smallest pivot magnitude accepted by ILU(0) relative to the matrix's largest diagonal entry.
const ILU_PIVOT_REL: f64 = 1e-14;

impl Preconditioner {
    /// Build an ILU(0) preconditioner for `a`, falling back to Jacobi if a zero/tiny pivot
    /// occurs. Returns [`Error::Singular`] if `a` has a missing or zero diagonal in Jacobi too.
    pub fn ilu0(a: &Csr<f64>) -> Result<Preconditioner> {
        let n = a.n;
        if n == 0 {
            return Ok(Preconditioner::Jacobi { inv_diag: Vec::new() });
        }
        let mut diag = vec![usize::MAX; n];
        let mut max_diag = 0.0f64;
        for (i, slot) in diag.iter_mut().enumerate() {
            let start = a.ptr.get(i).copied().unwrap_or(0);
            let end = a.ptr.get(i + 1).copied().unwrap_or(start);
            let cols = a.idx.get(start..end).unwrap_or_default();
            if let Ok(off) = cols.binary_search(&i) {
                let pos = start + off;
                *slot = pos;
                let v = a.val.get(pos).copied().unwrap_or(0.0).abs();
                if v > max_diag {
                    max_diag = v;
                }
            }
        }
        if !(max_diag > 0.0 && max_diag.is_finite()) {
            return Err(Error::Singular("system matrix has no finite non-zero diagonal entry".into()));
        }
        let pivot_floor = ILU_PIVOT_REL * max_diag;
        let mut val = a.val.clone();
        let mut ilu_ok = diag.iter().all(|&d| d != usize::MAX);
        if ilu_ok {
            'factor: for i in 0..n {
                let row_start = a.ptr.get(i).copied().unwrap_or(0);
                let row_end = a.ptr.get(i + 1).copied().unwrap_or(row_start);
                let diag_i = diag.get(i).copied().unwrap_or(row_end);
                // Eliminate entries strictly below the diagonal (k < diag_i).
                for k in row_start..diag_i {
                    let Some(&col) = a.idx.get(k) else {
                        ilu_ok = false;
                        break 'factor;
                    };
                    let diag_c = diag.get(col).copied().unwrap_or(usize::MAX);
                    let piv = val.get(diag_c).copied().unwrap_or(0.0);
                    if !(piv.abs() > pivot_floor && piv.is_finite()) {
                        ilu_ok = false;
                        break 'factor;
                    }
                    let lik = val.get(k).copied().unwrap_or(0.0) / piv;
                    if let Some(slot) = val.get_mut(k) {
                        *slot = lik;
                    }
                    if lik == 0.0 {
                        continue;
                    }
                    let c_end = a.ptr.get(col + 1).copied().unwrap_or(diag_c + 1);
                    let rest_cols = a.idx.get((k + 1)..row_end).unwrap_or_default();
                    for j in (diag_c + 1)..c_end {
                        let Some(&col_j) = a.idx.get(j) else { continue };
                        let u_cj = val.get(j).copied().unwrap_or(0.0);
                        if u_cj == 0.0 {
                            continue;
                        }
                        if let Ok(off) = rest_cols.binary_search(&col_j) {
                            let target = k + 1 + off;
                            if let Some(slot) = val.get_mut(target) {
                                *slot -= lik * u_cj;
                            }
                        }
                    }
                }
                let piv_i = val.get(diag_i).copied().unwrap_or(0.0);
                if !(piv_i.abs() > pivot_floor && piv_i.is_finite()) {
                    ilu_ok = false;
                    break 'factor;
                }
            }
        }
        if ilu_ok {
            return Ok(Preconditioner::Ilu0 { n, ptr: a.ptr.clone(), idx: a.idx.clone(), val, diag });
        }
        // Fallback: Jacobi diagonal preconditioner.
        let mut inv_diag = vec![1.0; n];
        for (i, slot) in inv_diag.iter_mut().enumerate() {
            let d = diag.get(i).copied().unwrap_or(usize::MAX);
            let v = if d != usize::MAX { a.val.get(d).copied().unwrap_or(0.0) } else { 0.0 };
            if v.abs() > pivot_floor && v.is_finite() {
                *slot = 1.0 / v;
            }
        }
        Ok(Preconditioner::Jacobi { inv_diag })
    }

    /// Apply M⁻¹ to `rhs`, writing the result into `out` (same length `n`).
    pub fn apply(&self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Preconditioner::Jacobi { inv_diag } => {
                for ((o, &r), &d) in out.iter_mut().zip(rhs).zip(inv_diag) {
                    *o = r * d;
                }
            }
            Preconditioner::Ilu0 { n, ptr, idx, val, diag } => {
                let len = (*n).min(rhs.len()).min(out.len());
                // Forward solve L y = rhs (unit diagonal).
                for i in 0..len {
                    let start = ptr.get(i).copied().unwrap_or(0);
                    let d_pos = diag.get(i).copied().unwrap_or(start);
                    let mut sum = rhs.get(i).copied().unwrap_or(0.0);
                    for k in start..d_pos {
                        let col = idx.get(k).copied().unwrap_or(0);
                        let l_ik = val.get(k).copied().unwrap_or(0.0);
                        sum -= l_ik * out.get(col).copied().unwrap_or(0.0);
                    }
                    if let Some(slot) = out.get_mut(i) {
                        *slot = sum;
                    }
                }
                // Backward solve U z = y.
                for i in (0..len).rev() {
                    let d_pos = diag.get(i).copied().unwrap_or(0);
                    let end = ptr.get(i + 1).copied().unwrap_or(d_pos + 1);
                    let mut sum = out.get(i).copied().unwrap_or(0.0);
                    for k in (d_pos + 1)..end {
                        let col = idx.get(k).copied().unwrap_or(0);
                        let u_ik = val.get(k).copied().unwrap_or(0.0);
                        sum -= u_ik * out.get(col).copied().unwrap_or(0.0);
                    }
                    let u_ii = val.get(d_pos).copied().unwrap_or(1.0);
                    if let Some(slot) = out.get_mut(i) {
                        *slot = sum / u_ii;
                    }
                }
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Solve A x = b with right-preconditioned restarted GMRES(m), using `x` as initial guess and
/// overwriting `x` with the converged solution.
pub fn solve_gmres(a: &Csr<f64>, precond: &Preconditioner, b: &[f64], x: &mut [f64], options: GmresOptions) -> Result<GmresStats> {
    let n = a.n;
    if b.len() != n || x.len() != n {
        return Err(Error::Invalid(format!("GMRES dimensions do not match: matrix is {n}×{n}, b is {}, x is {}", b.len(), x.len())));
    }
    if n == 0 {
        return Ok(GmresStats { iterations: 0, relative_residual: 0.0 });
    }
    if options.restart == 0 || options.max_iterations == 0 || !(options.tolerance > 0.0 && options.tolerance.is_finite()) {
        return Err(Error::Invalid("invalid GMRES options".into()));
    }
    let b_norm = norm2(b);
    if !b_norm.is_finite() {
        return Err(Error::Invalid("GMRES right-hand side is not finite".into()));
    }
    if b_norm == 0.0 {
        x.fill(0.0);
        return Ok(GmresStats { iterations: 0, relative_residual: 0.0 });
    }

    let m = options.restart.min(n).max(1);
    let mut r = vec![0.0; n];
    let mut ax = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut w = vec![0.0; n];
    // Orthonormal Krylov basis V[0..=m], stored flat.
    let mut v = vec![0.0; (m + 1) * n];
    // Upper Hessenberg matrix H ((m + 1) × m), column-major: col j has rows 0..=j+1.
    let mut h = vec![0.0; (m + 1) * m];
    let mut cs = vec![0.0; m];
    let mut sn = vec![0.0; m];
    let mut g = vec![0.0; m + 1];
    let mut y = vec![0.0; m];

    let mut total_iters = 0usize;
    let mut rel_res = 1.0;

    while total_iters < options.max_iterations {
        fieldcraft_model::progress::check().map_err(Error::Model)?;
        // r = b - A x
        a.mul(x, &mut ax);
        for i in 0..n {
            if let Some(ri) = r.get_mut(i) {
                *ri = b.get(i).copied().unwrap_or(0.0) - ax.get(i).copied().unwrap_or(0.0);
            }
        }
        let beta = norm2(&r);
        if !beta.is_finite() {
            return Err(Error::Singular("GMRES residual became non-finite".into()));
        }
        rel_res = beta / b_norm;
        if rel_res <= options.tolerance {
            return Ok(GmresStats { iterations: total_iters, relative_residual: rel_res });
        }

        // v_0 = r / beta
        if let Some(v0) = v.get_mut(0..n) {
            for (dst, &ri) in v0.iter_mut().zip(&r) {
                *dst = ri / beta;
            }
        }
        g.fill(0.0);
        if let Some(g0) = g.get_mut(0) {
            *g0 = beta;
        }
        h.fill(0.0);

        let steps = m.min(options.max_iterations - total_iters);
        let mut k_done = 0usize;

        for j in 0..steps {
            // z = M⁻¹ v_j; w = A z
            let vj_slice = v.get(j * n..(j + 1) * n).unwrap_or_default();
            precond.apply(vj_slice, &mut z);
            a.mul(&z, &mut w);

            // Twice Modified Gram–Schmidt for orthogonalization against V[0..=j].
            for _pass in 0..2 {
                for i in 0..=j {
                    let vi = v.get(i * n..(i + 1) * n).unwrap_or_default();
                    let hij = dot(&w, vi);
                    if let Some(slot) = h.get_mut(j * (m + 1) + i) {
                        *slot += hij;
                    }
                    for (wi, &vii) in w.iter_mut().zip(vi) {
                        *wi -= hij * vii;
                    }
                }
            }
            let h_next = norm2(&w);
            if let Some(slot) = h.get_mut(j * (m + 1) + j + 1) {
                *slot = h_next;
            }
            if h_next > 0.0
                && let Some(vnext) = v.get_mut((j + 1) * n..(j + 2) * n)
            {
                for (dst, &wi) in vnext.iter_mut().zip(&w) {
                    *dst = wi / h_next;
                }
            }

            // Apply previous Givens rotations to column j of H.
            for i in 0..j {
                let c = cs.get(i).copied().unwrap_or(1.0);
                let s = sn.get(i).copied().unwrap_or(0.0);
                let hi = h.get(j * (m + 1) + i).copied().unwrap_or(0.0);
                let hi1 = h.get(j * (m + 1) + i + 1).copied().unwrap_or(0.0);
                if let Some(slot) = h.get_mut(j * (m + 1) + i) {
                    *slot = c * hi + s * hi1;
                }
                if let Some(slot) = h.get_mut(j * (m + 1) + i + 1) {
                    *slot = -s * hi + c * hi1;
                }
            }

            // New Givens rotation to zero H[j+1, j].
            let hjj = h.get(j * (m + 1) + j).copied().unwrap_or(0.0);
            let hj1j = h.get(j * (m + 1) + j + 1).copied().unwrap_or(0.0);
            let denom = libm::hypot(hjj, hj1j);
            let (cj, sj) = if denom > 0.0 { (hjj / denom, hj1j / denom) } else { (1.0, 0.0) };
            if let Some(slot) = cs.get_mut(j) {
                *slot = cj;
            }
            if let Some(slot) = sn.get_mut(j) {
                *slot = sj;
            }
            if let Some(slot) = h.get_mut(j * (m + 1) + j) {
                *slot = cj * hjj + sj * hj1j;
            }
            if let Some(slot) = h.get_mut(j * (m + 1) + j + 1) {
                *slot = 0.0;
            }
            let gj = g.get(j).copied().unwrap_or(0.0);
            if let Some(slot) = g.get_mut(j) {
                *slot = cj * gj;
            }
            if let Some(slot) = g.get_mut(j + 1) {
                *slot = -sj * gj;
            }

            total_iters += 1;
            k_done = j + 1;
            rel_res = g.get(j + 1).copied().unwrap_or(0.0).abs() / b_norm;
            if rel_res <= options.tolerance || h_next == 0.0 {
                break;
            }
        }

        // Back-substitution for upper triangular H[0..k_done, 0..k_done] y = g[0..k_done].
        for i in (0..k_done).rev() {
            let mut sum = g.get(i).copied().unwrap_or(0.0);
            for j in (i + 1)..k_done {
                sum -= h.get(j * (m + 1) + i).copied().unwrap_or(0.0) * y.get(j).copied().unwrap_or(0.0);
            }
            let hii = h.get(i * (m + 1) + i).copied().unwrap_or(0.0);
            if !(hii.abs() > 0.0 && hii.is_finite()) {
                return Err(Error::Singular("GMRES Hessenberg matrix is singular".into()));
            }
            if let Some(slot) = y.get_mut(i) {
                *slot = sum / hii;
            }
        }

        // Update x += M⁻¹ (V[0..k_done] y).
        w.fill(0.0);
        for j in 0..k_done {
            let yj = y.get(j).copied().unwrap_or(0.0);
            let vj = v.get(j * n..(j + 1) * n).unwrap_or_default();
            for (wi, &vji) in w.iter_mut().zip(vj) {
                *wi += yj * vji;
            }
        }
        precond.apply(&w, &mut z);
        for (xi, &zi) in x.iter_mut().zip(&z) {
            *xi += zi;
        }

        if rel_res <= options.tolerance {
            // Confirm true residual norm.
            a.mul(x, &mut ax);
            let true_res: f64 = b.iter().zip(&ax).map(|(bi, ai)| (bi - ai) * (bi - ai)).sum::<f64>().sqrt() / b_norm;
            if true_res <= options.tolerance * 10.0 {
                return Ok(GmresStats { iterations: total_iters, relative_residual: true_res });
            }
        }
    }

    Err(Error::NotConverged(format!(
        "GMRES did not converge in {} iterations (relative residual {rel_res:.3e}, tolerance {:.3e})",
        options.max_iterations, options.tolerance
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a nonsymmetric 1D upwind advection–diffusion tridiagonal CSR matrix of size n:
    /// (2 D + v h) u_i − (D + v h) u_{i-1} − D u_{i+1} = b_i.
    fn advection_diffusion_1d(n: usize, d: f64, vh: f64) -> Csr<f64> {
        let mut ptr = Vec::with_capacity(n + 1);
        let mut idx = Vec::new();
        let mut val = Vec::new();
        ptr.push(0);
        for i in 0..n {
            if i > 0 {
                idx.push(i - 1);
                val.push(-(d + vh));
            }
            idx.push(i);
            val.push(2.0 * d + vh);
            if i + 1 < n {
                idx.push(i + 1);
                val.push(-d);
            }
            ptr.push(idx.len());
        }
        Csr { n, ptr, idx, val }
    }

    #[test]
    fn solves_nonsymmetric_advection_dominated_system() {
        let n = 120;
        let a = advection_diffusion_1d(n, 1.0, 25.0);
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64 + 1.0) / n as f64).sin()).collect();
        let mut b = vec![0.0; n];
        a.mul(&x_true, &mut b);
        let precond = Preconditioner::ilu0(&a).unwrap();
        let mut x = vec![0.0; n];
        let stats = solve_gmres(&a, &precond, &b, &mut x, GmresOptions::default()).unwrap();
        // Tridiagonal ILU(0) is exact LU, so GMRES should converge in 1 iteration!
        assert!(stats.iterations <= 2, "expected ≤ 2 iterations on tridiagonal, got {}", stats.iterations);
        assert!(stats.relative_residual < 1e-12);
        let err = x.iter().zip(&x_true).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-11, "max error {err}");
    }

    #[test]
    fn solves_2d_nonsymmetric_grid_and_is_thread_deterministic() {
        // 20 × 20 2D upwind advection–diffusion grid (nonsymmetric 5-point stencil).
        let nx = 20;
        let ny = 20;
        let n = nx * ny;
        let mut ptr = Vec::with_capacity(n + 1);
        let mut idx = Vec::new();
        let mut val = Vec::new();
        ptr.push(0);
        let (d, vx, vy) = (1.0, 12.0, 5.0);
        for iy in 0..ny {
            for ix in 0..nx {
                let r = iy * nx + ix;
                if iy > 0 {
                    idx.push((iy - 1) * nx + ix);
                    val.push(-(d + vy));
                }
                if ix > 0 {
                    idx.push(iy * nx + (ix - 1));
                    val.push(-(d + vx));
                }
                idx.push(r);
                val.push(4.0 * d + vx + vy);
                if ix + 1 < nx {
                    idx.push(iy * nx + (ix + 1));
                    val.push(-d);
                }
                if iy + 1 < ny {
                    idx.push((iy + 1) * nx + ix);
                    val.push(-d);
                }
                ptr.push(idx.len());
            }
        }
        let a = Csr { n, ptr, idx, val };
        let x_true: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64 * 0.13).cos()).collect();
        let mut b = vec![0.0; n];
        a.mul(&x_true, &mut b);
        let precond = Preconditioner::ilu0(&a).unwrap();

        let solve_with = |threads: usize| {
            fieldcraft_parallel::with_threads(threads, || {
                let mut x = vec![0.0; n];
                let stats = solve_gmres(&a, &precond, &b, &mut x, GmresOptions::default()).unwrap();
                (x, stats)
            })
        };
        let (x1, s1) = solve_with(1);
        let (x4, s4) = solve_with(4);
        assert_eq!(x1, x4, "GMRES must be bit-for-bit identical across thread counts");
        assert_eq!(s1.iterations, s4.iterations);
        let err = x1.iter().zip(&x_true).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-9, "max error {err}, stats={s1:?}");
    }
}
