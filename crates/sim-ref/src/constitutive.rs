//! Snow constitutive model (f64 reference): Hencky elasticity + cohesive Modified Cam-Clay.
//! Mirrored in `sim-core/shaders/mpm.wgsl` (`svd2`, `hencky_tau`, `return_map`).

use crate::{M2, mul};
use sim_model::SnowMaterial;

/// Row-major rotation by angle `a`.
pub fn rot(a: f64) -> M2 {
    let (s, c) = a.sin_cos();
    [[c, -s], [s, c]]
}

/// Closed-form 2x2 SVD (Blinn): F = U · diag(sig) · Vt, with U and Vt rotations.
/// `sig[1]` may be negative if det(F) < 0.
pub fn svd2(f: M2) -> (M2, [f64; 2], M2) {
    let (a, b, c, d) = (f[0][0], f[0][1], f[1][0], f[1][1]);
    let e = 0.5 * (a + d);
    let ff = 0.5 * (a - d);
    let g = 0.5 * (c + b);
    let h = 0.5 * (c - b);
    let q = (e * e + h * h).sqrt();
    let r = (ff * ff + g * g).sqrt();
    let a1 = g.atan2(ff);
    let a2 = h.atan2(e);
    let theta = 0.5 * (a2 - a1);
    let phi = 0.5 * (a2 + a1);
    (rot(phi), [q + r, q - r], rot(theta))
}

/// Material constants used by the solver, precomputed from `SnowMaterial`.
#[derive(Debug, Clone, Copy)]
pub struct MatConst {
    pub mu: f64,
    pub lambda: f64,
    pub kappa: f64,
    pub density: f64,
    pub m: f64,
    pub beta: f64,
    pub xi: f64,
    pub soften: f64,
    pub m_res: f64,
}

impl MatConst {
    /// 3D material constants (bulk modulus and Drucker–Prager slope differ from 2D).
    pub fn from3(s: &SnowMaterial) -> Self {
        Self { kappa: s.bulk3() as f64, m_res: s.residual_m3() as f64, ..Self::from(s) }
    }
}

impl From<&SnowMaterial> for MatConst {
    fn from(s: &SnowMaterial) -> Self {
        let (mu, lambda) = s.lame();
        Self {
            mu: mu as f64,
            lambda: lambda as f64,
            kappa: (mu + lambda) as f64,
            density: s.density as f64,
            m: s.friction_m as f64,
            beta: s.cohesion_beta as f64,
            xi: s.hardening_xi as f64,
            soften: s.softening_strain as f64,
            m_res: s.residual_m() as f64,
        }
    }
}

const SIG_MIN: f64 = 0.05;
const SIG_MAX: f64 = 20.0;

/// Hencky strain from singular values (clamped against degenerate compression/stretch).
fn hencky(sig: [f64; 2]) -> [f64; 2] {
    [sig[0].clamp(SIG_MIN, SIG_MAX).ln(), sig[1].abs().clamp(SIG_MIN, SIG_MAX).ln()]
}

/// Kirchhoff stress τ (row-major) of the elastic deformation gradient.
pub fn kirchhoff(f: M2, mat: &MatConst) -> M2 {
    let (u, sig, _) = svd2(f);
    let eps = hencky(sig);
    let tr = eps[0] + eps[1];
    let t = [2.0 * mat.mu * eps[0] + mat.lambda * tr, 2.0 * mat.mu * eps[1] + mat.lambda * tr];
    // U diag(t) Uᵀ
    let ut = [[u[0][0] * t[0], u[0][1] * t[1]], [u[1][0] * t[0], u[1][1] * t[1]]];
    mul(ut, [[u[0][0], u[1][0]], [u[0][1], u[1][1]]])
}

/// Consolidation pressure from the hardening state.
pub fn p0(alpha: f64, mat: &MatConst) -> f64 {
    mat.kappa * (mat.xi * (-alpha).max(0.0)).sinh()
}

/// Yield function: > 0 means outside the elastic region.
pub fn yield_fn(p: f64, q: f64, p0: f64, mat: &MatConst) -> f64 {
    (1.0 + 2.0 * mat.beta) * q * q + mat.m * mat.m * (p + mat.beta * p0) * (p - p0)
}

/// Closest point on the axis-aligned ellipse (x/A)² + (y/B)² = 1 to an outside point
/// (u, v) with u, v ≥ 0. Newton on the Lagrange multiplier, started where the secular
/// function is non-negative so the iteration converges monotonically.
pub fn closest_on_ellipse(a: f64, b: f64, u: f64, v: f64) -> (f64, f64) {
    let (a2, b2) = (a * a, b * b);
    let mut t = (a * u - a2).max(b * v - b2);
    for _ in 0..16 {
        let (pa, pb) = (a * u / (t + a2), b * v / (t + b2));
        let g = pa * pa + pb * pb - 1.0;
        let dg = -2.0 * (pa * pa / (t + a2) + pb * pb / (t + b2));
        if g.abs() < 1e-14 || dg == 0.0 {
            break;
        }
        t -= g / dg;
    }
    (a2 * u / (t + a2), b2 * v / (t + b2))
}

/// Project (p, q) onto the yield surface along the energy-norm closest point
/// (associative flow). Returns the new (p, q).
pub fn project(p: f64, q: f64, p0: f64, mat: &MatConst) -> (f64, f64) {
    if p0 <= 1e-9 {
        return (0.0, 0.0);
    }
    // Energy-norm scaling: elastic energy = p²/(2κ) + q²/(6μ).
    let s1 = (2.0 * mat.kappa).sqrt();
    let s2 = (6.0 * mat.mu).sqrt();
    let pc = 0.5 * p0 * (1.0 - mat.beta);
    let a = 0.5 * p0 * (1.0 + mat.beta);
    let b = mat.m * a / (1.0 + 2.0 * mat.beta).sqrt();
    let y0 = (p - pc) / s1;
    let (x0, x1) = closest_on_ellipse(a / s1, b / s2, y0.abs(), q / s2);
    (pc + y0.signum() * x0 * s1, x1 * s2)
}

/// Plastic return mapping on the trial elastic deformation gradient.
/// Returns the corrected F_e and updates α (log of plastic volume change) and damage.
pub fn return_map(f: M2, alpha: &mut f64, damage: &mut f64, mat: &MatConst) -> M2 {
    let (u, sig, vt) = svd2(f);
    let eps = hencky(sig);
    let tr = eps[0] + eps[1];
    let p = -mat.kappa * tr;
    let dev = [eps[0] - 0.5 * tr, eps[1] - 0.5 * tr];
    let dev_norm = (dev[0] * dev[0] + dev[1] * dev[1]).sqrt();
    let q = (1.5f64).sqrt() * 2.0 * mat.mu * dev_norm;

    let eps_new = if *damage >= 1.0 {
        // Granular: cohesionless Drucker–Prager cone, volume-preserving in shear.
        if p <= 0.0 {
            [0.0, 0.0] // no tensile strength: stress-free
        } else if q > mat.m_res * p {
            let k = mat.m_res * p / q;
            [dev[0] * k + 0.5 * tr, dev[1] * k + 0.5 * tr]
        } else {
            return f;
        }
    } else {
        let pz = p0(*alpha, mat) * (1.0 - *damage);
        if yield_fn(p, q, pz, mat) <= 0.0 {
            return f;
        }
        let (p_new, q_new) = project(p, q, pz, mat);
        let tr_new = -p_new / mat.kappa;
        let k = if dev_norm > 1e-12 { q_new / q } else { 0.0 };
        let e = [dev[0] * k + 0.5 * tr_new, dev[1] * k + 0.5 * tr_new];
        let dp = ((eps[0] - e[0]).powi(2) + (eps[1] - e[1]).powi(2)).sqrt();
        *damage = (*damage + dp / mat.soften).min(1.0);
        e
    };
    *alpha += tr - (eps_new[0] + eps_new[1]);

    // Keep the sign of a reflected second singular value.
    let s1 = if sig[1] < 0.0 { -eps_new[1].exp() } else { eps_new[1].exp() };
    let e0 = eps_new[0].exp();
    let us = [[u[0][0] * e0, u[0][1] * s1], [u[1][0] * e0, u[1][1] * s1]];
    mul(us, vt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_model::presets;

    const I2_ROT_FREE: M2 = [[1.0, 0.0], [0.0, 1.0]];

    fn close(a: M2, b: M2, tol: f64) -> bool {
        (0..2).all(|i| (0..2).all(|j| (a[i][j] - b[i][j]).abs() < tol))
    }

    #[test]
    fn svd_reconstructs() {
        let cases: [M2; 5] = [
            [[1.2, 0.3], [-0.1, 0.8]],
            [[0.9, -0.4], [0.5, 1.1]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, -1.0], [1.0, 0.0]],
            [[1.0, 0.2], [0.3, -0.5]], // det < 0
        ];
        for f in cases {
            let (u, s, vt) = svd2(f);
            let r = mul([[u[0][0] * s[0], u[0][1] * s[1]], [u[1][0] * s[0], u[1][1] * s[1]]], vt);
            assert!(close(r, f, 1e-12), "{f:?} -> {r:?}");
            assert!(s[0] >= s[1].abs() - 1e-12);
        }
    }

    #[test]
    fn ellipse_projection_lands_on_ellipse_and_is_orthogonal() {
        let (a, b) = (2.0, 0.7);
        for (u, v) in [(3.0, 1.0), (0.1, 2.0), (5.0, 0.0), (0.0, 3.0), (1.9, 0.6)] {
            let (x, y) = closest_on_ellipse(a, b, u, v);
            assert!(((x / a).powi(2) + (y / b).powi(2) - 1.0).abs() < 1e-9, "({u},{v})");
            // (u - x, v - y) must be parallel to the normal (x/a², y/b²).
            let cross = (u - x) * (y / (b * b)) - (v - y) * (x / (a * a));
            assert!(cross.abs() < 1e-9, "({u},{v}) cross {cross}");
        }
    }

    #[test]
    fn return_map_ends_on_yield_surface() {
        let mat = MatConst::from(&presets::WEAK);
        let alpha0 = presets::WEAK.alpha0() as f64;
        // Shear, tension, and compression states well outside the yield surface.
        for f in [
            [[1.0, 0.2], [0.0, 1.0]],
            [[1.08, 0.0], [0.0, 1.08]],
            [[0.7, 0.0], [0.0, 0.7]],
            [[0.98, 0.15], [0.05, 0.97]],
        ] {
            let mut alpha = alpha0;
            let fe = return_map(f, &mut alpha, &mut 0.0, &mat);
            let (_, sig, _) = svd2(fe);
            let eps = hencky(sig);
            let tr = eps[0] + eps[1];
            let p = -mat.kappa * tr;
            let q = 1.5f64.sqrt() * 2.0 * mat.mu * ((eps[0] - 0.5 * tr).powi(2) + (eps[1] - 0.5 * tr).powi(2)).sqrt();
            let y = yield_fn(p, q, p0(alpha0, &mat), &mat);
            let scale = p0(alpha0, &mat).powi(2);
            assert!(y.abs() < 1e-6 * scale, "F={f:?}: y/p0² = {}", y / scale);
        }
    }

    #[test]
    fn dilation_softens_and_compaction_hardens() {
        let mat = MatConst::from(&presets::WEAK);
        let alpha0 = presets::WEAK.alpha0() as f64;
        // Tension (beyond -β p0) → plastic dilation → α increases → weaker.
        let mut a = alpha0;
        return_map([[1.1, 0.0], [0.0, 1.1]], &mut a, &mut 0.0, &mat);
        assert!(a > alpha0);
        // Strong compression (beyond p0) → compaction → α decreases → stronger.
        let mut a = alpha0;
        return_map([[0.6, 0.0], [0.0, 0.6]], &mut a, &mut 0.0, &mat);
        assert!(a < alpha0);
    }

    #[test]
    fn plastic_strain_damages_and_damaged_snow_is_frictional() {
        let mat = MatConst::from(&presets::WEAK);
        let mut alpha = presets::WEAK.alpha0() as f64;
        let mut damage = 0.0;
        // Large shear: yields and accumulates damage.
        return_map([[1.0, 0.3], [0.0, 1.0]], &mut alpha, &mut damage, &mat);
        assert!(damage > 0.0);
        // Fully damaged: no tensile strength...
        let mut damage = 1.0;
        let fe = return_map([[1.05, 0.0], [0.0, 1.05]], &mut alpha, &mut damage, &mat);
        assert!(close(fe, I2_ROT_FREE, 1e-9), "{fe:?}");
        // ...but frictional strength under pressure: q = M_res·p after projection.
        let fe = return_map([[0.99, 0.2], [0.0, 0.99]], &mut alpha, &mut damage, &mat);
        let (_, sig, _) = svd2(fe);
        let eps = hencky(sig);
        let tr = eps[0] + eps[1];
        let p = -mat.kappa * tr;
        let q = 1.5f64.sqrt() * 2.0 * mat.mu * ((eps[0] - 0.5 * tr).powi(2) + (eps[1] - 0.5 * tr).powi(2)).sqrt();
        assert!(p > 0.0 && (q - mat.m_res * p).abs() < 1e-6 * p, "p {p} q {q}");
    }

    #[test]
    fn elastic_states_are_untouched() {
        let mat = MatConst::from(&presets::SLAB);
        let mut alpha = presets::SLAB.alpha0() as f64;
        let f = [[1.001, 0.0005], [0.0, 0.999]];
        assert_eq!(return_map(f, &mut alpha, &mut 0.0, &mat), f);
        assert_eq!(alpha, presets::SLAB.alpha0() as f64);
    }
}
