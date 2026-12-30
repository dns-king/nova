//! Bounded FP64 log-latency ridge regression and bootstrap acquisition.
use super::*;
/// Fixed feature count excluding the intercept.
pub const FEATURES: usize = 29;
/// Static predictors only.
pub fn features(d: &Description) -> Vec<f64> {
    let [m, k, n] = d.dims.map(|x| x as f64);
    let c = d.candidate;
    let (id, [v, r, l], [a, b, z], order) = match c.kernel {
        Spec::Reference => (0, [0; 3], [0; 3], false),
        Spec::Reordered => (1, [0; 3], [0; 3], false),
        Spec::Blocked(t, o) => (2, [0; 3], t, o),
        Spec::Vector(w) => (3, [w, 0, 0], [0; 3], false),
        Spec::Register(x) => (4, x, [0; 3], false),
        Spec::Hierarchical(x, t, o) => (5, x, t, o),
    };
    let (workers, split, min) = c.pool.unwrap_or((0, Split::Rows, 0));
    let (policy, g) = match split {
        Split::Rows => (0, 1),
        Split::Tiles(g) => (1, g),
        Split::Dynamic(g) => (2, g),
        Split::Columns(g) => (3, g),
    };
    let mut x = vec![
        m.ln(),
        k.ln(),
        n.ln(),
        (d.flops as f64).ln_1p(),
        m / n,
        k / n,
        (d.workspace as f64).ln_1p(),
        d.groups as f64,
        d.physical as f64,
        d.direct as f64,
        (d.tasks as f64).ln_1p(),
        workers as f64,
        (min as f64).ln_1p(),
        (g as f64).ln_1p(),
        policy as f64,
        v as f64,
        r as f64,
        l as f64,
        a as f64,
        b as f64,
        z as f64,
        f64::from(order),
        n % (l.max(1) as f64) / n,
    ];
    x.extend((0..6).map(|i| f64::from(i == id)));
    x
}
/// Standardization, intercept and slope coefficients learned from training rows only.
#[derive(Clone, Debug)]
pub struct Ridge {
    mean: Vec<f64>,
    scale: Vec<f64>,
    intercept: f64,
    coef: Vec<f64>,
}
impl Ridge {
    /// Fit log positive latencies by Cholesky factorization of a regularized Gram matrix.
    pub fn fit(rows: &[(Vec<f64>, f64)], lambda: f64) -> Result<Self> {
        let n = rows.len();
        let p = rows.first().map_or(0, |r| r.0.len());
        if !(2..=4096).contains(&n)
            || !(1..=64).contains(&p)
            || !lambda.is_finite()
            || lambda <= 0.
            || rows.iter().any(|(x, y)| {
                x.len() != p || !y.is_finite() || *y <= 0. || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(Error::Model);
        }
        let mut mean = vec![0.; p];
        let mut scale = vec![0.; p];
        let mut intercept = 0.;
        for (x, y) in rows {
            intercept += y.ln() / n as f64;
            for j in 0..p {
                mean[j] += x[j] / n as f64;
            }
        }
        for (x, _) in rows {
            for j in 0..p {
                scale[j] += (x[j] - mean[j]).powi(2) / n as f64;
            }
        }
        for s in &mut scale {
            if !s.is_finite() {
                return Err(Error::Model);
            }
            *s = if *s < 1e-24 { 1. } else { s.sqrt() };
        }
        let mut a = vec![vec![0.; p]; p];
        let mut rhs = vec![0.; p];
        for (x, y) in rows {
            let z: Vec<_> = (0..p).map(|j| (x[j] - mean[j]) / scale[j]).collect();
            for i in 0..p {
                rhs[i] += z[i] * (y.ln() - intercept);
                for j in 0..=i {
                    a[i][j] += z[i] * z[j];
                }
            }
        }
        for i in 0..p {
            a[i][i] += lambda;
            for j in 0..=i {
                let t = a[i][j] - (0..j).map(|k| a[i][k] * a[j][k]).sum::<f64>();
                if !t.is_finite() || (i == j && t <= 0.) {
                    return Err(Error::Model);
                }
                a[i][j] = if i == j { t.sqrt() } else { t / a[j][j] };
            }
            rhs[i] = (rhs[i] - (0..i).map(|j| a[i][j] * rhs[j]).sum::<f64>()) / a[i][i];
        }
        for i in (0..p).rev() {
            rhs[i] = (rhs[i] - (i + 1..p).map(|j| a[j][i] * rhs[j]).sum::<f64>()) / a[i][i];
            if !rhs[i].is_finite() {
                return Err(Error::Model);
            }
        }
        Ok(Self {
            mean,
            scale,
            intercept,
            coef: rhs,
        })
    }
    /// Predict log latency in the original training unit.
    pub fn predict(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.coef.len() {
            return Err(Error::Model);
        }
        let y = self.intercept
            + x.iter()
                .enumerate()
                .map(|(i, x)| (x - self.mean[i]) / self.scale[i] * self.coef[i])
                .sum::<f64>();
        y.is_finite().then_some(y).ok_or(Error::Model)
    }
}
pub(crate) fn ensemble(rows: &[(Vec<f64>, f64)], seed: u64) -> Result<Vec<Ridge>> {
    let mut rng = Rng(seed);
    (0..8)
        .map(|_| {
            let sample: Vec<_> = (0..rows.len())
                .map(|_| rows[rng.index(rows.len())].clone())
                .collect();
            Ridge::fit(&sample, 1.)
        })
        .collect()
}
pub(crate) fn score(models: &[Ridge], d: &Description) -> Result<[f64; 3]> {
    let x = features(d);
    let values = models
        .iter()
        .map(|m| m.predict(&x))
        .collect::<Result<Vec<_>>>()?;
    let avg = values.iter().sum::<f64>() / values.len() as f64;
    let sd = (values.iter().map(|v| (v - avg).powi(2)).sum::<f64>() / values.len() as f64).sqrt();
    let score = avg - 0.5 * sd;
    if !score.is_finite() {
        return Err(Error::Model);
    }
    Ok([score, avg, sd])
}
