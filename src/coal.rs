/// Exact port of SINGER's `approx_coalescent_calculator.{hpp,cpp}`.
#[derive(Clone, Debug)]
pub struct ApproxCoalCalc {
    pub cut_time: f64,
    pub n0: i32,
}

impl ApproxCoalCalc {
    pub fn new(cut_time: f64) -> Self {
        Self { cut_time, n0: 0 }
    }

    pub fn set_n0(&mut self, n0: i32) {
        self.n0 = n0;
    }

    #[inline]
    pub fn update(&mut self, deleted_time: f64, inserted_time: f64) {
        if deleted_time > self.cut_time {
            self.n0 -= 1;
        }
        if inserted_time > self.cut_time {
            self.n0 += 1;
        }
    }

    #[inline]
    pub fn prob_integral(&self, mut x: f64) -> f64 {
        x -= self.cut_time;
        if self.n0 == 1 {
            return 1.0 - (-x).exp();
        }
        let n0 = self.n0 as f64;
        let v = n0 + (1.0 - n0) * (-0.5 * x).exp();
        let p = (-2.0 * v.ln() - 2.0 * n0 / v) / (1.0 - n0) / (1.0 - n0);
        debug_assert!(!p.is_nan());
        p
    }

    #[inline]
    pub fn prob(&self, x: f64, y: f64) -> f64 {
        let p1 = self.prob_integral(x);
        let p2 = self.prob_integral(y);
        (p2 - p1).max(0.0)
    }

    #[inline]
    pub fn find_median(&self, mut x: f64, mut y: f64) -> f64 {
        if x == y {
            return x;
        }
        if y - x <= 0.01 {
            return 0.5 * (x + y);
        }
        if self.n0 == 1 {
            let q = 0.5 * ((-x).exp() + (-y).exp());
            let t = -q.ln();
            debug_assert!(t >= x && t <= y);
            return t;
        }
        x -= self.cut_time;
        y -= self.cut_time;
        let n0 = self.n0 as f64;
        let nx = n0 + (1.0 - n0) * (-0.5 * x).exp();
        let ny = n0 + (1.0 - n0) * (-0.5 * y).exp();
        let nm = (nx * ny).sqrt();
        let mut z = 2.0 * (n0 - 1.0).ln() - 2.0 * (n0 - nm).ln();
        if y.is_infinite() {
            z = x + 1.0;
        }
        if z < x || z > y || z.is_nan() {
            z = 0.5 * (x + y);
        }
        z + self.cut_time
    }

    /// O(1) exact expected full-tree recombination weight `E_{T_coal}[r(rho, T)]`
    /// using the closed-form inverse CDF of `ApproxCoalCalc` with 16-point midpoint quadrature.
    #[inline]
    pub fn expected_recomb_weight(&self, rho: f64, coalesced: bool) -> f64 {
        if rho <= 0.0 || self.n0 <= 0 {
            return 0.0;
        }
        let n0 = self.n0 as f64;
        const K: usize = 16;
        let inv_k = 1.0 / (K as f64);
        let mut sum = 0.0;
        for i in 0..K {
            let q = ((i as f64) + 0.5) * inv_k;
            let u = if self.n0 == 1 {
                -(1.0 - q).ln()
            } else {
                let s = (1.0 - q).sqrt();
                2.0 * ((1.0 + (n0 - 1.0) * s) / (n0 * s)).ln()
            };
            let rp = if coalesced {
                let z = (rho * u).max(0.0);
                (-(-z).exp_m1()).min(0.999999)
            } else {
                rho * u * (-rho * u).exp()
            };
            sum += rp;
        }
        sum * inv_k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coal_calc_n1_and_n50() {
        let mut c1 = ApproxCoalCalc::new(0.0);
        c1.set_n0(1);
        assert!((c1.prob(0.0, f64::INFINITY) - 1.0).abs() < 1e-12);
        assert!((c1.find_median(0.0, f64::INFINITY) - 2.0_f64.ln()).abs() < 1e-12);

        let mut c50 = ApproxCoalCalc::new(0.1);
        c50.set_n0(50);
        let p = c50.prob(0.1, 0.5);
        assert!(p > 0.0);
        let m = c50.find_median(0.1, 0.5);
        assert!(m >= 0.1 && m <= 0.5);
        let m_inf = c50.find_median(0.5, f64::INFINITY);
        assert!((m_inf - 1.5).abs() < 1e-12);
    }
}
