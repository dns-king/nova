use nova_reference::{DEFAULT_EPSILON, ReferenceInterpreter, Result, Tensor};

pub struct Generator(u32);
impl Generator {
    pub fn new() -> Self {
        Self(42)
    }
    pub fn tensor(&mut self, shape: &[usize], scale: f32) -> Result<Tensor> {
        Tensor::from_fn(shape, |_| {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            ((self.0 >> 8) as f32 / 8388608. - 1.) * scale
        })
    }
}

pub struct Block {
    pub x: Tensor,
    pub w1: Tensor,
    pub b1: Tensor,
    pub w2: Tensor,
    pub b2: Tensor,
    pub gamma: Tensor,
    pub beta: Tensor,
}
impl Block {
    pub fn new(seq: usize, h: usize, d: usize) -> Result<Self> {
        let mut g = Generator::new();
        Ok(Self {
            x: g.tensor(&[seq, h], 1.)?,
            w1: g.tensor(&[h, d], (3. / h as f32).sqrt())?,
            b1: g.tensor(&[d], 0.01)?,
            w2: g.tensor(&[d, h], (3. / d as f32).sqrt())?,
            b2: g.tensor(&[h], 0.01)?,
            gamma: Tensor::ones(&[h])?,
            beta: Tensor::zeros(&[h])?,
        })
    }
    pub fn parameters(&self) -> usize {
        [
            &self.w1,
            &self.b1,
            &self.w2,
            &self.b2,
            &self.gamma,
            &self.beta,
        ]
        .iter()
        .map(|t| t.numel())
        .sum()
    }
    pub fn run(&self) -> Result<Tensor> {
        let e = ReferenceInterpreter::new();
        let h = e.gelu(&e.add(&e.matmul(&self.x, &self.w1)?, &self.b1)?)?;
        let z = e.add(&e.matmul(&h, &self.w2)?, &self.b2)?;
        e.layer_norm(
            &e.add(&z, &self.x)?,
            &self.gamma,
            &self.beta,
            DEFAULT_EPSILON,
        )
    }
}
