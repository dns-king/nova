use super::*;
use nova_kernels::{Micro, Tile};
use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};
use std::fmt::Write;

/// Immutable canonical module, binary constants and deployment specifications.
pub struct Source {
    pub(crate) rust: String,
    pub(crate) data: Vec<u8>,
    pub(crate) spec: Json,
    pub(crate) parallel: bool,
}
impl Source {
    /// Inspect the specialized library module without invoking a toolchain.
    pub fn rust(&self) -> &str {
        &self.rust
    }
    /// Versioned constant data for include_bytes.
    pub fn constants(&self) -> &[u8] {
        &self.data
    }
    /// Static deployment contract.
    pub fn metadata(&self) -> &Json {
        &self.spec
    }
}
fn tile(t: Tile) -> String {
    let [m, n, k] = t.dimensions();
    format!("Tile::new({m},{n},{k})?")
}
fn micro(m: Micro) -> String {
    let (w, r, c) = m.dimensions();
    format!("Micro::new(Width::{w:?},{r},{c}).map_err(|_|Error::Format)?")
}
fn kernel(k: Kernel) -> String {
    match k {
        Kernel::Register(m) => format!("Kernel::Register({})", micro(m)),
        Kernel::Hierarchical(m, t, o) => format!(
            "Kernel::Hierarchical({},{},Order::{o:?})",
            micro(m),
            tile(t)
        ),
        Kernel::Reference => "Kernel::Reference".into(),
        Kernel::Reordered => "Kernel::Reordered".into(),
        Kernel::Vector(w) => format!("Kernel::Vector(Width::{w:?})"),
        Kernel::Blocked(t, o) => format!("Kernel::Blocked({},Order::{o:?})", tile(t)),
    }
}
impl Value {
    fn data(&self) -> String {
        match self.place {
            Place::Input(i) => format!("input[{i}].data()"),
            Place::Constant(i) => format!("ws.constants[{i}].data()"),
            Place::Scratch(i) => format!("&ws.buffer_{i}[..{}]", self.len),
            Place::Output(i) => format!("output_{i}.data()"),
        }
    }
    fn tensor(&self) -> String {
        match self.place {
            Place::Input(i) => format!("wire::copy(input[{i}])?"),
            Place::Constant(i) => format!("wire::copy(&ws.constants[{i}])?"),
            Place::Output(i) => format!("output_{i}"),
            Place::Scratch(_) => unreachable!("validated outputs are pinned"),
        }
    }
}
impl Program {
    fn loops(&self, s: &Step) -> Option<String> {
        if !matches!(self.config.mode, Mode::Loops) {
            return None;
        }
        let v = &self.values[s.dest];
        let index = |j: usize| {
            let src = &self.values[s.args[j]];
            if src.shape == v.shape {
                Some(format!("x{j}[i]"))
            } else if src.shape.is_empty() {
                Some(format!("x{j}[0]"))
            } else if v.shape.len() == 2 && src.shape == v.shape[1..] {
                Some(format!("x{j}[i%{}]", src.len))
            } else {
                None
            }
        };
        let a = index(0)?;
        let expr = match (s.pattern, &s.op) {
            (None, Operation::Relu) => format!("ops::relu_value({a})"),
            (None, Operation::Add) => format!("{a}+{}", index(1)?),
            (None, Operation::Mul) => format!("{a}*{}", index(1)?),
            (Some(Pattern::AddRelu), _) => format!("ops::relu_value({a}+{})", index(1)?),
            (Some(Pattern::AddGelu), _) => format!("ops::gelu_value({a}+{})", index(1)?),
            (Some(Pattern::AddAdd), _) => format!("({a}+{})+{}", index(1)?, index(2)?),
            (Some(Pattern::MulAdd), _) => format!("({a}*{})+{}", index(1)?, index(2)?),
            _ => return None,
        };
        Some(format!("for i in 0..{} {{ dst[i]={expr}; }}", v.len))
    }
    fn call(&self, s: &Step, parallel: bool) -> Result<String> {
        use Pattern::*;
        let eps = || match s.op {
            Operation::LayerNorm(v) => format!("f32::from_bits({})", v.to_bits()),
            _ => unreachable!(),
        };
        let call = match s.pattern {
            Some(AddRelu) => "elementwise(x0,x1,Chain::Relu,dst)".into(),
            Some(AddGelu) => "elementwise(x0,x1,Chain::Gelu,dst)".into(),
            Some(AddAdd) => "elementwise(x0,x1,Chain::Add(x2),dst)".into(),
            Some(MulAdd) => "elementwise(x0,x1,Chain::ProductPlus(x2),dst)".into(),
            Some(Attention) => {
                let Operation::AttentionContext(h) = s.op else {
                    return Err(Error::Storage);
                };
                let id = self.buffers.len().checked_sub(1).ok_or(Error::Storage)?;
                let a = format!("ops::Attention::new([x0,x1,x2,x3,x4],{h})?");
                return Ok(if parallel {
                    format!("pool.attention({a},dst,&mut ws.buffer_{id})?;")
                } else {
                    format!("{a}.run(dst,&mut ws.buffer_{id})?;")
                });
            }
            Some(AddNorm) => format!("ops::add_norm_into(x0,x1,x2,x3,{},dst)", eps()),
            Some(p) => {
                let post = match p {
                    Bias => "Identity",
                    BiasRelu => "Relu",
                    BiasGelu => "Gelu",
                    BiasResidual => "Residual(x3)",
                    _ => unreachable!(),
                };
                if parallel {
                    return Ok(format!(
                        "pool.project({},x0,x1,x2,Post::{post},dst)?;",
                        kernel(self.config.kernel)
                    ));
                }
                let (m, c) = match self.config.kernel {
                    Kernel::Register(m) => (m, "None".into()),
                    Kernel::Hierarchical(m, t, o) => {
                        (m, format!("Some(({},Order::{o:?}))", tile(t)))
                    }
                    _ => return Err(Error::Kernel),
                };
                format!("project({},{c},x0,x1,x2,Post::{post},dst)", micro(m))
            }
            None => match s.op {
                Operation::Add => "ops::add_into(x0,x1,dst)".into(),
                Operation::Mul => "ops::mul_into(x0,x1,dst)".into(),
                Operation::Relu => "ops::relu_into(x0,dst)".into(),
                Operation::Gelu => "ops::gelu_into(x0,dst)".into(),
                Operation::AttentionScores(h) => {
                    return Ok(format!("ops::attention_scores_into(x0,x1,{h},dst)?;"));
                }
                Operation::AttentionContext(h) => {
                    return Ok(format!("ops::attention_context_into(x0,x1,{h},dst)?;"));
                }
                Operation::Softmax(a) => format!("ops::softmax_into(x0,{a},dst)"),
                Operation::LayerNorm(_) => format!("ops::layer_norm_into(x0,x1,x2,{},dst)", eps()),
                Operation::MatMul if parallel => {
                    format!("pool.matmul({},x0,x1,dst)", kernel(self.config.kernel))
                }
                Operation::MatMul => format!("{}.into_dest(x0,x1,dst)", kernel(self.config.kernel)),
                _ => return Err(Error::Storage),
            },
        };
        if parallel && !call.starts_with("pool.") {
            return Ok(format!(
                "pool.{}?;",
                call.strip_prefix("ops::").unwrap_or(&call)
            ));
        }
        Ok(format!("{call}?;"))
    }
    /// Emit fixed calls, static extents and independent storage fields.
    pub fn emit(&self) -> Result<Source> {
        self.generate(false)
    }
    /// Emit calls accepting a borrowed runtime pool. Inline loops remain serial.
    pub fn emit_parallel(&self) -> Result<Source> {
        self.generate(true)
    }
    fn generate(&self, parallel: bool) -> Result<Source> {
        let mut data = Vec::with_capacity(self.bytes.checked_add(8).ok_or(Error::Storage)?);
        data.extend(b"NVCT0001");
        for t in &self.constants {
            for v in t.data() {
                data.extend(v.to_le_bytes());
            }
        }
        let mut rust = String::new();
        macro_rules! line{($($a:tt)*)=>{{
writeln!(rust,$($a)*).unwrap();
if rust.len()>self.config.limits.source{return Err(Error::Budget("source"))}
}}}
        line!(
            "#![forbid(unsafe_code)]\n#![allow(unused_imports,unused_variables,dead_code)]\nuse crate::wire::{{self,Error,Result}};\nuse nova_core::Tensor;\nuse nova_reference::ops::{{self,View,Dest}};\nuse nova_kernels::*;"
        );
        line!("pub const INPUTS:[(&str,&[usize]);{}]=[", self.inputs.len());
        for (name, i) in &self.inputs {
            line!("    ({name:?},&{:?}),", self.values[*i].shape)
        }
        line!("];\npub struct Workspace {{\n    constants:Vec<Tensor>,");
        for i in 0..self.buffers.len() {
            line!("    buffer_{i}:Vec<f32>,")
        }
        line!(
            "}}\nimpl Workspace {{\n    pub fn new()->Result<Self>{{Self::load(include_bytes!(\"constants.bin\"))}}"
        );
        line!(
            "    pub fn load(bytes:&[u8])->Result<Self>{{\n        let constants=wire::constants(bytes,&["
        );
        for t in &self.constants {
            line!("            &{:?},", t.shape())
        }
        line!(
            "        ],&{:?})?;\n        Ok(Self{{constants,",
            Sha256::digest(&data).as_slice()
        );
        for (i, n) in self.buffers.iter().enumerate() {
            line!("            buffer_{i}:wire::buffer({n})?,")
        }
        line!(
            "        }})\n    }}\n    pub fn buffers(&self)->[&Vec<f32>;{}]{{[",
            self.buffers.len()
        );
        for i in 0..self.buffers.len() {
            line!("        &self.buffer_{i},")
        }
        let extra = if parallel {
            ",pool:&nova_parallel::Context"
        } else {
            ""
        };
        line!(
            "    ]}}\n}}\npub fn execute(args:&[(&str,&Tensor)],ws:&mut Workspace{extra})->Result<Vec<Tensor>>{{\n    let input=wire::bind(&INPUTS,args)?;"
        );
        for s in &self.steps {
            let v = &self.values[s.dest];
            let out = match v.place {
                Place::Scratch(i) => format!("&mut ws.buffer_{i}[..{}]", v.len),
                Place::Output(i) => {
                    line!("    let mut output_{i}=Tensor::zeros(&{:?})?;", v.shape);
                    format!("output_{i}.data_mut()")
                }
                _ => return Err(Error::Storage),
            };
            line!("    {{ // {:?} from {:?}", s.pattern, s.origins);
            let loops = self.loops(s);
            for (j, &id) in s.args.iter().enumerate() {
                let a = &self.values[id];
                let data = a.data();
                if loops.is_some() {
                    line!("        let x{j}={data};")
                } else if let (Mode::Calls, Place::Input(i)) = (self.config.mode, &a.place) {
                    line!("        let x{j}=View::from(input[{i}]);")
                } else {
                    line!("        let x{j}=View::new(&{:?},{data})?;", a.shape)
                }
            }
            if let Some(code) = loops {
                line!("        let dst={out};\n        {code}")
            } else {
                line!(
                    "        let dst=Dest::new(&{:?},{out})?;\n        {}",
                    v.shape,
                    self.call(s, parallel)?
                )
            }
            line!("    }}")
        }
        let count = if self.first.is_empty() {
            self.outputs.len()
        } else {
            self.first.len()
        };
        line!("    let mut results:Vec<Tensor>=Vec::with_capacity({count});");
        let mut shapes = vec![];
        let mut unique = self.outputs.iter();
        for i in 0..count {
            let j = self.first.get(i).copied().unwrap_or(i);
            if j == i {
                let v = &self.values[*unique.next().ok_or(Error::Storage)?];
                shapes.push(v.shape.as_slice());
                line!("    results.push({});", v.tensor())
            } else {
                shapes.push(shapes[j]);
                line!("    results.push(wire::copy(&results[{j}])?);")
            }
        }
        line!("    Ok(results)\n}}");
        let inputs = self
            .inputs
            .iter()
            .map(|(n, i)| (n, &self.values[*i].shape))
            .collect::<Vec<_>>();
        let mut spec = json!({"version":1,"generator":env!("CARGO_PKG_VERSION"),"inputs":inputs,"outputs":shapes,"copies":self.first,"kernel":format!("{:?}",self.config.kernel),"fusion":self.policy,"patterns":self.steps.iter().map(|s|format!("{:?}",s.pattern)).collect::<Vec<_>>(),"mode":format!("{:?}",self.config.mode),"strategy":format!("{:?}",self.strategy),"buffers":self.buffers,"workspace":self.workspace,"instructions":self.instructions(),"constant_bytes":self.bytes,"source_bytes":rust.len()});
        if parallel {
            spec["execution"] = json!("runtime-pool");
        }
        Ok(Source {
            rust,
            data,
            spec,
            parallel,
        })
    }
}
