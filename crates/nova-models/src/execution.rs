use super::*;
use nova_fusion::Config as Fusion;
use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_memory::MemoryPlan;
use nova_runtime::{GraphExecutor, Workspace};

pub(super) fn kernel() -> Kernel {
    Kernel::Hierarchical(
        Micro::new(Width::Eight, 2, 16).unwrap(),
        Tile::new(64, 128, 16).unwrap(),
        Order::Mkn,
    )
}
pub(super) fn executor(workers: usize) -> Result<GraphExecutor> {
    if workers == 1 {
        return Ok(GraphExecutor::with_kernel(kernel()));
    }
    Ok(GraphExecutor::with_parallel(
        kernel(),
        nova_parallel::Context::new(nova_parallel::Config {
            workers,
            strategy: nova_parallel::Strategy::Tiles,
            grain: 2,
            minimum_work: 1024,
        })?,
    ))
}
// The graph owns the nodes borrowed by the plan. Keep the chain on the
// session stack until a different shape or output set arrives.
pub(super) fn serve(model: Model, ex: GraphExecutor, cfg: Config, rx: Receiver<Request>) {
    let Ok(mut req) = rx.recv() else { return };
    loop {
        match session(&model, &ex, cfg, &rx, &mut req) {
            Ok(false) => return,
            Ok(true) => (),
            Err(err) => {
                let _ = req.reply.send(Err(err));
                let Ok(next) = rx.recv() else { return };
                req = next;
            }
        }
    }
}
fn session(
    model: &Model,
    ex: &GraphExecutor,
    cfg: Config,
    rx: &Receiver<Request>,
    req: &mut Request,
) -> Result<bool> {
    let start = Instant::now();
    let s = req.tokens.padded;
    let diagnostic = req.diagnostic;
    let c = EncoderConfig {
        epsilon: model.epsilon,
        ..EncoderConfig::standard(s)
    };
    let m = c.build(6).map_err(|e| anyhow::anyhow!("{e}"))?;
    let ids: Vec<_> = m
        .layers
        .iter()
        .skip(if diagnostic { 0 } else { 5 })
        .map(|l| l[11])
        .collect();
    let build_ms = ms(start);
    let now = Instant::now();
    let p = m.graph.compile(&ids)?;
    let compile_ms = ms(now);
    let now = Instant::now();
    let fusion = match cfg.strategy {
        Strategy::Combined => Fusion::all().with_attention(),
        Strategy::Dense => Fusion::all(),
        Strategy::RowOnly => Fusion::default().with_attention(),
        _ => Fusion::default(),
    };
    let schedule = ex.discover(&p, fusion).schedule()?;
    let fusion_ms = ms(now);
    let now = Instant::now();
    let mem = MemoryPlan::with_workers(&schedule, nova_memory::Strategy::BestFit, cfg.workers)?;
    let stats = mem.statistics();
    let planning_ms = ms(now);
    let now = Instant::now();
    let mut workspace = if cfg.strategy == Strategy::Allocating {
        None
    } else {
        Some(Workspace::new(&mem, 1 << 26)?)
    };
    let reserve_ms = ms(now);
    let mut hit = false;
    loop {
        let now = Instant::now();
        let (x, mask) = model.prepare(&req.tokens)?;
        let input_ms = ms(now);
        let now = Instant::now();
        let bindings = args(&model.layers).chain([("x", &x), ("mask", &mask)]);
        let outputs = match workspace.as_mut() {
            Some(ws) => ex.run_with_workspace(&mem, ws, bindings)?,
            None => ex.run_physical(&schedule, bindings)?,
        };
        let encoder_ms = ms(now);
        let now = Instant::now();
        let mut values = masked_mean(outputs.last().unwrap().data(), &req.tokens.mask)?;
        let pool_ms = ms(now);
        let mut states = vec![];
        if diagnostic {
            states.push(x.data().to_vec());
            states.extend(outputs.iter().map(|x| x.data().to_vec()));
            states.push(values.clone());
        }
        let now = Instant::now();
        normalize(&mut values)?;
        let normalize_ms = ms(now);
        let setup = |v| if hit { 0. } else { v };
        let profile = json!({
            "hit":hit,"build_ms":setup(build_ms),"compile_ms":setup(compile_ms),
            "fusion_ms":setup(fusion_ms),"planning_ms":setup(planning_ms),"reserve_ms":setup(reserve_ms),
            "input_ms":input_ms,"encoder_ms":encoder_ms,"pool_ms":pool_ms,"normalize_ms":normalize_ms,
            "workspace":if workspace.is_some(){stats.workspace}else{0},
            "attention":stats.attention,"peak":stats.peak,"outputs":stats.outputs,
            "graph_nodes":m.graph.nodes().len(),"plan_nodes":p.nodes().len(),
            "node_bytes":m.graph.nodes().next().map(std::mem::size_of_val).unwrap_or(0),
            "plan_header":std::mem::size_of_val(&p)
        });
        if req
            .reply
            .send(Ok(Output {
                values,
                states,
                profile,
            }))
            .is_err()
        {
            return Ok(false);
        }
        let Ok(next) = rx.recv() else {
            return Ok(false);
        };
        *req = next;
        if req.tokens.padded != s || req.diagnostic != diagnostic {
            return Ok(true);
        }
        hit = true;
    }
}
