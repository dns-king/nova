//! Exact attention and encoder differential coverage.
use nova_core::Tensor;
use nova_fusion::{Config, Pattern, Rejection, Schedule};
use nova_memory::{MemoryPlan, Strategy};
use nova_reference::ops::{self, Dest};
use nova_runtime::{GraphExecutor, Workspace};
use nova_transformer::*;
use nova_tune::verify;
#[path = "../examples/support/mod.rs"]
mod support;
fn small(s: usize, d: usize, h: usize) -> EncoderConfig {
    EncoderConfig {
        sequence: s,
        hidden: d,
        heads: h,
        intermediate: d * 2,
        epsilon: 1e-5,
    }
}
#[test]
fn invalid() -> Result<()> {
    let c = small(3, 8, 2);
    for x in [
        small(0, 8, 2),
        small(1, 8, 0),
        small(1, 8, 3),
        small(3, 0, 1),
        small(usize::MAX, 8, 2),
        EncoderConfig {
            intermediate: 0,
            ..c
        },
        EncoderConfig {
            epsilon: f32::NAN,
            ..c
        },
        EncoderConfig { epsilon: 0., ..c },
    ] {
        assert!(x.build(1).is_err())
    }
    assert!(c.build(0).is_err());
    assert!(padding(2, 3).is_err());
    let x = Tensor::zeros(&[3, 8])?;
    let y = Tensor::zeros(&[2, 8])?;
    let p = Tensor::zeros(&[2, 3, 3])?;
    assert!(ops::attention_scores(&x, &y, 2).is_err());
    assert!(ops::attention_context(&p, &y, 2).is_err());
    assert!(ops::attention_context(&p, &x, 1).is_err());
    assert!(
        ops::attention_scores_into((&x).into(), (&x).into(), 2, Dest::new(&[1], &mut [0.])?)
            .is_err()
    );
    assert!(
        ops::attention_context_into((&p).into(), (&x).into(), 2, Dest::new(&[1], &mut [0.])?)
            .is_err()
    );
    Ok(())
}
#[test]
fn extremes() -> Result<()> {
    for (s, d, h) in [
        (1, 1, 1),
        (3, 3, 3),
        (5, 7, 1),
        (13, 15, 3),
        (37, 32, 4),
        (59, 12, 3),
        (73, 8, 2),
        (127, 16, 4),
    ] {
        let c = small(s, d, h);
        let (g, id) = c.attention_graph()?;
        let p = g.compile(&[id])?;
        for n in [1, 2, 4] {
            let e = support::executor(n)?;
            let q = e.discover(&p, Config::all().with_attention()).schedule()?;
            assert_eq!(q.slot_count() + 4, p.slot_count());
            let m = MemoryPlan::with_workers(&q, Strategy::BestFit, n)?;
            m.validate()?;
            assert_eq!(m.statistics().workspace, 4 * s * s.min(n));
            assert!(Workspace::new(&m, m.statistics().workspace - 1).is_err());
            let mut w = Workspace::new(&m, m.statistics().workspace)?;
            for case in 0..16 {
                let mut b = fixture(&g, 42 + case)?;
                match case {
                    0 => {
                        b.insert("mask".into(), padding(s, s)?);
                    }
                    1..=3 => b
                        .get_mut(["q", "k", "v"][case as usize - 1])
                        .unwrap()
                        .data_mut()
                        .fill(0.),
                    4 => {
                        b.insert("mask".into(), padding(s, 0)?);
                    }
                    5 => {
                        b.insert("mask".into(), padding(s, 1)?);
                    }
                    6 => b.get_mut("mask").unwrap().data_mut()[s / 2] = f32::NEG_INFINITY,
                    7..=10 => {
                        b.get_mut("q").unwrap().data_mut()[0] =
                            [-0., f32::NAN, f32::INFINITY, f32::NEG_INFINITY][case as usize - 7]
                    }
                    11 => {
                        b.get_mut("mask").unwrap().data_mut()[0] = f32::NEG_INFINITY;
                        b.get_mut("v").unwrap().data_mut()[0] = f32::INFINITY;
                    }
                    12 | 13 => {
                        b.get_mut("k").unwrap().data_mut().fill(1e10);
                        b.get_mut("q").unwrap().data_mut().fill(if case == 12 {
                            1e10
                        } else {
                            -1e10
                        });
                    }
                    14 => {
                        b.get_mut("k").unwrap().data_mut().fill(1.);
                        b.get_mut("v").unwrap().data_mut().fill(2.);
                    }
                    _ => b.get_mut("k").unwrap().data_mut().fill(1e-8),
                }
                let expected = c.eager_attention(&b)?;
                if case == 4 {
                    assert!(expected.data().iter().all(|v| v.is_nan()))
                }
                if case == 5 {
                    for row in expected.data().chunks(d) {
                        assert_eq!(row, &b["v"].data()[..d])
                    }
                }
                if case == 11 {
                    assert!(expected.data()[0].is_nan())
                }
                let out = e.run_with_workspace(&m, &mut w, args(&b))?;
                verify(&[expected], &out)?;
            }
        }
    }
    Ok(())
}
#[test]
fn observable_and_shared() -> Result<()> {
    let c = small(5, 15, 3);
    let mut m = c.build(1)?;
    let ids = m.layers[0];
    let ex = support::executor(1)?;
    let config = Config::all().with_attention();
    for id in [ids[3], ids[4], ids[5], ids[6]] {
        let other = m.graph.relu(id)?;
        for (extra, reason) in [(id, Rejection::Requested), (other, Rejection::Shared)] {
            let p = m.graph.compile(&[ids[11], extra])?;
            let q = ex.discover(&p, config).schedule()?;
            assert!(
                q.candidates()
                    .iter()
                    .any(|x| x.pattern == Pattern::Attention && x.rejection == Some(reason))
            );
            let b = fixture(&m.graph, 42)?;
            verify(&ex.run(&p, args(&b))?, &ex.run_physical(&q, args(&b))?)?;
        }
    }
    Ok(())
}
#[test]
fn stack_and_rebinding() -> Result<()> {
    for c in [
        small(5, 8, 2),
        small(7, 12, 3),
        small(13, 16, 4),
        small(8, 32, 4),
        small(9, 64, 8),
    ] {
        let m = c.build(2)?;
        let ids = m.layers[1];
        let opt = nova_opt::Optimizer::default().optimize(&m.graph, &[ids[11]])?;
        let p = opt.plan();
        let e = support::executor(4)?;
        let q = e.discover(p, Config::all().with_attention()).schedule()?;
        assert_eq!(
            q.candidates()
                .iter()
                .filter(|x| x.pattern == Pattern::Attention && x.rejection.is_none())
                .count(),
            2
        );
        let mem = MemoryPlan::with_workers(&q, Strategy::BestFit, 4)?;
        assert_eq!(mem.statistics().attention, 16 * c.sequence);
        let mut ws = Workspace::new(&mem, 1 << 22)?;
        let mut outputs = vec![];
        for seed in [42, 43] {
            let mut b = fixture(&m.graph, seed)?;
            assert_ne!(b["l0.wq"], b["l1.wq"]);
            if seed == 43 {
                for name in ["l0.wq", "l0.wk", "l0.wv"] {
                    b.insert(
                        name.into(),
                        Tensor::from_fn(&[c.hidden, c.hidden], |i| {
                            if i / c.hidden == i % c.hidden { 1. } else { 0. }
                        })?,
                    );
                }
            }
            let expected = c.eager(&b, 2)?;
            let mask = b.insert("mask".into(), Tensor::scalar(0.)).unwrap();
            assert!(e.run_with_workspace(&mem, &mut ws, args(&b)).is_err());
            b.insert("mask".into(), mask);
            let out = e.run_with_workspace(&mem, &mut ws, args(&b))?;
            verify(&expected[11..], &out)?;
            verify(&out, &GraphExecutor::new().run(p, args(&b))?)?;
            outputs.push((out, expected));
        }
        verify(&outputs[0].0, &outputs[0].1[11..])?;
    }
    Ok(())
}
#[test]
fn heads_and_probabilities() -> Result<()> {
    let mut g = nova_ir::Graph::new();
    let x = g.input("x", &[3, 4])?;
    let a = g.attention_scores(x, x, 1)?;
    let b = g.attention_scores(x, x, 2)?;
    let c = g.attention_scores(x, x, 2)?;
    let diff = g.add(b, c)?;
    let prob = g.softmax(b, 2)?;
    let opt = nova_opt::Optimizer::default().optimize(&g, &[a, b, prob, diff])?;
    assert_eq!(opt.mapped(b)?, opt.mapped(c)?);
    let t = Tensor::from_fn(&[3, 4], |_| 1.)?;
    let r = GraphExecutor::new().run(opt.plan(), [("x", &t)])?;
    assert_eq!(r[0].shape(), [1, 3, 3]);
    assert_eq!(r[1].shape(), [2, 3, 3]);
    for row in r[2].data().chunks(3) {
        assert!(row.iter().all(|&x| x == 1. / 3.));
        assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-6)
    }
    Ok(())
}

#[test]
fn prepared_and_attributes() -> Result<()> {
    let c = small(7, 15, 3);
    let m = c.build(1)?;
    let b = fixture(&m.graph, 73)?;
    let ids = m.layers[0];
    let targets = [ids[11], ids[6], ids[7]];
    let p = m.graph.compile(&targets)?;
    assert_eq!(p.statistics()?.attention_flops, 4 * 7 * 7 * 15);
    let prepared =
        nova_opt::Optimizer::default().prepare(&m.graph, &targets, Default::default())?;
    let ex = GraphExecutor::new();
    verify(
        &ex.run(&p, args(&b))?,
        &prepared.materialize(ex.run(prepared.plan(), args(&b))?)?,
    )?;
    Ok(())
}
#[test]
fn illegal_axis_scale_mask_and_values() -> Result<()> {
    for bad in 0..4 {
        let mut g = nova_ir::Graph::new();
        let q = g.input("q", &[3, 4])?;
        let a = g.attention_scores(q, q, 2)?;
        let scale = g.input("scale", if bad == 0 { &[1] } else { &[] })?;
        let mul = g.mul(a, scale)?;
        let mask = g.input("mask", if bad == 1 { &[1] } else { &[3] })?;
        let add = g.add(mul, mask)?;
        let p = g.softmax(add, if bad == 2 { 1 } else { 2 })?;
        let v = g.input("v", &[3, if bad == 3 { 6 } else { 4 }])?;
        let ctx = g.attention_context(p, v, 2)?;
        let plan = g.compile(&[ctx])?;
        let schedule = GraphExecutor::new()
            .discover(&plan, Config::all().with_attention())
            .schedule()?;
        assert!(
            schedule
                .candidates()
                .iter()
                .any(|x| x.pattern == Pattern::Attention && x.rejection == Some(Rejection::Shape))
        );
    }
    Ok(())
}
