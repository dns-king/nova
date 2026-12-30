use nova_tune::*;
use std::time::Instant;
pub(super) fn population(w: Workload, h: &Hardware) -> Vec<Candidate> {
    let cap = h.workers.min(4);
    let c = Candidate::fixed(w, cap);
    let mut v = vec![
        c,
        Candidate::fixed(w, 0),
        heuristic(w, h, &Budget::default()),
    ];
    for workers in [2, 8, 6, 3, 12] {
        if workers <= h.workers {
            v.push(Candidate::fixed(w, workers))
        }
    }
    for kernel in [
        Spec::Register([8, 2, 16]),
        Spec::Hierarchical([8, 2, 16], [64, 128, 16], true),
        Spec::Hierarchical([4, 4, 8], [32, 64, 32], false),
    ] {
        v.push(Candidate { kernel, ..c });
        v.push(Candidate {
            kernel,
            pool: None,
            ..c
        });
    }
    for s in [Split::Rows, Split::Dynamic(4), Split::Tiles(8)] {
        v.push(Candidate {
            pool: Some((cap, s, 0)),
            ..c
        })
    }
    if matches!(w, Workload::Ffn(_) | Workload::Chain(..)) {
        for fusion in [Fusion::Off, Fusion::Post, Fusion::All] {
            v.push(Candidate { fusion, ..c })
        }
    }
    v
}
pub(super) fn measure(f: &Fixture, d: &Description) -> Result<(u64, Vec<u64>)> {
    f.prepared(d.candidate, Budget::default(), |setup, run| {
        verify(&f.expected, &run()?)?;
        drop(std::hint::black_box(run()?));
        let mut samples = vec![];
        for _ in 0..4 {
            let s = Instant::now();
            drop(std::hint::black_box(run()?));
            samples.push(s.elapsed().as_nanos().max(1) as u64)
        }
        Ok((setup, samples))
    })
}
