//! Deterministic noise models and recorded legacy decisions. No live benchmarks.
use SelectionPolicy::*;
use nova_tune::*;
use std::fs::File;

fn history() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut count = 0;
    for seed in 42..45 {
        for i in 0..19 {
            let d: serde_json::Value = serde_json::from_reader(File::open(format!(
                "target/tuning/run{seed}/eval-{i}.json"
            ))?)?;
            for row in d["policies"].as_array().unwrap() {
                let c: Confirmation = serde_json::from_value(row["pair"].clone())?;
                let hist: Vec<Trial> = serde_json::from_value(row["trials"].clone())?;
                let mut cfg = Settings {
                    seed,
                    ..Default::default()
                };
                if row["wall"] == true {
                    cfg.budget.blocks = 400;
                }
                assert_eq!(nominations(cfg, &hist, LegacyPaired)?, [c.id]);
                assert_eq!(c.id, finalist(cfg, &hist));
                let yes = c.decide(cfg, LegacyPaired)? == Decision::Accepted;
                assert_eq!(yes, c.accepts(cfg));
                assert_eq!(row["id"], if yes { c.id } else { 0 });
                count += 1;
            }
        }
    }
    assert_eq!(count, 198);
    Ok(())
}
struct Noise(u64);
impl Noise {
    fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as f64 / 4294967296.
    }
    fn sample(&mut self, kind: &str, true_ns: f64, step: usize, common: f64) -> u64 {
        let u = self.draw() - 0.5;
        let factor = match kind {
            "multiplicative" => (0.5 * u).exp(),
            "outlier" if self.draw() < 0.08 => 5.,
            "correlated" => common,
            "order" if step % 2 == 1 => 1.15,
            "drift" => 1. + 0.015 * step as f64,
            _ => 1.,
        };
        (true_ns * factor * (1. + 0.04 * u)).round() as u64
    }
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::args().nth(1).as_deref() == Some("history") {
        return history();
    }
    println!("noise,policy,n,correct,incorrect_accept,missed_gain,retained,mean_regret,p90_regret");
    for kind in [
        "low",
        "multiplicative",
        "outlier",
        "correlated",
        "order",
        "drift",
    ] {
        for p in [LegacyPaired, RobustPaired, TwoStageFinalists] {
            let mut rng = Noise(173);
            let (mut correct, mut wrong, mut missed, mut retained) = (0, 0, 0, 0);
            let mut regret = vec![];
            for i in 0..3000 {
                let values = [
                    10000.,
                    [8000., 9500., 9900., 10000., 11000., 12000.][i % 6],
                    [8800., 10000., 11500.][i / 6 % 3],
                ];
                let mut ids = [0, 1, 2];
                let screen = values.map(|v| {
                    median(
                        &(0..3)
                            .map(|j| rng.sample(kind, v, j, 1.))
                            .collect::<Vec<_>>(),
                    )
                    .unwrap()
                });
                ids.sort_by(|&a, &b| screen[a].total_cmp(&screen[b]));
                let first = i % 2;
                let mut step = 0;
                let mut collect = |id: usize, n| {
                    let mut times = vec![];
                    for j in 0..n {
                        let k = (first + j) % 2;
                        let common = 1. + rng.draw();
                        let mut row = [0; 2];
                        for arm in [k, 1 - k] {
                            row[arm] = rng.sample(
                                kind,
                                if arm == 0 { values[0] } else { values[id] },
                                step,
                                common,
                            );
                            step += 1;
                        }
                        times.push(row);
                    }
                    Confirmation {
                        id,
                        times,
                        first,
                        setup: [1; 2],
                    }
                };
                let mut cfg = Settings::default();
                let id = if p == TwoStageFinalists && ids[0] != 0 {
                    let mut challengers = ids.into_iter().filter(|&x| x != 0).collect::<Vec<_>>();
                    challengers.rotate_left(first);
                    cfg.budget.pairs = 4;
                    runoff(
                        cfg,
                        &[collect(challengers[0], 2), collect(challengers[1], 2)],
                    )?
                } else {
                    ids[0]
                };
                let c = collect(id, cfg.budget.pairs);
                let chosen = if c.decide(cfg, p)? == Decision::Accepted {
                    id
                } else {
                    0
                };
                let best = values.into_iter().fold(f64::INFINITY, f64::min);
                let x = values[chosen];
                correct += usize::from(x == best);
                wrong += usize::from(chosen != 0 && x >= 9700.);
                missed += usize::from(chosen == 0 && best < 9700.);
                retained += usize::from(chosen == 0);
                regret.push(x / best - 1.);
            }
            regret.sort_by(f64::total_cmp);
            println!(
                "{kind},{p:?},3000,{correct},{wrong},{missed},{retained},{:.9},{:.9}",
                regret.iter().sum::<f64>() / 3000.,
                regret[2699]
            );
        }
    }
    Ok(())
}
