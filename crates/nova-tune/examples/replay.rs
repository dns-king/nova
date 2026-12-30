//! Separate aggregate replay and synthetic query experiments.
use nova_tune::*;
use serde_json::json;
fn table(text: &str) -> Result<Vec<u64>> {
    let mut values = Vec::new();
    for count in [4, 1, 2, 3, 6, 8, 10, 12] {
        let row = text
            .lines()
            .filter_map(|line| {
                let r: Vec<_> = line.split(',').collect();
                if r.len() > 14
                    && r[..3] == ["free", "element", "32x384x1536"]
                    && r[3] == count.to_string()
                    && r[4..7] == ["Tiles", "2", "Mkn"]
                {
                    r[14].parse::<f64>().ok()
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        if row.len() != 1 {
            return Err(Error::Invalid);
        }
        values.push(row[0].round() as u64);
    }
    Ok(values)
}
fn main() -> Result<()> {
    let w = Workload::Ffn(32);
    let hardware = Hardware {
        cpu: Some("i5-12450H replay".into()),
        affinity: Some("unrestricted".into()),
        workers: 12,
        target: "generic".into(),
        detected: None,
        enabled: [false; 4],
    };
    let train = table(include_str!("../../../docs/parallel-scaling.csv"))?;
    let test = table(include_str!("../../../docs/parallel-repeat.csv"))?;
    for kind in ["aggregate", "synthetic"] {
        let synthetic = kind == "synthetic";
        let mut candidates: Vec<_> = [4, 1, 2, 3, 6, 8, 10, 12]
            .into_iter()
            .map(|n| Candidate::fixed(w, n))
            .collect();
        if synthetic {
            candidates.extend(domain(w, &hardware, &Budget::default()));
        }
        let mut space = dry_run(w, &hardware, &Budget::default(), &candidates)?;
        space.valid.truncate(32);
        let truth: Vec<_> = if synthetic {
            (0..space.valid.len())
                .map(|i| {
                    if i == 3 {
                        u64::MAX
                    } else if i == 19 {
                        500
                    } else if i < 6 {
                        1200
                    } else {
                        900 + ((i % 4) * (i / 4) % 7) as u64 * 40
                    }
                })
                .collect()
        } else {
            test.clone()
        };
        let best = *truth.iter().min().unwrap();
        for algorithm in [Algorithm::Random, Algorithm::Halving(2), Algorithm::Guided] {
            for seed in 0..24 {
                let cfg = Settings {
                    algorithm,
                    seed,
                    budget: Budget {
                        unique: if synthetic { 12 } else { 6 },
                        blocks: if synthetic { 52 } else { 34 },
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let hist = replay(cfg, w, &hardware, &space, |q| {
                    let i = q.id;
                    if !synthetic {
                        return Ok((0, vec![train[i]; q.blocks]));
                    }
                    if i == 3 {
                        return Err(Error::Numerics);
                    }
                    Ok((
                        i as u64 * 10,
                        (0..q.blocks)
                            .map(|j| {
                                let x =
                                    seed * 13 + i as u64 * 17 + j as u64 * 31 + q.round as u64 * 73;
                                truth[i] + x % 41 + if x.is_multiple_of(29) { 2000 } else { 0 }
                            })
                            .collect(),
                    ))
                })?;
                let id = finalist(cfg, &hist);
                println!(
                    "{}",
                    json!({"kind":kind,"policy":format!("{algorithm:?}"),"seed":seed,"selected":id,"best":best,"regret":truth[id]as f64/best as f64-1.,"trials":hist})
                );
            }
        }
    }
    Ok(())
}
