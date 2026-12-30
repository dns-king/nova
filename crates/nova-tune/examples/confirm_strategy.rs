//! Fixed-policy, independent process comparison after discovery.
use nova_tune::*;
use serde_json::json;
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let seed = std::env::args()
        .nth(1)
        .ok_or("provide a fresh seed")?
        .parse::<u64>()?;
    let h = Hardware::inspect();
    let (w, workers) = match std::env::args().nth(2).as_deref() {
        None => (Workload::Matrix(128, 384, 1536), 8),
        Some("ffn") => (Workload::Ffn(32), 10),
        _ => return Err("expected ffn or no second argument".into()),
    };
    if h.workers < workers {
        return Err("insufficient eligible workers".into());
    }
    let mut challenger = Candidate::fixed(w, workers);
    if matches!(w, Workload::Ffn(_)) {
        challenger.kernel = Spec::Hierarchical([8, 2, 16], [64, 128, 16], true);
    }
    let requests = [Candidate::fixed(w, 4), challenger];
    let settings = Settings {
        seed,
        budget: Budget {
            unique: 2,
            blocks: 26,
            pairs: 12,
            ..Default::default()
        },
        ..Default::default()
    };
    let fixture = Fixture::new(w, seed as u32)?;
    let pair = fixture.prepared(requests[0], settings.budget, |a, base| {
        fixture.prepared(requests[1], settings.budget, |b, selected| {
            for _ in 0..2 {
                verify(&fixture.expected, &base()?)?;
                verify(&fixture.expected, &selected()?)?
            }
            let mut times = vec![];
            for i in 0..settings.budget.pairs {
                let mut row = [0u64; 2];
                for offset in 0..2 {
                    let arm = (seed as usize % 2 + i + offset) % 2;
                    let start = std::time::Instant::now();
                    drop(std::hint::black_box(if arm == 0 {
                        base()?
                    } else {
                        selected()?
                    }));
                    row[arm] = start.elapsed().as_nanos() as u64;
                }
                times.push(row);
            }
            Ok(Confirmation {
                id: 1,
                setup: [a, b],
                times,
                first: (seed % 2) as usize,
            })
        })
    })?;
    println!(
        "{}",
        json!({"workload":w,"hardware":h,"seed":seed,"configurations":requests,"pair":pair})
    );
    Ok(())
}
