//! Destination measurements. CSV times are nanoseconds per call.
use nova_core::Tensor;
use nova_kernels::*;
use nova_reference::ops::Dest;
use std::{hint::black_box, time::Instant};
fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let screen = mode == "screen";
    let session: usize = std::env::args()
        .nth(2)
        .unwrap_or_default()
        .parse()
        .unwrap_or(0);
    let mut shapes = if screen {
        vec![(32, 384, 1536), (16, 256, 256), (37, 73, 157)]
    } else if mode == "confirm" {
        let mut v = vec![
            (37, 73, 157),
            (64, 64, 64),
            (127, 131, 129),
            (512, 64, 1),
            (8, 384, 385),
        ];
        for m in [1, 8, 32, 128] {
            v.extend([(m, 384, 1536), (m, 1536, 384)])
        }
        v
    } else {
        vec![(32, 384, 1536)]
    };
    if session % 2 == 1 {
        shapes.reverse()
    }
    for (m, k, n) in shapes {
        let mut seed = 42u32;
        let mut matrix = |s: &[usize]| {
            Tensor::from_fn(s, |_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .unwrap()
        };
        let a = matrix(&[m, k]);
        let b = matrix(&[k, n]);
        let expected = Kernel::Reference.matmul(&a, &b).unwrap();
        let mut c = vec![f32::NAN; expected.numel()];
        let configs = if screen {
            let mut list = vec![];
            for bm in [4, 8, 16, 32, 64] {
                for bn in [16, 32, 64, 128] {
                    for bk in [16, 32, 64, 128] {
                        for order in [Order::Mnk, Order::Mkn] {
                            list.push((Tile::new(bm, bn, bk).unwrap(), order))
                        }
                    }
                }
            }
            list
        } else {
            vec![
                (Tile::new(64, 128, 16).unwrap(), Order::Mkn),
                (Tile::new(64, 128, 16).unwrap(), Order::Mnk),
            ]
        };
        let (t, o) = configs[0];
        let prepare = || PackedRhs::prepare(&b, t, o, PackedRhs::LIMIT).unwrap();
        let packed = prepare();
        let mut variants = vec![
            ("ijk".to_owned(), Some(Kernel::Reference)),
            ("ikj".to_owned(), Some(Kernel::Reordered)),
        ];
        for (tile, order) in configs {
            let [x, y, z] = tile.dimensions();
            variants.push((
                format!("{order:?}-{x}-{y}-{z}"),
                Some(Kernel::Blocked(tile, order)),
            ));
        }
        if !screen {
            variants.push(("packed".into(), None))
        }
        let flops = [2usize, m, k, n]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .unwrap();
        let batch = if screen {
            1
        } else {
            (500000 / flops).clamp(1, 256)
        };
        let count = variants.len();
        variants.rotate_left(session % count);
        for round in 0..=if screen { 3 } else { 4 } {
            if round > 0 {
                variants.reverse()
            }
            if screen && round == 3 {
                variants.rotate_left(53)
            }
            for (pos, (name, kernel)) in variants.iter().enumerate() {
                let start = Instant::now();
                for _ in 0..batch {
                    let shape = [m, n];
                    let dst = Dest::new(&shape, &mut c).unwrap();
                    match kernel {
                        Some(v) => v.into_dest((&a).into(), (&b).into(), dst),
                        None => packed.into_dest((&a).into(), dst),
                    }
                    .unwrap();
                    black_box(&c);
                }
                let ns = start.elapsed().as_nanos() as f64 / batch as f64;
                let errors = c
                    .iter()
                    .zip(expected.data())
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert_eq!(errors, 0, "{name} {m} {k} {n}");
                if mode.is_empty() && round == 1 {
                    let checksum: f64 = c
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (i + 1) as f64 * v as f64)
                        .sum();
                    println!(
                        "MKN {m} {k} {n}, {flops} FLOPs, {name} {kernel:?}, packed layout {t:?} {o:?}, {} packed bytes + {} descriptor, checksum {checksum}, mismatches {errors}, max abs 0, {ns} ns, {} GFLOPS",
                        packed.bytes(),
                        size_of::<PackedRhs>(),
                        flops as f64 / ns
                    );
                } else if !mode.is_empty() && round > 0 {
                    println!("{m},{k},{n},{round},{pos},{name},{ns}")
                }
            }
            if !screen && mode == "confirm" {
                let start = Instant::now();
                for _ in 0..batch {
                    black_box(prepare());
                }
                if round > 0 {
                    println!(
                        "{m},{k},{n},{round},{count},prep,{}",
                        start.elapsed().as_nanos() as f64 / batch as f64
                    )
                }
            }
        }
    }
}
