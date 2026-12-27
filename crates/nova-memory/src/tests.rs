use super::*;
use nova_ir::Graph;
#[test]
fn malformed_assignments() {
    let mut g = Graph::new();
    let x = g.input("x", &[4]).unwrap();
    let a = g.relu(x).unwrap();
    let b = g.add(a, a).unwrap();
    let y = g.relu(b).unwrap();
    let p = g.compile(&[y]).unwrap();
    let make = || MemoryPlan::new(&p, Strategy::BestFit).unwrap();
    let mut m = make();
    assert_eq!(m.buffers.len(), 2);
    m.entries.pop();
    assert_eq!(m.validate(), Err(Error::AssignmentCount));
    let mut m = make();
    m.entries[2].slot = m.entries[1].slot;
    assert_eq!(m.validate(), Err(Error::Lifetime(2)));
    let mut m = make();
    m.entries[1].end = LastUse::Output;
    assert_eq!(m.validate(), Err(Error::Lifetime(1)));
    for (i, storage, error) in [
        (1, Storage::Scratch(BufferId(9)), Error::Buffer(BufferId(9))),
        (
            2,
            Storage::Scratch(BufferId(0)),
            Error::Overlap(BufferId(0)),
        ),
        (3, Storage::Scratch(BufferId(0)), Error::Class(3)),
        (0, Storage::Constant, Error::Class(0)),
        (3, Storage::Output(1), Error::Class(3)),
    ] {
        let mut m = make();
        m.entries[i].storage = storage;
        assert_eq!(m.validate(), Err(error));
    }
    let mut m = make();
    m.buffers[0].elements = 2;
    assert_eq!(m.validate(), Err(Error::Capacity(BufferId(0))));
    let mut m = make();
    m.stats.workspace = 0;
    assert_eq!(m.validate(), Err(Error::Metadata));
    assert_eq!(plus(usize::MAX, 1), Err(Error::Overflow));
    assert_eq!(bytes(usize::MAX), Err(Error::Overflow));
}

#[test]
fn structural_overflow() {
    let mut g = Graph::new();
    let x = g.input("x", &[isize::MAX as usize / 4]).unwrap();
    let mut y = x;
    for _ in 0..4 {
        y = g.relu(y).unwrap();
    }
    let p = g.compile(&[y]).unwrap();
    assert!(matches!(
        MemoryPlan::new(&p, Strategy::FirstFit),
        Err(Error::Overflow)
    ));
}

// Explore partitions in order of first use. Equal expiry and capacity imply
// interchangeable buffers. At most Bell(8) = 4140 complete partitions.
fn exact(xs: &[(usize, usize)]) -> usize {
    assert!(xs.len() <= 8);
    fn visit(xs: &[(usize, usize)], i: usize, b: &mut Vec<(usize, usize)>, best: &mut usize) {
        let total = b
            .iter()
            .map(|x| x.1)
            .try_fold(0usize, usize::checked_add)
            .unwrap();
        if total >= *best {
            return;
        }
        if i == xs.len() {
            *best = total;
            return;
        }
        let (d, n) = xs[i];
        for j in 0..b.len() {
            let old = b[j];
            if old.0 >= i || b[..j].contains(&old) {
                continue;
            }
            b[j] = (d, n.max(old.1));
            visit(xs, i + 1, b, best);
            b[j] = old;
        }
        b.push((d, n));
        visit(xs, i + 1, b, best);
        b.pop();
    }
    let mut best = usize::MAX;
    visit(xs, 0, &mut vec![], &mut best);
    best
}
#[test]
fn oracle() {
    let cases = [
        [
            (1, 16),
            (4, 16),
            (5, 16),
            (5, 1),
            (5, 2),
            (8, 1),
            (8, 1),
            (11, 4),
        ],
        [
            (2, 4),
            (2, 16),
            (3, 2),
            (8, 1),
            (5, 1),
            (7, 1),
            (10, 4),
            (11, 2),
        ],
        [
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (8, 1),
        ],
        [
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 4),
            (5, 5),
            (6, 6),
            (7, 7),
            (8, 8),
        ],
        [
            (9, 16),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (8, 1),
        ],
        [
            (9, 1),
            (2, 16),
            (3, 1),
            (4, 16),
            (5, 1),
            (6, 16),
            (7, 1),
            (8, 16),
        ],
    ];
    for (k, xs) in cases.iter().enumerate() {
        let peak = (0..xs.len())
            .map(|i| {
                xs[..=i]
                    .iter()
                    .filter(|x| x.0 >= i)
                    .map(|x| x.1)
                    .sum::<usize>()
            })
            .max()
            .unwrap();
        let solve = |strategy| {
            let mut pool = assign::Pool::new(strategy, xs.len()).unwrap();
            let mut ids = Vec::new();
            for (i, &(end, elements)) in xs.iter().enumerate() {
                let id = pool
                    .assign(
                        i,
                        end,
                        Buffer {
                            elements,
                            bytes: bytes(elements).unwrap(),
                        },
                    )
                    .unwrap();
                for (j, old) in ids.iter().enumerate() {
                    assert!(*old != id || xs[j].0 < i);
                }
                ids.push(id);
            }
            (pool.buffers.iter().map(|b| b.elements).sum::<usize>(), ids)
        };
        let best = exact(xs);
        let a = solve(Strategy::FirstFit);
        let b = solve(Strategy::BestFit);
        assert!(peak <= best && best <= a.0.min(b.0));
        assert_eq!(a, solve(Strategy::FirstFit));
        assert_eq!(b, solve(Strategy::BestFit));
        match k {
            0 => assert!(a.0 > b.0),
            1 => assert!(a.0 < b.0),
            2 => assert_eq!(a, b),
            _ => {}
        }
        println!(
            "case {k} peak {peak} exact {best} first {} best {} elements",
            a.0, b.0
        );
    }
}
