use crate::wire;
use nova_core::Tensor;
type Execute<W> = fn(&[(&str, &Tensor)], &mut W) -> wire::Result<Vec<Tensor>>;
pub fn equal(seed: usize, a: &[Tensor], b: &[Tensor]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.shape(), y.shape());
        for (j, (&l, &r)) in x.data().iter().zip(y.data()).enumerate() {
            assert!(
                l.to_bits() == r.to_bits() || l.is_nan() && r.is_nan(),
                "seed {seed} result {i} flat {j} {l} {:08x} vs {r} {:08x}",
                l.to_bits(),
                r.to_bits()
            );
        }
    }
}
pub fn check<W>(
    seed: usize,
    mut ws: W,
    mut other: W,
    run: Execute<W>,
    buffers: fn(&W) -> Vec<(String, usize)>,
) {
    let read =
        |kind: &str| wire::read(std::fs::File::open(format!("{seed}-{kind}")).unwrap()).unwrap();
    let inputs = read("in");
    let mut args = inputs
        .iter()
        .map(|(n, t)| (n.as_str(), t))
        .collect::<Vec<_>>();
    let expected = read("out").into_iter().map(|(_, t)| t).collect::<Vec<_>>();
    let before = buffers(&ws);
    let retained = run(&args, &mut ws).unwrap();
    equal(seed, &expected, &retained);
    if !args.is_empty() {
        assert!(run(&args[1..], &mut ws).is_err());
        args.push(args[0]);
        assert!(run(&args, &mut ws).is_err());
        args.pop();
        args.reverse();
    }
    equal(seed, &expected, &run(&args, &mut ws).unwrap());
    equal(seed, &expected, &run(&args, &mut other).unwrap());
    equal(seed, &expected, &retained);
    assert_eq!(before, buffers(&ws));
}
