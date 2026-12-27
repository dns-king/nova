use super::{Buffer, BufferId, Error, Result, Strategy};
use std::{
    cmp::Reverse,
    collections::{BTreeSet, BinaryHeap},
};

enum Free {
    Never,
    // Leaves are buffer IDs. Internal maxima allow a leftmost adequate
    // buffer search without a linear scan of inadequate smaller buffers.
    First(Vec<usize>),
    Best(BTreeSet<(usize, BufferId)>),
}
impl Free {
    fn update(tree: &mut [usize], id: BufferId, capacity: usize) {
        let mut i = tree.len() / 2 + id.0;
        tree[i] = capacity;
        while i > 1 {
            i /= 2;
            tree[i] = tree[2 * i].max(tree[2 * i + 1]);
        }
    }
    fn insert(&mut self, id: BufferId, n: usize) {
        match self {
            Self::Never => {}
            Self::First(t) => Self::update(t, id, n),
            Self::Best(s) => {
                s.insert((n, id));
            }
        }
    }
    fn take(&mut self, n: usize) -> Option<BufferId> {
        match self {
            Self::Never => None,
            Self::Best(s) => {
                let key = *s.range((n, BufferId(0))..).next()?;
                s.remove(&key);
                Some(key.1)
            }
            Self::First(t) => {
                if t[1] < n {
                    return None;
                }
                let mut i = 1;
                while i < t.len() / 2 {
                    i *= 2;
                    if t[i] < n {
                        i += 1;
                    }
                }
                let id = BufferId(i - t.len() / 2);
                Self::update(t, id, 0);
                Some(id)
            }
        }
    }
}

pub(super) struct Pool {
    free: Free,
    active: BinaryHeap<Reverse<(usize, BufferId)>>,
    pub(super) buffers: Vec<Buffer>,
}
impl Pool {
    pub(super) fn new(strategy: Strategy, n: usize) -> Result<Self> {
        let free = match strategy {
            Strategy::Dedicated => Free::Never,
            Strategy::BestFit => Free::Best(BTreeSet::new()),
            Strategy::FirstFit => {
                let size = n
                    .checked_next_power_of_two()
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(Error::Overflow)?;
                Free::First(vec![0; size])
            }
        };
        Ok(Self {
            free,
            active: BinaryHeap::new(),
            buffers: vec![],
        })
    }
    pub(super) fn assign(&mut self, birth: usize, end: usize, b: Buffer) -> Result<BufferId> {
        if birth >= end {
            return Err(Error::Lifetime(birth));
        }
        while let Some(&Reverse((death, id))) = self.active.peek() {
            if death >= birth {
                break;
            }
            self.active.pop();
            self.free.insert(id, self.buffers[id.0].elements);
        }
        let id = self.free.take(b.elements).unwrap_or_else(|| {
            let id = BufferId(self.buffers.len());
            self.buffers.push(b);
            id
        });
        if !matches!(self.free, Free::Never) {
            self.active.push(Reverse((end, id)));
        }
        Ok(id)
    }
}
