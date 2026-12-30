//! Deterministic, bounded logical extents independent of worker assignment.
use crate::{Config, Error, Strategy};
use std::ops::Range;

/// Hard limit for one explicitly constructed context.
pub const MAX_WORKERS: usize = 64;
/// Dynamic schedules coarsen the requested grain above this many tasks.
pub const MAX_TASKS: usize = 4096;

/// Nonempty intervals formed without an allocation per task.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    len: usize,
    grain: usize,
    units: usize,
    tasks: usize,
}
impl Plan {
    /// Split a row or column count. Grain is in units of the selected axis.
    pub fn new(len: usize, config: Config) -> Result<Self, Error> {
        config.validate()?;
        if len == 0 {
            return Err(Error::Empty);
        }
        let grain = match config.strategy {
            Strategy::Rows => 1,
            Strategy::Dynamic => config.grain.max(len.div_ceil(MAX_TASKS)),
            _ => config.grain,
        };
        let units = len.div_ceil(grain);
        let tasks = if config.strategy == Strategy::Dynamic {
            units
        } else {
            units.min(config.workers)
        };
        Ok(Self {
            len,
            grain,
            units,
            tasks,
        })
    }
    /// Actual number of logical tasks, including a possible partial last task.
    pub fn tasks(self) -> usize {
        self.tasks
    }
    pub(crate) fn boundary(self, i: usize) -> usize {
        if i == self.tasks {
            return self.len;
        }
        // Interior boundaries never exceed the last complete grain.
        (i * (self.units / self.tasks) + i.min(self.units % self.tasks)) * self.grain
    }
    /// Ordered disjoint intervals.
    pub fn ranges(self) -> impl ExactSizeIterator<Item = Range<usize>> {
        (0..self.tasks).map(move |i| self.boundary(i)..self.boundary(i + 1))
    }
}

/// Largest-remainder planning in integer grain units. Ties favor lower
/// indices. Empty shares retain their worker index for fixed assignment.
pub fn weighted(len: usize, grain: usize, rates: &[u32]) -> Result<Vec<Range<usize>>, Error> {
    if len == 0 {
        return Err(Error::Empty);
    }
    if grain == 0 {
        return Err(Error::Grain);
    }
    if rates.is_empty() || rates.len() > MAX_WORKERS || rates.contains(&0) {
        return Err(Error::Rates);
    }
    let total: u128 = rates.iter().map(|&x| u128::from(x)).sum();
    let units = len.div_ceil(grain);
    let mut shares = Vec::new();
    let mut order = Vec::new();
    for (i, &rate) in rates.iter().enumerate() {
        let product = units as u128 * u128::from(rate);
        shares.push((product / total) as usize);
        order.push((std::cmp::Reverse(product % total), i));
    }
    order.sort_unstable();
    for &(_, i) in order.iter().take(units - shares.iter().sum::<usize>()) {
        shares[i] += 1
    }
    let mut start = 0usize;
    Ok(shares
        .into_iter()
        .map(|count| {
            let end = start.saturating_add(count.saturating_mul(grain)).min(len);
            let range = start..end;
            start = end;
            range
        })
        .collect())
}
