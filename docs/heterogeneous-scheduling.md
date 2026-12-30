# Scheduling across CPU classes

## What the measurements establish

The test Core i5-12450H exposed eight physical cores and twelve logical
processors in one Windows processor group. The topology probe grouped sibling
IDs by physical core and read the efficiency class. Logical IDs 0/1, 2/3,
4/5 and 6/7 shared four performance cores (P). IDs 8 through 11 were four
efficiency cores (E). IDs and classes are specific to this machine.

The process study uses Python and psutil to set and read back each fresh
child's eligible processors before pool creation. The unrestricted child
keeps its original mask. Every serial comparison inherits the same mask.
Neither a process mask nor a Rayon worker index records actual residency.
The table shows mean warm FFN milliseconds across six processes per condition,
with elementwise fusion. See [all paired comparisons](parallel-placement.csv).

| Eligible CPUs | Workers | 32 tokens | 47 | 128 |
| --- | ---: | ---: | ---: | ---: |
| Unrestricted | 4 | 2.016 | 2.357 | 4.806 |
| Unrestricted | 8 | 2.447 | 2.463 | 5.346 |
| One logical CPU per P core | 4 | 1.940 | 2.383 | 5.680 |
| Both siblings on P cores | 8 | 1.770 | 2.219 | 4.524 |
| E cores | 4 | 4.026 | 5.006 | 10.259 |
| One logical CPU per physical core | 8 | 2.154 | 3.352 | 5.427 |
| All logical CPUs | 12 | 2.201 | 2.251 | 4.626 |

On one P processor, direct 32 × 384 × 1536 products took 1.364 and
1.390 ms for Mkn and Mnk. On one E processor they took 2.908 and 2.911 ms.
The P sibling configuration had lower mean latency than P-only four-worker
execution in these runs. Both concurrency and eligibility changed. Shared
resources, frequency and migration prevent isolating an SMT effect.

## Fixed assignment

The portable scheduler normally lets workers steal subtrees. Equal task
sizes can leave faster workers idle at the barrier. For fixed assignment,
`weighted(len, grain, rates)` divides the ceiling number of grain units by
positive integer rates using wide integer products. It distributes leftover
units by descending fractional remainder, breaking ties by index, then clips
the last extent. A zero share preserves its index. With Tiles,
`ctx.clone().with_rates(&rates)?` requires one rate per worker. A broadcast
hands each worker its exclusive slice through a one-use slot and releases
the lock before computation. Empty slots do no math. This adds metadata and
barrier costs. Rates alone provide no CPU placement.

In a separate Windows experiment, the controller identified named threads
in a waiting child and applied singleton masks to worker indices 0–7 in
order on CPUs 0, 2, 4, 6, 8, 9, 10, 11. It reapplied each mask and checked
the previous value. The worker mapping was verified before releasing the
child. No instruction-level residency trace was collected.

After two warmups, eight equal 128 × 384 × 1536 products supplied per-worker
durations. Each rate was the integer rows per second using the fifth sorted
duration. Across six launches, mean rates by index ranged from 13,018–13,832
on P and 6,483–6,645 on E. At 32 rows the two-row grain yielded six rows
per P worker and two per E worker in the representative 2:1 split. The same
rates applied across the FFN, including operations with different cost profiles.

Each process then ran two warmups and six balanced blocks per length using
the same pool. Times are warm means in ms. Savings compare fixed equal
and fixed calibrated assignment with paired 95% t half-widths. Diagnostics
measure imbalance as maximum accumulated busy time divided by the mean
across all workers, minus one. Idle workers contribute zero. These separate
timings include preemption and exclude queue wait.

| Tokens | Fixed equal | Calibrated | Stealable tiles | Saved ms | Equal → calibrated imbalance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2.609 | 2.191 | 2.614 | 0.419 ± 0.314 | 35.1% → 19.1% |
| 47 | 2.944 | 2.398 | 2.959 | 0.546 ± 0.159 | 36.0% → 11.4% |
| 128 | 5.992 | 4.436 | 5.782 | 1.557 ± 1.268 | 34.8% → 12.5% |

These are measured outcomes for one mapping and kernel. The proportional
allocation model assumes stationary rates. Calibration and pinning costs
are excluded. The experiment cannot establish a universal dispatch rule
or profitability for a short-lived process. See [reproduction](parallel-benchmarks.md).
