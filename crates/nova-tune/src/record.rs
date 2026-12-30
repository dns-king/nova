use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
};
impl Record {
    /// Atomic replacement in the same directory. A checksum detects accidental corruption.
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = serde_json::to_vec(self).map_err(|_| Error::Corrupt)?;
        let hash = format!("{:x}", Sha256::digest(&bytes));
        let mut data = format!("{{\"sha256\":\"{hash}\",\"record\":").into_bytes();
        data.extend(bytes);
        data.push(b'}');
        if data.len() > self.settings.budget.record_bytes {
            return Err(Error::Limit);
        }
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.tmp", std::process::id()));
        let mut file = File::options()
            .write(true)
            .create_new(true)
            .open(&name)
            .map_err(|_| Error::Io)?;
        let result = (|| {
            file.write_all(&data)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&name, path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&name);
            return Err(Error::Io);
        }
        Ok(())
    }
}
/// Validate identity, resources, deterministic proposal progression and completion.
pub fn load(
    path: &Path,
    w: Workload,
    h: &Hardware,
    cfg: Settings,
    requests: &[Candidate],
) -> Result<Record> {
    load_with_policy(path, w, h, cfg, requests, SelectionPolicy::LegacyPaired)
}
/// Load a record only for the exact requested confirmation rule.
pub fn load_with_policy(
    path: &Path,
    w: Workload,
    h: &Hardware,
    cfg: Settings,
    requests: &[Candidate],
    policy: SelectionPolicy,
) -> Result<Record> {
    policy.check(cfg)?;
    h.check()?;
    let mut data = Vec::new();
    let limit = cfg.budget.record_bytes;
    File::open(path)
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Error::Missing
            } else {
                Error::Io
            }
        })?
        .take(limit as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|_| Error::Io)?;
    if data.len() > limit {
        return Err(Error::Limit);
    }
    let s = std::str::from_utf8(&data).map_err(|_| Error::Corrupt)?;
    let (hash, body) = s
        .strip_prefix("{\"sha256\":\"")
        .and_then(|s| s.strip_suffix('}'))
        .and_then(|s| s.split_once("\",\"record\":"))
        .ok_or(Error::Corrupt)?;
    if hash != format!("{:x}", Sha256::digest(body.as_bytes())) {
        return Err(Error::Corrupt);
    }
    let r: Record = serde_json::from_str(body).map_err(|_| Error::Corrupt)?;
    if r.version != 2 || r.implementation != env!("TUNE_ID") {
        return Err(Error::Stale);
    }
    if r.hardware != *h || h.cpu.is_none() || h.affinity.is_none() {
        return Err(Error::Hardware);
    }
    if r.settings.budget != cfg.budget {
        return Err(Error::Limit);
    }
    if r.policy != policy || r.workload != w || r.settings != cfg || r.proposals != requests {
        return Err(Error::Incompatible);
    }
    if r.space != dry_run(w, h, &cfg.budget, requests)?
        || r.trials.len() > cfg.budget.blocks
        || r.trials
            .windows(2)
            .any(|t| t[0].elapsed > t[1].elapsed || t[0].session > t[1].session)
        || r.session > 10000
    {
        return Err(Error::Corrupt);
    }
    for (i, t) in r.trials.iter().enumerate() {
        let q = ask(cfg, w, h, &r.space, &r.trials[..i])?.ok_or(Error::Corrupt)?;
        if (q.id, q.round, q.blocks) != (t.query.id, t.query.round, t.query.blocks)
            || q.acquisition != t.query.acquisition
            || q.fallback != t.query.fallback
            || t.samples.len() > q.blocks
            || t.samples.contains(&0)
            || t.session > r.session
            || t.elapsed > r.elapsed
            || (t.error.is_none() && t.setup > cfg.budget.prepare_ms.saturating_mul(1_000_000))
            || (i > 0 && r.trials[0].error.is_some())
            || t.error.is_none()
                && (t.samples.len() != q.blocks || t.setup == 0 || t.validation == 0 || t.warm == 0)
        {
            return Err(Error::Corrupt);
        }
    }

    r.validate_trace()?;
    Ok(r)
}
impl Record {
    pub(crate) fn reconstruct(&self) -> Result<(Decision, usize)> {
        let mut cfg = self.settings;
        let ids = nominations(cfg, &self.trials, self.policy)?;
        let tr = &self.trace;
        if ids != tr.finalists || ids.iter().any(|&id| id >= self.space.valid.len()) {
            return Err(Error::Corrupt);
        }
        let c = self.confirmation.as_ref().ok_or(Error::Corrupt)?;
        let first = (cfg.seed % 2) as usize;
        let id = if ids.len() == 2 {
            if tr.preliminary.len() != 2
                || tr.preliminary.iter().enumerate().any(|(i, p)| {
                    p.id != ids[(first + i) % 2] || p.first != first || p.setup[0] != c.setup[0]
                })
            {
                return Err(Error::Corrupt);
            }
            let id = runoff(cfg, &tr.preliminary)?;
            cfg.budget.pairs = 4;
            id
        } else {
            if !tr.preliminary.is_empty() {
                return Err(Error::Corrupt);
            }
            ids[0]
        };
        if c.first != first || c.id != id {
            return Err(Error::Corrupt);
        }
        let decision = c.decide(cfg, self.policy)?;
        Ok((
            decision,
            if decision == Decision::Accepted {
                id
            } else {
                0
            },
        ))
    }
    pub(crate) fn validate_trace(&self) -> Result<()> {
        let tr = &self.trace;
        let b = self.settings.budget;
        self.policy.check(self.settings)?;
        let calls = self
            .trials
            .iter()
            .try_fold(0usize, |n, t| n.checked_add(t.samples.len()))
            .ok_or(Error::Corrupt)?;
        let warm = self
            .trials
            .iter()
            .try_fold(tr.warm, |n, t| n.checked_add(t.warm))
            .ok_or(Error::Corrupt)?;
        if calls > b.blocks - 2 * b.pairs
            || tr.calls > 2 * b.pairs
            || warm != self.warm
            || tr.elapsed > self.elapsed
            || self
                .trials
                .last()
                .is_some_and(|t| t.elapsed > self.elapsed.saturating_sub(tr.elapsed))
            || tr.preliminary.len() > 2
            || tr.preliminary_ns > tr.elapsed
            || tr.preliminary.is_empty() != (tr.preliminary_ns == 0)
            || tr.orphan == Some(0)
            || self
                .trials
                .iter()
                .any(|t| t.query.id >= self.space.valid.len())
            || (warm > b.warm_ms.saturating_mul(1_000_000)
                && self.stopped != Some(Error::Limit)
                && self
                    .trials
                    .last()
                    .is_none_or(|t| t.error != Some(Error::Limit)))
        {
            return Err(Error::Corrupt);
        }
        if let Some(c) = &self.confirmation {
            let (decision, id) = self.reconstruct().map_err(|_| Error::Corrupt)?;
            let setup = tr.preliminary.iter().try_fold(
                c.setup[0].checked_add(c.setup[1]).ok_or(Error::Corrupt)?,
                |n, p| n.checked_add(p.setup[1]),
            );
            if self.trials.first().is_none_or(|t| t.error.is_some())
                || self.stopped.is_some()
                || tr.partial.is_some()
                || tr.orphan.is_some()
                || tr.decision != Some(decision)
                || tr.selected != Some(id)
                || tr.calls != 2 * b.pairs
                || tr.validation == 0
                || tr.warm == 0
                || tr.elapsed == 0
                || warm > b.warm_ms.saturating_mul(1_000_000)
                || tr
                    .preliminary
                    .iter()
                    .chain([c])
                    .flat_map(|p| p.times.iter().flatten())
                    .try_fold(0u64, |n, v| n.checked_add(*v))
                    .and_then(|n| n.checked_add(tr.warm))
                    .and_then(|n| n.checked_add(tr.validation))
                    .and_then(|n| n.checked_add(tr.setup))
                    .is_none_or(|n| n > tr.elapsed)
                || setup != Some(tr.setup)
            {
                return Err(Error::Corrupt);
            }
        } else {
            if tr.selected.is_some() || tr.decision.is_some() {
                return Err(Error::Corrupt);
            }
            if tr.finalists.is_empty() {
                if tr.calls != 0
                    || tr.partial.is_some()
                    || tr.orphan.is_some()
                    || !tr.preliminary.is_empty()
                    || tr.elapsed != 0
                    || tr.setup != 0
                    || tr.warm != 0
                    || tr.validation != 0
                {
                    return Err(Error::Corrupt);
                }
            } else {
                if self.stopped.is_none()
                    || tr.finalists != nominations(self.settings, &self.trials, self.policy)?
                {
                    return Err(Error::Corrupt);
                }
                let two = tr.finalists.len() == 2;
                let first = (self.settings.seed % 2) as usize;
                for (i, p) in tr.preliminary.iter().enumerate() {
                    if !two
                        || p.id != tr.finalists[(first + i) % 2]
                        || p.times.len() > 2
                        || (i + 1 < tr.preliminary.len() && p.times.len() != 2)
                    {
                        return Err(Error::Corrupt);
                    }
                }
                if let Some(p) = &tr.partial {
                    let expected = if two {
                        runoff(self.settings, &tr.preliminary).map_err(|_| Error::Corrupt)?
                    } else {
                        tr.finalists[0]
                    };
                    if p.id != expected || p.times.len() >= if two { 4 } else { b.pairs } {
                        return Err(Error::Corrupt);
                    }
                }
                let mut measured = usize::from(tr.orphan.is_some());
                for p in tr.preliminary.iter().chain(&tr.partial) {
                    if p.times.len() > b.pairs
                        || p.times.iter().flatten().any(|&x| x == 0)
                        || !tr.finalists.contains(&p.id)
                        || p.first != (self.settings.seed % 2) as usize
                    {
                        return Err(Error::Corrupt);
                    }
                    measured += 2 * p.times.len();
                }
                if !(measured..=measured + 1).contains(&tr.calls) {
                    return Err(Error::Corrupt);
                }
            }
        }
        Ok(())
    }
}
