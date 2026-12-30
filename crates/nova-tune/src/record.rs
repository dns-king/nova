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
    cfg.check()?;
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
    if r.version != 1 || r.implementation != env!("TUNE_ID") {
        return Err(Error::Stale);
    }
    if r.hardware != *h || h.cpu.is_none() || h.affinity.is_none() {
        return Err(Error::Hardware);
    }
    if r.settings.budget != cfg.budget {
        return Err(Error::Limit);
    }
    if r.workload != w || r.settings != cfg || r.proposals != requests {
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
            || t.error.is_none()
                && (t.samples.len() != q.blocks || t.setup == 0 || t.validation == 0 || t.warm == 0)
        {
            return Err(Error::Corrupt);
        }
    }
    if let Some(c) = &r.confirmation
        && (r.trials.first().is_none_or(|t| t.error.is_some())
            || c.id != finalist(cfg, &r.trials)
            || c.first != (cfg.seed % 2) as usize
            || c.times.len() != cfg.budget.pairs
            || c.times.iter().flatten().any(|&v| v == 0)
            || c.setup.contains(&0)
            || r.stopped.is_some())
    {
        return Err(Error::Corrupt);
    }
    Ok(r)
}
