//! Export exact binary fixtures and diagnostic stages.
use nova_transformer::*;
use std::{fs::File, io::BufWriter};
fn main() -> Result<()> {
    std::fs::create_dir_all("target/encoder")?;
    for s in [1, 13, 37, 59, 73, 127] {
        let c = EncoderConfig::standard(s);
        let m = c.build(1)?;
        let b = fixture(&m.graph, 42)?;
        let out = c.eager(&b, 1)?;
        let logical = m.graph.compile(&m.layers[0])?;
        nova_tune::verify(
            &out,
            &nova_runtime::GraphExecutor::new().run(&logical, args(&b))?,
        )?;
        let mut values = args(&b).collect::<Vec<_>>();
        values.extend(STAGES.into_iter().zip(&out));
        nova_codegen::wire::write(
            BufWriter::new(File::create(format!("target/encoder/export-{s}"))?),
            &values,
        )?;
    }
    Ok(())
}
