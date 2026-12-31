use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;
use zh_frontend::{MiliYomiZh, ZhFrontend};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = std::env::args().nth(1).ok_or("expected the Q8 Yomi model path")?;
    let frontend = ZhFrontend::new();
    let yomi = MiliYomiZh::from_file(Path::new(&model))?;
    let mut writer = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line?)?;
        let text = request["text"].as_str().ok_or("missing text")?;
        let start = Instant::now();
        let (pred, confs) = yomi.predict_with_conf(text);
        let readings = frontend.predict_sentence_pre_sandhi_from_pred(text, &pred, &confs);
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        let response = if let Some(pos) = request["pos"].as_u64() {
            let pos = pos as usize;
            let rule = frontend.predict_char_pinyin_cpp(text, pos);
            json!({
                "rule": rule,
                "yomi": readings.get(pos),
                "neural": pred.pinyin.get(pos),
                "confidence": confs.get(pos),
                "ns": elapsed_ns
            })
        } else {
            json!({
                "readings": readings,
                "neural": pred.pinyin,
                "breaks": pred.breaks,
                "confidence": confs,
                "ns": elapsed_ns
            })
        };
        serde_json::to_writer(&mut writer, &response)?;
        writeln!(writer)?;
        writer.flush()?;
    }
    Ok(())
}
