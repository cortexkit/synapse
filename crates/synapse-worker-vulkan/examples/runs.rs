//! runs SLUG PACKAGE OUT ROUNDS: raw results of many shapes, several times over.
use sha2::{Digest, Sha256};
use synapse_worker_vulkan::{admission::requirements, manifest, runtime};

fn row(length: usize, seed: usize) -> Vec<i32> {
    (0..length)
        .map(|k| 1000 + ((seed * 7919 + k * 104_729) % 40_000) as i32)
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (slug, out, rounds) = (&a[0], &a[2], a[3].parse::<usize>().unwrap());
    let m = manifest();
    let required = requirements(m, slug).unwrap();
    std::fs::create_dir_all(out).unwrap();
    let bytes = std::fs::read(&a[1]).unwrap();
    let mut cases: Vec<(String, Vec<Vec<i32>>)> = [
        1, 2, 3, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 100, 127, 128, 129, 257, 511, 512,
        513, 1025,
    ]
    .into_iter()
    .map(|length| (format!("1x{length}"), vec![row(length, length)]))
    .collect();
    for (name, count, spread, least) in [
        ("64mixed", 64, 500, 3),
        ("20x350", 20, 7, 344),
        ("20x60", 20, 7, 54),
    ] {
        let rows = (0..count)
            .map(|i| row(least + i * 37 % spread, i))
            .collect();
        cases.push((name.into(), rows));
    }
    for load in 0..2 {
        let prepared = runtime::prepare(required).unwrap();
        println!("# {slug} on {} load {load}", prepared.adapter.device_name);
        let (header, data) = synapse_parity::safetensors::split_file(&bytes).unwrap();
        let header = synapse_parity::safetensors::parse_header_json(header).unwrap();
        let engine = runtime::Engine::load(
            m.models[slug].clone(),
            m.profiles[&format!("{slug}.owned-vulkan")].clone(),
            prepared,
            required,
            &header,
            data,
        )
        .unwrap();
        for (name, rows) in &cases {
            let mut line = format!("{load}\t{name}");
            for round in 0..rounds {
                let raw: Vec<u8> = engine
                    .infer(rows)
                    .unwrap()
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                line += &format!("\t{}", &format!("{:x}", Sha256::digest(&raw))[..8]);
                std::fs::write(format!("{out}/{load}-{round}-{name}.bin"), raw).unwrap();
            }
            println!("{line}");
        }
    }
}
