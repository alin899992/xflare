//! GLM-5.3 (`glm_moe_dsa`) NVFP4 -> XFW1 MXFP4 or XFW2 native-NVFP4 packer.
//!
//! The checkpoint stores each routed expert as ModelOpt NVFP4: `u8` packed E2M1 nibbles with one
//! `F8_E4M3` scale per 16-element block plus one `F32` scale per tensor. xflare's CPU expert engine
//! consumes MXFP4: E2M1 nibbles with one `ue8m0` (power-of-two) scale per 32-element block. This
//! tool reads the checkpoint's NVFP4 tensors and writes either the XFW1 MXFP4 row layout
//! (`[gate scales][up scales][interleaved 16B gate | 16B up]` per gate/up row, `[down scales][down
//! nibbles]` per down row) or, with `--format nvfp4`, the XFW2 native-NVFP4 row layout that keeps
//! the checkpoint's E4M3 block-16 scales verbatim behind a 64-byte `Nvfp4ExpertMeta` prefix.
//!
//! Usage:
//!   xflare_pack_glm --model-dir <ckpt> --out-dir <dir> [--format mxfp4|nvfp4] [--num-layers 78] [--first-routed 3]
//!                   [--num-experts 256] [--hidden 6144] [--inter 2048] [--num-nodes 1]
//!                   [--workers 16]

use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;
use xflare_cpu::xfw::{
    write_xfw_header, write_xfw_header_v2, XfwHeader, XfwHeaderV2Ext, XfwPoolManifest,
    XFW_HEADER_BYTES, XFW_MAGIC, XFW_VERSION, XFW_VERSION_V2,
};
use xflare_cpu::Nvfp4ExpertMeta;

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize, Clone, Debug)]
struct TensorEntry {
    #[allow(dead_code)]
    dtype: String,
    #[allow(dead_code)]
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct ShardFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, TensorEntry>,
}

impl ShardFile {
    fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hlen = u64::from_le_bytes(len_buf);
        let mut hdr_buf = vec![0u8; hlen as usize];
        f.read_exact(&mut hdr_buf)?;
        let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut tensors = HashMap::with_capacity(raw.len());
        for (k, v) in raw {
            if k == "__metadata__" {
                continue;
            }
            if let Ok(entry) = serde_json::from_value::<TensorEntry>(v) {
                tensors.insert(k, entry);
            }
        }
        Ok(Self { file: f, data_start: 8 + hlen, tensors })
    }

    fn read_into(&self, name: &str, dst: &mut [u8]) -> io::Result<()> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor {name}")))?;
        let nbytes = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        if dst.len() != nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Size mismatch for {name}: expected {} B, hands {} B", nbytes, dst.len()),
            ));
        }
        let off = (self.data_start + entry.data_offsets[0]) as i64;
        let fd = self.file.as_raw_fd();
        let mut done = 0usize;
        while done < nbytes {
            let rc = unsafe {
                libc::pread(
                    fd,
                    dst.as_mut_ptr().add(done) as *mut libc::c_void,
                    nbytes - done,
                    off + done as i64,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if rc == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("EOF reading {name}")));
            }
            done += rc as usize;
        }
        Ok(())
    }
}

/// E2M1 magnitudes for the three mantissa/exponent bits.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn e2m1_from_nibble(n: u8) -> f32 {
    let magnitude = E2M1[(n & 0x7) as usize];
    if n & 0x8 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = ((b >> 3) & 0x0f) as i32;
    let mantissa = (b & 0x07) as f32;
    let value = if exponent == 0 {
        (mantissa / 8.0) * 2f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    };
    sign * value
}

/// Nearest E2M1 nibble (with sign) for `value / scale`.
fn encode_e2m1(value: f32, scale: f32) -> u8 {
    let x = if scale > 0.0 { value / scale } else { 0.0 };
    let magnitude = x.abs();
    let code = if magnitude < 0.25 {
        0
    } else if magnitude < 0.75 {
        1
    } else if magnitude < 1.25 {
        2
    } else if magnitude < 1.75 {
        3
    } else if magnitude < 2.5 {
        4
    } else if magnitude < 3.5 {
        5
    } else if magnitude < 5.0 {
        6
    } else {
        7
    };
    if x < 0.0 && code != 0 {
        code | 0x8
    } else {
        code
    }
}

/// `ue8m0` byte and the scale it stands for, from the block's largest magnitude.
fn ue8m0_scale(max_abs: f32) -> (u8, f32) {
    if !(max_abs > 0.0) {
        return (0, 0.0);
    }
    let exponent = (max_abs / E2M1[7]).log2().ceil() as i32;
    let byte = (exponent + 127).clamp(0, 254) as u8;
    (byte, 2f32.powi(byte as i32 - 127))
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut num_layers: usize = 78;
    let mut first_routed: usize = 3;
    let mut num_experts: usize = 256;
    let mut hidden: usize = 6144;
    let mut inter: usize = 2048;
    let mut num_nodes: usize = 1;
    let mut workers: usize = 16;
    let mut only_layer: Option<usize> = None;
    let mut fmt = String::from("mxfp4");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = Some(PathBuf::from(&args[i])); }
            "--out-dir" => { i += 1; out_dir = Some(PathBuf::from(&args[i])); }
            "--num-layers" => { i += 1; num_layers = args[i].parse().unwrap(); }
            "--first-routed" => { i += 1; first_routed = args[i].parse().unwrap(); }
            "--num-experts" => { i += 1; num_experts = args[i].parse().unwrap(); }
            "--hidden" => { i += 1; hidden = args[i].parse().unwrap(); }
            "--inter" => { i += 1; inter = args[i].parse().unwrap(); }
            "--num-nodes" => { i += 1; num_nodes = args[i].parse().unwrap(); }
            "--workers" => { i += 1; workers = args[i].parse().unwrap(); }
            "--only-layer" => { i += 1; only_layer = Some(args[i].parse().unwrap()); }
            "--format" => { i += 1; fmt = args[i].clone(); }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let model_dir = model_dir.unwrap_or_else(|| {
        eprintln!("Usage: xflare_pack_glm --model-dir <model_dir> --out-dir <out_dir> [options]");
        std::process::exit(2);
    });
    let out_dir = out_dir.unwrap_or_else(|| {
        eprintln!("Usage: xflare_pack_glm --model-dir <model_dir> --out-dir <out_dir> [options]");
        std::process::exit(2);
    });

    let nvfp4 = match fmt.as_str() {
        "mxfp4" => false,
        "nvfp4" => true,
        other => {
            eprintln!("Unknown --format {other} (expected mxfp4 or nvfp4)");
            std::process::exit(2);
        }
    };
    let t0 = Instant::now();
    let h_blks = hidden / 32;
    let i_blks = inter / 32;
    let meta_bytes = if nvfp4 { std::mem::size_of::<Nvfp4ExpertMeta>() } else { 0 };
    let gu_rb = if nvfp4 { (hidden / 16) * 2 + hidden } else { h_blks * 2 + hidden };
    let dn_rb = if nvfp4 { inter / 16 + inter / 2 } else { i_blks + inter / 2 };
    let i_n = inter / num_nodes;
    let h_n = hidden / num_nodes;
    let gu_bytes = i_n * gu_rb;
    let dn_bytes = h_n * dn_rb;
    let align = if nvfp4 { 4096 } else { 64 };
    let expert_stride = (meta_bytes + gu_bytes + dn_bytes + (align - 1)) & !(align - 1);
    let total_per_node = (num_layers * num_experts) as u64 * expert_stride as u64;
    println!(
        "[pack_glm] L={num_layers} E={num_experts} H={hidden} I={inter} nodes={num_nodes} stride={expert_stride} B \
         ({:.2} GiB/node)",
        total_per_node as f64 / (1u64 << 30) as f64
    );

    let idx_path = model_dir.join("model.safetensors.index.json");
    let idx: SafetensorsIndex = serde_json::from_str(&fs::read_to_string(&idx_path)?)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let wm = Arc::new(idx.weight_map);

    let layers: Vec<usize> = (first_routed..num_layers)
        .filter(|l| only_layer.map_or(true, |only| only == *l))
        .collect();
    let mut needed: HashMap<String, ()> = HashMap::new();
    for &l in &layers {
        for e in 0..num_experts {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                for suf in ["weight", "weight_scale", "weight_scale_2"] {
                    let k = format!("model.layers.{l}.mlp.experts.{e}.{p}.{suf}");
                    match wm.get(&k) {
                        Some(sh) => { needed.insert(sh.clone(), ()); }
                        None => return Err(io::Error::new(io::ErrorKind::NotFound, format!("Key {k} missing"))),
                    }
                }
            }
        }
    }
    let mut shards: HashMap<String, Arc<ShardFile>> = HashMap::new();
    for name in needed.keys() {
        shards.insert(name.clone(), Arc::new(ShardFile::open(&model_dir.join(name))?));
    }
    let shards = Arc::new(shards);
    println!("[pack_glm] opened {} shards in {:.2}s", shards.len(), t0.elapsed().as_secs_f64());

    fs::create_dir_all(&out_dir)?;
    let mut out_paths = Vec::with_capacity(num_nodes);
    let mut out_files: Vec<Arc<File>> = Vec::with_capacity(num_nodes);
    for n in 0..num_nodes {
        let p = out_dir.join(format!("node{n}.xfw"));
        let mut f = fs::OpenOptions::new().create(true).write(true).truncate(true).open(&p)?;
        let hdr = XfwHeader {
            magic: XFW_MAGIC,
            version: if nvfp4 { XFW_VERSION_V2 } else { XFW_VERSION },
            num_layers: num_layers as u32,
            num_experts: num_experts as u32,
            hidden: hidden as u32,
            inter: inter as u32,
            num_nodes: num_nodes as u32,
            node_id: n as u32,
            act_kind: 0,
            act_limit: 0.0,
            expert_stride: expert_stride as u64,
            gu_bytes: gu_bytes as u64,
            dn_bytes: dn_bytes as u64,
            payload_offset: XFW_HEADER_BYTES as u64,
            total_payload_bytes: total_per_node,
        };
        if nvfp4 {
            let mut ext = XfwHeaderV2Ext {
                inter_col_offset: (n * i_n) as u32,
                inter_per_node: i_n as u32,
                hidden_col_offset: (n * h_n) as u32,
                hidden_per_node: h_n as u32,
                ..Default::default()
            };
            for l in 0..num_layers {
                ext.layer_formats[l] = 1; // ExpertFormat::Nvfp4Block16
                ext.layer_expert_stride[l] = expert_stride as u32;
                ext.layer_gu_bytes[l] = gu_bytes as u32;
                ext.layer_dn_bytes[l] = dn_bytes as u32;
                ext.layer_file_offset[l] = XFW_HEADER_BYTES as u64 + (l * num_experts) as u64 * expert_stride as u64;
            }
            write_xfw_header_v2(&mut f, &hdr, &ext)?;
        } else {
            write_xfw_header(&mut f, &hdr)?;
        }
        let full_len = ((XFW_HEADER_BYTES as u64 + total_per_node + 4095) & !4095) as u64;
        f.set_len(full_len)?;
        out_paths.push(p.to_string_lossy().to_string());
        out_files.push(Arc::new(f));
    }

    let tasks: Vec<(usize, usize)> = layers
        .iter()
        .flat_map(|l| (0..num_experts).map(move |e| (*l, e)))
        .collect();
    let total_tasks = tasks.len();
    let next = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let wm2 = Arc::clone(&wm);
    let shards2 = Arc::clone(&shards);
    let outs = Arc::new(out_files);
    let err_slot: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));

    let h_bytes = hidden / 16;               // NVFP4 scale bytes per gate/up row (one per 16 columns)
    let gu_w_row = hidden / 2;               // packed weight bytes per gate/up row
    let dn_w_row = inter / 2;                // packed weight bytes per down row
    let dn_s_row = inter / 16;               // NVFP4 scale bytes per down row

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let tasks = tasks.clone();
        let next = Arc::clone(&next);
        let done = Arc::clone(&done);
        let wm = Arc::clone(&wm2);
        let shards = Arc::clone(&shards2);
        let outs = Arc::clone(&outs);
        let err_slot = Arc::clone(&err_slot);
        let (h_blks, i_blks, gu_rb, dn_rb, gu_bytes) = (h_blks, i_blks, gu_rb, dn_rb, gu_bytes);

        handles.push(thread::spawn(move || {
            let mut gw = vec![0u8; inter * gu_w_row];
            let mut gs = vec![0u8; inter * h_bytes];
            let mut uw = vec![0u8; inter * gu_w_row];
            let mut us = vec![0u8; inter * h_bytes];
            let mut dw = vec![0u8; hidden * dn_w_row];
            let mut ds = vec![0u8; hidden * dn_s_row];
            let mut g2 = [0u8; 4];
            let mut u2 = [0u8; 4];
            let mut d2 = [0u8; 4];
            let mut buf = vec![0u8; expert_stride];

            loop {
                if err_slot.lock().unwrap().is_some() {
                    return;
                }
                let ti = next.fetch_add(1, Ordering::Relaxed);
                if ti >= total_tasks {
                    return;
                }
                let (l, e) = tasks[ti];
                let p = format!("model.layers.{l}.mlp.experts.{e}");
                let read = |suf: &str, dst: &mut [u8]| -> io::Result<()> {
                    let key = format!("{p}.{suf}");
                    let sh = &wm[&key];
                    shards[sh].read_into(&key, dst)
                };
                let res = read("gate_proj.weight", &mut gw)
                    .and_then(|_| read("gate_proj.weight_scale", &mut gs))
                    .and_then(|_| read("gate_proj.weight_scale_2", &mut g2))
                    .and_then(|_| read("up_proj.weight", &mut uw))
                    .and_then(|_| read("up_proj.weight_scale", &mut us))
                    .and_then(|_| read("up_proj.weight_scale_2", &mut u2))
                    .and_then(|_| read("down_proj.weight", &mut dw))
                    .and_then(|_| read("down_proj.weight_scale", &mut ds))
                    .and_then(|_| read("down_proj.weight_scale_2", &mut d2));
                if let Err(err) = res {
                    *err_slot.lock().unwrap() = Some(err);
                    return;
                }
                let gate_global = f32::from_le_bytes(g2);
                let up_global = f32::from_le_bytes(u2);
                let down_global = f32::from_le_bytes(d2);

                let global_eid = (l * num_experts + e) as u64;
                let file_off = XFW_HEADER_BYTES as u64 + global_eid * expert_stride as u64;
                for n in 0..num_nodes {
                    buf.fill(0);
                    if nvfp4 {
                        // Native XFW2 record: 64 B meta, then gate/up rows
                        // ([sg: H/16][su: H/16][interleaved 16 B gate | 16 B up]) and down rows
                        // ([sd: I/16][down nibbles]). Checkpoint block scales are copied verbatim.
                        let meta = Nvfp4ExpertMeta {
                            w13_amax: 6.0 * gate_global,
                            w13_denom: 6.0,
                            w2_amax: 6.0 * down_global,
                            w2_denom: 6.0,
                            scale_gu: gate_global,
                            scale_dn: down_global,
                            _pad: [0; 10],
                        };
                        let meta_src = unsafe {
                            std::slice::from_raw_parts(
                                &meta as *const Nvfp4ExpertMeta as *const u8,
                                std::mem::size_of::<Nvfp4ExpertMeta>(),
                            )
                        };
                        buf[..meta_bytes].copy_from_slice(meta_src);
                        let gu_base = meta_bytes;
                        for r in 0..i_n {
                            let gr = n * i_n + r;
                            let row = &mut buf[gu_base + r * gu_rb..gu_base + (r + 1) * gu_rb];
                            let (scales, weights) = row.split_at_mut(2 * h_bytes);
                            scales[..h_bytes].copy_from_slice(&gs[gr * h_bytes..(gr + 1) * h_bytes]);
                            scales[h_bytes..].copy_from_slice(&us[gr * h_bytes..(gr + 1) * h_bytes]);
                            let gw_row = &gw[gr * gu_w_row..(gr + 1) * gu_w_row];
                            let uw_row = &uw[gr * gu_w_row..(gr + 1) * gu_w_row];
                            for b in 0..h_blks {
                                weights[b * 32..b * 32 + 16].copy_from_slice(&gw_row[b * 16..(b + 1) * 16]);
                                weights[b * 32 + 16..b * 32 + 32].copy_from_slice(&uw_row[b * 16..(b + 1) * 16]);
                            }
                        }
                        let dn_base = meta_bytes + gu_bytes;
                        for r in 0..h_n {
                            let gr = n * h_n + r;
                            let row = &mut buf[dn_base + r * dn_rb..dn_base + (r + 1) * dn_rb];
                            let (scales, weights) = row.split_at_mut(inter / 16);
                            scales.copy_from_slice(&ds[gr * dn_s_row..(gr + 1) * dn_s_row]);
                            weights.copy_from_slice(&dw[gr * dn_w_row..(gr + 1) * dn_w_row]);
                        }
                    } else {
                        // gate/up rows: this node owns rows [n*i_n, (n+1)*i_n) of the intermediate axis.
                        for r in 0..i_n {
                            let gr = n * i_n + r;
                            let row = &mut buf[r * gu_rb..(r + 1) * gu_rb];
                            let (scales, weights) = row.split_at_mut(2 * h_blks);
                            let gw_row = &gw[gr * gu_w_row..(gr + 1) * gu_w_row];
                            let gw_s = &gs[gr * h_bytes..(gr + 1) * h_bytes];
                            let uw_row = &uw[gr * gu_w_row..(gr + 1) * gu_w_row];
                            let uw_s = &us[gr * h_bytes..(gr + 1) * h_bytes];
                            for b in 0..h_blks {
                                // 32 elements per MXFP4 block = two NVFP4 16-element blocks.
                                let mut gvals = [0f32; 32];
                                let mut uvals = [0f32; 32];
                                for half in 0..2 {
                                    let nb = b * 2 + half;
                                    let g_scale = e4m3_to_f32(gw_s[nb]) * gate_global;
                                    let u_scale = e4m3_to_f32(uw_s[nb]) * up_global;
                                    for j in 0..16 {
                                        let byte = gw_row[nb * 8 + j / 2];
                                        let nib = if j % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                                        gvals[half * 16 + j] = e2m1_from_nibble(nib) * g_scale;
                                        let byte = uw_row[nb * 8 + j / 2];
                                        let nib = if j % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                                        uvals[half * 16 + j] = e2m1_from_nibble(nib) * u_scale;
                                    }
                                }
                                let (g_byte, g_scale) =
                                    ue8m0_scale(gvals.iter().fold(0f32, |m, v| m.max(v.abs())));
                                let (u_byte, u_scale) =
                                    ue8m0_scale(uvals.iter().fold(0f32, |m, v| m.max(v.abs())));
                                scales[b] = g_byte;
                                scales[h_blks + b] = u_byte;
                                for j in 0..16 {
                                    let gcode = encode_e2m1(gvals[2 * j], g_scale);
                                    let gcode2 = encode_e2m1(gvals[2 * j + 1], g_scale);
                                    weights[b * 32 + j] = gcode | (gcode2 << 4);
                                    let ucode = encode_e2m1(uvals[2 * j], u_scale);
                                    let ucode2 = encode_e2m1(uvals[2 * j + 1], u_scale);
                                    weights[b * 32 + 16 + j] = ucode | (ucode2 << 4);
                                }
                            }
                        }
                        // down rows: this node owns rows [n*h_n, (n+1)*h_n) of the hidden axis.
                        for r in 0..h_n {
                            let gr = n * h_n + r;
                            let off = gu_bytes + r * dn_rb;
                            let row = &mut buf[off..off + dn_rb];
                            let (scales, weights) = row.split_at_mut(i_blks);
                            let dw_row = &dw[gr * dn_w_row..(gr + 1) * dn_w_row];
                            let dw_s = &ds[gr * dn_s_row..(gr + 1) * dn_s_row];
                            for b in 0..i_blks {
                                let mut vals = [0f32; 32];
                                for half in 0..2 {
                                    let nb = b * 2 + half;
                                    let scale = e4m3_to_f32(dw_s[nb]) * down_global;
                                    for j in 0..16 {
                                        let byte = dw_row[nb * 8 + j / 2];
                                        let nib = if j % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                                        vals[half * 16 + j] = e2m1_from_nibble(nib) * scale;
                                    }
                                }
                                let (byte, scale) =
                                    ue8m0_scale(vals.iter().fold(0f32, |m, v| m.max(v.abs())));
                                scales[b] = byte;
                                for j in 0..16 {
                                    let c0 = encode_e2m1(vals[2 * j], scale);
                                    let c1 = encode_e2m1(vals[2 * j + 1], scale);
                                    weights[b * 16 + j] = c0 | (c1 << 4);
                                }
                            }
                        }

                    }
                    let fd = outs[n].as_raw_fd();
                    let mut written = 0usize;
                    while written < expert_stride {
                        let rc = unsafe {
                            libc::pwrite(
                                fd,
                                buf.as_ptr().add(written) as *const libc::c_void,
                                expert_stride - written,
                                (file_off + written as u64) as i64,
                            )
                        };
                        if rc <= 0 {
                            *err_slot.lock().unwrap() = Some(io::Error::last_os_error());
                            return;
                        }
                        written += rc as usize;
                    }
                }

                let c = done.fetch_add(1, Ordering::Relaxed) + 1;
                if c % 256 == 0 || c == total_tasks {
                    let dt = t0.elapsed().as_secs_f64();
                    let gb = (c as f64 * expert_stride as f64) / 1e9;
                    println!("[pack_glm] {c}/{total_tasks} experts ({gb:.1} GB in {dt:.1}s, {:.2} GB/s)", gb / dt);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    if let Some(err) = err_slot.lock().unwrap().take() {
        return Err(err);
    }

    let layer_formats: Vec<String> = if nvfp4 {
        vec!["nvfp4".to_string(); num_layers]
    } else {
        Vec::new()
    };
    let block_vec = |rows: usize| -> Vec<usize> { vec![rows / num_nodes / 32; num_nodes] };
    let manifest = XfwPoolManifest {
        format: if nvfp4 { "XFW2".to_string() } else { "XFW1".to_string() },
        model_name: model_dir.file_name().unwrap_or_default().to_string_lossy().to_string(),
        source_checkpoint: model_dir.to_string_lossy().to_string(),
        num_layers,
        num_experts,
        hidden,
        inter,
        num_nodes,
        act_kind: "swiglu".to_string(),
        act_limit: 0.0,
        act_up_cap: 0.0,
        expert_stride,
        layer_formats,
        inter_blocks_per_node: if nvfp4 { block_vec(inter) } else { Vec::new() },
        hidden_blocks_per_node: if nvfp4 { block_vec(hidden) } else { Vec::new() },
        shard_files: out_paths,
    };
    fs::write(out_dir.join("manifest.json"),
              serde_json::to_string_pretty(&manifest).unwrap() + "\n")?;
    println!("[pack_glm] DONE in {:.2}s -> {:?}", t0.elapsed().as_secs_f64(),
             out_dir.join("manifest.json"));
    Ok(())
}
