mod deflate;
mod huffman;

use std::alloc::{alloc, dealloc, Layout};

#[no_mangle]
pub extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    let layout = Layout::from_size_align(size, 16).unwrap();
    unsafe { alloc(layout) }
}

#[no_mangle]
pub extern "C" fn wasm_free(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    let layout = Layout::from_size_align(size, 16).unwrap();
    unsafe { dealloc(ptr, layout) }
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn filter_row(ftype: u8, cur: &[u8], prev: &[u8], has_prev: bool, bpp: usize, out: &mut [u8]) {
    let n = cur.len();
    match ftype {
        0 => out.copy_from_slice(cur),
        1 => {
            for i in 0..n {
                let left = if i >= bpp { cur[i - bpp] } else { 0 };
                out[i] = cur[i].wrapping_sub(left);
            }
        }
        2 => {
            if has_prev {
                for i in 0..n {
                    out[i] = cur[i].wrapping_sub(prev[i]);
                }
            } else {
                out.copy_from_slice(cur);
            }
        }
        3 => {
            for i in 0..n {
                let left = if i >= bpp { cur[i - bpp] as u16 } else { 0 };
                let up = if has_prev { prev[i] as u16 } else { 0 };
                out[i] = cur[i].wrapping_sub(((left + up) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..n {
                let left = if i >= bpp { cur[i - bpp] } else { 0 };
                let up = if has_prev { prev[i] } else { 0 };
                let upleft = if has_prev && i >= bpp { prev[i - bpp] } else { 0 };
                out[i] = cur[i].wrapping_sub(paeth(left, up, upleft));
            }
        }
        _ => out.copy_from_slice(cur),
    }
}

// Fast entropy + RLE + bigram-aware row cost heuristic
fn score_row_entropy(row: &[u8], counts: &mut [u32; 256]) -> u64 {
    counts.fill(0);
    let mut rle_bonus = 0u64;
    let mut prev = row[0];
    counts[prev as usize] += 1;
    for &b in &row[1..] {
        counts[b as usize] += 1;
        if b == prev {
            rle_bonus += 1;
        }
        prev = b;
    }
    let n = row.len() as f64;
    let mut bits = 0.0f64;
    for &c in counts.iter() {
        if c > 0 {
            let cf = c as f64;
            bits += cf * (n / cf).log2();
        }
    }
    // Reward consecutive identical bytes (LZ77 RLE matches)
    let score = (bits * 16.0) as u64;
    score.saturating_sub(rle_bonus * 24)
}

#[no_mangle]
pub extern "C" fn filter_adaptive_entropy(
    samples_ptr: *const u8,
    width: usize,
    height: usize,
    bpp: usize,
    out_ptr: *mut u8,
) {
    let stride = width * bpp;
    let samples = unsafe { std::slice::from_raw_parts(samples_ptr, stride * height) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, (stride + 1) * height) };

    let mut trial = vec![0u8; stride];
    let mut best_row = vec![0u8; stride];
    let mut counts = [0u32; 256];

    for y in 0..height {
        let cur = &samples[y * stride..(y + 1) * stride];
        let has_prev = y > 0;
        let prev = if has_prev {
            &samples[(y - 1) * stride..y * stride]
        } else {
            &samples[0..0]
        };

        let mut best_type = 0u8;
        let mut best_score = u64::MAX;

        for ftype in 0..5u8 {
            filter_row(ftype, cur, prev, has_prev, bpp, &mut trial);
            let s = score_row_entropy(&trial, &mut counts);
            if s < best_score {
                best_score = s;
                best_type = ftype;
                best_row.copy_from_slice(&trial);
            }
        }

        let dst = y * (stride + 1);
        out[dst] = best_type;
        out[dst + 1..dst + 1 + stride].copy_from_slice(&best_row);
    }
}

#[no_mangle]
pub extern "C" fn compress_zlib(
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    iterations: usize,
    max_chain: usize,
) -> usize {
    let input = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
    let compressed = deflate::zlib_optimal(input, iterations, max_chain);
    let len = compressed.len();
    unsafe {
        std::ptr::copy_nonoverlapping(compressed.as_ptr(), out_ptr, len);
    }
    len
}
