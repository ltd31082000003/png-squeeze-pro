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

#[inline]
fn lz_hash3(a: u8, b: u8, c: u8) -> usize {
    (((a as usize) << 10) ^ ((b as usize) << 5) ^ (c as usize)) & 0x7FFF
}

#[no_mangle]
pub extern "C" fn filter_lz_context(
    samples_ptr: *const u8,
    width: usize,
    height: usize,
    bpp: usize,
    out_ptr: *mut u8,
) {
    let stride = width * bpp;
    let row_len = stride + 1;
    let total_len = row_len * height;
    let samples = unsafe { std::slice::from_raw_parts(samples_ptr, stride * height) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, total_len) };

    let mut trials = vec![0u8; 5 * row_len];
    let mut head = vec![-1i32; 32768];
    let mut prev_pos = vec![-1i32; total_len];

    let mut counts = [4u32; 256];
    let mut total_bytes: u32 = 256 * 4;
    let mut lit_cost = [8u32 * 16; 256];

    let max_chain = if total_len > 800_000 { 12 } else { 24 };

    for y in 0..height {
        let cur = &samples[y * stride..(y + 1) * stride];
        let has_prev = y > 0;
        let prev_row = if has_prev {
            &samples[(y - 1) * stride..y * stride]
        } else {
            &samples[0..0]
        };

        let dst = y * row_len;
        let mut best_type = 0u8;
        let mut best_cost = u64::MAX;

        // Recompute approximate literal bit-costs (fixed-point * 16) every 4 rows
        if (y & 3) == 0 {
            let log_tot = 31 - total_bytes.leading_zeros();
            for i in 0..256 {
                let c = counts[i];
                let log_c = 31 - c.leading_zeros();
                let bits = (log_tot.saturating_sub(log_c)).clamp(1, 13);
                lit_cost[i] = bits * 16;
            }
        }

        for ftype in 0..5u8 {
            let t_off = (ftype as usize) * row_len;
            trials[t_off] = ftype;
            filter_row(ftype, cur, prev_row, has_prev, bpp, &mut trials[t_off + 1..t_off + row_len]);
            let row = &trials[t_off..t_off + row_len];

            // Estimate compressed bit-cost of `row` using rolling LZ77 against `out[0..dst]`
            let mut cost: u64 = 0;
            let mut i = 0usize;
            while i < row_len {
                let mut best_mlen = 0usize;
                let mut best_mdist = 0usize;
                if i + 2 < row_len && dst > 0 {
                    let h = lz_hash3(row[i], row[i + 1], row[i + 2]);
                    let mut p = head[h];
                    let min_p = if (dst + i) > 32768 { (dst + i - 32768) as i32 } else { 0 };
                    let mut chain = 0usize;
                    let max_l = (row_len - i).min(258);
                    while p >= min_p && chain < max_chain {
                        let pu = p as usize;
                        if pu + 2 < dst && out[pu] == row[i] && out[pu + 1] == row[i + 1] && out[pu + 2] == row[i + 2] {
                            let mut l = 3usize;
                            let avail = (dst - pu).min(max_l);
                            while l < avail && out[pu + l] == row[i + l] {
                                l += 1;
                            }
                            if l > best_mlen {
                                best_mlen = l;
                                best_mdist = (dst + i) - pu;
                                if l >= 32 {
                                    break;
                                }
                            }
                        }
                        p = prev_pos[pu];
                        chain += 1;
                    }
                }

                if best_mlen >= 3 {
                    let d_bits = 31 - (best_mdist as u32).leading_zeros();
                    let l_bits = if best_mlen < 11 { 4 } else { 7 };
                    let m_cost = ((l_bits + 4 + (d_bits / 2)) * 16) as u64;
                    let mut lit_sum = 0u64;
                    for k in 0..best_mlen {
                        lit_sum += lit_cost[row[i + k] as usize] as u64;
                    }
                    if m_cost < lit_sum {
                        cost += m_cost;
                        i += best_mlen;
                        continue;
                    }
                }
                cost += lit_cost[row[i] as usize] as u64;
                i += 1;
            }

            if cost < best_cost {
                best_cost = cost;
                best_type = ftype;
            }
        }

        let win_off = (best_type as usize) * row_len;
        out[dst..dst + row_len].copy_from_slice(&trials[win_off..win_off + row_len]);

        // Commit winning row into hash chain and byte histogram
        for k in 0..row_len {
            let b = out[dst + k];
            counts[b as usize] += 1;
            total_bytes += 1;
            let pos = dst + k;
            if pos >= 2 {
                let h = lz_hash3(out[pos - 2], out[pos - 1], out[pos]);
                prev_pos[pos - 2] = head[h];
                head[h] = (pos - 2) as i32;
            }
        }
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
