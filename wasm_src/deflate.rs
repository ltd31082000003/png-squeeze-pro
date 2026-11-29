use crate::huffman::{build_canonical_codes, compute_code_lengths};

const WINDOW_SIZE: usize = 32768;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_MASK: usize = HASH_SIZE - 1;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

#[inline]
fn length_symbol(len: u16) -> (usize, u8, u16) {
    if len == 258 {
        return (285, 0, 0);
    }
    // Binary or linear search over 29 entries
    let mut i = 0;
    while i < 28 && len >= LEN_BASE[i + 1] {
        i += 1;
    }
    (257 + i, LEN_EXTRA[i], len - LEN_BASE[i])
}

#[inline]
fn dist_symbol(dist: u16) -> (usize, u8, u16) {
    let mut lo = 0;
    let mut hi = 29;
    while lo < hi {
        let mid = (lo + hi + 1) >> 1;
        if DIST_BASE[mid] <= dist {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    (lo, DIST_EXTRA[lo], dist - DIST_BASE[lo])
}

#[derive(Clone, Copy)]
pub struct Token {
    pub litlen: u16, // 0..=255 for literal, >= 257 for length
    pub dist: u16,   // 0 for literal, 1..=32768 for match
}

struct BitWriter {
    buf: Vec<u8>,
    bit_buf: u64,
    bit_len: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_len: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, bits: u8) {
        if bits == 0 {
            return;
        }
        self.bit_buf |= (val as u64) << self.bit_len;
        self.bit_len += bits as u32;
        while self.bit_len >= 8 {
            self.buf.push(self.bit_buf as u8);
            self.bit_buf >>= 8;
            self.bit_len -= 8;
        }
    }

    fn align_byte(&mut self) {
        if self.bit_len > 0 {
            self.buf.push(self.bit_buf as u8);
            self.bit_buf = 0;
            self.bit_len = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.buf
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

// Fast 3-byte hash
#[inline]
fn hash3(data: &[u8], i: usize) -> usize {
    let v = (data[i] as usize) | ((data[i + 1] as usize) << 8) | ((data[i + 2] as usize) << 16);
    ((v.wrapping_mul(0x1e35a7bd)) >> (32 - HASH_BITS)) & HASH_MASK
}

struct MatchFinder {
    head: Vec<i32>,
    prev: Vec<i32>,
}

impl MatchFinder {
    fn new(n: usize) -> Self {
        Self {
            head: vec![-1; HASH_SIZE],
            prev: vec![-1; n],
        }
    }

    fn build(&mut self, data: &[u8]) {
        if data.len() < 3 {
            return;
        }
        for i in 0..=data.len() - 3 {
            let h = hash3(data, i);
            self.prev[i] = self.head[h];
            self.head[h] = i as i32;
        }
    }

    // Find all (len, dist) candidates at position `pos` using `prev` chain,
    // returning best matches per length bucket or all improving lengths.
    fn find_matches(&self, data: &[u8], pos: usize, max_chain: usize, out: &mut Vec<(u16, u16)>) {
        out.clear();
        let avail = data.len() - pos;
        if avail < MIN_MATCH {
            return;
        }
        let max_len = avail.min(MAX_MATCH);

        // O(1) RLE shortcut: if previous byte equals current and we have a full 258-byte run
        let b0 = data[pos];
        if pos > 0 && data[pos - 1] == b0 && max_len == MAX_MATCH && data[pos + MAX_MATCH - 1] == b0 {
            let mut all_eq = true;
            let mut k = 1;
            while k < MAX_MATCH {
                if data[pos + k] != b0 {
                    all_eq = false;
                    break;
                }
                k += 1;
            }
            if all_eq {
                out.push((MAX_MATCH as u16, 1));
                return;
            }
        }

        let mut cur = self.prev[pos];
        let min_pos = pos.saturating_sub(WINDOW_SIZE) as i32;
        let mut best_len = MIN_MATCH - 1;
        let mut chain = 0;

        while cur >= min_pos && chain < max_chain {
            let p = cur as usize;
            // Quick end-byte filter
            if data[p + best_len] == data[pos + best_len] && data[p] == b0 {
                let mut l = 1;
                while l < max_len && data[p + l] == data[pos + l] {
                    l += 1;
                }
                if l > best_len {
                    let dist = (pos - p) as u16;
                    out.push((l as u16, dist));
                    best_len = l;
                    if l == max_len {
                        break;
                    }
                }
            }
            cur = self.prev[p];
            chain += 1;
        }
    }
}

fn greedy_lz77(data: &[u8], mf: &MatchFinder, max_chain: usize) -> Vec<Token> {
    let mut tokens = Vec::with_capacity(data.len() / 2);
    let mut matches = Vec::with_capacity(32);
    let mut i = 0;
    while i < data.len() {
        mf.find_matches(data, i, max_chain, &mut matches);
        if let Some(&(best_l, best_d)) = matches.last() {
            if best_l >= 3 {
                // Lazy check at i+1
                if i + 1 < data.len() && best_l < 128 {
                    let mut next_matches = Vec::with_capacity(16);
                    mf.find_matches(data, i + 1, max_chain / 2, &mut next_matches);
                    if let Some(&(nl, _)) = next_matches.last() {
                        if nl > best_l + 1 {
                            tokens.push(Token { litlen: data[i] as u16, dist: 0 });
                            i += 1;
                            continue;
                        }
                    }
                }
                tokens.push(Token { litlen: best_l, dist: best_d });
                i += best_l as usize;
                continue;
            }
        }
        tokens.push(Token { litlen: data[i] as u16, dist: 0 });
        i += 1;
    }
    tokens
}

// Cost model in fixed-point bits (1 bit = 256 units)
struct CostModel {
    litlen_cost: [u32; 286],
    dist_cost: [u32; 30],
}

impl CostModel {
    fn default_initial() -> Self {
        let mut litlen_cost = [0u32; 286];
        for i in 0..=143 { litlen_cost[i] = 8 * 256; }
        for i in 144..=255 { litlen_cost[i] = 9 * 256; }
        for i in 256..=279 { litlen_cost[i] = 7 * 256; }
        for i in 280..=285 { litlen_cost[i] = 8 * 256; }
        let dist_cost = [5 * 256; 30];
        Self { litlen_cost, dist_cost }
    }

    fn from_tokens(tokens: &[Token]) -> Self {
        let mut lit_freq = [0u32; 286];
        let mut dist_freq = [0u32; 30];
        lit_freq[256] = 1;
        let mut lit_total = 1u32;
        let mut dist_total = 0u32;
        for &t in tokens {
            if t.dist == 0 {
                lit_freq[t.litlen as usize] += 1;
                lit_total += 1;
            } else {
                let (lsym, _, _) = length_symbol(t.litlen);
                let (dsym, _, _) = dist_symbol(t.dist);
                lit_freq[lsym] += 1;
                dist_freq[dsym] += 1;
                lit_total += 1;
                dist_total += 1;
            }
        }

        let mut litlen_cost = [0u32; 286];
        let log_lit = (lit_total as f64).log2();
        for i in 0..286 {
            let f = lit_freq[i];
            let bits = if f == 0 {
                (log_lit + 1.0).min(15.0)
            } else {
                (log_lit - (f as f64).log2()).clamp(1.0, 15.0)
            };
            litlen_cost[i] = (bits * 256.0) as u32;
        }

        let mut dist_cost = [0u32; 30];
        let log_dist = if dist_total > 0 { (dist_total as f64).log2() } else { 4.0 };
        for i in 0..30 {
            let f = dist_freq[i];
            let bits = if f == 0 {
                (log_dist + 1.0).min(15.0)
            } else {
                (log_dist - (f as f64).log2()).clamp(1.0, 15.0)
            };
            dist_cost[i] = (bits * 256.0) as u32;
        }

        Self { litlen_cost, dist_cost }
    }

    #[inline]
    fn match_cost(&self, len: u16, dist: u16) -> u32 {
        let (lsym, lextra, _) = length_symbol(len);
        let (dsym, dextra, _) = dist_symbol(dist);
        self.litlen_cost[lsym]
            + (lextra as u32) * 256
            + self.dist_cost[dsym]
            + (dextra as u32) * 256
    }
}

// Forward DP shortest path under CostModel
fn dp_lz77(data: &[u8], mf: &MatchFinder, model: &CostModel, max_chain: usize) -> Vec<Token> {
    let n = data.len();
    if n == 0 {
        return Vec::new();
    }
    let mut costs = vec![u32::MAX; n + 1];
    let mut best_len = vec![0u16; n + 1];
    let mut best_dist = vec![0u16; n + 1];
    let mut matches = Vec::with_capacity(32);

    // Precompute length/dist symbol costs for lengths 3..=258
    let mut len_sym_cost = [0u32; 259];
    for l in 3..=258 {
        let (lsym, lextra, _) = length_symbol(l as u16);
        len_sym_cost[l] = model.litlen_cost[lsym] + (lextra as u32) * 256;
    }

    costs[0] = 0;
    for i in 0..n {
        let c0 = costs[i];
        if c0 == u32::MAX {
            continue;
        }
        // Literal step
        let lit_c = c0 + model.litlen_cost[data[i] as usize];
        if lit_c < costs[i + 1] {
            costs[i + 1] = lit_c;
            best_len[i + 1] = 1;
            best_dist[i + 1] = 0;
        }

        // Match steps
        mf.find_matches(data, i, max_chain, &mut matches);
        let mut prev_l = 2usize;
        for &(ml, md) in &matches {
            let (dsym, dextra, _) = dist_symbol(md);
            let d_cost = model.dist_cost[dsym] + (dextra as u32) * 256;
            let ml_usize = ml as usize;
            for l in (prev_l + 1)..=ml_usize {
                let mc = c0 + len_sym_cost[l] + d_cost;
                if mc < costs[i + l] {
                    costs[i + l] = mc;
                    best_len[i + l] = l as u16;
                    best_dist[i + l] = md;
                }
            }
            prev_l = ml_usize;
        }
    }

    // Backtrack
    let mut rev = Vec::with_capacity(n / 2);
    let mut cur = n;
    while cur > 0 {
        let l = best_len[cur];
        let d = best_dist[cur];
        if d == 0 {
            rev.push(Token { litlen: data[cur - 1] as u16, dist: 0 });
            cur -= 1;
        } else {
            rev.push(Token { litlen: l, dist: d });
            cur -= l as usize;
        }
    }
    rev.reverse();
    rev
}

fn encode_cl_rle(lengths: &[u8]) -> Vec<(u8, u8)> {
    let mut out = Vec::with_capacity(lengths.len());
    let mut i = 0;
    while i < lengths.len() {
        let l = lengths[i];
        let mut run = 1;
        while i + run < lengths.len() && lengths[i + run] == l {
            run += 1;
        }
        i += run;
        if l == 0 {
            while run >= 11 {
                let take = run.min(138);
                out.push((18, (take - 11) as u8));
                run -= take;
            }
            while run >= 3 {
                let take = run.min(10);
                out.push((17, (take - 3) as u8));
                run -= take;
            }
            for _ in 0..run {
                out.push((0, 0));
            }
        } else {
            out.push((l, 0));
            run -= 1;
            while run >= 3 {
                let take = run.min(6);
                out.push((16, (take - 3) as u8));
                run -= take;
            }
            for _ in 0..run {
                out.push((l, 0));
            }
        }
    }
    out
}

fn write_dynamic_block(bw: &mut BitWriter, tokens: &[Token], is_final: bool) {
    let mut lit_freq = [0u32; 286];
    let mut dist_freq = [0u32; 30];
    lit_freq[256] = 1; // EOB

    for &t in tokens {
        if t.dist == 0 {
            lit_freq[t.litlen as usize] += 1;
        } else {
            let (lsym, _, _) = length_symbol(t.litlen);
            let (dsym, _, _) = dist_symbol(t.dist);
            lit_freq[lsym] += 1;
            dist_freq[dsym] += 1;
        }
    }

    // Ensure at least 1 distance symbol if any match exists, or dummy 1 dist symbol
    if dist_freq.iter().all(|&f| f == 0) {
        dist_freq[0] = 1;
    }

    let lit_lens = compute_code_lengths(&lit_freq, 15);
    let dist_lens = compute_code_lengths(&dist_freq, 15);

    let lit_codes = build_canonical_codes(&lit_lens, 15);
    let dist_codes = build_canonical_codes(&dist_lens, 15);

    let mut hlit = 286usize;
    while hlit > 257 && lit_lens[hlit - 1] == 0 {
        hlit -= 1;
    }
    let mut hdist = 30usize;
    while hdist > 1 && dist_lens[hdist - 1] == 0 {
        hdist -= 1;
    }

    let mut combined = Vec::with_capacity(hlit + hdist);
    combined.extend_from_slice(&lit_lens[..hlit]);
    combined.extend_from_slice(&dist_lens[..hdist]);

    let rle = encode_cl_rle(&combined);
    let mut cl_freq = [0u32; 19];
    for &(sym, _) in &rle {
        cl_freq[sym as usize] += 1;
    }
    let cl_lens = compute_code_lengths(&cl_freq, 7);
    let cl_codes = build_canonical_codes(&cl_lens, 7);

    let mut hclen = 19usize;
    while hclen > 4 && cl_lens[CL_ORDER[hclen - 1]] == 0 {
        hclen -= 1;
    }

    // Write block header
    bw.write_bits(if is_final { 1 } else { 0 }, 1);
    bw.write_bits(2, 2); // BTYPE = 2 (Dynamic Huffman)
    bw.write_bits((hlit - 257) as u32, 5);
    bw.write_bits((hdist - 1) as u32, 5);
    bw.write_bits((hclen - 4) as u32, 4);

    for i in 0..hclen {
        bw.write_bits(cl_lens[CL_ORDER[i]] as u32, 3);
    }

    for &(sym, extra) in &rle {
        let s = sym as usize;
        bw.write_bits(cl_codes[s] as u32, cl_lens[s]);
        match sym {
            16 => bw.write_bits(extra as u32, 2),
            17 => bw.write_bits(extra as u32, 3),
            18 => bw.write_bits(extra as u32, 7),
            _ => {}
        }
    }

    for &t in tokens {
        if t.dist == 0 {
            let s = t.litlen as usize;
            bw.write_bits(lit_codes[s] as u32, lit_lens[s]);
        } else {
            let (lsym, lextra, lval) = length_symbol(t.litlen);
            let (dsym, dextra, dval) = dist_symbol(t.dist);
            bw.write_bits(lit_codes[lsym] as u32, lit_lens[lsym]);
            bw.write_bits(lval as u32, lextra);
            bw.write_bits(dist_codes[dsym] as u32, dist_lens[dsym]);
            bw.write_bits(dval as u32, dextra);
        }
    }

    // EOB (256)
    bw.write_bits(lit_codes[256] as u32, lit_lens[256]);
}

// Estimate bit cost of encoding `tokens` as a single Dynamic Huffman block
fn estimate_block_bits(tokens: &[Token]) -> u64 {
    if tokens.is_empty() {
        return 32;
    }
    let mut lit_freq = [0u32; 286];
    let mut dist_freq = [0u32; 30];
    lit_freq[256] = 1;
    let mut extra_bits = 0u64;

    for &t in tokens {
        if t.dist == 0 {
            lit_freq[t.litlen as usize] += 1;
        } else {
            let (lsym, lextra, _) = length_symbol(t.litlen);
            let (dsym, dextra, _) = dist_symbol(t.dist);
            lit_freq[lsym] += 1;
            dist_freq[dsym] += 1;
            extra_bits += (lextra + dextra) as u64;
        }
    }
    if dist_freq.iter().all(|&f| f == 0) {
        dist_freq[0] = 1;
    }

    let lit_lens = compute_code_lengths(&lit_freq, 15);
    let dist_lens = compute_code_lengths(&dist_freq, 15);

    let mut data_bits = 0u64;
    for i in 0..286 {
        data_bits += (lit_freq[i] as u64) * (lit_lens[i] as u64);
    }
    for i in 0..30 {
        data_bits += (dist_freq[i] as u64) * (dist_lens[i] as u64);
    }

    // Approximate tree header cost
    let active_lit = lit_lens.iter().filter(|&&l| l > 0).count() as u64;
    let active_dist = dist_lens.iter().filter(|&&l| l > 0).count() as u64;
    let header_bits = 17 + (active_lit + active_dist) * 3;

    header_bits + data_bits + extra_bits
}

fn split_blocks(tokens: &[Token], max_blocks: usize) -> Vec<&[Token]> {
    let mut blocks: Vec<&[Token]> = vec![tokens];
    while blocks.len() < max_blocks {
        let mut best_blk_idx = None;
        let mut best_split = 0;
        let mut best_gain = 128u64; // require at least 16 bytes gain

        for (bi, blk) in blocks.iter().enumerate() {
            if blk.len() < 1024 {
                continue;
            }
            let whole_cost = estimate_block_bits(blk);
            // Probe 7 candidate split points
            for step in 1..=7 {
                let sp = (blk.len() * step) / 8;
                if sp < 256 || blk.len() - sp < 256 {
                    continue;
                }
                let c1 = estimate_block_bits(&blk[..sp]);
                let c2 = estimate_block_bits(&blk[sp..]);
                if c1 + c2 + best_gain < whole_cost {
                    best_gain = whole_cost - (c1 + c2);
                    best_blk_idx = Some(bi);
                    best_split = sp;
                }
            }
        }

        if let Some(bi) = best_blk_idx {
            let blk = blocks[bi];
            let left = &blk[..best_split];
            let right = &blk[best_split..];
            blocks.splice(bi..=bi, [left, right]);
        } else {
            break;
        }
    }
    blocks
}

pub fn zlib_optimal(data: &[u8], iterations: usize, max_chain: usize) -> Vec<u8> {
    let mut mf = MatchFinder::new(data.len());
    mf.build(data);

    let mut best_tokens = greedy_lz77(data, &mf, max_chain);
    let mut best_cost = estimate_block_bits(&best_tokens);
    let mut model = CostModel::from_tokens(&best_tokens);

    for _ in 0..iterations {
        let candidate = dp_lz77(data, &mf, &model, max_chain);
        let cand_cost = estimate_block_bits(&candidate);
        model = CostModel::from_tokens(&candidate);
        if cand_cost < best_cost {
            best_cost = cand_cost;
            best_tokens = candidate;
        }
    }

    let blocks = split_blocks(&best_tokens, 16);
    let mut bw = BitWriter::new(data.len() / 2 + 64);
    // Zlib header: CMF=0x78 (32K window, deflate), FLG=0xDA (FLEVEL=3, FCHECK)
    bw.write_bits(0x78, 8);
    bw.write_bits(0xDA, 8);

    for (idx, blk) in blocks.iter().enumerate() {
        let is_final = idx + 1 == blocks.len();
        write_dynamic_block(&mut bw, blk, is_final);
    }

    let mut out = bw.finish();
    let csum = adler32(data);
    out.extend_from_slice(&csum.to_be_bytes());
    out
}
