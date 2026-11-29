// Exact length-limited Huffman code lengths (Package-Merge / Kraft-valid fallback)

pub fn compute_code_lengths(freqs: &[u32], max_bits: usize) -> Vec<u8> {
    let n = freqs.len();
    let mut lengths = vec![0u8; n];

    // Collect active symbols
    let mut active: Vec<(u32, usize)> = freqs
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(i, &f)| (f, i))
        .collect();

    if active.is_empty() {
        return lengths;
    }
    if active.len() == 1 {
        lengths[active[0].1] = 1;
        return lengths;
    }
    if active.len() == 2 {
        lengths[active[0].1] = 1;
        lengths[active[1].1] = 1;
        return lengths;
    }

    // Sort ascending by frequency (tie-break by symbol index)
    active.sort_unstable();

    // Package-Merge algorithm
    let m = active.len();
    // Each package at level l is (total_weight, list_of_symbol_counts or leaf_mask)
    // Since m <= 286, we can represent a package's symbol contributions compactly or via tree nodes.
    // Using a flat node pool for O(m * max_bits) Package-Merge:
    struct Node {
        weight: u64,
        sym: i32,      // >= 0 for leaf, -1 for internal package
        left: i32,
        right: i32,
    }

    let mut nodes: Vec<Node> = Vec::with_capacity(m * max_bits * 2);
    let mut prev_list: Vec<i32> = Vec::with_capacity(m * 2);

    for bit in 0..max_bits {
        let mut curr_list: Vec<(u64, i32)> = Vec::with_capacity(m + prev_list.len() / 2);

        // Add singleton leaves
        for &(f, sym) in &active {
            let idx = nodes.len() as i32;
            nodes.push(Node {
                weight: f as u64,
                sym: sym as i32,
                left: -1,
                right: -1,
            });
            curr_list.push((f as u64, idx));
        }

        // Package pairs from previous level
        let pairs = prev_list.len() / 2;
        for p in 0..pairs {
            let l = prev_list[2 * p];
            let r = prev_list[2 * p + 1];
            let w = nodes[l as usize].weight + nodes[r as usize].weight;
            let idx = nodes.len() as i32;
            nodes.push(Node {
                weight: w,
                sym: -1,
                left: l,
                right: r,
            });
            curr_list.push((w, idx));
        }

        // Sort curr_list by weight ascending
        curr_list.sort_unstable_by_key(|&(w, _)| w);

        prev_list.clear();
        if bit + 1 < max_bits {
            for &(_, idx) in &curr_list {
                prev_list.push(idx);
            }
        } else {
            // Final level: take first 2 * (m - 1) items and count leaf occurrences
            let take = 2 * (m - 1);
            let mut stack: Vec<i32> = Vec::with_capacity(64);
            for &(_, idx) in curr_list.iter().take(take) {
                stack.push(idx);
                while let Some(u) = stack.pop() {
                    let node = &nodes[u as usize];
                    if node.sym >= 0 {
                        lengths[node.sym as usize] += 1;
                    } else {
                        stack.push(node.left);
                        stack.push(node.right);
                    }
                }
            }
        }
    }

    lengths
}

pub fn build_canonical_codes(lengths: &[u8], max_bits: usize) -> Vec<u16> {
    let mut bl_count = vec![0u32; max_bits + 1];
    for &l in lengths {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }

    let mut next_code = vec![0u16; max_bits + 1];
    let mut code = 0u32;
    for bits in 1..=max_bits {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code as u16;
    }

    let mut codes = vec![0u16; lengths.len()];
    for (i, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            // Reverse bits of c of length l for LSB-first DEFLATE bitstream
            let mut rev = 0u16;
            for b in 0..l {
                if (c >> (l - 1 - b)) & 1 != 0 {
                    rev |= 1 << b;
                }
            }
            codes[i] = rev;
        }
    }
    codes
}
