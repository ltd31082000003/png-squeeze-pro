# png-squeeze-pro

Ultra-compact lossless screenshot PNG compressor for make.fun's `png-squeeze-01-run-20261127` competition.

[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/ltd31082000003/png-squeeze-pro/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/ltd31082000003/png-squeeze-pro/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

## Compression Pipeline

1. **Color Space Reduction:**
   - **Indexed Palette (Type 3):** Automatically detected for images with $\le 256$ colors, reducing pixel size from 4 bytes to 1 byte.
   - **Grayscale (Type 0 / 4):** Evaluated for monochrome content.
   - **RGB (Type 2):** Selected for opaque color images, dropping unnecessary alpha channels.
   - **tRNS Keying:** Eliminates full alpha channels for images with single-color transparency.

2. **Per-Row Adaptive Filtering:**
   - Evaluates filter heuristics (None, Sub, Up, Average, Paeth) and chooses the optimal filter per scanline to minimize entropy.

3. **Multi-Strategy Zlib Deflation:**
   - Compresses candidates using max compression level 9 across `Z_DEFAULT_STRATEGY`, `Z_FILTERED`, and `Z_RLE` to secure the smallest byte footprint.

## License

MIT
