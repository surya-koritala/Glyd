//! Glyd's own weight formats on the Apple GPU (#187): a matrix held in its pack, as the save keeps it, and multiplied by the kernels of `formats.metal`,
//! which decode each step of 64 rows by 16 columns into a tile and multiply it by the activations. What it takes: the levels' block layouts (kestrel's
//! six-bit, linnet's five-bit, wren's four-bit codes, each run of 32 a bf16 scale; the exact four-bit layout of a release trained to four bits) and
//! penguin's two lossless layouts (the tiered one, the exponents coded in three tiers with escapes and a list of literals, and the 12-bit one). Every
//! weight a kernel decodes is the bf16 glyd-gpu's CPU decoder gives (`pack::unpack_int6` and its kin, `unpack_tiered`, `unpack_twelve`), bit for bit;
//! a product is f32 sums in the order of k, so it is the CPU reference's (f64 sums) to about 1e-6 of its scale.
//!
//! A pack is read from a model file, so it is held to its shape before a byte of it reaches the GPU (`QMat::of_tiered`, `QMat::of_twelve`): every
//! buffer's length against its steps, a tiered pack's blocks against the digits that say how long each must be (`pack::tiered_blocks_hold`, the check
//! the CUDA path makes before its decode), a 12-bit pack's exception runs rising and inside its list. A launch is held to the numbers its loops use
//! (`QMat::product`, `QMat::unpack`: the activations', the output's and the pack's buffers against the rows, columns and tokens), and the kernels read a
//! step's variable-length parts only below the lengths given.
use super::gpu::{AfRef, Buf, CbRef, Gpu, PackRef, Pairs, Pass, RowsRef};
use crate::ffi::{err, Result};
use glyd_gpu::pack::{self, Tiered, Twelve};

/// A format the kernels take, by the number `formats.metal` names it with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    /// Six-bit block codes (kestrel).
    Int6,
    /// Five-bit block codes (linnet).
    Int5,
    /// Four-bit block codes (wren).
    Int4,
    /// Exact four-bit block codes (a release trained to four bits, held bit for bit).
    Int4H,
    /// Three-bit block codes (no level: a mixture of experts' experts may be held in them).
    Int3,
    /// Penguin's tiered layout.
    Tiered,
    /// The tiered layout of weights of three fraction bits, a sign-and-mantissa byte a nibble (candidate A, lossy).
    Compact,
    /// Penguin's 12-bit layout.
    Twelve,
    /// The row layouts of six, five and four bits (i6r, i5r, i4r): the pack is the linear's weight turned, one input's weights to every output a row;
    /// `QMat::rows` and `cols` are the linear's (outputs, inputs), the pack's turned; of several experts' (`QMat::stack`), each one's pack after another.
    Rows(u32),
}

impl Fmt {
    fn code(self) -> u32 {
        match self {
            Fmt::Int6 => 6,
            Fmt::Int5 => 5,
            Fmt::Int4 => 4,
            Fmt::Int4H => 13,
            Fmt::Int3 => 3,
            Fmt::Tiered => 2,
            Fmt::Compact => 14,
            Fmt::Twelve => 12,
            Fmt::Rows(b) => b,
        }
    }

    /// A step's bytes in `data`.
    fn step_bytes(self) -> usize {
        match self {
            Fmt::Int6 => pack::INT6_STEP_BYTES,
            Fmt::Int5 => pack::INT5_STEP_BYTES,
            Fmt::Int4 | Fmt::Int4H => pack::INT4_STEP_BYTES,
            Fmt::Int3 => pack::INT3_STEP_BYTES,
            Fmt::Tiered => 1280,
            Fmt::Compact => pack::COMPACT_STEP_BYTES,
            Fmt::Twelve => 1536,
            // (a row layout is not in steps: its rows' bytes are held by `held`)
            Fmt::Rows(_) => 0,
        }
    }
}

/// A matrix [rows, cols] (a row an output) in its pack on the GPU.
pub struct QMat {
    pub fmt: Fmt,
    pub rows: usize,
    pub cols: usize,
    data: Buf,
    aux: Buf,
    base: Buf,
    words: [u32; 3],
    /// `in_halves` of a block layout of the kernels made for speed; false of any other.
    halves: bool,
    /// The experts whose packs follow one another in a row layout, each of `rows / stack` outputs; 1 of any other, whose rows are one matrix's end to end.
    stack: usize,
}

/// The refusal of a pack, in words.
fn no<T>(why: impl std::fmt::Display) -> Result<T> {
    err(format!("Metal: a pack {why}"))
}

/// A shape the layouts take, its steps: rows a multiple of 64, columns of 16 (of 32 for the block layouts, a scale a run of 32), and every count the
/// kernels keep in 32 bits (the columns, the rows, the steps).
fn steps_of(rows: usize, cols: usize, runs: bool) -> Result<usize> {
    if rows == 0 || rows % 64 != 0 || cols == 0 || cols % if runs { 32 } else { 16 } != 0 {
        return no(format!("of [{rows}, {cols}]: its layout takes rows of 64 and columns of {}", if runs { 32 } else { 16 }));
    }
    let steps = (rows / 64).checked_mul(cols / 16).filter(|&s| s < u32::MAX as usize && rows <= u32::MAX as usize && cols <= u32::MAX as usize);
    steps.map_or_else(|| no(format!("of [{rows}, {cols}]: too large")), Ok)
}

/// Whether each step of a tiered pack (whose blocks `pack::tiered_blocks_hold` has held to its digits) lists at most as many literals as it has escapes
/// (each literal is one escape's exponent): every lane of the decode scans a step's literals, so without this a block's length, which only the file
/// bounds, would set a kernel's time. With it a step's decode reads at most 1,024 literals a lane.
fn literals_bounded(data: &[u8], blocks: &[u8], base: &[i32]) -> bool {
    let n = data.len() / 1280;
    (0..n).all(|s| {
        let d = &data[s * 1280..s * 1280 + 256];
        let (start, end) = (pack::block_start(base[s]), pack::block_start(base[s + 1]));
        let b = &blocks[start..end];
        let t1: usize =
            d.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).map(|w| (w & (w >> 1) & 0x5555_5555).count_ones() as usize).sum();
        let digits = 4 * t1.div_ceil(16);
        let t2 = (0..t1).filter(|&k| (b[b.len() - 4 * ((k >> 4) + 1) + ((k & 15) >> 2)] >> (2 * (k & 3))) & 3 == 3).count();
        let r0 = (2 * t2 + 7) >> 3;
        let list = b.len() - digits - r0;
        8 * list / 18 <= t1
    })
}

/// Whether every weight of a block layout of `bits` a code with these scales (bf16, little-endian) is, times 4,096, a normal 16-bit float exactly (products.metal's
/// `turns`): each scale 0, or at least 2^-26 (a weight is no smaller than its scale) and below 2^(5 - bits) (none is larger than 2^(bits - 1) times it).
fn in_halves(scales: &[u8], bits: u32) -> bool {
    let within = 127 - 26..127 + 5 - bits as u16;
    scales.chunks_exact(2).map(|s| u16::from_le_bytes([s[0], s[1]]) & 0x7fff).fold(true, |all, s| all & (s == 0 || within.contains(&(s >> 7))))
}

impl QMat {
    /// A pack in the tiered layout's arrays (`pack::Tiered`): a block layout by its tag (six-, five-, four-bit, exact four-bit) or penguin's tiered
    /// layout, held to its shape and put on the GPU; the refusal, in words, of any other tag (the compact and three-bit layouts, the tiered layout of
    /// glyd 0.27 and before) and of buffers that are not its shape's.
    pub fn of_tiered(gpu: &Gpu, p: &Tiered) -> Result<QMat> {
        let fmt = match p.tiers[0] >> 24 {
            pack::INT6_TAG => Fmt::Int6,
            pack::INT5_TAG => Fmt::Int5,
            pack::INT4_TAG => Fmt::Int4,
            pack::INT4H_TAG => Fmt::Int4H,
            pack::INT3_TAG => Fmt::Int3,
            pack::TIERED_TAG => Fmt::Tiered,
            pack::COMPACT_TAG => Fmt::Compact,
            t @ (pack::INT6_ROW_TAG | pack::INT5_ROW_TAG | pack::INT4_ROW_TAG) => return Self::of_rows(gpu, p, pack::rows_bits(t).unwrap_or(4), 1),
            t => {
                return no(format!(
                    "of the layout numbered {t}: the Metal backend reads the block layouts (six to three bits, and the row ones), penguin's and the compact one"
                ))
            }
        };
        let blocks = !matches!(fmt, Fmt::Tiered | Fmt::Compact);
        let steps = steps_of(p.rows, p.cols, blocks)?;
        if p.data.len() != steps * fmt.step_bytes() {
            return no(format!("of [{}, {}] with {} bytes of steps, not {}", p.rows, p.cols, p.data.len(), steps * fmt.step_bytes()));
        }
        let words = match fmt {
            Fmt::Tiered | Fmt::Compact => {
                // (a compact pack's digits are the tiered layout's: held in its bytes restored, as glyd-gpu's verify holds them)
                let restored = match fmt {
                    Fmt::Compact => pack::expand_compact(&Tiered { blocks: Vec::new(), block_base: Vec::new(), ..p.clone() }).map(|t| t.data),
                    _ => None,
                };
                let data = restored.as_deref().unwrap_or(&p.data);
                if (fmt == Fmt::Compact && restored.is_none()) || !pack::tiered_blocks_hold(data, &p.blocks, &p.block_base) {
                    return no("whose blocks do not hold what its digits say (the decode would read past them)");
                }
                if !literals_bounded(data, &p.blocks, &p.block_base) {
                    return no("with a step of more literals than escapes (each lane of its decode would scan them all)");
                }
                p.tiers
            }
            Fmt::Int4H => [p.tiers[1], 0, 0],
            _ => [0, 0, 0],
        };
        if blocks && p.blocks.len() != steps / 2 * 128 {
            return no(format!("with {} bytes of scales, not {}", p.blocks.len(), steps / 2 * 128));
        }
        if p.blocks.len() > u32::MAX as usize {
            return no("whose blocks are too large");
        }
        let base = match fmt {
            Fmt::Tiered | Fmt::Compact => gpu.upload(&p.block_base)?,
            _ => gpu.buffer(4)?,
        };
        let halves = matches!(fmt, Fmt::Int6 | Fmt::Int5 | Fmt::Int4) && in_halves(&p.blocks, fmt.code());
        Ok(QMat { fmt, rows: p.rows, cols: p.cols, data: gpu.upload(&p.data)?, aux: gpu.upload(&p.blocks)?, base, words, halves, stack: 1 })
    }

    /// A pack in a row layout of `bits` (pack::pack_rows: P [R, C], the linear [C, R] turned), held to its shape (columns of runs of 32, each row
    /// `pack::rows_stride` bytes, a bf16 scale a run of a row) and put on the GPU as the linear [C, R]; or `stack` experts' packs, one's rows after
    /// another's, as their linears [C, R / stack] end to end.
    pub fn of_rows(gpu: &Gpu, p: &Tiered, bits: u32, stack: usize) -> Result<QMat> {
        let (r, c) = (p.rows, p.cols);
        if stack == 0 || r % stack != 0 || c.checked_mul(stack).is_none_or(|n| n > u32::MAX as usize) {
            return no(format!("in a row layout of [{r}, {c}] for {stack} experts"));
        }
        if r == 0 || c == 0 || c % 32 != 0 || r > u32::MAX as usize || c > u32::MAX as usize {
            return no(format!("in a row layout of [{r}, {c}]: columns of runs of 32"));
        }
        let stride = pack::rows_stride(bits, c);
        if r.checked_mul(stride) != Some(p.data.len()) || r.checked_mul(c / 32 * 2) != Some(p.blocks.len()) || stride > u32::MAX as usize {
            return no(format!("in a row layout of [{r}, {c}] whose rows or scales are not its shape's"));
        }
        let fmt = Fmt::Rows(bits);
        Ok(QMat {
            fmt,
            rows: c * stack,
            cols: r / stack,
            data: gpu.upload(&p.data)?,
            aux: gpu.upload(&p.blocks)?,
            base: gpu.buffer(4)?,
            words: [stride as u32, 0, 0],
            halves: false,
            stack,
        })
    }

    /// A pack in penguin's 12-bit layout, held to its shape (its base hb 0-120 and its words, its exception runs rising from 0 and inside its list)
    /// and put on the GPU.
    pub fn of_twelve(gpu: &Gpu, p: &Twelve) -> Result<QMat> {
        let steps = steps_of(p.rows, p.cols, false)?;
        if p.data.len() != steps * 1536 || p.exc_base.len() != steps + 1 {
            return no(format!("of [{}, {}] whose buffers are not its shape's", p.rows, p.cols));
        }
        if p.hb() > 120 || p.sym != pack::twelve_words(p.hb()) {
            return no("whose base is not 0-120");
        }
        let b = &p.exc_base;
        if b[0] != 0 || b.windows(2).any(|w| w[1] < w[0]) || b[steps] as usize > p.exc.len() || p.exc.len() > (u32::MAX / 4) as usize {
            return no("whose exceptions' runs do not rise from 0 inside its list");
        }
        let exc = if p.exc.is_empty() { gpu.buffer(4)? } else { gpu.upload(&p.exc)? };
        let (data, base) = (gpu.upload(&p.data)?, gpu.upload(&p.exc_base)?);
        Ok(QMat { fmt: Fmt::Twelve, rows: p.rows, cols: p.cols, data, aux: exc, base, words: [p.sym[0], 0, 0], halves: false, stack: 1 })
    }

    /// The bytes the pack holds on the GPU.
    pub fn bytes(&self) -> usize {
        self.data.bytes() + self.aux.bytes() + self.base.bytes()
    }

    fn steps(&self) -> usize {
        self.rows / 64 * (self.cols / 16)
    }

    /// The pack as the format kernels' launchers take it (`Pass::gq_product` and its kin hold each of its buffers to its shape's reach).
    fn pack(&self) -> PackRef<'_> {
        let QMat { fmt, rows, cols, ref data, ref aux, ref base, words, halves, .. } = *self;
        PackRef { data, aux, base, fmt: fmt.code(), words, rows, cols, halves }
    }

    /// A row layout's pack: P [inputs, outputs], the linear turned (`stack` of them, one after another).
    fn rows_ref(&self, bits: u32) -> RowsRef<'_> {
        RowsRef { data: &self.data, blocks: &self.aux, bits, r: self.cols * self.stack, c: self.rows / self.stack }
    }

    /// `in_halves`, as it was found when the pack was made.
    #[cfg(test)]
    pub fn halves(&self) -> bool {
        self.halves
    }

    /// y [tokens, rows] = x [tokens, cols] times this matrix turned, in `p`.
    pub fn product(&self, p: &mut Pass, x: &Buf, y: &Buf, tokens: usize) -> Result<()> {
        self.product_rows(p, x, y, tokens, 0, self.rows)
    }

    /// y [tokens, n] = x [tokens, cols] times rows `row0` to `row0 + n` of this matrix turned, in `p` (a merged pack's part: the queries of one holding
    /// the queries, keys and values): the rows whole row blocks of 64 inside the matrix; the launcher holds every buffer to those numbers.
    pub fn product_rows(&self, p: &mut Pass, x: &Buf, y: &Buf, tokens: usize, row0: usize, n: usize) -> Result<()> {
        if tokens == 0 || n == 0 {
            return Ok(());
        }
        self.held()?;
        match self.fmt {
            Fmt::Rows(bits) if row0 == 0 && n == self.rows && self.stack == 1 => p.gq_rows(&self.rows_ref(bits), Some((x, y, tokens)), None),
            Fmt::Rows(_) => err("Metal: a row layout's product of some of its outputs: the Metal backend multiplies all of them"),
            _ => p.gq_product(x, &self.pack(), y, tokens, row0, n),
        }
    }

    /// The experts' gather, in `p`: this pack holding every expert's matrix [O, cols] end to end (O = rows / experts, whole row blocks of 64), y [pairs, O]
    /// = for each pair its row of x, f32, times its expert's matrix turned (`Pairs`; an expert past the last gives zeros and reads no weight): the launcher
    /// holds the buffers to those numbers.
    pub fn gather(&self, p: &mut Pass, x: &Buf, y: &Buf, of: &Pairs) -> Result<()> {
        if of.n == 0 {
            return Ok(());
        }
        self.held()?;
        match self.fmt {
            Fmt::Rows(bits) if self.stack == of.experts => p.gq_rows_gather(x, &self.rows_ref(bits), y, of),
            Fmt::Rows(_) => err(format!("Metal: a gather of {} experts of a row layout's {}", of.experts, self.stack)),
            _ => p.gq_gather(x, &self.pack(), y, of),
        }
    }

    /// Whether the pack is in a block layout: every weight's code and scale at a place its row and column give.
    pub fn in_blocks(&self) -> bool {
        matches!(self.fmt, Fmt::Int6 | Fmt::Int5 | Fmt::Int4 | Fmt::Int4H | Fmt::Int3)
    }

    /// The rows of this embedding, a pack in a block layout, of the `n` tokens in `tokens`, each times `scale`: x [n, cols], in `p`.
    pub fn embed(&self, p: &mut Pass, tokens: &Buf, x: &Buf, n: usize, scale: f32) -> Result<()> {
        self.held()?;
        p.gq_embed(tokens, &self.pack(), x, n, scale)
    }

    /// The matrix decoded to bf16, row-major, into `out` (at least rows x cols u16s), in `p`; a row layout as stored (the pack [inputs, outputs]).
    pub fn unpack(&self, p: &mut Pass, out: &Buf) -> Result<()> {
        self.held()?;
        match self.fmt {
            Fmt::Rows(bits) => p.gq_rows(&self.rows_ref(bits), None, Some(out)),
            _ => p.gq_unpack(&self.pack(), out),
        }
    }

    /// The pack's own buffers against its shape again before a launch (they are made only by `of_tiered` and `of_twelve`, which held them; this keeps a
    /// launch from ever reading past them should that change).
    fn held(&self) -> Result<()> {
        if let Fmt::Rows(bits) = self.fmt {
            let RowsRef { r, c, .. } = self.rows_ref(bits);
            let stride = pack::rows_stride(bits, c);
            let ok = self.words[0] as usize == stride && self.data.bytes() >= r * stride && self.aux.bytes() >= r * (c / 32) * 2;
            return match ok && c % 32 == 0 {
                true => Ok(()),
                false => err(format!("Metal: a row-layout pack of [{r}, {c}] whose buffers are shorter than its rows")),
            };
        }
        let steps = self.steps();
        let scales = self.in_blocks();
        let ok = self.data.bytes() >= steps * self.fmt.step_bytes()
            && (!scales || self.aux.bytes() >= steps / 2 * 128)
            && (scales || self.base.bytes() >= 4 * (steps + 1));
        match ok {
            true => Ok(()),
            false => err(format!("Metal: a pack of [{}, {}] whose buffers are shorter than its steps", self.rows, self.cols)),
        }
    }
}

/// A matrix [rows, cols] (a row an output) of an MLX checkpoint on the GPU as its file stores it (`quantized::Affine`): the codes, a scale and a bias a
/// group, multiplied without being decoded to 16 bits first (`gq_affine_product`).
pub struct AfMat {
    pub rows: usize,
    pub cols: usize,
    pub bits: u32,
    pub group: usize,
    dt: u32,
    codes: Buf,
    scales: Buf,
    biases: Buf,
}

impl AfMat {
    /// `a` held to its shape (`Affine::is_valid`) and put on the GPU.
    pub fn of(gpu: &Gpu, a: &crate::quantized::Affine) -> Result<AfMat> {
        if !a.is_valid() || a.rows > u32::MAX as usize || a.cols > u32::MAX as usize {
            return no(format!("in MLX's layout of [{}, {}] at {} bits in groups of {} whose arrays are not its shape's", a.rows, a.cols, a.bits, a.group));
        }
        let dt = match a.dtype.as_str() {
            "BF16" => 0,
            "F16" => 1,
            _ => 2,
        };
        let (codes, scales, biases) = (gpu.upload(&a.codes)?, gpu.upload(&a.scales)?, gpu.upload(&a.biases)?);
        Ok(AfMat { rows: a.rows, cols: a.cols, bits: a.bits, group: a.group, dt, codes, scales, biases })
    }

    pub fn bytes(&self) -> usize {
        self.codes.bytes() + self.scales.bytes() + self.biases.bytes()
    }

    fn af_ref(&self) -> AfRef<'_> {
        let AfMat { rows, cols, bits, group, dt, codes, scales, biases } = self;
        AfRef { codes, scales, biases, bits: *bits, group: *group, dt: *dt, rows: *rows, cols: *cols }
    }

    /// y [tokens, rows] = x [tokens, cols] times this matrix turned, in `p`.
    pub fn product(&self, p: &mut Pass, x: &Buf, y: &Buf, tokens: usize) -> Result<()> {
        match tokens {
            0 => Ok(()),
            _ => p.gq_affine_product(x, &self.af_ref(), y, tokens),
        }
    }

    /// The experts' gather, in `p`, this matrix holding every expert's end to end (`Pass::gq_affine_gather`): `place` is y's width and where in it.
    pub fn gather(&self, p: &mut Pass, x: &Buf, y: &Buf, of: &Pairs, place: (usize, usize)) -> Result<()> {
        match of.n {
            0 => Ok(()),
            _ => p.gq_affine_gather(x, &self.af_ref(), y, of, place),
        }
    }

    /// The rows of this embedding of the `n` tokens in `tokens`, each times `scale`: x [n, cols], in `p`.
    pub fn embed(&self, p: &mut Pass, tokens: &Buf, x: &Buf, n: usize, scale: f32) -> Result<()> {
        p.gq_affine_embed(tokens, &self.af_ref(), x, n, scale)
    }
}

/// A matrix in Hummingbird's codebook row layout (glyd-gpu's `codebook::CbRows`: c3r, c2r) on the GPU: [n, c] neuron rows, each weight a code into
/// its row's codebook times its run's scale, the product of two bf16 exact in f32. `turned`: the pack is its linear turned (an experts' down matrix, held
/// as its neurons' rows), so the linear is [c, n].
pub struct CbMat {
    pub n: usize,
    pub c: usize,
    pub bits: u32,
    pub turned: bool,
    codes: Buf,
    scales: Buf,
    book: Buf,
}

impl CbMat {
    /// `p` held to its shape (`CbRows::is_valid`: 2 or 3 bits, columns in runs of 32, each array's length; every scale and entry finite, which
    /// `CbRows::new` holds a pack read from a file to) and put on the GPU.
    pub fn of(gpu: &Gpu, p: &glyd_gpu::codebook::CbRows, turned: bool) -> Result<CbMat> {
        if !p.is_valid() || p.rows > u32::MAX as usize || p.cols > u32::MAX as usize {
            return no(format!("in a codebook row layout of [{}, {}] at {} bits whose arrays are not its shape's", p.rows, p.cols, p.bits));
        }
        Ok(CbMat { n: p.rows, c: p.cols, bits: p.bits, turned, codes: gpu.upload(&p.codes)?, scales: gpu.upload(&p.scales)?, book: gpu.upload(&p.codebook)? })
    }

    /// The linear's outputs and inputs.
    pub fn shape(&self) -> (usize, usize) {
        if self.turned {
            (self.c, self.n)
        } else {
            (self.n, self.c)
        }
    }

    fn cb_ref(&self) -> CbRef<'_> {
        CbRef { codes: &self.codes, scales: &self.scales, book: &self.book, bits: self.bits, n: self.n, c: self.c }
    }

    fn held(&self) -> Result<()> {
        let (cs, ss, bs) = glyd_gpu::codebook::cb_strides(self.bits, self.c);
        match self.codes.bytes() >= self.n * cs && self.scales.bytes() >= self.n * ss && self.book.bytes() >= self.n * bs && self.c % 32 == 0 {
            true => Ok(()),
            false => err(format!("Metal: a codebook row pack of [{}, {}] whose buffers are shorter than its rows", self.n, self.c)),
        }
    }

    /// y [tokens, outputs] = x [tokens, inputs] times the linear turned, in `p`: the buffers held to those numbers first.
    pub fn product(&self, p: &mut Pass, x: &Buf, y: &Buf, tokens: usize) -> Result<()> {
        let (o, i) = self.shape();
        if tokens == 0 {
            return Ok(());
        }
        let need = |m: usize| m.checked_mul(tokens).and_then(|v| v.checked_mul(4));
        if tokens > u32::MAX as usize || need(i).is_none_or(|m| x.bytes() < m) || need(o).is_none_or(|m| y.bytes() < m) {
            return err(format!(
                "Metal: a codebook product of [{o}, {i}] on {tokens} tokens with {} bytes of activations and {} of output",
                x.bytes(),
                y.bytes()
            ));
        }
        self.held()?;
        p.gq_cb(&self.cb_ref(), Some((x, y, tokens, self.turned)), None)
    }

    /// The pack decoded to f32 as stored ([n, c]: `codebook::decode_codebook_rows`), into `out`, in `p`.
    pub fn decode(&self, p: &mut Pass, out: &Buf) -> Result<()> {
        if out.bytes() < 4 * self.n * self.c {
            return err(format!("Metal: [{}, {}] decoded into {} bytes", self.n, self.c, out.bytes()));
        }
        self.held()?;
        p.gq_cb(&self.cb_ref(), None, Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::super::gpu::Plan;
    use super::super::saved::Lin;
    use super::super::seam::Mat;
    use super::*;
    use crate::runtime::reference::testing::{fill, rel};

    /// bf16 words of `n` values drawn from `name` in [-a, a].
    fn bf16s(name: &str, n: usize, a: f32) -> Vec<u16> {
        fill(name, n, -a, a).into_iter().map(|v| (v.to_bits() >> 16) as u16).collect()
    }

    /// The scales whose weights a 16-bit float holds 4,096 times: every bf16, at each width of a code, against the weights it makes.
    #[test]
    fn a_scale_is_in_halves_where_all_its_weights_are() {
        // (a normal 16-bit float: eleven bits of a power from 2^-14 to 2^15)
        let normal = |v: f32| v == 0.0 || (2f32.powi(-14)..=65504.0).contains(&v.abs()) && v.to_bits() & 0x1fff == 0;
        for bits in [6u32, 5, 4] {
            for s in 0..=u16::MAX {
                let v = f32::from_bits((s as u32) << 16);
                let all = v.is_finite() && (1..=1 << (bits - 1)).all(|c| normal(crate::runtime::reference::bf16(v * c as f32) * 4096.0));
                assert_eq!(in_halves(&s.to_le_bytes(), bits), all, "{bits} bits, a scale of {v:e}");
            }
        }
        assert!(in_halves(&[], 6) && !in_halves(&[0, 0, 0x80, 0x7f], 6));
    }

    /// bf16 words whose exponents spread wide (some far from the rest): penguin's tiered layout then takes escapes of every tier, literals and steps
    /// of the general decode.
    fn wide(name: &str, n: usize) -> Vec<u16> {
        let u = fill(name, 3 * n, 0.0, 1.0);
        (0..n)
            .map(|i| {
                let (a, b, c) = (u[3 * i], u[3 * i + 1], u[3 * i + 2]);
                let e = if a < 0.6 {
                    120 + (b * 8.0) as u32
                } else if a < 0.97 {
                    100 + (b * 40.0) as u32
                } else {
                    1 + (b * 250.0) as u32
                };
                ((c < 0.5) as u16) << 15 | (e.min(254) as u16) << 7 | ((c * 1e4) as u16 & 0x7F)
            })
            .collect()
    }

    /// The pack decoded by the kernel, and its product with `tokens` rows of activations by the kernel.
    fn on_gpu(g: &Gpu, m: &QMat, x: &[f32], tokens: usize) -> (Vec<u16>, Vec<f32>) {
        let (out, xb, yb) = (g.buffer(2 * m.rows * m.cols).unwrap(), g.upload(x).unwrap(), g.buffer(4 * tokens * m.rows).unwrap());
        let mut p = g.pass().unwrap();
        m.unpack(&mut p, &out).unwrap();
        m.product(&mut p, &xb, &yb, tokens).unwrap();
        p.wait().unwrap();
        (out.read::<u16>()[..m.rows * m.cols].to_vec(), yb.read::<f32>()[..tokens * m.rows].to_vec())
    }

    /// The rows of `tokens` that `launch` embeds, [tokens, cols].
    fn embedded(g: &Gpu, cols: usize, tokens: &[u32], launch: impl Fn(&mut Pass, &Buf, &Buf) -> Result<()>) -> Vec<f32> {
        let (t, x) = (g.upload(tokens).unwrap(), g.buffer(4 * tokens.len() * cols).unwrap());
        let mut p = g.pass().unwrap();
        launch(&mut p, &t, &x).unwrap();
        p.wait().unwrap();
        x.read::<f32>()[..tokens.len() * cols].to_vec()
    }

    /// `w` [rows, cols] (the CPU's decode) times `tokens` rows of x, by the reference (f64 sums).
    fn want(w: &[u16], cols: usize, x: &[f32]) -> Vec<f32> {
        let wf: Vec<f32> = w.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        x.chunks(cols).flat_map(|r| crate::runtime::reference::matvec(&wf, cols, r)).collect()
    }

    /// The CPU's decode of a pack in the tiered layout's arrays, by its tag.
    fn cpu_unpack(p: &Tiered) -> Vec<u16> {
        let mut out = vec![0u16; p.rows * p.cols];
        let ok = match p.tiers[0] >> 24 {
            pack::INT6_TAG => pack::unpack_int6(p, &mut out),
            pack::INT5_TAG => pack::unpack_int5(p, &mut out),
            pack::INT4_TAG | pack::INT4H_TAG => pack::unpack_int4(p, &mut out),
            _ => pack::unpack_tiered(p, &mut out),
        };
        assert!(ok, "the CPU decodes the pack");
        out
    }

    /// Each pack's decode on the GPU against the CPU's (bit for bit) and its product against the reference's on the CPU's weights (1e-5 of the
    /// largest magnitude), for 1 to 47 tokens (each of the products' kernels, and what is left between them).
    fn check(g: &Gpu, m: &QMat, cpu: &[u16], what: &str) {
        for tokens in [1, 2, 5, 13, 47] {
            let x = fill(&format!("{what} x"), tokens * m.cols, -1.0, 1.0);
            let (got_w, got_y) = on_gpu(g, m, &x, tokens);
            let bad = got_w.iter().zip(cpu).filter(|(a, b)| a != b).count();
            assert_eq!(bad, 0, "{what}: {bad} of {} weights decode to other bits than the CPU's", cpu.len());
            let r = rel(&got_y, &want(cpu, m.cols, &x));
            assert!(r <= 1e-5, "{what}, {tokens} tokens: the product off the reference by {r:.2e}");
            if tokens == 47 {
                println!("{what} [{}, {}]: decode bit for bit, product off the reference by {r:.2e}", m.rows, m.cols);
            }
        }
    }

    /// The rows of a block layout's pack read as an embedding's, times a factor, against the CPU's decode: the same f32 values.
    fn check_rows(g: &Gpu, m: &QMat, cpu: &[u16], what: &str) {
        let tokens: Vec<u32> = [0, 1, 9, 63, m.rows - 1, m.rows / 2].map(|r| r as u32).to_vec();
        let got = embedded(g, m.cols, &tokens, |p, t, x| m.embed(p, t, x, tokens.len(), 12.0));
        let want = tokens.iter().flat_map(|&r| &cpu[r as usize * m.cols..(r as usize + 1) * m.cols]).map(|&h| f32::from_bits((h as u32) << 16) * 12.0);
        assert!(got.iter().copied().eq(want), "{what}: an embedding's rows are the CPU's decode");
    }

    /// The block layouts of the lossy levels (kestrel's six bits, linnet's five, wren's four) and the exact four-bit layout: every weight the kernel
    /// decodes is the CPU's, bit for bit, the product is the reference's to 1e-5, and an embedding's rows are the decode's.
    #[test]
    fn the_block_layouts_on_metal_are_the_cpus_decode() {
        let g = Gpu::open().unwrap();
        for (rows, cols) in [(64, 32), (192, 320), (256, 1024)] {
            let w = bf16s(&format!("w {rows} {cols}"), rows * cols, 0.05);
            let packs = [
                ("int6", pack::pack_int6_checked(&w, rows, cols)),
                ("int5", pack::pack_int5_checked(&w, rows, cols)),
                ("int4", pack::pack_int4_checked(&w, rows, cols)),
            ];
            for (what, p) in packs {
                let p = p.unwrap();
                let m = QMat::of_tiered(&g, &p).unwrap();
                check(&g, &m, &cpu_unpack(&p), what);
                check_rows(&g, &m, &cpu_unpack(&p), what);
            }
        }
        // (an exact four-bit pack: weights that are four-bit codes times a bf16 scale of each run, as a release trained to four bits holds them; the
        // codes powers of two and zero, so each product is a bf16 itself)
        let (rows, cols) = (128, 256);
        let s = bf16s("int4h scales", rows * cols / 32, 0.02);
        let c = fill("int4h codes", rows * cols, 0.0, 8.0);
        let k = [-8.0f32, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0];
        let w: Vec<u16> = (0..rows * cols)
            .map(|i| {
                // (each run's first weight the code -8: its largest magnitude, so the run's scale is the one drawn)
                let code = if i % 32 == 0 { -8.0 } else { k[c[i] as usize % 8] };
                ((code * f32::from_bits((s[i / 32] as u32) << 16)).to_bits() >> 16) as u16
            })
            .collect();
        let p = pack::pack_int4h_checked(&w, rows, cols).expect("weights of four-bit codes pack exactly");
        assert_eq!(p.tiers[0] >> 24, pack::INT4H_TAG);
        let m = QMat::of_tiered(&g, &p).unwrap();
        assert_eq!(m.fmt, Fmt::Int4H);
        let cpu = cpu_unpack(&p);
        assert_eq!(cpu, w, "the exact four-bit layout holds its weights");
        check(&g, &m, &cpu, "int4h");
        check_rows(&g, &m, &cpu, "int4h");
    }

    /// Penguin's two lossless layouts: the kernel's decode is the matrix itself, bit for bit (and the CPU's), the product the reference's to 1e-5. The
    /// tiered layout on matrices of narrow exponents (most steps the fast decode's) and of wide ones (escapes of every tier, literals, steps of the
    /// general decode); the 12-bit layout on both (wide: many exceptions).
    #[test]
    fn penguins_layouts_on_metal_are_the_weights() {
        let g = Gpu::open().unwrap();
        for (rows, cols) in [(64, 16), (128, 272), (320, 1024)] {
            for (kind, w) in [("narrow", bf16s(&format!("p {rows} {cols}"), rows * cols, 0.05)), ("wide", wide(&format!("p {rows} {cols}"), rows * cols))] {
                let t = pack::pack_tiered_checked(&w, rows, cols).unwrap();
                let m = QMat::of_tiered(&g, &t).unwrap();
                assert_eq!(cpu_unpack(&t), w);
                check(&g, &m, &w, &format!("tiered ({kind}, {} of {} steps of the general decode)", pack::cold_steps(&t.block_base), rows * cols / 1024));
                let t = pack::pack_twelve_checked(&w, rows, cols).unwrap();
                let m = QMat::of_twelve(&g, &t).unwrap();
                check(&g, &m, &w, &format!("12-bit ({kind}, {} exceptions)", t.exc_base[rows * cols / 1024]));
            }
        }
    }

    /// The experts' gather: 6 experts' [128, 256] matrices end to end in each format, in the row layouts (each expert's turned) and as 16- and 32-bit
    /// values, 5 tokens with 3 experts each (one pair's expert past the last): each pair's rows are its token times its expert's matrix (1e-5 of the largest magnitude), the stray pair's zeros;
    /// a gather whose ids or output are short, or whose experts do not divide the pack's rows, is refused.
    #[test]
    fn the_experts_gather_on_metal_is_each_experts_product() {
        let g = Gpu::open().unwrap();
        let (e, o, k, tokens, topk) = (6usize, 128usize, 256usize, 5usize, 3usize);
        let w = bf16s("experts", e * o * k, 0.05);
        let packs: Vec<(&str, Tiered)> = vec![
            ("int6", pack::pack_int6_checked(&w, e * o, k).unwrap()),
            ("int5", pack::pack_int5_checked(&w, e * o, k).unwrap()),
            ("int4", pack::pack_int4_checked(&w, e * o, k).unwrap()),
            ("tiered", pack::pack_tiered_checked(&w, e * o, k).unwrap()),
        ];
        let ids: Vec<u32> = (0..tokens * topk).map(|j| if j == 7 { e as u32 + 3 } else { ((j * 5 + 1) % e) as u32 }).collect();
        let x = fill("experts x", tokens * k, -1.0, 1.0);
        let (xb, ib) = (g.upload(&x).unwrap(), g.upload(&ids).unwrap());
        let whole = |m: QMat| Lin::Packed { row0: 0, rows: m.rows, m: std::sync::Arc::new(m) };
        let mut all: Vec<(&str, Lin, Vec<u16>)> = packs.iter().map(|(n, p)| (*n, whole(QMat::of_tiered(&g, p).unwrap()), cpu_unpack(p))).collect();
        let tw = pack::pack_twelve_checked(&w, e * o, k).unwrap();
        all.push(("12-bit", whole(QMat::of_twelve(&g, &tw).unwrap()), w.clone()));
        let values: Vec<f32> = w.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        all.push(("bf16", Lin::Dense(Mat::new(&g, e * o, k, &values).unwrap()), w.clone()));
        all.push(("f32", Lin::Dense(Mat { buf: g.upload(&values).unwrap(), rows: e * o, cols: k, bf16: false }), w.clone()));
        // (a row layout's: each expert's matrix turned, [k, o], one after another)
        let turned: Vec<u16> = w.chunks(o * k).flat_map(|m| pack::transpose(m, o, k)).collect();
        for (what, bits) in [("int6 rows", 6), ("int5 rows", 5), ("int4 rows", 4)] {
            let p = pack::pack_rows_checked(bits, &turned, e * k, o).unwrap();
            let mut back = vec![0u16; e * o * k];
            assert!(pack::unpack_rows(&p, &mut back));
            let m = QMat::of_rows(&g, &p, bits, e).unwrap();
            assert_eq!((m.rows, m.cols), (e * o, k));
            all.push((what, whole(m), back.chunks(o * k).flat_map(|m| pack::transpose(m, k, o)).collect()));
        }
        let plan = Plan::new(&g, tokens * topk).unwrap();
        let of = |ids, n, experts| Pairs { ids, plan: Some(&plan), n, experts, topk: 3, each: 3 };
        for (what, m, cpu) in &all {
            let yb = g.buffer(4 * tokens * topk * o).unwrap();
            let mut p = g.pass().unwrap();
            p.moe_plan(&ib, &plan, tokens * topk, e).unwrap();
            m.gather(&mut p, &xb, &yb, &of(&ib, tokens * topk, e)).unwrap();
            p.wait().unwrap();
            let got = yb.read::<f32>();
            let mut worst = 0f32;
            for (j, &id) in ids.iter().enumerate() {
                let row = &got[j * o..(j + 1) * o];
                if id as usize >= e {
                    assert!(row.iter().all(|&v| v == 0.0), "{what}: pair {j} of a stray expert");
                    continue;
                }
                let at = id as usize * o * k;
                let want = want(&cpu[at..at + o * k], k, &x[(j / topk) * k..(j / topk + 1) * k]);
                worst = worst.max(rel(row, &want));
            }
            assert!(worst <= 1e-5, "{what}: the gather off each expert's product by {worst:.2e}");
            println!("{what}: the gather of {} pairs off each expert's product by {worst:.2e}", tokens * topk);
        }
        let mut p = g.pass().unwrap();
        let short = g.buffer(4 * (tokens * topk - 1)).unwrap();
        for (what, m, _) in [&all[0], &all[all.len() - 1]] {
            let mut to = |x: &Buf, bytes: usize, of: Pairs| m.gather(&mut p, x, &g.buffer(bytes).unwrap(), &of).is_err();
            let out = 4 * tokens * topk * o;
            assert!(to(&xb, out, of(&short, tokens * topk, e)), "{what}: a list of experts too short");
            assert!(to(&xb, out - 4, of(&ib, tokens * topk, e)), "{what}: an output too short");
            assert!(to(&xb, out, of(&ib, tokens * topk, 5)), "{what}: another number of experts");
            assert!(to(&g.buffer(4 * tokens * k - 4).unwrap(), out, of(&ib, tokens * topk, e)), "{what}: an input too short");
        }
        p.wait().unwrap();
    }

    /// The layouts no level saves a model in alone, each bit for bit its CPU decoder's and its product the reference's to 1e-5: the three-bit block
    /// layout (`unpack_int3`), the compact tiered layout of weights of three fraction bits (`expand_compact` then `unpack_tiered`, on narrow and wide
    /// exponents), and the row layouts of six, five and four bits (`unpack_rows`: the pack is the linear turned, so its product is against the pack's
    /// transpose).
    #[test]
    fn the_other_layouts_on_metal_are_the_cpus_decode() {
        let g = Gpu::open().unwrap();
        for (rows, cols) in [(64, 32), (192, 320)] {
            let w = bf16s(&format!("o {rows} {cols}"), rows * cols, 0.05);
            let p = pack::pack_int3(&w, rows, cols).unwrap();
            let mut cpu = vec![0u16; rows * cols];
            assert!(pack::unpack_int3(&p, &mut cpu));
            let m = QMat::of_tiered(&g, &p).unwrap();
            assert_eq!(m.fmt, Fmt::Int3);
            check(&g, &m, &cpu, "int3");
            for (kind, w) in [("narrow", w.clone()), ("wide", wide(&format!("c {rows} {cols}"), rows * cols))] {
                let a: Vec<u16> = w.iter().map(|&x| pack::round_a(x)).collect();
                let p = pack::pack_compact_checked(&a, rows, cols).unwrap();
                assert_eq!(p.tiers[0] >> 24, pack::COMPACT_TAG, "{kind}: a compact pack");
                let m = QMat::of_tiered(&g, &p).unwrap();
                assert_eq!(m.fmt, Fmt::Compact);
                check(&g, &m, &a, &format!("compact ({kind})"));
            }
        }
        // (the row layouts: P [R, C], the linear [C, R])
        for (r, c) in [(32, 64), (320, 192)] {
            let w = bf16s(&format!("rows {r} {c}"), r * c, 0.05);
            for bits in [6, 5, 4] {
                let p = pack::pack_rows_checked(bits, &w, r, c).unwrap();
                let mut cpu = vec![0u16; r * c];
                assert!(pack::unpack_rows(&p, &mut cpu));
                let m = QMat::of_tiered(&g, &p).unwrap();
                assert_eq!((m.fmt, m.rows, m.cols), (Fmt::Rows(bits), c, r));
                for tokens in [1, 5] {
                    let x = fill(&format!("rows x {bits}"), tokens * r, -1.0, 1.0);
                    let (got_w, got_y) = on_gpu(&g, &m, &x, tokens);
                    let bad = got_w.iter().zip(&cpu).filter(|(a, b)| a != b).count();
                    assert_eq!(bad, 0, "i{bits}r [{r}, {c}]: {bad} weights decode to other bits than the CPU's");
                    let r_ = rel(&got_y, &want(&pack::transpose(&cpu, r, c), r, &x));
                    assert!(r_ <= 1e-5, "i{bits}r [{r}, {c}], {tokens} tokens: the product off the reference by {r_:.2e}");
                    println!("i{bits}r [{r}, {c}]: decode bit for bit, product off the reference by {r_:.2e}");
                }
            }
        }
    }

    /// Hummingbird's codebook row layouts of three and two bits: every weight the kernel decodes is the CPU's (`decode_codebook_rows`, f32, bit for
    /// bit), and the products, as held (an up matrix) and turned (a down matrix held as its neurons' rows), are the reference's to 1e-5; a pack whose
    /// arrays are not its shape's is refused.
    #[test]
    fn the_codebook_layouts_on_metal_are_the_cpus_decode() {
        let g = Gpu::open().unwrap();
        for bits in [3u32, 2] {
            let (n, c) = (96usize, 256usize);
            let codes: Vec<u8> = fill(&format!("cb codes {bits}"), n * c, 0.0, (1u32 << bits) as f32 - 0.01).iter().map(|&v| v as u8).collect();
            let scales = bf16s(&format!("cb scales {bits}"), n * c / 32, 0.05);
            let book = bf16s(&format!("cb book {bits}"), n << bits, 2.0);
            let pk = glyd_gpu::codebook::pack_codebook_rows(&codes, &scales, &book, bits, n, c).unwrap();
            let mut cpu = vec![0f32; n * c];
            assert!(glyd_gpu::codebook::decode_codebook_rows(&pk, &mut cpu));
            for turned in [false, true] {
                let m = CbMat::of(&g, &pk, turned).unwrap();
                let (o, i) = m.shape();
                let tokens = 3;
                let x = fill(&format!("cb x {bits} {turned}"), tokens * i, -1.0, 1.0);
                let (out, xb, yb) = (g.buffer(4 * n * c).unwrap(), g.upload(&x).unwrap(), g.buffer(4 * tokens * o).unwrap());
                let mut p = g.pass().unwrap();
                m.decode(&mut p, &out).unwrap();
                m.product(&mut p, &xb, &yb, tokens).unwrap();
                p.wait().unwrap();
                let bad = out.read::<f32>()[..n * c].iter().zip(&cpu).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(bad, 0, "c{bits}r: {bad} weights decode to other bits than the CPU's");
                let w: Vec<f32> = match turned {
                    false => cpu.clone(),
                    true => (0..c * n).map(|k| cpu[(k % n) * c + k / n]).collect(),
                };
                let want: Vec<f32> = x.chunks(i).flat_map(|r| crate::runtime::reference::matvec(&w, i, r)).collect();
                let r = rel(&yb.read::<f32>()[..tokens * o], &want);
                assert!(r <= 1e-5, "c{bits}r (turned {turned}): the product off the reference by {r:.2e}");
                println!("c{bits}r [{n}, {c}] (turned {turned}): decode bit for bit, product off the reference by {r:.2e}");
            }
        }
        let bad = glyd_gpu::codebook::CbRows { rows: 4, cols: 64, bits: 3, codes: vec![0; 10], scales: vec![0; 16], codebook: vec![0; 64] };
        assert!(CbMat::of(&g, &bad, false).is_err());
    }

    /// A random matrix in MLX's layout: codes of every value, scales and biases in `dtype`.
    fn affine(name: &str, rows: usize, cols: usize, bits: u32, group: usize, dtype: &str) -> crate::quantized::Affine {
        let codes = fill(&format!("{name} codes"), rows * cols / 8 * bits as usize, 0.0, 255.99).iter().map(|&v| v as u8).collect();
        let runs = |what: &str, lo: f32, hi: f32| -> Vec<u8> {
            let v = fill(&format!("{name} {what}"), rows * cols / group, lo, hi);
            match dtype {
                "BF16" => v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect(),
                // (an f16 of the same few bits: a normal number of 10 bits of fraction, 2^-6 to 2^-5)
                "F16" => v.iter().flat_map(|x| (((x < &0.0) as u16) << 15 | 9 << 10 | ((x.abs() * 1e5) as u16 & 0x3ff)).to_le_bytes()).collect(),
                _ => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            }
        };
        let (scales, biases) = (runs("scales", 0.001, 0.02), runs("biases", -0.1, 0.0));
        crate::quantized::Affine { rows, cols, bits, group, dtype: dtype.into(), codes, scales, biases }
    }

    /// MLX's affine matrices at every width of a code, in groups of 32, 64 and 128, their scales in each float type: the kernel's product is the
    /// reference's over the CPU's decode (`mlx_affine`) to 1e-5, for one token and for more than a group's eight; an embedding's row is the decode's to 1e-6; the
    /// experts' gather over a stack is each chosen expert's own product, written where it is asked, an expert past the last zeros; and what is not a
    /// matrix of its shape is refused before the GPU sees it.
    #[test]
    fn mlx_matrices_on_metal_are_the_cpus_decode() {
        let g = Gpu::open().unwrap();
        let want = |a: &crate::quantized::Affine, x: &[f32]| -> Vec<f32> {
            let w = a.decoded().unwrap();
            x.chunks(a.cols).flat_map(|r| crate::runtime::reference::matvec(&w, a.cols, r)).collect()
        };
        for bits in crate::quantized::MLX_BITS {
            for (group, dtype, rows, cols) in [(64, "BF16", 70, 1088), (32, "F16", 33, 96), (128, "F32", 5, 2560)] {
                let a = affine(&format!("mlx {bits} {group}"), rows, cols, bits, group, dtype);
                let m = AfMat::of(&g, &a).unwrap();
                assert_eq!(m.bytes(), a.codes.len() + a.scales.len() + a.biases.len());
                for tokens in [1usize, 11] {
                    let x = fill(&format!("mlx x {bits} {group} {tokens}"), tokens * cols, -1.0, 1.0);
                    let (xb, yb) = (g.upload(&x).unwrap(), g.buffer(4 * tokens * rows).unwrap());
                    let mut p = g.pass().unwrap();
                    m.product(&mut p, &xb, &yb, tokens).unwrap();
                    p.wait().unwrap();
                    let r = rel(&yb.read::<f32>()[..tokens * rows], &want(&a, &x));
                    assert!(r <= 1e-5, "{bits} bits, groups of {group}, {dtype}, {tokens} tokens: off the reference by {r:.2e}");
                }
                let w = a.decoded().unwrap();
                let last = embedded(&g, cols, &[rows as u32 - 1], |p, t, x| m.embed(p, t, x, 1, 1.0));
                assert!(rel(&last, &w[(rows - 1) * cols..]) <= 1e-6, "{bits} bits, groups of {group}: an embedding's row");
            }
        }
        // (the experts' gather: 3 experts of [40, 64] at 6 bits, two a token, into columns 8 to 48 of 50)
        let (e, o, k, topk, width, at) = (3usize, 40usize, 64usize, 2usize, 50usize, 8usize);
        let one: Vec<crate::quantized::Affine> = (0..e).map(|i| affine(&format!("mlx expert {i}"), o, k, 6, 32, "BF16")).collect();
        let m = AfMat::of(&g, &crate::quantized::Affine::stacked(one.clone()).unwrap()).unwrap();
        let x = fill("mlx gather x", 2 * k, -1.0, 1.0);
        let ids = [2u32, 0, 7, 1];
        let (xb, ib, yb) = (g.upload(&x).unwrap(), g.upload(&ids).unwrap(), g.buffer(4 * 4 * width).unwrap());
        let mut p = g.pass().unwrap();
        m.gather(&mut p, &xb, &yb, &Pairs { ids: &ib, plan: None, n: 4, experts: e, topk, each: topk }, (width, at)).unwrap();
        p.wait().unwrap();
        for (j, &id) in ids.iter().enumerate() {
            let y = &yb.read::<f32>()[j * width..(j + 1) * width];
            assert!(y[..at].iter().chain(&y[at + o..]).all(|&v| v == 0.0), "pair {j} writes outside its place");
            match one.get(id as usize) {
                Some(a) => assert!(rel(&y[at..at + o], &want(a, &x[j / topk * k..(j / topk + 1) * k])) <= 1e-5, "pair {j}"),
                None => assert!(y.iter().all(|&v| v == 0.0), "an expert past the last"),
            }
        }
        let good = affine("mlx bad", 4, 64, 4, 32, "BF16");
        assert!(good.is_valid());
        for bad in [
            crate::quantized::Affine { codes: good.codes[1..].to_vec(), ..good.clone() },
            crate::quantized::Affine { scales: Vec::new(), ..good.clone() },
            crate::quantized::Affine { group: 0, ..good.clone() },
            crate::quantized::Affine { group: 16, ..good.clone() },
            crate::quantized::Affine { bits: 7, ..good.clone() },
            crate::quantized::Affine { cols: 48, ..good.clone() },
            crate::quantized::Affine { dtype: "F64".into(), ..good.clone() },
            crate::quantized::Affine { rows: usize::MAX, ..good.clone() },
        ] {
            assert!(AfMat::of(&g, &bad).is_err(), "{} rows, {} columns, {} bits, groups of {}", bad.rows, bad.cols, bad.bits, bad.group);
        }
        assert!(crate::quantized::Affine::stacked(vec![good.clone(), affine("mlx bad", 4, 64, 6, 32, "BF16")]).is_none());
        let short = g.buffer(4 * 3).unwrap();
        let mut p = g.pass().unwrap();
        assert!(AfMat::of(&g, &good).unwrap().product(&mut p, &g.buffer(4 * 64).unwrap(), &short, 1).is_err(), "an output of three rows of four");
    }

    /// One matrix of [2560, 2560] (a 3B model's attention output) multiplied by one token's activations, 50 times in one pass, in each format and as
    /// bf16 by the dense kernel (`matmul_bf16`): the time a product takes on the GPU with a pass's cost spread out, and the bytes a second it reads.
    /// A measurement, nothing tuned: not in the gate.
    #[test]
    #[ignore]
    fn the_formats_products_timed() {
        let g = Gpu::open().unwrap();
        let (rows, cols, reps) = (2560usize, 2560usize, 50);
        let w = bf16s("timed", rows * cols, 0.05);
        let (x, y) = (g.upload(&fill("timed x", cols, -1.0, 1.0)).unwrap(), g.buffer(4 * rows).unwrap());
        let time = |run: &dyn Fn(&mut Pass)| -> f64 {
            let t = std::time::Instant::now();
            let mut p = g.pass().unwrap();
            for _ in 0..reps {
                run(&mut p);
            }
            p.wait().unwrap();
            t.elapsed().as_secs_f64() / reps as f64
        };
        let wf: Vec<f32> = w.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
        let dense = super::super::seam::Mat::new(&g, rows, cols, &wf).unwrap();
        let t = time(&|p| dense.product(p, &x, &y, 1).unwrap());
        println!("dense bf16: {:.3} ms, {:.1} GB/s", 1e3 * t, (2 * rows * cols) as f64 / t / 1e9);
        for bits in [4u32, 6, 8] {
            let m = AfMat::of(&g, &affine("timed", rows, cols, bits, 64, "BF16")).unwrap();
            let t = time(&|p| m.product(p, &x, &y, 1).unwrap());
            println!("MLX {bits}-bit: {:.3} ms, {:.1} GB/s", 1e3 * t, m.bytes() as f64 / t / 1e9);
        }
        let mats: Vec<(&str, QMat)> = vec![
            ("int6", QMat::of_tiered(&g, &pack::pack_int6_checked(&w, rows, cols).unwrap()).unwrap()),
            ("int5", QMat::of_tiered(&g, &pack::pack_int5_checked(&w, rows, cols).unwrap()).unwrap()),
            ("int4", QMat::of_tiered(&g, &pack::pack_int4_checked(&w, rows, cols).unwrap()).unwrap()),
            ("tiered", QMat::of_tiered(&g, &pack::pack_tiered_checked(&w, rows, cols).unwrap()).unwrap()),
            ("12-bit", QMat::of_twelve(&g, &pack::pack_twelve_checked(&w, rows, cols).unwrap()).unwrap()),
        ];
        for (n, m) in &mats {
            let t = time(&|p| m.product(p, &x, &y, 1).unwrap());
            let t8 = time(&|p| m.product(p, &x, &y, 1).unwrap());
            let t = t.min(t8);
            println!("{n}: {:.3} ms, {:.1} GB/s of its pack, {} groups of 32 threads", 1e3 * t, m.bytes() as f64 / t / 1e9, rows / 64);
        }
    }

    /// A pack whose buffers are not its shape's is refused before any launch, in words: a tiered block start past its blocks, a block too short for
    /// its digits, steps missing, a 12-bit exception run past its list or falling, another layout's tag; and a launch on buffers shorter than its
    /// numbers.
    #[test]
    fn a_pack_that_is_not_its_shapes_is_refused() {
        let g = Gpu::open().unwrap();
        let (rows, cols) = (128, 64);
        let w = wide("refused", rows * cols);
        let t = pack::pack_tiered_checked(&w, rows, cols).unwrap();
        let refused = |t: &Tiered| QMat::of_tiered(&g, t).err().map(|e| e.msg).expect("refused");
        let mut bad = t.clone();
        *bad.block_base.last_mut().unwrap() = bad.blocks.len() as i32 + 4096;
        assert!(refused(&bad).contains("blocks"));
        let mut bad = t.clone();
        bad.block_base[1] = bad.block_base[0] & 0x7FFF_FFFF;
        bad.block_base[2] = bad.block_base[1];
        assert!(refused(&bad).contains("blocks"), "a block too short for its digits");
        let mut bad = t.clone();
        bad.data.truncate(bad.data.len() - 1280);
        assert!(refused(&bad).contains("bytes of steps"));
        let mut bad = t.clone();
        bad.tiers[0] = (bad.tiers[0] & 0x00FF_FFFF) | pack::FP4_TAG << 24;
        assert!(refused(&bad).contains("layout numbered"));
        let p = pack::pack_int4_checked(&bf16s("refused int4", rows * cols, 0.1), rows, cols).unwrap();
        let mut bad = p.clone();
        bad.blocks.truncate(bad.blocks.len() - 2);
        assert!(refused(&bad).contains("scales"));
        let tw = pack::pack_twelve_checked(&w, rows, cols).unwrap();
        let mut bad = tw.clone();
        *bad.exc_base.last_mut().unwrap() = bad.exc.len() as i32 + 1;
        assert!(QMat::of_twelve(&g, &bad).is_err());
        let mut bad = tw.clone();
        bad.exc_base[1] = -1;
        assert!(QMat::of_twelve(&g, &bad).is_err());
        // (a launch on activations shorter than tokens x cols, an output shorter than tokens x rows)
        let m = QMat::of_tiered(&g, &p).unwrap();
        let mut pass = g.pass().unwrap();
        let (x, y) = (g.buffer(4 * 2 * cols - 4).unwrap(), g.buffer(4 * 2 * rows).unwrap());
        assert!(m.product(&mut pass, &x, &y, 2).is_err());
        let (x, y) = (g.buffer(4 * 2 * cols).unwrap(), g.buffer(4 * 2 * rows - 4).unwrap());
        assert!(m.product(&mut pass, &x, &y, 2).is_err());
        assert!(m.unpack(&mut pass, &g.buffer(2 * rows * cols - 2).unwrap()).is_err());
        pass.wait().unwrap();
    }
}
