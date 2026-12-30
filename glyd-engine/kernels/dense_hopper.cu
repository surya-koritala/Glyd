// The product of a pass of many rows by a whole matrix on Hopper (sm_90a), by wgmma, on the four-, five- and six-bit block layouts and the lossless 12-bit one (glyd-gpu/src/pack.rs): y [M, N] = x [M, K] W^T. Included by engine.cu after fold.cu, whose
// library it takes its barriers and copies from; src/dense_hopper.rs launches it.
//
// After the dense product of humming (humming-kernels 0.1.21, https://github.com/vllm-project/humming, Apache License 2.0: include/humming/kernel/humming_ws.cuh, and what its tuner picks for this GPU,
// humming/tune/sm90.py). Taken from it: one block a processor for the whole launch, with a thread that only feeds beside warpgroups that decode the codes of 16 columns from shared memory straight into the registers wgmma
// reads the weights from; the next columns' codes read while the present ones multiply (here decoded too); tiles of up to 176 rows of x by 256 outputs, as few of them as the rows need; blocks in clusters that read their
// rows of x from memory once for all; a prompt's sums that go out of a tile by one tensor copy while the next tile is multiplied (include/humming/epilogue/gmem_writer.cuh); and the registers shared out between the feeding
// threads and the multiplying ones. Changed here: the weights in our packs' own steps, no second order of them stored; two forms of scale
// by one source; the rest of the tiles that are dealt out whole (include/humming/scheduler.cuh, for passes of several tiles of rows: `many`) cut in runs of equal parts, as are the shorter passes; and a tile that several
// blocks share added up from places of their own in the blocks' order, where humming adds as they come: the same sum in every run.
//
// A stage of the ring is 64 columns: the rows' values as wgmma wants them (128 bytes a row, rows of eight swizzled, by a tensor map) and the codes and scales as the pack holds them. The feeding thread waits until
// every warpgroup that reads a stage has let it go, orders its copies and leaves; they count themselves in on the stage's barrier. The sums are not the bits of the older products: wgmma adds a row's terms in an
// order of its own, and a tile's columns are cut where the blocks' shares end, which the number of rows moves. One launch gives the same bits every time.
//
// The registers are shared out with setmaxnreg: a block's threads begin with an equal share, the feeding warps give most of theirs back and the others take them. The shares must add up to no more than what the block
// began with, or the others wait for ever: `Form` counts them.

namespace dh {
// A box of a block's shared memory, row behind row, to its place in a matrix by one tensor copy (src/device.rs `tensor_map_out`): what lies past the matrix is not written. The copy is on its way when this returns; `out_is_read` waits until the
// box may be written again.
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void copy_out(const CUtensorMap*, uint32_t, int, int) {}  // (an AMD GPU never runs this file's kernels)
__device__ __forceinline__ void out_is_read() {}
#else
__device__ __forceinline__ void copy_out(const CUtensorMap* map, uint32_t from, int col, int row) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\ncp.async.bulk.commit_group;\n" ::"l"((uint64_t)map), "r"(from), "r"(col), "r"(row) : "memory");
}
__device__ __forceinline__ void out_is_read() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
#endif

// ROWS rows of x by WG * 128 outputs a block (WG warpgroups multiply, two row blocks of 64 outputs each), CL blocks a cluster side by side along the outputs, at most MOST stages in shared memory. EXACT: the layout whose
// scales have twelve bits of their own form (glib::Int4H); else a scale is a bf16 (glib::Int4, Int5 and Int6, by BITS).
// TOGETHER, a step's: a tile that several blocks share is added up by all of them, each a share of it, and the matrix goes to the tensor cores two pieces of 16 columns to a commit, one after the other to the same sums (PAIR),
// and two commits under way at once (FLIGHT). A prompt's: by all of them or by the last block to come, as the launch says (SHARES; `many`), a piece to a commit and one commit at a time. Neither changes a bit of the sums.
// Twelve bits are the lossless layout (glib::Nib), whose weights are the release's to the bit: where the others have a stage's scales, a row block has its exceptions (up to 128 of them, a copy of their run; a stage with more has
// them read from global memory) and behind them the five bounds that say which are whose step's. A thread a row block fetches them, beside the one that feeds the rest, and a warp has 256 bytes, zero between two steps, that
// its lanes hand each other the exceptions in.
// WIDE, a head's: the sums go out as they are, a float each.
// TALL: a warpgroup's two sets of sums are of the same 64 outputs over 2 ROWS rows, not of 128 outputs over ROWS, and one instruction adds to both. The tensor cores do the same work; the weights a warp makes for it are half
// as many, for each serves twice the rows, and so are the bytes of the matrix a stage holds, beside twice the rows' values. A commit then holds two pieces of 16 columns (PAIR), one after the other to the same sums. In a cluster
// (CL 2) each block copies half of the rows to both.
template <bool EXACT_, int BITS_, int ROWS_, int CL_, int MOST_, bool TOGETHER_ = false, bool WIDE_ = false, bool TALL_ = false> struct Form {
    static constexpr bool EXACT = EXACT_, WIDE = WIDE_, TALL = TALL_;
    static_assert(!WIDE_ || !TOGETHER_);
    static_assert(!TALL_ || (CL_ <= 2 && BITS_ != 12 && !TOGETHER_ && !WIDE_), "no such tile is launched");
    static constexpr int SETS = TALL ? 1 : 2, HALVES = 2 / SETS;  // (row blocks of 64 outputs a warpgroup, and how many times ROWS rows each is multiplied by)
    static constexpr bool FEW = ROWS_ <= 64;  // (a step's rows: blocks that share a tile hand over the sums of the rows there are, not of all the tile has)
    static constexpr int BITS = BITS_, HIGH = 128 * (BITS - 4);  // (a step's bytes of the bits above a code's low four, which come before those)
    static constexpr bool TOGETHER = TOGETHER_, LOSSLESS = BITS_ == 12, SHARES = !TOGETHER_ && !WIDE_ && BITS_ != 12;
    static constexpr int PAIR = TOGETHER || TALL ? 2 : 1, FLIGHT = TOGETHER ? 2 : 1, ROWS = ROWS_, WG = 2, CL = CL_, BLOCKS = SETS * WG, STEP = 128 * BITS, EXC = 512, BLOCK = 4 * STEP + (LOSSLESS ? EXC + 64 : 2 * 128);  // (a row block's bytes of a stage: four steps of codes, the scales of two pairs of steps)
    static constexpr int XB = HALVES * ROWS * 128, SLOT = (XB + BLOCKS * BLOCK + 1023) / 1024 * 1024, TURN = ROWS * 128 * WG * 2, SCRATCH = LOSSLESS ? 4 * WG * 256 : 0, ROOM = 227 * 1024 - 1024 - 256 - TURN - SCRATCH;
    static constexpr int NS = ROOM / SLOT < MOST_ ? ROOM / SLOT : MOST_, SHARED = 1024 + NS * SLOT + TURN + 256 + SCRATCH;  // (TURN: a tile's sums on their way out; 256: the barriers)
    static constexpr int THREADS = 128 * WG + 128, FEEDS = 40, EACH = 65536 / THREADS / 8 * 8, FREE = (EACH * THREADS - 128 * FEEDS) / (128 * WG) / 8 * 8, USES = FREE < 232 ? FREE : 232;
    static constexpr int PART = ROWS * 128 * WG;  // a block's sums of a tile, floats
    static_assert(128 * FEEDS + 128 * WG * USES <= EACH * THREADS, "the multiplying warps would wait for registers for ever");
    static_assert(!EXACT || BITS == 4);
    static_assert(NS >= 2, "a stage is filled while another is read");
};

// Whether `weights` has room for a bf16 scale: of a size under 128, however small (what is lost of a small one is said there).
__device__ __forceinline__ bool has_room(uint32_t scale) { return (scale & 0x7FFFu) < 0x4300u; }

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// d [64, ROWS] += (or = where `acc` is 0) the products of 64 outputs by ROWS rows over 16 columns: the weights in registers, the rows in shared memory at the descriptor `at`.
#define DH_RA "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define DH_DA "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define DH_RB "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define DH_DB "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
#define DH_RC "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define DH_DC "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
#define DH_RD "%80, %81, %82, %83, %84, %85, %86, %87"
#define DH_DD "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
#define DH_RH "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define DH_DH "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
#define DH_RS "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define DH_DS "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
#define DH_WGMMA(ROWS, REGS, OUTS, A0, A1, A2, A3, AT, ACC) \
    __device__ __forceinline__ void wgmma(float (&d)[ROWS / 2], const uint32_t (&a)[4], uint64_t at, int acc) { \
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " ACC ", 0;\nwgmma.mma_async.sync.aligned.m64n" #ROWS "k16.f32.bf16.bf16 {" REGS "}, {" A0 ", " A1 ", " A2 ", " A3 "}, " AT ", p, 1, 1, 0;\n}\n" \
                     : OUTS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(at), "r"(acc)); \
    }
#define DH_COMMA ,
DH_WGMMA(32, DH_RS, DH_DS, "%16", "%17", "%18", "%19", "%20", "%21")
DH_WGMMA(64, DH_RA, DH_DA, "%32", "%33", "%34", "%35", "%36", "%37")
DH_WGMMA(128, DH_RA ", " DH_RB, DH_DA DH_COMMA DH_DB, "%64", "%65", "%66", "%67", "%68", "%69")
DH_WGMMA(160, DH_RA ", " DH_RB ", " DH_RC, DH_DA DH_COMMA DH_DB DH_COMMA DH_DC, "%80", "%81", "%82", "%83", "%84", "%85")
DH_WGMMA(176, DH_RA ", " DH_RB ", " DH_RC ", " DH_RD, DH_DA DH_COMMA DH_DB DH_COMMA DH_DC DH_COMMA DH_DD, "%88", "%89", "%90", "%91", "%92", "%93")
#define DH_RE "%88, %89, %90, %91, %92, %93, %94, %95"
#define DH_DE "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
DH_WGMMA(192, DH_RA ", " DH_RB ", " DH_RC ", " DH_RD ", " DH_RE, DH_DA DH_COMMA DH_DB DH_COMMA DH_DC DH_COMMA DH_DD DH_COMMA DH_DE, "%96", "%97", "%98", "%99", "%100", "%101")
DH_WGMMA(256, DH_RA ", " DH_RB ", " DH_RH, DH_DA DH_COMMA DH_DB DH_COMMA DH_DH, "%128", "%129", "%130", "%131", "%132", "%133")

typedef __nv_bfloat162 bf2;
__device__ __forceinline__ bf2 as_bf2(uint32_t v) { return *reinterpret_cast<const bf2*>(&v); }
__device__ __forceinline__ uint32_t bits(bf2 v) { return *reinterpret_cast<const uint32_t*>(&v); }

// The two scales of a lane's word `sc`, of pairs 0 and 1 and of pairs 2 and 3 of 32 columns, as the weights of both halves of those columns are multiplied by them. A scale of twelve bits is the sum of two bf16s, its
// first eight bits (`hi`) and its last four (`rest`): both scales of the word at once, `top` their signs and exponents, `base` the pack's own exponent in both halves of a word.
struct Scales {
    uint32_t hi, rest;
    template <bool EXACT> __device__ __forceinline__ void set(uint32_t sc, uint32_t base) {
        hi = sc, rest = 0;
        if constexpr (EXACT) {
            const uint32_t top = (sc & 0x80008000u) | ((((sc >> 11) & 0x000F000Fu) + base) << 7), least = top - 0x02000200u;
            hi = top | ((sc >> 4) & 0x007F007Fu), rest = bits(__hsub2(as_bf2(least | (sc & 0x000F000Fu)), as_bf2(least)));
        }
    }
};
// v's lower half twice, or its upper one: written so, an fma that reads them picks the half itself.
template <int UPPER> __device__ __forceinline__ bf2 twice_the_half(uint32_t v) {
    uint32_t r;
    if constexpr (UPPER) asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\nmov.b32 %0, {b, b};\n}" : "=r"(r) : "r"(v));
    else asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\nmov.b32 %0, {a, a};\n}" : "=r"(r) : "r"(v));
    return as_bf2(r);
}

// How a layout's weights are made of their codes. A code needs no exponent laid over it to be a number: bf16's lowest eight bits, read as a whole number n, are n x 2^-133 throughout, below the normal numbers (n under 128) and
// in the first of them, and fma takes such numbers as they are. So a masked pair of codes is a pair of bf16.
// With bf16 scales one fma is the whole weight, rounded once: code x S - middle x S, whose second part is exact. S x 2^133 would be past bf16's range, so the weights are made of 1/`UNIT` of their size; the sums are of that size too,
// and are multiplied by it where they go out (`whole`). A power of two moves no bit of either, but of a sum under 2^-114, which stands below fp32's normal numbers in the loop: of those nothing is promised.
// With exact scales one fma makes the codes less eight, of 2^-SMALLER of their size, and the scales are made as much larger, in their exponents: these weights and their sums have their own size.
// Read on a GPU of class 8.9, 2026-12-26, against the layout's own definition: every bf16 scale whose size is 0 or from 2^-114 up to 128, at four, five and six bits, and every exact scale word with every base from 5 to 233, with
// every code in every place. (5 is where an exact scale's last bits begin to be lost, and past 233 it would have to be larger than bf16's numbers.) src/dense_hopper.rs holds a pack to both ends of the bases, and to the upper end of the scales (`EXACT_BASES`, `has_room`).
// A bf16 scale under 2^-114 is let in too, for packs have them: a group of 32 weights that are all but empty has one, and there are whole matrices with some hundreds of such groups in many thousands. Of 1/`UNIT` of their size such
// weights stand below bf16's normal numbers, where its steps are 2^-133: each is within 2^-121 of what Fmt::decode gives, and the smallest become 0. In a sum with any weight of an ordinary size that is far below the last bit of fp32. A sum of
// such weights alone, which is 2^-109 of its inputs or less, is off by as much, and never infinite or no number.
constexpr float UNIT = 4096.f;
constexpr uint32_t SMALLER = 6;
template <class C> __device__ __forceinline__ float whole(float sum) { return C::LOSSLESS || C::EXACT ? sum : sum * UNIT; }

// The two scales of a lane's word, of pairs 0 and 1 and of pairs 2 and 3 of 32 columns, as `weights` wants them. EXACT: `Scales` of a base `SMALLER` above the pack's, `a` and `b`. Else the scale times 2^121 (`a`), and times
// 2^117 for a code that stands four bits up (`b`, at four bits), and times the middle of the layout's codes, less and of 1/`UNIT` of its size (`c`).
template <class C> struct Made {
    uint32_t a, b, c;
    __device__ __forceinline__ void set(uint32_t sc, uint32_t base) {
        if constexpr (C::EXACT) {
            Scales s;
            s.template set<true>(sc, base);
            a = s.hi, b = s.rest, c = 0;
        } else {
            constexpr uint32_t LESS = 0x8000u | (uint32_t)(127 + C::BITS - 1 - 12) << 7;
            a = bits(__hmul2(as_bf2(sc), as_bf2(0x7C007C00u))), b = C::BITS == 4 ? bits(__hmul2(as_bf2(sc), as_bf2(0x7A007A00u))) : 0, c = bits(__hmul2(as_bf2(sc), as_bf2(LESS * 0x00010001u)));
        }
    }
};
// -1/8 twice in a register, as a number the compiler does not know. (One instruction holds one number of its own: two in one are two instructions, on every pair of weights, beside products that leave a processor few. A grid has
// one layer: `gridDim.z` is 1.)
__device__ __forceinline__ uint32_t an_eighth_less() { return 0xBE00BE00u - 1u + gridDim.z; }

// The eight weights of 16 columns that a lane holds of a row block: `lo` the low four bits of their codes (pair r at bits 4 r and 16 + 4 r), `hi` the bits above those (BITS - 4 of each, pair r at bits (BITS - 4) r and as
// far above 16), `sc` their scales, `eighth` from `an_eighth_less`. Into `a` in wgmma's order (pairs 0, 2, 1, 3), each weight the bits Fmt::decode gives it, of the size that `whole` undoes.
template <class C> __device__ __forceinline__ void weights(uint32_t lo, uint32_t hi, const Made<C>& sc, uint32_t eighth, uint32_t (&a)[4]) {
    constexpr int H = C::BITS - 4;
    const auto weight = [&](auto pair) {
        constexpr int r = decltype(pair)::value, UPPER = r >> 1;
        if constexpr (H > 0) {
            const uint32_t above = H * r >= 4 ? hi >> (H * r - 4) : hi << (4 - H * r), v = ((lo >> (4 * r)) & 0x000F000Fu) | (above & (((1u << H) - 1) << 4) * 0x00010001u);
            return bits(__hfma2(as_bf2(v), twice_the_half<UPPER>(sc.a), twice_the_half<UPPER>(sc.c)));
        } else {
            constexpr bool UP = r & 1;  // (the pair stands four bits up in its half of the word, sixteen times as large, and is taken there)
            const bf2 v = as_bf2((UPPER ? lo >> 8 : lo) & (UP ? 0x00F000F0u : 0x000F000Fu));
            if constexpr (!C::EXACT) return bits(__hfma2(v, twice_the_half<UPPER>(UP ? sc.b : sc.a), twice_the_half<UPPER>(sc.c)));
            else {
                const bf2 k = __hfma2(v, as_bf2(UP ? 0x7D007D00u : 0x7F007F00u), as_bf2(eighth));
                // (a code by a scale's last four bits is exact, four bits by four: one rounding of the sum of both products is the rounded product of the code and the whole scale)
                return bits(__hfma2(k, twice_the_half<UPPER>(sc.a), __hmul2(k, twice_the_half<UPPER>(sc.b))));
            }
        }
    };
    a[0] = weight(std::integral_constant<int, 0>()), a[2] = weight(std::integral_constant<int, 1>()), a[1] = weight(std::integral_constant<int, 2>()), a[3] = weight(std::integral_constant<int, 3>());
}

// Sums of many inputs. The tensor cores round towards zero each time they add products to a sum in fp32, so that a sum of many inputs in a row leans towards zero, in step with their number (over a real prompt's inputs on an
// H100 by 3 parts in a million at 3,840 of them and 15 at 15,360, 2026-12-25). So the warps start their sums anew every so many columns: a sum is cut in two without a loss, itself rounded to bf16, which is set aside, and
// the rest, exact and at most a 256th of it, which stays in the register. When the two are joined again they are added to nearest.
// The part set aside is in bf16 because it lies in the shared memory the finished tile goes out by, which is empty until then and has two bytes a sum. A second set of registers would not fit: the sums take up to 176 of the
// 232 a thread can have.
// While the tensor cores work, a processor gets through some 60 other instructions in the time of one product of 64 outputs by 128 rows (64 clocks), whether of bf16, logic or conversions; of fp32 more, which then slows the
// products (measured on an H100 by a loop of products with one other thing beside them, 2026-12-26). What does not fit is done while they wait, so what counts here is the number of instructions.
// `SOME`: a part is there, to be joined first; `MORE`: columns follow, so set aside. `odd`: nought before, and no number for good behind a part that is infinite or none.
template <class C, bool SOME, bool MORE> __device__ __forceinline__ void sums_apart(float (&d)[2][C::ROWS / 2], int4* kept, uint32_t (&odd)[4]) {
    constexpr int E = C::ROWS / 16;  // (eight sums a piece)
    int4 next = {};                  // (the next piece's parts, read a piece ahead)
    if constexpr (SOME) next = kept[0];
#pragma unroll
    for (int q = 0; q < 2 * E; q++) {
        float* const v = &d[q / E][8 * (q % E)];
        if constexpr (SOME) {
            const int4 h = next;
            if (q + 1 < 2 * E) next = kept[128 * (q + 1)];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint32_t two = reinterpret_cast<const uint32_t*>(&h)[i >> 1];
                v[i] += __uint_as_float(i & 1 ? two & 0xFFFF0000u : two << 16);
            }
        }
        if constexpr (MORE) {
            int4 h;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t two = bits(__floats2bfloat162_rn(v[2 * i], v[2 * i + 1]));
                reinterpret_cast<uint32_t*>(&h)[i] = two;
                v[2 * i] -= __uint_as_float(two << 16), v[2 * i + 1] -= __uint_as_float(two & 0xFFFF0000u);
                odd[i] = sk_fma2(two, 0u, odd[i]);
            }
            kept[128 * q] = h;
        }
    }
}
template <class C> __device__ __forceinline__ void set_aside(float (&d)[2][C::ROWS / 2], int4* kept, bool some) {
    constexpr uint32_t ONE = 0x3F803F80u;
    uint32_t odd[4] = {};
    if (some) sums_apart<C, true, true>(d, kept, odd);  // (one question for all pieces)
    else sums_apart<C, false, true>(d, kept, odd);
    // A sum that is infinite stays so: its rest, infinite less infinite, is no number and gives way to the other of fminf's two. Where every part is finite, so is every rest, and far below that number.
    if ((sk_fma2(odd[0], ONE, odd[1]) | sk_fma2(odd[2], ONE, odd[3])) & 0x7FFF7FFFu) {
#pragma unroll
        for (int i = 0; i < C::ROWS; i++) {
            float& v = d[2 * i / C::ROWS][i % (C::ROWS / 2)];
            v = fminf(v, 0x1p126f);
        }
    }
}
template <class C> __device__ __forceinline__ void set_aside_back(float (&d)[2][C::ROWS / 2], int4* kept) {
    uint32_t odd[4];
    sums_apart<C, true, false>(d, kept, odd);
}
#endif

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// Lane 0 of a block waits until *p is `want`, and sees what the blocks that counted there wrote before. A block that waits for ever ends the launch with an error: by a trap or, TRAP false, by a write to address 0. (With a trap in
// it the assembler holds a kernel of two blocks a processor to fewer registers than its warps take for the sums: it then waits after every product and keeps sums in memory.)
template <bool TRAP = true> __device__ __forceinline__ void arrived(const int* p, int want) {
    const long long from = clock64();
    for (int v = 0, spin = 1; v < want; spin++) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
        if ((spin & 4095) == 0 && clock64() - from > 1ll << 34) {  // (some ten seconds: a block that shares the tile has not run)
            if constexpr (TRAP) __trap();
            else asm volatile("st.global.u32 [%0], 0;\n" ::"l"(0ll) : "memory");
        }
    }
}

// `f` of 0, 1 and so on, each a constant of its own type, for as long as it says yes: a loop written out by the types. (`#pragma unroll` on a loop over stages with a way out of its middle was left a loop by nvcc 13.0.88, and said nothing.)
template <class F, int... U> __device__ __forceinline__ bool in_turn(const F& f, std::integer_sequence<int, U...>) { return (f(std::integral_constant<int, U>()) && ...); }

// The sums of the pieces from..to of a tile that blocks `first` to `fin` share, by `write`(place, sum): the blocks' parts added in the blocks' order. A lane has one float4 of a piece in a part. P pieces and B blocks are
// asked for at once, so that a wait for the memory serves them all.
template <int P, int B, class Part, class Write> __device__ __forceinline__ void add_parts(int from, int to, int64_t first, int64_t fin, const Part& part, const Write& write) {
    for (int i = from; i < to; i += P) {
        float r[P][4];
#pragma unroll
        for (int u = 0; u < 4 * P; u++) r[u >> 2][u & 3] = 0.f;
        for (int64_t b = first; b <= fin; b += B) {
            float4 v[P][B];
#pragma unroll
            for (int u = 0; u < P * B; u++)
                if (i + u / B < to && b + u % B <= fin) v[u / B][u % B] = __ldcg(part(b + u % B, i + u / B));
#pragma unroll
            for (int u = 0; u < P * B; u++)
                if (i + u / B < to && b + u % B <= fin) {
                    float* const q = r[u / B];
                    const float4 w = v[u / B][u % B];
                    q[0] += w.x, q[1] += w.y, q[2] += w.z, q[3] += w.w;
                }
        }
#pragma unroll
        for (int u = 0; u < P; u++)
            if (i + u < to) write(i + u, r[u]);
    }
}
#endif

// The lossless layout's own arrays: the exceptions, a step's run of them from exc_base[step] on.
struct Exceptions {
    const uint32_t* exc;
    const int32_t* exc_base;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// The eight weights of a step of the lossless layout that a lane holds of a row block, as glib::decode12_rows takes them of four: their codes' word `nibbles` and low bytes `low`, and the step's exceptions, entries `from` to
// `to` of the matrix's (`copy`: shared memory from entry `at` on; at < 0: read from global memory). `scratch`: the warp's 64 words, zero before and after.
__device__ __forceinline__ void exact_weights(uint32_t nibbles, uint2 low, uint32_t hb4, const uint32_t* exc, const uint32_t* copy, int from, int to, int at, int lane, int w, uint32_t* scratch, uint32_t (&a)[4]) {
    uint32_t h0 = glib::Nib::high1(nibbles, hb4, 0), h1 = glib::Nib::high1(nibbles, hb4, 1);
    if (to > from) {
        bool any = false;
        for (int k = from + lane; k < to; k += 32) {
            const uint32_t x = at >= 0 ? copy[k - at] : __ldg(exc + k), i = x & 31;
            if ((int)(i >> 3) == w) reinterpret_cast<uint8_t*>(scratch)[(((x >> 5) & 31) * 2 + ((i >> 2) & 1)) * 4 + (i & 3)] = (uint8_t)(x >> 16), any = true;
        }
        if (__any_sync(0xffffffffu, any)) {
            __syncwarp();
            uint2* const mine = reinterpret_cast<uint2*>(scratch) + lane;
            const uint2 v = *mine;
            h0 ^= v.x, h1 ^= v.y;
            *mine = make_uint2(0u, 0u);
            __syncwarp();
        }
    }
    a[0] = __byte_perm(low.x, h0, 0x5140), a[1] = __byte_perm(low.y, h1, 0x5140), a[2] = __byte_perm(low.x, h0, 0x7362), a[3] = __byte_perm(low.y, h1, 0x7362);
}
#endif

// No more than `run` stages of a tile are added up in a row. `dealt`: how the blocks share the tiles out (src/dense_hopper.rs `dealt`): at 0 each has a run of them, as long as every other's, the tiles of one group of rows after
// those of another, so that a weight is read once for every group, each time long after the last. At 1 + r every block has r whole tiles first, as many as every other, block b the tiles b, b + blocks and so on, and the tiles of
// all groups of rows by the same outputs lie side by side: the blocks that read the same weights do so at the same moment, and the GPU's memory is asked for them once. What is left over is cut in runs among all blocks. (The
// order is that of humming-kernels' `Scheduler`, include/humming/scheduler.cuh.)
// `copied`: the map of y by which a tile's sums go out in one copy, where the block goes on with the next tile's products while they do; none: each thread writes its own. The same bits either way.
// `together`: whether the blocks that share a tile add its sums up together, each a share of it, and not the last to come alone (src/dense_hopper.rs `adds_together`); the same bits either way.
// The lossless layout: its high bytes' base for `base_exponent`, its exceptions in `more`, no scales.
template <class C>
__device__ __forceinline__ void many(const CUtensorMap& xmap, const uint8_t* data, const uint8_t* scales, uint32_t base_exponent, __nv_bfloat16* Y, int O, int K, int M, float4* parts, int* done, int run,
                                     const Exceptions& more = {nullptr, nullptr}, int dealt = 0, int together = 0, const CUtensorMap* copied = nullptr) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int NT = C::ROWS, TILE = C::HALVES * NT, CL = C::CL, WG = C::WG, NS = C::NS, F = NT / 2;  // (NT rows a wgmma, TILE a tile)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int came;
    const uint32_t raw = (uint32_t)__cvta_generic_to_shared(smem_raw), base = (raw + 1023) & ~1023u, full = base + NS * C::SLOT + C::TURN, empty = full + 8 * NS;
    uint8_t* const sm = smem_raw + (base - raw);
    const uint32_t twice = (base_exponent + (C::EXACT ? SMALLER : 0u)) * 0x00010001u;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int rank = 0;
    if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const int RB = O / 64, G = (RB + C::BLOCKS * CL - 1) / (C::BLOCKS * CL), S = K / 64, T = (M + TILE - 1) / TILE;
    const int nb = gridDim.x / CL, me = blockIdx.x / CL, rounds = dealt > 0 ? dealt - 1 : 0, alone = rounds * S, before = rounds * nb;
    const int64_t all = (int64_t)(G * T - before) * S;
    const auto cut = [&](int64_t b) { return b * all / nb; };
    const int u0 = (int)cut(me), n = (int)(alone + cut(me + 1) - u0);
    // The tile p of the block's stage j, that stage's place s in it, and the tile's outputs g and rows t: asked at the first stage of a tile. (In 32 bits: a launch has some ten million stages at most, and every block divides
    // here before it asks for its first copy.)
    const auto tile_of = [&](int j, int& p, int& s, int& g, int& t) {
        const int u = u0 + j - alone;
        if (j < alone) p = me + j / S * nb, s = 0;
        else p = before + u / S, s = u % S;
        g = dealt ? p / T : p % G, t = dealt ? p % T : p / G;
    };
    if (tid == 0) {
        for (int i = 0; i < NS; i++) glib::mbar_init(full + 8 * i, C::LOSSLESS ? 1 + C::BLOCKS : 1), glib::mbar_init(empty + 8 * i, WG * CL);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    else __syncthreads();
    if (warp >= 4 * WG) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(C::FEEDS));
        if constexpr (C::LOSSLESS) {
            // A row block's exceptions, a lane of the second feeding warp each: their bounds asked for a stage ahead, for how much is copied goes by them, and written to the stage before the lane counts itself in.
            if (warp == 4 * WG + 1 && lane < C::BLOCKS) {
                int p, s, g, t, now4, soon4;
                int4 now, soon;
                tile_of(0, p, s, g, t);
                const auto ask = [&]() {
                    const int32_t* const e = more.exc_base + ((int64_t)min((g * CL + rank) * C::BLOCKS + lane, RB - 1) * S + s) * 4;
                    soon = __ldg(reinterpret_cast<const int4*>(e)), soon4 = __ldg(e + 4);
                };
                ask();
                for (int j = 0; j < n; j++) {
                    const int sl = j % NS;
                    const uint32_t bar = full + 8 * sl, off = sl * C::SLOT + C::XB + lane * C::BLOCK + 4 * C::STEP;
                    now = soon, now4 = soon4;
                    if (++s == S && j + 1 < n) tile_of(j + 1, p, s, g, t);
                    if (j + 1 < n) ask();
                    int at, some;
                    glib::exc_copy(now.x, now4, C::EXC, at, some);
                    if (j >= NS) glib::mbar_wait(empty + 8 * sl, (j / NS - 1) & 1);
                    *reinterpret_cast<int4*>(sm + off + C::EXC) = now, *reinterpret_cast<int*>(sm + off + C::EXC + 16) = now4;
                    if (some > 0) glib::mbar_expect_tx(bar, 4 * some), glib::bulk_g2s(base + off, more.exc + at, 4 * some, bar);
                    else glib::mbar_arrive(bar);
                }
                return;
            }
        }
        if (tid != 128 * WG) return;
        int p, s, g, t;
        tile_of(0, p, s, g, t);
        for (int j = 0; j < n; j++) {
            const int sl = j % NS;
            const uint32_t to = base + sl * C::SLOT, bar = full + 8 * sl;
            if (j >= NS) glib::mbar_wait(empty + 8 * sl, (j / NS - 1) & 1);
            glib::mbar_expect_tx(bar, C::XB + C::BLOCKS * (C::LOSSLESS ? 4 * C::STEP : C::BLOCK));
            if constexpr (CL > 1) glib::tma_2d_mc(to + rank * (C::XB / CL), &xmap, s * 64, t * TILE + rank * (TILE / CL), bar, (uint16_t)((1 << CL) - 1));
            else
#pragma unroll
                for (int h = 0; h < C::HALVES; h++) glib::tma_2d(to + h * NT * 128, &xmap, s * 64, t * TILE + h * NT, bar);
#pragma unroll
            for (int r = 0; r < C::BLOCKS; r++) {
                const int64_t rb = min((g * CL + rank) * C::BLOCKS + r, RB - 1);  // (past the matrix: its last row block, whose sums are not written)
                const uint32_t w = to + C::XB + r * C::BLOCK;
                glib::bulk_g2s(w, data + (rb * S * 4 + 4 * s) * C::STEP, 4 * C::STEP, bar);
                if constexpr (!C::LOSSLESS) glib::bulk_g2s(w + 4 * C::STEP, scales + (rb * S * 2 + 2 * s) * 128, 256, bar);
            }
            if (++s == S && j + 1 < n) tile_of(j + 1, p, s, g, t);
        }
        for (int j = max(0, n - NS); j < n; j++) glib::mbar_wait(empty + 8 * (j % NS), (j / NS) & 1);  // (the cluster's other blocks copy into this one's memory, and arrive there)
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(C::USES));
    const int wg = tid >> 7, w = warp & 3, ct = tid & 127;
    float d[2][F];
#pragma unroll
    for (int i = 0; i < 2 * F; i++) d[i / F][i % F] = 0.f;
    constexpr int R = C::PAIR, KS = 4 / R;  // (pieces of 16 columns a commit, commits a stage)
    uint32_t A[2][R][C::SETS][4];
    Made<C> held[C::SETS];
    const uint32_t eighth = an_eighth_less();
    const auto keep_d = [&]() {
#pragma unroll
        for (int i = 0; i < 2 * F; i++) asm volatile("" : "+f"(d[i / F][i % F])::"memory");
    };
    const auto keep_a = [&](uint32_t (&a)[R][C::SETS][4]) {
#pragma unroll
        for (int i = 0; i < 4 * C::SETS * R; i++) asm volatile("" : "+r"(a[i / (4 * C::SETS)][i / 4 % C::SETS][i & 3])::"memory");
    };
    uint32_t* const scratch = reinterpret_cast<uint32_t*>(sm + (full - base) + 256) + 64 * warp;
    if constexpr (C::LOSSLESS) {
        scratch[lane] = scratch[32 + lane] = 0;
        __syncwarp();  // (before a lane hands another one an exception)
    }
    // the weights of a commit's columns (kk of a stage's KS) of this warp's outputs of its row blocks: the codes from shared memory and, before the first and the third piece of 16, the scales, which two pieces share
    const auto decode = [&](int j, int kk, uint32_t (&a)[R][C::SETS][4]) {
        if constexpr (C::LOSSLESS) {
            uint32_t nibbles[R][2];
            uint2 low[R][2];
#pragma unroll
            for (int i = 0; i < 2 * R; i++) {
                const uint8_t* const step = sm + j % NS * C::SLOT + C::XB + (2 * wg + (i & 1)) * C::BLOCK + (kk * R + (i >> 1)) * C::STEP;
                nibbles[i >> 1][i & 1] = *reinterpret_cast<const uint32_t*>(step + 16 * lane + 4 * w);
                low[i >> 1][i & 1] = *reinterpret_cast<const uint2*>(step + 512 + 512 * (w >> 1) + 16 * lane + 8 * (w & 1));
            }
#pragma unroll
            for (int i = 0; i < 2 * R; i++) {
                const int k = kk * R + (i >> 1);
                const uint32_t* const copy = reinterpret_cast<const uint32_t*>(sm + j % NS * C::SLOT + C::XB + (2 * wg + (i & 1)) * C::BLOCK + 4 * C::STEP);
                const int* const e = reinterpret_cast<const int*>(copy + C::EXC / 4);
                int at, some;
                glib::exc_copy(e[0], e[4], C::EXC, at, some);
                exact_weights(nibbles[i >> 1][i & 1], low[i >> 1][i & 1], base_exponent, more.exc, copy, e[k], e[k + 1], some < 0 ? -1 : at, lane, w, scratch, a[i >> 1][i & 1]);
            }
            return;
        }
        constexpr int ALL = R * C::SETS;
        uint32_t lo[ALL], hi[ALL];
        Made<C> sc[ALL];
#pragma unroll
        for (int i = 0; i < ALL; i++) {
            const int b = i % C::SETS, k = kk * R + i / C::SETS;
            const uint8_t* const p = sm + j % NS * C::SLOT + C::XB + (C::SETS * wg + b) * C::BLOCK;
            const uint8_t* const step = p + k * C::STEP;
            lo[i] = *reinterpret_cast<const uint32_t*>(step + C::HIGH + (w >> 1) * 256 + lane * 8 + (w & 1) * 4), hi[i] = 0;
            if (C::BITS == 5) hi[i] = reinterpret_cast<const uint32_t*>(step)[lane] >> (4 * w);
            if (C::BITS == 6) hi[i] = reinterpret_cast<const uint32_t*>(step)[lane + 32 * (w >> 1)] >> (8 * (w & 1));
            if (!(k & 1)) held[b].set(*reinterpret_cast<const uint32_t*>(p + 4 * C::STEP + (k >> 1) * 128 + (lane >> 2) * 16 + w * 4), twice);
            sc[i] = held[b];
        }
#pragma unroll
        for (int i = 0; i < ALL; i++) weights<C>(lo[i], hi[i], sc[i], eighth, a[i / C::SETS][i % C::SETS]);
    };
    const auto let_go = [&](int j) {  // (warp 0's first lanes, one on each block of the cluster: the products of all four warps are done, so their reads are)
        const uint32_t go = w == 0 && lane < CL, bar = empty + 8 * (j % NS);
        if constexpr (CL > 1) asm volatile("{\n.reg .pred p;\n.reg .b32 ra;\nsetp.ne.u32 p, %1, 0;\nmapa.shared::cluster.u32 ra, %0, %2;\n@p mbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n" ::"r"(bar), "r"(go), "r"(lane) : "memory");
        else asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(go) : "memory");
    };
    __nv_bfloat16* const out = reinterpret_cast<__nv_bfloat16*>(sm + NS * C::SLOT + wg * (C::TURN / WG));
    int4* const aside = reinterpret_cast<int4*>(out) + ct;
    bool going = false;  // (whether a tile is still being copied out of `out`)
    const auto out_is_free = [&]() {
        if constexpr (C::SHARES) {
            if (!going) return;
            if (ct == 0) out_is_read();
            glib::bar_sync<128>(2 + wg), going = false;
        }
    };
    for (int j = 0, p, s, g, t; j < n;) {
        tile_of(j, p, s, g, t);
        const int len = min(S - s, n - j), end = j + len, begin = j;
        bool kept = false;  // (whether a part of the tile's sums is set aside)
        int left = run - s % run;  // (stages until the sums are next set aside: counted, for a division a stage is felt)
        glib::mbar_wait(full + 8 * (j % NS), (j / NS) & 1);
        decode(j, 0, A[0]);
        for (; j < end; j++) {
            const uint64_t desc = glib::sw128_desc(base + j % NS * C::SLOT);
#pragma unroll
            for (int kk = 0; kk < KS; kk++) {
                keep_d(), keep_a(A[kk & 1]);
                glib::wg_fence();
#pragma unroll
                for (int i = 0; i < C::SETS * R; i++) {  // (a descriptor counts in 16 bytes)
                    const int k = kk * R + i % R, add = j != begin || k > 0;
                    if constexpr (C::TALL) wgmma(reinterpret_cast<float (&)[2 * F]>(d), A[kk & 1][i][0], desc + 2 * k, add);
                    else wgmma(d[i / R], A[kk & 1][i % R][i / R], desc + 2 * k, add);
                }
                asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
                const bool more = kk < KS - 1 || j + 1 < end;
                if (kk == KS - 1 && more) glib::mbar_wait(full + 8 * ((j + 1) % NS), ((j + 1) / NS) & 1);
                if constexpr (C::FLIGHT == 2) {  // (the commit before this one is done: its registers take the next weights, and its stage, if that was its last, is let go)
                    glib::wg_wait<1>();
                    keep_a(A[(kk + 1) & 1]);
                    if (kk == 0 && j != begin) let_go(j - 1);
                }
                if (more) decode(j + (kk == KS - 1), (kk + 1) % KS, A[(kk + 1) & 1]);
                if constexpr (C::FLIGHT == 1) {
                    glib::wg_wait<0>();
                    keep_d(), keep_a(A[kk & 1]);
                    if (kk == KS - 1) let_go(j);
                }
            }
            const bool full_run = --left == 0;
            if (full_run) left = run;
            if (j + 1 < end && full_run) {
                if constexpr (C::FLIGHT == 2) glib::wg_wait<0>(), keep_d();
                out_is_free(), set_aside<C>(d, aside, kept), kept = true;
            }
        }
        if constexpr (C::FLIGHT == 2) glib::wg_wait<0>(), keep_d(), let_go(end - 1);
        if (kept) {
            set_aside_back<C>(d, aside);
            glib::bar_sync<128>(2 + wg);  // (the tile goes out by the same memory: every thread has its own part back)
        }
        // the tile's sums. Several blocks' are added in the blocks' order, from the places each wrote its own to.
        const int64_t top = (int64_t)(p - before) * S;  // (its first stage among those that are cut; a tile that was dealt out whole has one block)
        const int64_t first = top < 0 ? me : ((top + 1) * nb - 1) / all, fin = top < 0 ? me : ((top + S) * nb - 1) / all;
        const int o0 = ((g * CL + rank) * C::BLOCKS + wg * C::SETS) * 64, high = min(NT, M - t * TILE);  // (high: the tile's rows that are there)
        if (first != fin) {
            const bool early = cut(first) < top;  // (a block has two places, one for the tile it begins in and one for the tile it ends in where that is another: only the first of a tile's can have begun before it)
            const auto place = [&](int64_t b) { return parts + (2 * (b * CL + rank) + (b == first && early)) * (C::PART / 4); };
            int* const count = done + (int64_t)p * CL + rank;
            float4* const at = place(me);
#pragma unroll
            for (int q = 0; q < NT / 4; q++) {
                const float* const v = &d[q / (NT / 8)][4 * (q % (NT / 8))];
                if (!C::FEW || 8 * (q % (NT / 8)) < high) at[q * 128 * WG + tid] = make_float4(v[0], v[1], v[2], v[3]);
            }
            glib::bar_sync<128 * WG>(1);
            if (C::TOGETHER || (C::SHARES && together)) {
                // Those of its blocks add it up that have no other columns to do, each a share: all but the last one, which goes on with the next tile. (With 15 tiles for 114 blocks a tile has the sums of eight or nine:
                // one processor alone would read them all while the others stood idle.)
                if (tid == 0) glib::atom_inc_acq_rel(count);
                if (j < n) continue;
                const int sharers = (int)(fin - first) + 1, adders = sharers - (cut(fin + 1) > top + S), nth = (int)(me - first);
                if (tid == 0) arrived(count, sharers);
                glib::bar_sync<128 * WG>(1);
                out_is_free();
                // (a piece is eight rows by 64 outputs of this warpgroup's 128, or of its 64 and of the first or the second half of the rows; a thread's float4 of it is two rows by two outputs)
                const int pieces = 2 * ((high + 7) / 8), from = pieces * nth / adders, to = pieces * (nth + 1) / adders;
                const auto part = [&](int64_t b, int i) { return place(b) + ((i & 1) * (NT / 8) + (i >> 1)) * 128 * WG + tid; };
                const auto write = [&](int i, const float (&v)[4]) {
#pragma unroll
                    for (int u = 0; u < 4; u++) out[(i - from) * 512 + (2 * (lane & 3) + (u & 1)) * 64 + 16 * w + (lane >> 2) + 8 * (u >> 1)] = __float2bfloat16_rn(whole<C>(v[u]));
                };
                if (sharers <= 2) add_parts<8, 2>(from, to, first, fin, part, write);
                else add_parts<4, 4>(from, to, first, fin, part, write);
                glib::bar_sync<128 * WG>(1);
                if (tid == 0 && glib::atom_inc_acq_rel(count) == sharers + adders - 1) *count = 0;  // (the last to have read them leaves the count as it was)
                for (int i = from; i < to; i++) {
                    const int m = t * TILE + (C::TALL ? (i & 1) * NT : 0) + 8 * (i >> 1) + (ct >> 4), o = o0 + (C::TALL ? 0 : 64 * (i & 1)) + (ct & 15) * 4;
                    if (m < M && o < O) *reinterpret_cast<uint2*>(Y + (int64_t)m * O + o) = reinterpret_cast<const uint2*>(out)[(i - from) * 128 + ct];
                }
                break;
            }
            if (tid == 0) {
                came = glib::atom_inc_acq_rel(count) == fin - first;
                if (came) *count = 0;
            }
            glib::bar_sync<128 * WG>(1);
            if (!came) continue;
#pragma unroll
            for (int i = 0; i < 2 * F; i++) d[i / F][i % F] = 0.f;
            for (int64_t b = first; b <= fin; b++) {
                const float4* const o = place(b);
#pragma unroll
                for (int q = 0; q < NT / 4; q++) {
                    if (C::FEW && 8 * (q % (NT / 8)) >= high) continue;
                    const float4 v = __ldcg(o + q * 128 * WG + tid);
                    float* const r = &d[q / (NT / 8)][4 * (q % (NT / 8))];
                    r[0] += v.x, r[1] += v.y, r[2] += v.z, r[3] += v.w;
                }
            }
        }
        if constexpr (C::WIDE) {
            // (four bytes a sum, so the two row blocks of 64 outputs go out one after the other by the memory that holds both in bf16)
            float* const turn = reinterpret_cast<float*>(out);
#pragma unroll
            for (int b = 0; b < 2; b++) {
#pragma unroll
                for (int jn = 0; jn < NT / 8; jn++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int c = 0; c < 2; c++) turn[(8 * jn + 2 * (lane & 3) + c) * 64 + 16 * w + (lane >> 2) + 8 * h] = whole<C>(d[b][4 * jn + 2 * h + c]);
                glib::bar_sync<128>(2 + wg);
#pragma unroll
                for (int i = 0; i < NT / 8; i++) {
                    const int id = ct + 128 * i, m = t * NT + (id >> 4), o = o0 + 64 * b + (id & 15) * 4;
                    if (m < M && o < O) *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y) + (int64_t)m * O + o) = reinterpret_cast<const float4*>(turn)[id];
                }
                glib::bar_sync<128>(2 + wg);
            }
        } else {
            out_is_free();
            // (a row's outputs side by side: 128, or 64 where the second set's are the tile's later rows)
#pragma unroll
            for (int b = 0; b < 2; b++)
#pragma unroll
                for (int jn = 0; jn < NT / 8; jn++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int c = 0; c < 2; c++) out[(8 * jn + 2 * (lane & 3) + c) * 64 * C::SETS + (C::TALL ? NT : 1) * 64 * b + 16 * w + (lane >> 2) + 8 * h] = __float2bfloat16_rn(whole<C>(d[b][4 * jn + 2 * h + c]));
            if constexpr (C::SHARES) if (copied) {
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                glib::bar_sync<128>(2 + wg);
                if (ct == 0 && o0 < O) copy_out(copied, (uint32_t)__cvta_generic_to_shared(out), o0, t * TILE);
                going = true;
                continue;
            }
            glib::bar_sync<128>(2 + wg);
#pragma unroll
            for (int i = 0; i < NT / 8; i++) {
                const int id = ct + 128 * i, m = t * TILE + id / (8 * C::SETS), o = o0 + id % (8 * C::SETS) * 8;
                if (m < M && o < O) *reinterpret_cast<uint4*>(Y + (int64_t)m * O + o) = reinterpret_cast<const uint4*>(out)[id];
            }
            glib::bar_sync<128>(2 + wg);
        }
    }
    if constexpr (C::SHARES) if (going && ct == 0) out_is_read();
#else
    __trap();
#endif
}
}  // namespace dh

#define MANY_ROWS(NAME, EXACT, BITS, ROWS, CL, MOST, WIDE, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__((dh::Form<EXACT, BITS, ROWS, CL, MOST, false, WIDE>::THREADS), 1) manyrows##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned char* scales, unsigned base, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run, int dealt, int together, const __grid_constant__ CUtensorMap ymap, int copied) { waits_first(); \
        static_assert(dh::Form<EXACT, BITS, ROWS, CL, MOST, false, WIDE>::SHARED == SHARED_BYTES && dh::Form<EXACT, BITS, ROWS, CL, MOST, false, WIDE>::THREADS == 384, "src/dense_hopper.rs `SHARED`"); \
        dh::many<dh::Form<EXACT, BITS, ROWS, CL, MOST, false, WIDE>>(xmap, data, scales, base, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run, {}, dealt, together, copied ? &ymap : nullptr); \
    }
MANY_ROWS(128l4, false, 4, 128, 1, 5, false, 194816)
MANY_ROWS(160l4, false, 4, 160, 1, 4, false, 201984)
MANY_ROWS(176l4, false, 4, 176, 2, 4, false, 218368)
// (tall ones, 256 or 192 rows by 128 outputs a block, and by two blocks that read the rows together: a tile costs its whole time however few rows it holds, so 192 rows have one of their own)
#define TALL_ROWS(NAME, EXACT, BITS, ROWS, CL, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__(384, 1) manyrows##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned char* scales, unsigned base, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run, int dealt, int together, const __grid_constant__ CUtensorMap ymap, int copied) { waits_first(); \
        using Tall = dh::Form<EXACT, BITS, ROWS / 2, CL, 4, false, false, true>; \
        static_assert(Tall::SHARED == SHARED_BYTES && Tall::THREADS == 384 && Tall::NS == 4, "src/dense_hopper.rs `SHARED`"); \
        dh::many<Tall>(xmap, data, scales, base, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run, {}, dealt, together, copied ? &ymap : nullptr); \
    }
TALL_ROWS(256l4, false, 4, 256, 1, 218368)
TALL_ROWS(192l4, false, 4, 192, 1, 169216)
TALL_ROWS(256l5, false, 5, 256, 1, 222464)
TALL_ROWS(192l5, false, 5, 192, 1, 173312)
TALL_ROWS(256l6, false, 6, 256, 1, 226560)
TALL_ROWS(192l6, false, 6, 192, 1, 177408)
TALL_ROWS(256l4h, true, 4, 256, 1, 218368)
TALL_ROWS(192l4h, true, 4, 192, 1, 169216)
TALL_ROWS(256pl4, false, 4, 256, 2, 218368)
TALL_ROWS(192pl4, false, 4, 192, 2, 169216)
TALL_ROWS(256pl5, false, 5, 256, 2, 222464)
TALL_ROWS(192pl5, false, 5, 192, 2, 173312)
TALL_ROWS(256pl6, false, 6, 256, 2, 226560)
TALL_ROWS(192pl6, false, 6, 192, 2, 177408)
TALL_ROWS(256pl4h, true, 4, 256, 2, 218368)
TALL_ROWS(192pl4h, true, 4, 192, 2, 169216)
MANY_ROWS(128l5, false, 5, 128, 1, 5, false, 205056)
MANY_ROWS(160l5, false, 5, 160, 1, 4, false, 210176)
MANY_ROWS(176l5, false, 5, 176, 2, 4, false, 226560)
MANY_ROWS(128l6, false, 6, 128, 1, 5, false, 215296)
MANY_ROWS(160l6, false, 6, 160, 1, 4, false, 218368)
MANY_ROWS(176l6, false, 6, 176, 2, 4, false, 198912)
MANY_ROWS(128l4h, true, 4, 128, 1, 5, false, 194816)
MANY_ROWS(160l4h, true, 4, 160, 1, 4, false, 201984)
MANY_ROWS(176l4h, true, 4, 176, 2, 4, false, 218368)
// (a head's of 65 to 128 rows: the first tile's sums, not rounded)
MANY_ROWS(128wl4, false, 4, 128, 1, 5, true, 194816)
MANY_ROWS(128wl5, false, 5, 128, 1, 5, true, 205056)
MANY_ROWS(128wl6, false, 6, 128, 1, 5, true, 215296)
MANY_ROWS(128wl4h, true, 4, 128, 1, 5, true, 194816)

// *outside = 1 where one of the 2 `words` bf16 scales at `scales` is none that the kernels above have room for (`dh::has_room`); src/dense_hopper.rs reads it once a matrix.
extern "C" __global__ void scales_outside(const unsigned int* scales, long long words, unsigned int* outside) {
    bool bad = false;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (long long)gridDim.x * blockDim.x) bad |= !dh::has_room(scales[i] & 0xFFFFu) || !dh::has_room(scales[i] >> 16);
    if (bad) *outside = 1;
}

// The lossless layout's: tiles of 128 and of 160 rows, of three stages. (Of 176 no more than two would have room, and one alone would be read while the other is filled.)
#define MANY_ROWS_LOSSLESS(NAME, ROWS, MOST, WIDE, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__(384, 1) manyrows##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned int* exc, const int* exc_base, unsigned hb4, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run, int dealt, int together) { waits_first(); \
        static_assert(dh::Form<false, 12, ROWS, 1, MOST, false, WIDE>::SHARED == SHARED_BYTES && dh::Form<false, 12, ROWS, 1, MOST, false, WIDE>::THREADS == 384 && dh::Form<false, 12, ROWS, 1, MOST, false, WIDE>::NS == 3, "src/dense_hopper.rs `LOSSLESS_SHARED`"); \
        dh::many<dh::Form<false, 12, ROWS, 1, MOST, false, WIDE>>(xmap, data, nullptr, hb4, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run, dh::Exceptions{exc, exc_base}, dealt, together); \
    }
MANY_ROWS_LOSSLESS(128l12, 128, 4, false, 200960)
MANY_ROWS_LOSSLESS(160l12, 160, 4, false, 229632)
MANY_ROWS_LOSSLESS(128wl12, 128, 4, true, 200960)

// A step's 17 to 64 rows, all of them rows that decode: tiles of 64 rows by 256 outputs and six stages, whatever the rows, so that a row's bits are its own at any number of them. Measured on an H100 PCIe beside tiles of 128 outputs, two blocks a
// processor, and of twice the stages. (One thread that orders copies of one kilobyte does not keep that GPU's memory busy; of two kilobytes and more, as here, it does.)
#define STEP_ROWS(NAME, EXACT, BITS, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__(384, 1) steprows##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned char* scales, unsigned base, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run) { waits_first(); \
        static_assert(dh::Form<EXACT, BITS, 64, 1, 6, true>::SHARED == SHARED_BYTES && dh::Form<EXACT, BITS, 64, 1, 6, true>::THREADS == 384, "src/dense_hopper.rs `STEP_SHARED`"); \
        dh::many<dh::Form<EXACT, BITS, 64, 1, 6, true>>(xmap, data, scales, base, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run); \
    }
STEP_ROWS(l4, false, 4, 138496)
STEP_ROWS(l5, false, 5, 150784)
STEP_ROWS(l6, false, 6, 163072)
STEP_ROWS(l4h, true, 4, 138496)

// The lossless layout's, of five stages.
#define STEP_ROWS_LOSSLESS(NAME, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__(384, 1) steprows##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned int* exc, const int* exc_base, unsigned hb4, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run) { waits_first(); \
        static_assert(dh::Form<false, 12, 64, 1, 6, true>::SHARED == SHARED_BYTES && dh::Form<false, 12, 64, 1, 6, true>::THREADS == 384, "src/dense_hopper.rs `LOSSLESS_STEP_SHARED`"); \
        dh::many<dh::Form<false, 12, 64, 1, 6, true>>(xmap, data, nullptr, hb4, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run, dh::Exceptions{exc, exc_base}); \
    }
STEP_ROWS_LOSSLESS(l12, 215296)
