#include "cpu/rknpu_matmul.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__linux__) && defined(__aarch64__)

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace rookery::cpu {

namespace {

// ============================================================================
// Minimal Linux DRM & RK3588 RKNPU UAPI definitions (zero libdrm dependency)
// ============================================================================
#define RKNPU_DRM_IOCTL_BASE        'd'
#define RKNPU_DRM_COMMAND_BASE      0x40
#define RKNPU_DRM_IOWR(nr, type)    _IOWR(RKNPU_DRM_IOCTL_BASE, nr, type)

struct RknpuDrmVersion {
    int    version_major;
    int    version_minor;
    int    version_patchlevel;
    size_t name_len;
    char * name;
    size_t date_len;
    char * date;
    size_t desc_len;
    char * desc;
};
#define RKNPU_DRM_IOCTL_VERSION RKNPU_DRM_IOWR(0x00, struct RknpuDrmVersion)

enum : uint32_t {
    RKNPU_JOB_PC       = 1u << 0,
    RKNPU_JOB_PINGPONG = 1u << 2,
};

enum : uint32_t {
    RKNPU_CORE0_MASK = 0x01,
    RKNPU_CORE1_MASK = 0x02,
    RKNPU_CORE2_MASK = 0x04,
    RKNPU_CORE_ALL   = 0x07,
};

enum : uint32_t {
    RKNPU_MEM_NON_CONTIGUOUS = 1u << 0,
    RKNPU_MEM_CACHEABLE      = 1u << 1,
    RKNPU_MEM_KERNEL_MAPPING = 1u << 3,
    RKNPU_MEM_IOMMU          = 1u << 4,
};

enum : uint32_t {
    RKNPU_MEM_SYNC_TO_DEVICE   = 1u << 0,
    RKNPU_MEM_SYNC_FROM_DEVICE = 1u << 1,
};

enum : uint32_t {
    RKNPU_GET_IOMMU_DOMAIN_ID = 24,
    RKNPU_SET_IOMMU_DOMAIN_ID = 25,
};

struct RknpuMemCreate {
    uint32_t handle;
    uint32_t flags;
    uint64_t size;
    uint64_t obj_addr;
    uint64_t dma_addr;
    uint64_t sram_size;
    int32_t  iommu_domain_id;
    uint32_t core_mask;
};

struct RknpuMemMap {
    uint32_t handle;
    uint32_t reserved;
    uint64_t offset;
};

struct RknpuMemDestroy {
    uint32_t handle;
    uint32_t reserved;
    uint64_t obj_addr;
};

struct RknpuMemSync {
    uint32_t flags;
    uint32_t reserved;
    uint64_t obj_addr;
    uint64_t offset;
    uint64_t size;
};

struct RknpuAction {
    uint32_t flags;
    uint32_t value;
};

struct RknpuTask {
    uint32_t flags;
    uint32_t op_idx;
    uint32_t enable_mask;
    uint32_t int_mask;
    uint32_t int_clear;
    uint32_t int_status;
    uint32_t regcfg_amount;
    uint32_t regcfg_offset;
    uint64_t regcmd_addr;
} __attribute__((packed));

struct RknpuSubcoreTask {
    uint32_t task_start;
    uint32_t task_number;
};

struct RknpuSubmit {
    uint32_t flags;
    uint32_t timeout;
    uint32_t task_start;
    uint32_t task_number;
    uint32_t task_counter;
    int32_t  priority;
    uint64_t task_obj_addr;
    uint32_t iommu_domain_id;
    uint32_t reserved;
    uint64_t task_base_addr;
    int64_t  hw_elapse_time;
    uint32_t core_mask;
    int32_t  fence_fd;
    RknpuSubcoreTask subcore_task[5];
};

static_assert(sizeof(RknpuMemCreate) == 48, "RknpuMemCreate ABI size");
static_assert(sizeof(RknpuMemMap) == 16, "RknpuMemMap ABI size");
static_assert(sizeof(RknpuMemDestroy) == 16, "RknpuMemDestroy ABI size");
static_assert(sizeof(RknpuMemSync) == 32, "RknpuMemSync ABI size");
static_assert(sizeof(RknpuAction) == 8, "RknpuAction ABI size");
static_assert(sizeof(RknpuTask) == 40, "RknpuTask ABI size");
static_assert(sizeof(RknpuSubmit) == 104, "RknpuSubmit ABI size");

#define RKNPU_IOCTL_ACTION      RKNPU_DRM_IOWR(RKNPU_DRM_COMMAND_BASE + 0x00, struct RknpuAction)
#define RKNPU_IOCTL_SUBMIT      RKNPU_DRM_IOWR(RKNPU_DRM_COMMAND_BASE + 0x01, struct RknpuSubmit)
#define RKNPU_IOCTL_MEM_CREATE  RKNPU_DRM_IOWR(RKNPU_DRM_COMMAND_BASE + 0x02, struct RknpuMemCreate)
#define RKNPU_IOCTL_MEM_MAP     RKNPU_DRM_IOWR(RKNPU_DRM_COMMAND_BASE + 0x03, struct RknpuMemMap)
#define RKNPU_IOCTL_MEM_DESTROY RKNPU_DRM_IOWR(RKNPU_DRM_COMMAND_BASE + 0x04, struct RknpuMemDestroy)
#define RKNPU_IOCTL_MEM_SYNC    RKNPU_DRM_IOWR(RKNPU_DRM_COMMAND_BASE + 0x05, struct RknpuMemSync)

static constexpr uint32_t kTgtVersion = 0x0041;
static constexpr uint32_t kTgtPc      = 0x0081;
static constexpr uint32_t kTgtPcReg   = 0x0101;
static constexpr uint32_t kTgtCna     = 0x0201;
static constexpr uint32_t kTgtCore    = 0x0801;
static constexpr uint32_t kTgtDpu     = 0x1001;

static constexpr int kCbufBankBytes = 32768;
static constexpr int kCbufBanks     = 12;
static constexpr int kMaxDomains    = 4;
// Keep each IOMMU domain well below the ~2.6 GiB real rknpu kernel IOVA ceiling so spillover is clean!
static constexpr size_t kMaxDomainBytes = 2048ULL * 1024ULL * 1024ULL;

static inline uint64_t make_regword(uint32_t tgt, uint32_t reg, uint32_t val) noexcept {
    return (static_cast<uint64_t>(tgt) << 48) | (static_cast<uint64_t>(val) << 16) | static_cast<uint64_t>(reg);
}

struct NpuBo {
    uint32_t handle   = 0;
    uint64_t obj_addr = 0;
    uint64_t dma_addr = 0;
    uint64_t size     = 0;
    void *   cpu      = nullptr;
    int      domain   = 0;
};

static bool bo_create(int fd, uint64_t size, uint32_t flags, int domain, NpuBo & out) {
    out = {};
    const uint64_t sz = (size + 4095ULL) & ~4095ULL;
    RknpuMemCreate cm{};
    cm.flags           = flags;
    cm.size            = sz;
    cm.iommu_domain_id = domain;
    if (ioctl(fd, RKNPU_IOCTL_MEM_CREATE, &cm) != 0) {
        return false;
    }
    RknpuMemMap mm{cm.handle, 0, 0};
    if (ioctl(fd, RKNPU_IOCTL_MEM_MAP, &mm) != 0) {
        RknpuMemDestroy md{cm.handle, 0, cm.obj_addr};
        (void) ioctl(fd, RKNPU_IOCTL_MEM_DESTROY, &md);
        return false;
    }
    void * p = mmap(nullptr, static_cast<size_t>(sz), PROT_READ | PROT_WRITE, MAP_SHARED, fd, static_cast<off_t>(mm.offset));
    if (p == MAP_FAILED) {
        RknpuMemDestroy md{cm.handle, 0, cm.obj_addr};
        (void) ioctl(fd, RKNPU_IOCTL_MEM_DESTROY, &md);
        return false;
    }
    out = {cm.handle, cm.obj_addr, cm.dma_addr, sz, p, domain};
    return true;
}

static void bo_destroy(int fd, NpuBo & b) {
    if (b.cpu != nullptr) {
        munmap(b.cpu, static_cast<size_t>(b.size));
    }
    if (b.handle != 0 && fd >= 0) {
        RknpuMemDestroy md{b.handle, 0, b.obj_addr};
        (void) ioctl(fd, RKNPU_IOCTL_MEM_DESTROY, &md);
    }
    b = {};
}

// Partial cache-line-aligned BO sync: only flushes/invalidates the actual bytes used!
static inline void bo_sync(int fd, const NpuBo & b, uint32_t dir, uint64_t actual_bytes = 0) noexcept {
    const uint64_t n = (actual_bytes > 0 && actual_bytes < b.size)
        ? std::min<uint64_t>(b.size, (actual_bytes + 63ULL) & ~63ULL)
        : b.size;
    RknpuMemSync ms{dir, 0, b.obj_addr, 0, n};
    (void) ioctl(fd, RKNPU_IOCTL_MEM_SYNC, &ms);
}

static size_t query_mem_available_bytes() {
    FILE * fp = std::fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    size_t avail_kb = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            avail_kb = static_cast<size_t>(std::strtoull(line + 13, nullptr, 10));
            break;
        }
    }
    std::fclose(fp);
    return avail_kb * 1024ULL;
}

// Helper: execute parallel_for across all compute cores (big + LITTLE on RK3588) when pool is provided
template <typename Fn>
static inline void run_parallel_work(ThreadPool * pool, int count, int min_for_mt, Fn && fn) {
    if (pool == nullptr || count < min_for_mt || pool->num_compute_threads() <= 1) {
        fn(0, count);
        return;
    }
    const int n_thr = pool->num_compute_threads();
    if (count >= n_thr * 4) {
        // Dynamic chunk stealing balances 4x A76 + 4x A55 cleanly!
        const int chunk = std::max(1, std::min(16, count / (n_thr * 4)));
        std::atomic<int> next_i{0};
        pool->parallel_compute([&](int, int) {
            while (true) {
                const int i0 = next_i.fetch_add(chunk, std::memory_order_relaxed);
                if (i0 >= count) break;
                fn(i0, std::min(count, i0 + chunk));
            }
        });
    } else {
        pool->parallel_for(count, [&](int i0, int i1, int) { fn(i0, i1); });
    }
}

// ============================================================================
// Fast ARM64 NEON Quantized Weight Dequantizers (for fast cold weight packing)
// ============================================================================
struct RkBlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct RkBlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};

struct RkBlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};

static inline void get_scale_min_k4_fast(int j, const uint8_t * q, uint8_t & sc, uint8_t & m) noexcept {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static inline void dequant_row_fast_neon(DType dt, const void * row_ptr, int K, float * dst) noexcept {
    if (dt == DType::Q4_K) {
        const auto * blks = static_cast<const RkBlockQ4_K *>(row_ptr);
        const int nb = K >> 8;
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        for (int b = 0; b < nb; ++b) {
            const float d    = f16_to_f32(blks[b].d);
            const float dmin = f16_to_f32(blks[b].dmin);
            const uint8_t * q = blks[b].qs;
            float * out = dst + (b << 8);
            for (int sb = 0; sb < 4; ++sb) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_fast(sb * 2 + 0, blks[b].scales, sc0, m0);
                get_scale_min_k4_fast(sb * 2 + 1, blks[b].scales, sc1, m1);
                const float32x4_t vd0 = vdupq_n_f32(d * sc0);
                const float32x4_t vm0 = vdupq_n_f32(-dmin * m0);
                const float32x4_t vd1 = vdupq_n_f32(d * sc1);
                const float32x4_t vm1 = vdupq_n_f32(-dmin * m1);

                for (int h = 0; h < 2; ++h) {
                    const uint8x16_t bytes = vld1q_u8(q + sb * 32 + h * 16);
                    const uint8x16_t lo    = vandq_u8(bytes, mask_lo);
                    const uint8x16_t hi    = vshrq_n_u8(bytes, 4);

                    // Low nibbles -> out[sb*64 + h*16 .. +15]
                    const uint16x8_t lo0 = vmovl_u8(vget_low_u8(lo));
                    const uint16x8_t lo1 = vmovl_u8(vget_high_u8(lo));
                    float * o0 = out + sb * 64 + h * 16;
                    vst1q_f32(o0 + 0,  vfmaq_f32(vm0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo0))),  vd0));
                    vst1q_f32(o0 + 4,  vfmaq_f32(vm0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo0))), vd0));
                    vst1q_f32(o0 + 8,  vfmaq_f32(vm0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo1))),  vd0));
                    vst1q_f32(o0 + 12, vfmaq_f32(vm0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo1))), vd0));

                    // High nibbles -> out[sb*64 + 32 + h*16 .. +15]
                    const uint16x8_t hi0 = vmovl_u8(vget_low_u8(hi));
                    const uint16x8_t hi1 = vmovl_u8(vget_high_u8(hi));
                    float * o1 = out + sb * 64 + 32 + h * 16;
                    vst1q_f32(o1 + 0,  vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi0))),  vd1));
                    vst1q_f32(o1 + 4,  vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi0))), vd1));
                    vst1q_f32(o1 + 8,  vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi1))),  vd1));
                    vst1q_f32(o1 + 12, vfmaq_f32(vm1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi1))), vd1));
                }
            }
        }
        return;
    }
    if (dt == DType::Q6_K) {
        const auto * blks = static_cast<const RkBlockQ6_K *>(row_ptr);
        const int nb = K >> 8;
        const uint8x16_t m4  = vdupq_n_u8(0x0Fu);
        const uint8x16_t m30 = vdupq_n_u8(0x30u);
        const int8x16_t  c32 = vdupq_n_s8(32);
        auto store16 = [](int8x16_t q, float sc, float * o) {
            const float32x4_t vs = vdupq_n_f32(sc);
            const int16x8_t lo = vmovl_s8(vget_low_s8(q));
            const int16x8_t hi = vmovl_s8(vget_high_s8(q));
            vst1q_f32(o +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vs));
            vst1q_f32(o +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vs));
            vst1q_f32(o +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vs));
            vst1q_f32(o + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vs));
        };
        for (int b = 0; b < nb; ++b) {
            const float d = f16_to_f32(blks[b].d);
            for (int h = 0; h < 2; ++h) {
                const uint8_t * ql = blks[b].ql + h * 64;
                const uint8_t * qh = blks[b].qh + h * 32;
                const int8_t *  sc = blks[b].scales + h * 8;
                float * out = dst + (b << 8) + h * 128;
                for (int is = 0; is < 2; ++is) {
                    const int off = is * 16;
                    const uint8x16_t ql0 = vld1q_u8(ql + off);
                    const uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
                    const uint8x16_t qhv = vld1q_u8(qh + off);
                    const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vandq_u8(vshlq_n_u8(qhv, 4), m30))), c32);
                    const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vandq_u8(vshlq_n_u8(qhv, 2), m30))), c32);
                    const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qhv, m30))), c32);
                    const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(vshrq_n_u8(qhv, 2), m30))), c32);
                    store16(q1, d * sc[is + 0], out +  0 + off);
                    store16(q2, d * sc[is + 2], out + 32 + off);
                    store16(q3, d * sc[is + 4], out + 64 + off);
                    store16(q4, d * sc[is + 6], out + 96 + off);
                }
            }
        }
        return;
    }
    if (dt == DType::Q8_0) {
        const auto * blks = static_cast<const RkBlockQ8_0 *>(row_ptr);
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const float32x4_t vd = vdupq_n_f32(f16_to_f32(blks[b].d));
            const int8_t * qs = blks[b].qs;
            float * out = dst + (b << 5);
            for (int h = 0; h < 2; ++h) {
                const int8x16_t v = vld1q_s8(qs + h * 16);
                const int16x8_t lo = vmovl_s8(vget_low_s8(v));
                const int16x8_t hi = vmovl_s8(vget_high_s8(v));
                float * o = out + h * 16;
                vst1q_f32(o + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vd));
                vst1q_f32(o + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vd));
                vst1q_f32(o + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vd));
                vst1q_f32(o + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vd));
            }
        }
        return;
    }
    dequant_row_to_f32(dt, row_ptr, K, dst);
}

// ============================================================================
// Fast NEON Block-256 Orthogonal Walsh-Hadamard Transform (H_256)
// Computes y = x * H_256 in-place (H_256 * H_256^T = 256 * I).
// ============================================================================
static inline void fwht256_block_neon(float * p) noexcept {
    // Stages 1 & 2 (stride 1 and 2) in registers
    for (int i = 0; i < 256; i += 4) {
        const float a = p[i + 0], b = p[i + 1], c = p[i + 2], d = p[i + 3];
        const float abp = a + b, abm = a - b;
        const float cdp = c + d, cdm = c - d;
        p[i + 0] = abp + cdp;
        p[i + 1] = abm + cdm;
        p[i + 2] = abp - cdp;
        p[i + 3] = abm - cdm;
    }
    // Stages 3..8 (stride = 4, 8, 16, 32, 64, 128) in 4-wide NEON
    for (int len = 4; len < 256; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 256; i += step) {
            float * p0 = p + i;
            float * p1 = p + i + len;
            for (int j = 0; j < len; j += 4) {
                float32x4_t a = vld1q_f32(p0 + j);
                float32x4_t b = vld1q_f32(p1 + j);
                vst1q_f32(p0 + j, vaddq_f32(a, b));
                vst1q_f32(p1 + j, vsubq_f32(a, b));
            }
        }
    }
}

static inline void fwht256_row_neon(float * p, int K) noexcept {
    for (int k = 0; k < K; k += 256) {
        fwht256_block_neon(p + k);
    }
}

// Fast NEON FP32 -> round-to-nearest-even BF16 conversion (8 elems per iter)
static inline void f32_to_bf16_row_neon(const float * src, uint16_t * dst, int K) noexcept {
    const uint32x4_t v7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t vone  = vdupq_n_u32(1u);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        uint32x4_t u0 = vld1q_u32(reinterpret_cast<const uint32_t *>(src + k));
        uint32x4_t u1 = vld1q_u32(reinterpret_cast<const uint32_t *>(src + k + 4));
        u0 = vaddq_u32(u0, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u0, 16), vone)));
        u1 = vaddq_u32(u1, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u1, 16), vone)));
        vst1q_u16(dst + k, vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
    }
    for (; k < K; ++k) {
        uint32_t u;
        std::memcpy(&u, src + k, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[k] = static_cast<uint16_t>(u >> 16);
    }
}

// Fast NEON FP32 row -> signed INT8 + per-row scale (max_abs / 127.0f)
static inline float quantize_row_i8_neon(const float * src, int8_t * dst, int K) noexcept {
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src + k)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src + k + 4)));
    }
    float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    for (; k < K; ++k) amax = std::max(amax, std::fabs(src[k]));

    if (amax < 1e-30f) {
        std::memset(dst, 0, static_cast<size_t>(K));
        return 0.0f;
    }
    const float inv_scale = 127.0f / amax;
    const float scale     = amax / 127.0f;
    const float32x4_t vinv = vdupq_n_f32(inv_scale);
    k = 0;
    for (; k + 16 <= K; k += 16) {
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + k + 0),  vinv));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + k + 4),  vinv));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + k + 8),  vinv));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + k + 12), vinv));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(dst + k, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
    }
    for (; k < K; ++k) {
        int v = static_cast<int>(std::lrintf(src[k] * inv_scale));
        dst[k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
    }
    return scale;
}

// Fast NEON exp & tanh for fused SwiGLU / GeGLU-tanh inside L1d output dequant
static inline float32x4_t npu_vexpq_f32(float32x4_t x) noexcept {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2   = vdupq_n_f32(0.6931471805599453f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r  = vfmsq_f32(x, fx, ln2);
    float32x4_t p  = vdupq_n_f32(0.0013888889f);
    p = vfmaq_f32(vdupq_n_f32(0.0083333333f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.0416666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.1666666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),          p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),          p, r);
    int32x4_t ei = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ei));
}

static inline float32x4_t npu_vsilu_mul_f32(float32x4_t g, float32x4_t u) noexcept {
    float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), npu_vexpq_f32(vnegq_f32(g)));
    return vmulq_f32(vdivq_f32(g, denom), u);
}

static inline float32x4_t npu_vgeglu_mul_f32(float32x4_t g, float32x4_t u) noexcept {
    // GELU_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))
    // tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z)) = 2 / (1 + exp(-2z)) - 1
    // => 0.5 * (1 + tanh(z)) = 1 / (1 + exp(-2z)) = sigmoid(2z)!
    const float32x4_t c0 = vdupq_n_f32(0.044715f);
    const float32x4_t c1 = vdupq_n_f32(1.5957691216057308f); // 2 * sqrt(2/pi)
    float32x4_t g2 = vmulq_f32(g, g);
    float32x4_t z2 = vmulq_f32(c1, vfmaq_f32(g, vmulq_f32(c0, g2), g));
    float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), npu_vexpq_f32(vnegq_f32(z2)));
    return vmulq_f32(vdivq_f32(g, denom), u);
}

// ============================================================================
// RK3588 CNA -> CORE -> DPU Register Command Encoders (Row-Major A & C)
// ============================================================================
static int choose_kt_int8(int K) noexcept {
    if (K <= 4096) return K;
    if ((K % 2) == 0 && (K / 2) <= 5120 && ((K / 2) & 31) == 0) return K / 2;
    if ((K % 4) == 0 && (K / 4) <= 4096 && ((K / 4) & 31) == 0) return K / 4;
    return 2560;
}

static int max_mt_int8(int Kt) noexcept {
    const int wb = std::max(2, (32 * Kt + kCbufBankBytes - 1) / kCbufBankBytes + 1);
    const int db_usable = std::max(1, kCbufBanks - wb - 1);
    return std::max(1, (db_usable * kCbufBankBytes) / Kt);
}

static int choose_kt_bf16(int K) noexcept {
    if (K <= 3072) return K;
    if ((K % 2) == 0 && (K / 2) <= 3072 && ((K / 2) & 31) == 0) return K / 2;
    if ((K % 4) == 0 && (K / 4) <= 3072 && ((K / 4) & 31) == 0) return K / 4;
    return 2560;
}

static int max_mt_bf16(int Kt) noexcept {
    const int wb = std::max(2, (64 * Kt + kCbufBankBytes - 1) / kCbufBankBytes);
    const int db_usable = std::max(1, kCbufBanks - wb);
    return std::max(1, (db_usable * kCbufBankBytes) / (Kt * 2));
}

static int encode_int8_regcmd(int M, int K, int N,
                              uint32_t a_addr, uint32_t b_addr, uint32_t c_addr,
                              uint64_t * out, int & regcfg_amount) noexcept {
    const int align_in  = (K + 31) & ~31;
    const int align_out = (N + 31) & ~31;
    const int wb_min    = std::max(2, (32 * align_in + kCbufBankBytes - 1) / kCbufBankBytes + 1);
    int data_banks      = (M * align_in + kCbufBankBytes - 1) / kCbufBankBytes + 1; // +1 Erratum E4 slack
    if (data_banks > kCbufBanks - wb_min) data_banks = kCbufBanks - wb_min;
    if (data_banks < 1) data_banks = 1;
    const int line_stride = std::max(1, align_in / 16);
    const int notch       = 8 * (align_out / 32) - 1;

    int n = 0;
    auto e = [&](uint32_t t, uint32_t r, uint32_t v) { out[n++] = make_regword(t, r, v); };
    e(kTgtDpu,  0x4004, 0x0eu);
    e(kTgtCna,  0x100c, 1u << 29);
    e(kTgtCna,  0x1010, static_cast<uint32_t>(M + 1) << 4);
    e(kTgtCna,  0x1014, 0x09u);
    e(kTgtCna,  0x1020, 0x10000u | static_cast<uint32_t>(M));
    e(kTgtCna,  0x1024, (static_cast<uint32_t>(align_in - 1) << 16) | static_cast<uint32_t>(align_in));
    e(kTgtCna,  0x1028, 1u);
    e(kTgtCna,  0x102c, static_cast<uint32_t>(M));
    e(kTgtCna,  0x1030, static_cast<uint32_t>(align_in * align_out));
    e(kTgtCna,  0x1034, static_cast<uint32_t>(align_in));
    e(kTgtCna,  0x1038, 0x01010000u | static_cast<uint32_t>(align_out));
    e(kTgtCna,  0x1040, static_cast<uint32_t>(((kCbufBanks - data_banks) << 4) | data_banks));
    e(kTgtCna,  0x1044, static_cast<uint32_t>((align_in + 63) / 64));
    e(kTgtCna,  0x104c, 0x0bu);
    e(kTgtCna,  0x1050, 0x10000u);
    e(kTgtCna,  0x1054, 0x10000u);
    e(kTgtCna,  0x1058, 0x10000u);
    e(kTgtCna,  0x105c, 0x10000u);
    e(kTgtCna,  0x1070, a_addr);
    e(kTgtCna,  0x1078, 0x000f000fu);
    e(kTgtCna,  0x107c, static_cast<uint32_t>(line_stride));
    e(kTgtCna,  0x1080, 0u);
    e(kTgtCna,  0x1084, 0x10000u | static_cast<uint32_t>(M));
    e(kTgtCna,  0x1088, static_cast<uint32_t>(align_in));
    e(kTgtCna,  0x1110, b_addr);
    e(kTgtCore, 0x3010, 1u);
    e(kTgtCore, 0x3014, static_cast<uint32_t>(M - 1) << 16);
    e(kTgtCore, 0x3018, static_cast<uint32_t>(align_out - 1));
    e(kTgtCore, 0x3030, 0u);
    e(kTgtDpu,  0x400c, 0x01e4u);
    e(kTgtDpu,  0x4010, 4u << 29);
    e(kTgtDpu,  0x4020, c_addr);
    e(kTgtDpu,  0x4024, 0x10u);
    e(kTgtDpu,  0x4030, 0u);
    e(kTgtDpu,  0x4034, static_cast<uint32_t>(M - 1));
    e(kTgtDpu,  0x4038, (static_cast<uint32_t>(notch) << 16) | static_cast<uint32_t>(notch));
    e(kTgtDpu,  0x403c, (static_cast<uint32_t>(align_out - 1) << 16) | static_cast<uint32_t>(align_out - 1));
    e(kTgtDpu,  0x4040, 0x53u);
    e(kTgtDpu,  0x4050, 0x7fcu);
    e(kTgtDpu,  0x4058, static_cast<uint32_t>(align_out - 1));
    e(kTgtDpu,  0x405c, static_cast<uint32_t>(M - 1) << 16);
    e(kTgtDpu,  0x4060, 0x53u);
    e(kTgtDpu,  0x4070, 0x383u);
    e(kTgtDpu,  0x4084, 1u);
    e(kTgtDpu,  0x40c0, 0x80u);

    regcfg_amount = n;
    e(0x0001u,     0x0000, 0u);
    e(kTgtPcReg,   0x0014, 0u);
    e(kTgtVersion, 0x0000, 0u);
    e(kTgtPc,      0x0008, 0x0du);
    return n;
}

static int encode_bf16_regcmd(int M, int K, int N,
                              uint32_t a_addr, uint32_t b_addr, uint32_t c_addr,
                              uint64_t * out, int & regcfg_amount) noexcept {
    const int align_in  = (K + 31) & ~31;
    const int align_out = (N + 15) & ~15;
    const int row_bytes = align_in * 2;
    const int wb_min    = std::max(2, (64 * align_in + kCbufBankBytes - 1) / kCbufBankBytes);
    int data_banks      = (M * row_bytes + kCbufBankBytes - 1) / kCbufBankBytes;
    if (data_banks > kCbufBanks - wb_min) data_banks = kCbufBanks - wb_min;
    if (data_banks < 1) data_banks = 1;
    const int notch = align_out / 4 - 1;
    const uint32_t prec = 3u;

    int n = 0;
    auto e = [&](uint32_t t, uint32_t r, uint32_t v) { out[n++] = make_regword(t, r, v); };
    e(kTgtDpu,  0x4004, 0x0eu);
    e(kTgtCna,  0x100c, (1u << 29) | (prec << 7) | (prec << 4));
    e(kTgtCna,  0x1010, static_cast<uint32_t>(M + 1) << 4);
    e(kTgtCna,  0x1014, 0x09u);
    e(kTgtCna,  0x1020, 0x10000u | static_cast<uint32_t>(M));
    e(kTgtCna,  0x1024, (static_cast<uint32_t>(align_in - 1) << 16) | static_cast<uint32_t>(align_in));
    e(kTgtCna,  0x1028, 1u);
    e(kTgtCna,  0x102c, static_cast<uint32_t>(M));
    e(kTgtCna,  0x1030, static_cast<uint32_t>(row_bytes * align_out));
    e(kTgtCna,  0x1034, static_cast<uint32_t>(row_bytes));
    e(kTgtCna,  0x1038, 0x01010000u | static_cast<uint32_t>(align_out));
    e(kTgtCna,  0x1040, static_cast<uint32_t>(((kCbufBanks - data_banks) << 4) | data_banks));
    e(kTgtCna,  0x1044, static_cast<uint32_t>(align_in / 32));
    e(kTgtCna,  0x104c, 0x0bu);
    e(kTgtCna,  0x1050, 0x10000u);
    e(kTgtCna,  0x1054, 0x10000u);
    e(kTgtCna,  0x1058, 0x10000u);
    e(kTgtCna,  0x105c, 0x10000u);
    e(kTgtCna,  0x1070, a_addr);
    e(kTgtCna,  0x1078, 0x000f000fu);
    e(kTgtCna,  0x107c, static_cast<uint32_t>(align_in / 8));
    e(kTgtCna,  0x1080, 0u);
    e(kTgtCna,  0x1084, 0x10000u | static_cast<uint32_t>(M));
    e(kTgtCna,  0x1088, static_cast<uint32_t>(align_in));
    e(kTgtCna,  0x1110, b_addr);
    e(kTgtCore, 0x3010, (prec << 8) | 1u);
    e(kTgtCore, 0x3014, static_cast<uint32_t>(M - 1) << 16);
    e(kTgtCore, 0x3018, static_cast<uint32_t>(align_out - 1));
    e(kTgtCore, 0x3030, 0u);
    e(kTgtDpu,  0x400c, 0x01e4u);
    e(kTgtDpu,  0x4010, (5u << 29) | (prec << 26) | prec);
    e(kTgtDpu,  0x4020, c_addr);
    e(kTgtDpu,  0x4024, 0x10u);
    e(kTgtDpu,  0x4030, 0u);
    e(kTgtDpu,  0x4034, static_cast<uint32_t>(M - 1));
    e(kTgtDpu,  0x4038, (static_cast<uint32_t>(notch) << 16) | static_cast<uint32_t>(notch));
    e(kTgtDpu,  0x403c, (static_cast<uint32_t>(align_out - 1) << 16) | static_cast<uint32_t>(align_out - 1));
    e(kTgtDpu,  0x4040, 0x53u);
    e(kTgtDpu,  0x4050, 0x36eu);
    e(kTgtDpu,  0x4058, static_cast<uint32_t>(align_out - 1));
    e(kTgtDpu,  0x405c, static_cast<uint32_t>(M - 1) << 16);
    e(kTgtDpu,  0x4060, 0x53u);
    e(kTgtDpu,  0x4070, 0x383u);
    e(kTgtDpu,  0x4078, 1u);
    e(kTgtDpu,  0x4084, 1u);
    e(kTgtDpu,  0x40c0, 0x40u);

    regcfg_amount = n;
    e(0x0001u,     0x0000, 0u);
    e(kTgtPcReg,   0x0014, 0u);
    e(kTgtVersion, 0x0000, 0u);
    e(kTgtPc,      0x0008, 0x0du);
    return n;
}

static uint64_t hash_weight_content(const CpuTensor & W) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const uint8_t * p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    const auto * base = static_cast<const uint8_t *>(W.ptr);
    if (!base || W.nbytes == 0) return h;
    const size_t n = std::min<size_t>(32, W.nbytes);
    mix(base, n);
    if (W.nbytes > 64) mix(base + (W.nbytes / 2 - 16), 32);
    if (W.nbytes > 32) mix(base + (W.nbytes - 32), 32);
    return h;
}

struct WeightKey {
    const void * ptr;
    const void * ptr2; // non-null for fused [W_gate; W_up] pairs!
    int          rows;
    int          cols;
    DType        dtype;
    bool         use_bf16;
    bool         use_fwht;
    uint64_t     fp;
    bool operator==(const WeightKey & o) const noexcept {
        return ptr == o.ptr && ptr2 == o.ptr2 && rows == o.rows && cols == o.cols &&
               dtype == o.dtype && use_bf16 == o.use_bf16 &&
               use_fwht == o.use_fwht && fp == o.fp;
    }
};

struct WeightKeyHash {
    size_t operator()(const WeightKey & k) const noexcept {
        uint64_t h = reinterpret_cast<uintptr_t>(k.ptr) ^ (reinterpret_cast<uintptr_t>(k.ptr2) * 0x9e3779b97f4a7c15ULL) ^ k.fp;
        h ^= (static_cast<uint64_t>(k.rows) << 32) ^ static_cast<uint64_t>(k.cols);
        h ^= static_cast<uint64_t>(k.dtype) * 0xbf58476d1ce4e5b9ULL;
        if (k.use_bf16) h ^= 0x55555555ULL;
        if (k.use_fwht) h ^= 0xAAAAAAAAULL;
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct CachedWeight {
    WeightKey          key;
    int                K        = 0;
    int                N        = 0;
    int                Kt       = 0;
    int                ncores   = 1;
    int                ns[3]    = {0, 0, 0};
    int                domain   = 0;
    bool               use_bf16 = false;
    bool               use_fwht = false;
    bool               is_pair  = false; // if true: each core c holds [gate(fs[c]) | up(fs[c])] where ns[c] = 2*fs[c]
    NpuBo              boB[3];
    std::vector<float> b_scales; // [N], already divided by 256 if use_fwht; for pair: per-core [g_sc | u_sc]
    size_t             total_bo_bytes = 0;
};

struct DomainScratch {
    bool   inited = false;
    bool   sealed = false; // set true if kernel IOVA cap hit on this domain
    int    domain = 0;
    NpuBo  boA;
    NpuBo  boC[3];
    NpuBo  boReg;
    NpuBo  boTk;
    size_t used_weight_bytes = 0;
};

} // namespace

struct RknpuEngine::Impl {
    int            fd              = -1;
    bool           avail             = false;
    bool           multi_domain_ok   = false;
    bool           fwht_enabled      = true;
    bool           attn_enabled      = true;
    bool           attn_int8_qk      = true;
    bool           head_proj_enabled = true;
    bool           stats_on_exit     = false;
    RknpuPrec      prec_mode         = RknpuPrec::Auto;
    int            min_m             = 16;
    size_t         budget_bytes      = 0;
    int            active_domain     = 0;
    bool           degraded          = false;
    int            fail_streak       = 0;

    mutable std::mutex mu;
    DomainScratch domains[kMaxDomains];
    // Dedicated tiny reusable BOs on Domain 0 for NPU BF16 Flash-Attention K/V tiles
    NpuBo boAttK[3];
    NpuBo boAttV[3];

    using LruList = std::list<CachedWeight>;
    LruList lru;
    std::unordered_map<WeightKey, LruList::iterator, WeightKeyHash> cache;
    size_t resident_bytes = 0;

    // Reusable host scratch buffers (protected by `mu`)
    std::vector<int8_t>   a_i8_host;
    std::vector<uint16_t> a_bf16_host;
    std::vector<float>    a_scales;
    std::vector<int32_t>  c_i32_accum;
    std::vector<uint16_t> att_q_bf16;
    std::vector<int8_t>   att_q_i8;
    std::vector<float>    att_q_scales;
    std::vector<float>    att_k_scales;
    std::vector<uint16_t> att_v_tile;
    std::vector<float>    att_v_f32;
    std::vector<float>    att_v_scales;
    std::vector<float>    att_p_scales;
    std::vector<float>    att_out_tile;
    std::vector<float>    att_m_i;
    std::vector<float>    att_l_i;

    RknpuStats st;

    Impl() {
        const char * env_npu = std::getenv("ROOKERY_NPU");
        if (env_npu && (std::strcmp(env_npu, "0") == 0 || std::strcmp(env_npu, "off") == 0 || std::strcmp(env_npu, "false") == 0)) {
            return;
        }
        const char * env_prec = std::getenv("ROOKERY_NPU_PREC");
        if (env_prec) {
            if (std::strcmp(env_prec, "bf16") == 0 || std::strcmp(env_prec, "fp16") == 0) prec_mode = RknpuPrec::Bf16;
            else if (std::strcmp(env_prec, "int8") == 0) prec_mode = RknpuPrec::Int8;
        }
        if (const char * env_fwht = std::getenv("ROOKERY_NPU_FWHT")) {
            fwht_enabled = (std::atoi(env_fwht) != 0);
        }
        if (const char * env_attn = std::getenv("ROOKERY_NPU_ATTN")) {
            attn_enabled = (std::atoi(env_attn) != 0);
        }
        if (const char * env_qk8 = std::getenv("ROOKERY_NPU_ATTN_INT8_QK")) {
            attn_int8_qk = (std::atoi(env_qk8) != 0);
        }
        if (const char * env_hp = std::getenv("ROOKERY_NPU_HEAD_PROJ")) {
            head_proj_enabled = (std::atoi(env_hp) != 0);
        }
        if (const char * env_minm = std::getenv("ROOKERY_NPU_MIN_M")) {
            min_m = std::max(4, std::atoi(env_minm));
        }
        if (const char * env_stats = std::getenv("ROOKERY_NPU_STATS")) {
            stats_on_exit = (std::atoi(env_stats) != 0);
        }

        int drv_maj = 0, drv_min = 0, drv_pat = 0;
        for (int i = 128; i < 136; ++i) {
            char path[64];
            std::snprintf(path, sizeof(path), "/dev/dri/renderD%d", i);
            int f = open(path, O_RDWR | O_CLOEXEC);
            if (f < 0) continue;
            char name[32]{}, date[32]{}, desc[64]{};
            RknpuDrmVersion v{};
            v.name_len = sizeof(name); v.name = name;
            v.date_len = sizeof(date); v.date = date;
            v.desc_len = sizeof(desc); v.desc = desc;
            if (ioctl(f, RKNPU_DRM_IOCTL_VERSION, &v) == 0 && std::strcmp(name, "rknpu") == 0) {
                fd      = f;
                drv_maj = v.version_major;
                drv_min = v.version_minor;
                drv_pat = v.version_patchlevel;
                break;
            }
            close(f);
        }
        if (fd < 0) return;

        RknpuAction act{RKNPU_SET_IOMMU_DOMAIN_ID, 1};
        if (ioctl(fd, RKNPU_IOCTL_ACTION, &act) == 0) {
            multi_domain_ok = true;
            RknpuAction act0{RKNPU_SET_IOMMU_DOMAIN_ID, 0};
            (void) ioctl(fd, RKNPU_IOCTL_ACTION, &act0);
        }
        active_domain = 0;

        const char * env_mb = std::getenv("ROOKERY_NPU_CACHE_MB");
        if (env_mb && std::atoi(env_mb) > 0) {
            budget_bytes = static_cast<size_t>(std::atoi(env_mb)) * 1024ULL * 1024ULL;
        } else {
            const size_t avail_ram = query_mem_available_bytes();
            const size_t reserve   = 3072ULL * 1024ULL * 1024ULL;
            const size_t max_cap   = multi_domain_ok ? (6144ULL * 1024ULL * 1024ULL) : kMaxDomainBytes;
            if (avail_ram > reserve + 512ULL * 1024ULL * 1024ULL) {
                budget_bytes = std::min(avail_ram - reserve, max_cap);
            } else {
                budget_bytes = std::min<size_t>(1024ULL * 1024ULL * 1024ULL, max_cap);
            }
        }

        if (!init_domain_scratch(0)) {
            close(fd);
            fd = -1;
            return;
        }

        avail = true;
        st.budget_bytes   = budget_bytes;
        st.active_domains = 1;
        std::printf("[rknpu] RK3588 NPU active (rknpu %d.%d.%d, 3 cores, prec=%s%s, min_M=%d, cache_budget=%.1f GiB, iommu_domains=%s)\n",
                    drv_maj, drv_min, drv_pat,
                    (prec_mode == RknpuPrec::Bf16) ? "bf16" : "int8",
                    (prec_mode != RknpuPrec::Bf16 && fwht_enabled) ? "+fwht256" : "",
                    min_m,
                    static_cast<double>(budget_bytes) / (1024.0 * 1024.0 * 1024.0),
                    multi_domain_ok ? "multi" : "single");
        std::fflush(stdout);
    }

    ~Impl() {
        if (stats_on_exit && avail && st.calls > 0) {
            print_stats_unlocked();
        }
        clear_cache_unlocked();
        for (int c = 0; c < 3; ++c) {
            bo_destroy(fd, boAttK[c]);
            bo_destroy(fd, boAttV[c]);
        }
        for (int d = 0; d < kMaxDomains; ++d) {
            free_domain_scratch(d);
        }
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

    bool set_domain(int dom) {
        if (dom == active_domain) return true;
        if (!multi_domain_ok || dom < 0 || dom >= kMaxDomains) return false;
        RknpuAction act{RKNPU_SET_IOMMU_DOMAIN_ID, static_cast<uint32_t>(dom)};
        if (ioctl(fd, RKNPU_IOCTL_ACTION, &act) != 0) return false;
        active_domain = dom;
        return true;
    }

    bool init_domain_scratch(int dom) {
        if (dom < 0 || dom >= kMaxDomains) return false;
        auto & ds = domains[dom];
        if (ds.inited) return true;
        if (!set_domain(dom)) return false;
        ds.domain = dom;
        const uint32_t df = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
        const uint32_t tf = df | RKNPU_MEM_KERNEL_MAPPING;
        if (!bo_create(fd, 8192, df, dom, ds.boReg)) return false;
        if (!bo_create(fd, 4096, tf, dom, ds.boTk)) {
            bo_destroy(fd, ds.boReg);
            return false;
        }
        ds.inited = true;
        int n_dom = 0;
        for (int i = 0; i < kMaxDomains; ++i) if (domains[i].inited) ++n_dom;
        st.active_domains = n_dom;
        return true;
    }

    void free_domain_scratch(int dom) {
        auto & ds = domains[dom];
        if (!ds.inited) return;
        bo_destroy(fd, ds.boA);
        for (int c = 0; c < 3; ++c) bo_destroy(fd, ds.boC[c]);
        bo_destroy(fd, ds.boReg);
        bo_destroy(fd, ds.boTk);
        ds.inited = false;
        ds.sealed = false;
        ds.used_weight_bytes = 0;
    }

    bool ensure_scratch_sizes(int dom, size_t a_bytes, const size_t c_bytes[3], int ncores) {
        if (!init_domain_scratch(dom)) return false;
        if (!set_domain(dom)) return false;
        auto & ds = domains[dom];
        const uint32_t df = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
        if (ds.boA.size < a_bytes) {
            bo_destroy(fd, ds.boA);
            size_t alloc_sz = std::max<size_t>(a_bytes, 2ULL * 1024ULL * 1024ULL);
            if (!bo_create(fd, alloc_sz, df, dom, ds.boA)) return false;
        }
        for (int c = 0; c < ncores; ++c) {
            if (ds.boC[c].size < c_bytes[c]) {
                bo_destroy(fd, ds.boC[c]);
                size_t alloc_sz = std::max<size_t>(c_bytes[c], 4ULL * 1024ULL * 1024ULL);
                if (!bo_create(fd, alloc_sz, df, dom, ds.boC[c])) return false;
            }
        }
        return true;
    }

    bool ensure_attn_bos(const size_t k_bytes[3], int nk_cores, const size_t v_bytes[3], int nv_cores) {
        if (!init_domain_scratch(0)) return false;
        if (!set_domain(0)) return false;
        const uint32_t df = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
        for (int c = 0; c < nk_cores; ++c) {
            if (boAttK[c].size < k_bytes[c]) {
                bo_destroy(fd, boAttK[c]);
                size_t alloc_sz = std::max<size_t>(k_bytes[c], 512ULL * 1024ULL);
                if (!bo_create(fd, alloc_sz, df, 0, boAttK[c])) return false;
            }
        }
        for (int c = 0; c < nv_cores; ++c) {
            if (boAttV[c].size < v_bytes[c]) {
                bo_destroy(fd, boAttV[c]);
                size_t alloc_sz = std::max<size_t>(v_bytes[c], 512ULL * 1024ULL);
                if (!bo_create(fd, alloc_sz, df, 0, boAttV[c])) return false;
            }
        }
        return true;
    }

    static void split_n_bf16(int N, int & ncores, int ns[3]) noexcept {
        if (N >= 48 && ((N & 15) == 0)) {
            int n0 = (((N + 2) / 3 + 15) & ~15);
            int rem = N - n0;
            int n1 = (((rem + 1) / 2 + 15) & ~15);
            int n2 = N - n0 - n1;
            if (n2 >= 16 && (n2 & 15) == 0 && n0 <= 8192) {
                ncores = 3;
                ns[0] = n0; ns[1] = n1; ns[2] = n2;
                return;
            }
        }
        ncores = 1;
        ns[0] = N; ns[1] = 0; ns[2] = 0;
    }

    static void split_n_int8(int N, int & ncores, int ns[3]) noexcept {
        if (N >= 96 && ((N & 31) == 0)) {
            int n0 = (((N + 2) / 3 + 31) & ~31);
            int rem = N - n0;
            int n1 = (((rem + 1) / 2 + 31) & ~31);
            int n2 = N - n0 - n1;
            if (n2 >= 32 && (n2 & 31) == 0 && n0 <= 8192) {
                ncores = 3;
                ns[0] = n0; ns[1] = n1; ns[2] = n2;
                return;
            }
        }
        ncores = 1;
        ns[0] = N; ns[1] = 0; ns[2] = 0;
    }

    bool run_npu_bf16_raw(int dom, int M, int K, int ncores, const int ns[3], const NpuBo boB[3],
                          const uint64_t * b_off = nullptr) {
        if (!set_domain(dom)) return false;
        const int max_m = std::min(max_mt_bf16(K), 512);
        const int n_mt  = (M + max_m - 1) / max_m;
        const int Mt    = (M + n_mt - 1) / n_mt;

        auto & ds = domains[dom];
        const auto ts0 = std::chrono::steady_clock::now();
        for (int m0 = 0; m0 < M; m0 += Mt) {
            const int mc = std::min(Mt, M - m0);
            auto * regs = static_cast<uint64_t *>(ds.boReg.cpu);
            auto * tk   = static_cast<RknpuTask *>(ds.boTk.cpu);
            std::memset(regs, 0, static_cast<size_t>(ncores) * 64 * sizeof(uint64_t));
            std::memset(tk,   0, 4096);

            const uint32_t a_addr = static_cast<uint32_t>(ds.boA.dma_addr + static_cast<uint64_t>(m0) * K * 2ULL);
            for (int c = 0; c < ncores; ++c) {
                int regcfg = 0;
                const uint32_t b_addr = static_cast<uint32_t>(boB[c].dma_addr + (b_off ? b_off[c] : 0ULL));
                const uint32_t c_addr = static_cast<uint32_t>(ds.boC[c].dma_addr + static_cast<uint64_t>(m0) * ns[c] * 4ULL);
                encode_bf16_regcmd(mc, K, ns[c], a_addr, b_addr, c_addr, regs + c * 64, regcfg);

                tk[c].enable_mask   = 0xdu;
                tk[c].int_mask      = 0x300u;
                tk[c].int_clear     = 0x1ffffu;
                tk[c].int_status    = 0x100u;
                tk[c].regcfg_amount = static_cast<uint32_t>(regcfg);
                tk[c].regcmd_addr   = ds.boReg.dma_addr + static_cast<uint64_t>(c * 64 * 8);
            }
            bo_sync(fd, ds.boReg, RKNPU_MEM_SYNC_TO_DEVICE, static_cast<uint64_t>(ncores) * 64 * 8);
            bo_sync(fd, ds.boTk,  RKNPU_MEM_SYNC_TO_DEVICE, 4096);

            RknpuSubmit s{};
            s.flags           = RKNPU_JOB_PC | RKNPU_JOB_PINGPONG;
            s.timeout         = 5000;
            s.task_obj_addr   = ds.boTk.obj_addr;
            s.iommu_domain_id = static_cast<uint32_t>(dom);
            s.task_base_addr  = 0;
            s.task_number     = static_cast<uint32_t>(ncores);
            s.fence_fd        = -1;
            if (ncores == 3) {
                s.core_mask = RKNPU_CORE_ALL;
                for (int c = 0; c < 3; ++c) s.subcore_task[c + 2] = {static_cast<uint32_t>(c), 1u};
            } else {
                s.core_mask = RKNPU_CORE0_MASK;
                s.subcore_task[0] = {0u, 1u};
            }
            if (ioctl(fd, RKNPU_IOCTL_SUBMIT, &s) != 0) {
                std::fprintf(stderr, "[rknpu] submit(bf16_raw %dx%dx%d) failed: %s\n",
                             mc, K, (ncores == 3 ? ns[0] + ns[1] + ns[2] : ns[0]), strerror(errno));
                if (++fail_streak >= 3) degraded = true;
                return false;
            }
        }
        fail_streak = 0;
        for (int c = 0; c < ncores; ++c) {
            bo_sync(fd, ds.boC[c], RKNPU_MEM_SYNC_FROM_DEVICE, static_cast<uint64_t>(M) * ns[c] * 4ULL);
        }
        const int N_tot = (ncores == 3) ? (ns[0] + ns[1] + ns[2]) : ns[0];
        st.submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        st.calls     += 1;
        st.total_ops += 2ULL * static_cast<uint64_t>(M) * static_cast<uint64_t>(K) * static_cast<uint64_t>(N_tot);
        return true;
    }

    bool run_npu_int8_raw(int dom, int M, int K, int ncores, const int ns[3], const NpuBo boB[3],
                          const uint64_t * b_off = nullptr) {
        if (!set_domain(dom)) return false;
        const int max_m = std::min(max_mt_int8(K), 512);
        const int n_mt  = (M + max_m - 1) / max_m;
        const int Mt    = (M + n_mt - 1) / n_mt;

        auto & ds = domains[dom];
        const auto ts0 = std::chrono::steady_clock::now();
        for (int m0 = 0; m0 < M; m0 += Mt) {
            const int mc = std::min(Mt, M - m0);
            auto * regs = static_cast<uint64_t *>(ds.boReg.cpu);
            auto * tk   = static_cast<RknpuTask *>(ds.boTk.cpu);
            std::memset(regs, 0, static_cast<size_t>(ncores) * 64 * sizeof(uint64_t));
            std::memset(tk,   0, 4096);

            const uint32_t a_addr = static_cast<uint32_t>(ds.boA.dma_addr + static_cast<uint64_t>(m0) * K);
            for (int c = 0; c < ncores; ++c) {
                int regcfg = 0;
                const uint32_t b_addr = static_cast<uint32_t>(boB[c].dma_addr + (b_off ? b_off[c] : 0ULL));
                const uint32_t c_addr = static_cast<uint32_t>(ds.boC[c].dma_addr + static_cast<uint64_t>(m0) * ns[c] * 4ULL);
                encode_int8_regcmd(mc, K, ns[c], a_addr, b_addr, c_addr, regs + c * 64, regcfg);

                tk[c].enable_mask   = 0xdu;
                tk[c].int_mask      = 0x300u;
                tk[c].int_clear     = 0x1ffffu;
                tk[c].int_status    = 0x100u;
                tk[c].regcfg_amount = static_cast<uint32_t>(regcfg);
                tk[c].regcmd_addr   = ds.boReg.dma_addr + static_cast<uint64_t>(c * 64 * 8);
            }
            bo_sync(fd, ds.boReg, RKNPU_MEM_SYNC_TO_DEVICE, static_cast<uint64_t>(ncores) * 64 * 8);
            bo_sync(fd, ds.boTk,  RKNPU_MEM_SYNC_TO_DEVICE, 4096);

            RknpuSubmit s{};
            s.flags           = RKNPU_JOB_PC | RKNPU_JOB_PINGPONG;
            s.timeout         = 5000;
            s.task_obj_addr   = ds.boTk.obj_addr;
            s.iommu_domain_id = static_cast<uint32_t>(dom);
            s.task_base_addr  = 0;
            s.task_number     = static_cast<uint32_t>(ncores);
            s.fence_fd        = -1;
            if (ncores == 3) {
                s.core_mask = RKNPU_CORE_ALL;
                for (int c = 0; c < 3; ++c) s.subcore_task[c + 2] = {static_cast<uint32_t>(c), 1u};
            } else {
                s.core_mask = RKNPU_CORE0_MASK;
                s.subcore_task[0] = {0u, 1u};
            }
            if (ioctl(fd, RKNPU_IOCTL_SUBMIT, &s) != 0) {
                std::fprintf(stderr, "[rknpu] submit(int8_raw %dx%dx%d) failed: %s\n",
                             mc, K, (ncores == 3 ? ns[0] + ns[1] + ns[2] : ns[0]), strerror(errno));
                if (++fail_streak >= 3) degraded = true;
                return false;
            }
        }
        fail_streak = 0;
        for (int c = 0; c < ncores; ++c) {
            bo_sync(fd, ds.boC[c], RKNPU_MEM_SYNC_FROM_DEVICE, static_cast<uint64_t>(M) * ns[c] * 4ULL);
        }
        const int N_tot = (ncores == 3) ? (ns[0] + ns[1] + ns[2]) : ns[0];
        st.submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        st.calls     += 1;
        st.total_ops += 2ULL * static_cast<uint64_t>(M) * static_cast<uint64_t>(K) * static_cast<uint64_t>(N_tot);
        return true;
    }

    void clear_cache_unlocked() {
        for (auto & entry : lru) {
            for (int c = 0; c < 3; ++c) bo_destroy(fd, entry.boB[c]);
        }
        lru.clear();
        cache.clear();
        resident_bytes = 0;
        for (int d = 0; d < kMaxDomains; ++d) {
            domains[d].used_weight_bytes = 0;
            domains[d].sealed = false;
        }
    }

    void evict_until_fits(size_t need_bytes) {
        while (!lru.empty() && resident_bytes + need_bytes > budget_bytes) {
            auto & victim = lru.back();
            cache.erase(victim.key);
            for (int c = 0; c < 3; ++c) bo_destroy(fd, victim.boB[c]);
            resident_bytes -= victim.total_bo_bytes;
            domains[victim.domain].used_weight_bytes -= victim.total_bo_bytes;
            domains[victim.domain].sealed = false;
            lru.pop_back();
            ++st.cache_evicts;
        }
    }

    // Allocate weight BOs across domains with automatic failover if a domain hits its IOVA ceiling!
    int alloc_weight_bos(size_t need_bytes, const int ns[3], int ncores, int K, size_t elem_b, NpuBo out_bo[3]) {
        const int max_d = multi_domain_ok ? kMaxDomains : 1;
        const uint32_t df = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
        for (int attempt = 0; attempt < 2; ++attempt) {
            for (int d = 0; d < max_d; ++d) {
                if (domains[d].sealed) continue;
                if (domains[d].used_weight_bytes + need_bytes > kMaxDomainBytes) continue;
                if (!init_domain_scratch(d) || !set_domain(d)) continue;

                bool ok = true;
                for (int c = 0; c < ncores; ++c) {
                    const size_t b_sz = static_cast<size_t>(ns[c]) * static_cast<size_t>(K) * elem_b;
                    if (!bo_create(fd, b_sz, df, d, out_bo[c])) {
                        for (int j = 0; j < c; ++j) bo_destroy(fd, out_bo[j]);
                        ok = false;
                        break;
                    }
                }
                if (ok) return d;
                // Mark domain sealed so we immediately spill into domain d+1!
                domains[d].sealed = true;
            }
            // If all domains full, evict LRU entries and retry once
            if (attempt == 0 && !lru.empty()) {
                size_t freed = 0;
                while (!lru.empty() && freed < need_bytes * 2) {
                    auto & victim = lru.back();
                    cache.erase(victim.key);
                    for (int c = 0; c < 3; ++c) bo_destroy(fd, victim.boB[c]);
                    resident_bytes -= victim.total_bo_bytes;
                    domains[victim.domain].used_weight_bytes -= victim.total_bo_bytes;
                    domains[victim.domain].sealed = false;
                    freed += victim.total_bo_bytes;
                    lru.pop_back();
                    ++st.cache_evicts;
                }
            }
        }
        return -1;
    }

    bool decide_bf16(const CpuTensor & W) const noexcept {
        if (prec_mode == RknpuPrec::Bf16) return true;
        if (prec_mode == RknpuPrec::Int8) return false;
        const int N = static_cast<int>(W.ne[1]);
        if ((N & 31) != 0) return true;
        if (W.dtype == DType::BF16 || W.dtype == DType::F16) return true;
        if (W.dtype == DType::F32 && N <= 512) return true;
        return false;
    }

    CachedWeight * get_or_pack_weight(ThreadPool * pool, const CpuTensor & W, bool use_bf16, bool use_fwht) {
        const int K = static_cast<int>(W.ne[0]);
        const int N = static_cast<int>(W.ne[1]);
        WeightKey key{W.ptr, nullptr, N, K, W.dtype, use_bf16, use_fwht, hash_weight_content(W)};
        auto it = cache.find(key);
        if (it != cache.end()) {
            ++st.cache_hits;
            lru.splice(lru.begin(), lru, it->second);
            return &(*it->second);
        }
        ++st.cache_misses;

        const auto t0 = std::chrono::steady_clock::now();
        const int align_n = use_bf16 ? 16 : 32;
        const int N_pad   = (N + align_n - 1) & ~(align_n - 1);
        int n_per = ((N_pad / 3 + align_n - 1) / align_n) * align_n;
        int ns[3] = {n_per, n_per, N_pad - 2 * n_per};
        int ncores = 3;
        if (ns[2] <= 0 || (ns[2] % align_n) != 0 || ns[0] > 8192 || ns[2] > 8192) {
            if (N_pad <= 8192 && (N_pad % align_n) == 0) {
                ncores = 1;
                ns[0] = N_pad; ns[1] = 0; ns[2] = 0;
            } else {
                return nullptr;
            }
        }

        const size_t elem_b = use_bf16 ? 2ULL : 1ULL;
        const size_t need_bytes = static_cast<size_t>(N_pad) * static_cast<size_t>(K) * elem_b;
        if (need_bytes > budget_bytes || need_bytes > kMaxDomainBytes) return nullptr;
        evict_until_fits(need_bytes);

        CachedWeight entry;
        const int dom = alloc_weight_bos(need_bytes, ns, ncores, K, elem_b, entry.boB);
        if (dom < 0) return nullptr;
        if (N_pad > N) {
            for (int c = 0; c < ncores; ++c) {
                std::memset(entry.boB[c].cpu, 0, static_cast<size_t>(ns[c]) * K * elem_b);
            }
        }

        entry.key      = key;
        entry.K        = K;
        entry.N        = N;
        entry.Kt       = use_bf16 ? choose_kt_bf16(K) : choose_kt_int8(K);
        entry.ncores   = ncores;
        entry.ns[0]    = ns[0]; entry.ns[1] = ns[1]; entry.ns[2] = ns[2];
        entry.domain   = dom;
        entry.use_bf16 = use_bf16;
        entry.use_fwht = use_fwht;
        entry.is_pair  = false;
        size_t alloc_tot = 0;
        for (int c = 0; c < ncores; ++c) alloc_tot += entry.boB[c].size;
        entry.total_bo_bytes = alloc_tot;
        if (!use_bf16) entry.b_scales.resize(static_cast<size_t>(N));

        const auto tr = dtype_traits(W.dtype);
        const size_t row_bytes = (static_cast<size_t>(K) / tr.block_elems) * tr.block_bytes;
        const auto * raw_base  = static_cast<const uint8_t *>(W.ptr);
        const int Kt = entry.Kt;
        const float fwht_div = use_fwht ? (1.0f / 256.0f) : 1.0f;
        const int core_n_off[3] = {0, ns[0], ns[0] + ns[1]};

        run_parallel_work(pool, N, 64, [&](int r0, int r1) {
            std::vector<float>    row_f32(static_cast<size_t>(K));
            std::vector<int8_t>   row_i8(use_bf16 ? 0 : static_cast<size_t>(K));
            std::vector<uint16_t> row_bf16(use_bf16 ? static_cast<size_t>(K) : 0);

            for (int r = r0; r < r1; ++r) {
                const uint8_t * rp = raw_base + static_cast<size_t>(r) * row_bytes;
                int core = 0, ln = r;
                if (ncores == 3) {
                    if (r >= core_n_off[2])      { core = 2; ln = r - core_n_off[2]; }
                    else if (r >= core_n_off[1]) { core = 1; ln = r - core_n_off[1]; }
                }
                const int nc = ns[core];

                if (use_bf16) {
                    if (W.dtype == DType::BF16) {
                        std::memcpy(row_bf16.data(), rp, static_cast<size_t>(K) * 2);
                    } else {
                        dequant_row_fast_neon(W.dtype, rp, K, row_f32.data());
                        f32_to_bf16_row_neon(row_f32.data(), row_bf16.data(), K);
                    }
                    auto * dst_base = static_cast<uint16_t *>(entry.boB[core].cpu);
                    size_t kt_off = 0;
                    const int ng = ln >> 4, ni = ln & 15;
                    for (int k0 = 0; k0 < K; k0 += Kt) {
                        const int kc = std::min(Kt, K - k0);
                        const int k_grps = kc >> 5;
                        uint16_t * slice = dst_base + kt_off;
                        for (int kg = 0; kg < k_grps; ++kg) {
                            const size_t idx = ((static_cast<size_t>(ng) * k_grps + kg) * 16 + ni) * 32;
                            std::memcpy(slice + idx, row_bf16.data() + k0 + kg * 32, 64);
                        }
                        kt_off += static_cast<size_t>(nc) * static_cast<size_t>(kc);
                    }
                } else {
                    dequant_row_fast_neon(W.dtype, rp, K, row_f32.data());
                    if (use_fwht) fwht256_row_neon(row_f32.data(), K);
                    const float sc = quantize_row_i8_neon(row_f32.data(), row_i8.data(), K);
                    entry.b_scales[r] = sc * fwht_div;

                    auto * dst_base = static_cast<int8_t *>(entry.boB[core].cpu);
                    size_t kt_off = 0;
                    const int ng = ln >> 5, ni = ln & 31;
                    for (int k0 = 0; k0 < K; k0 += Kt) {
                        const int kc = std::min(Kt, K - k0);
                        const int k_grps = kc >> 5;
                        int8_t * slice = dst_base + kt_off;
                        for (int kg = 0; kg < k_grps; ++kg) {
                            const size_t idx = ((static_cast<size_t>(ng) * k_grps + kg) * 32 + ni) * 32;
                            std::memcpy(slice + idx, row_i8.data() + k0 + kg * 32, 32);
                        }
                        kt_off += static_cast<size_t>(nc) * static_cast<size_t>(kc);
                    }
                }
            }
        });

        for (int c = 0; c < ncores; ++c) {
            bo_sync(fd, entry.boB[c], RKNPU_MEM_SYNC_TO_DEVICE);
        }

        lru.push_front(std::move(entry));
        cache[key] = lru.begin();
        resident_bytes += alloc_tot;
        domains[dom].used_weight_bytes += alloc_tot;

        st.pack_w_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.resident_bytes = resident_bytes;
        return &(*lru.begin());
    }

    // Pack fused [W_gate; W_up] per-core interleaved: each core c gets [gate(fs[c]) | up(fs[c])], ns[c] = 2*fs[c]
    CachedWeight * get_or_pack_pair(ThreadPool * pool, const CpuTensor & Wg, const CpuTensor & Wu, bool use_bf16, bool use_fwht) {
        const int K = static_cast<int>(Wg.ne[0]);
        const int F = static_cast<int>(Wg.ne[1]);
        const int N = 2 * F;
        const uint64_t fp = hash_weight_content(Wg) ^ (hash_weight_content(Wu) * 0x9e3779b97f4a7c15ULL);
        WeightKey key{Wg.ptr, Wu.ptr, N, K, Wg.dtype, use_bf16, use_fwht, fp};
        auto it = cache.find(key);
        if (it != cache.end()) {
            ++st.cache_hits;
            lru.splice(lru.begin(), lru, it->second);
            return &(*it->second);
        }
        ++st.cache_misses;

        const auto t0 = std::chrono::steady_clock::now();
        const int align_f = use_bf16 ? 16 : 32;
        int f_per = ((F / 3 + align_f - 1) / align_f) * align_f;
        int fs[3] = {f_per, f_per, F - 2 * f_per};
        int ncores = 3;
        if (fs[2] <= 0 || (fs[2] % align_f) != 0 || 2 * fs[0] > 8192 || 2 * fs[2] > 8192) {
            if (N <= 8192 && (F % align_f) == 0) {
                ncores = 1;
                fs[0] = F; fs[1] = 0; fs[2] = 0;
            } else {
                return nullptr;
            }
        }
        const int ns[3] = {2 * fs[0], 2 * fs[1], 2 * fs[2]};

        const size_t elem_b = use_bf16 ? 2ULL : 1ULL;
        const size_t need_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * elem_b;
        if (need_bytes > budget_bytes || need_bytes > kMaxDomainBytes) return nullptr;
        evict_until_fits(need_bytes);

        CachedWeight entry;
        const int dom = alloc_weight_bos(need_bytes, ns, ncores, K, elem_b, entry.boB);
        if (dom < 0) return nullptr;

        entry.key      = key;
        entry.K        = K;
        entry.N        = N;
        entry.Kt       = use_bf16 ? choose_kt_bf16(K) : choose_kt_int8(K);
        entry.ncores   = ncores;
        entry.ns[0]    = ns[0]; entry.ns[1] = ns[1]; entry.ns[2] = ns[2];
        entry.domain   = dom;
        entry.use_bf16 = use_bf16;
        entry.use_fwht = use_fwht;
        entry.is_pair  = true;
        size_t alloc_tot = 0;
        for (int c = 0; c < ncores; ++c) alloc_tot += entry.boB[c].size;
        entry.total_bo_bytes = alloc_tot;
        if (!use_bf16) entry.b_scales.resize(static_cast<size_t>(N)); // laid out matching boC: core0 [g|u], core1 [g|u], core2 [g|u]

        const auto tr_g = dtype_traits(Wg.dtype);
        const auto tr_u = dtype_traits(Wu.dtype);
        const size_t g_row_b = (static_cast<size_t>(K) / tr_g.block_elems) * tr_g.block_bytes;
        const size_t u_row_b = (static_cast<size_t>(K) / tr_u.block_elems) * tr_u.block_bytes;
        const auto * g_raw   = static_cast<const uint8_t *>(Wg.ptr);
        const auto * u_raw   = static_cast<const uint8_t *>(Wu.ptr);
        const int Kt = entry.Kt;
        const float fwht_div = use_fwht ? (1.0f / 256.0f) : 1.0f;
        const int core_f_off[3] = {0, fs[0], fs[0] + fs[1]};
        const int core_s_off[3] = {0, ns[0], ns[0] + ns[1]};

        run_parallel_work(pool, F, 64, [&](int f0, int f1) {
            std::vector<float>    row_f32(static_cast<size_t>(K));
            std::vector<int8_t>   row_i8(use_bf16 ? 0 : static_cast<size_t>(K));
            std::vector<uint16_t> row_bf16(use_bf16 ? static_cast<size_t>(K) : 0);

            auto pack_one = [&](int core, int ln, const uint8_t * rp, DType dt, int sc_idx) {
                const int nc = ns[core];
                if (use_bf16) {
                    if (dt == DType::BF16) {
                        std::memcpy(row_bf16.data(), rp, static_cast<size_t>(K) * 2);
                    } else {
                        dequant_row_fast_neon(dt, rp, K, row_f32.data());
                        f32_to_bf16_row_neon(row_f32.data(), row_bf16.data(), K);
                    }
                    auto * dst_base = static_cast<uint16_t *>(entry.boB[core].cpu);
                    size_t kt_off = 0;
                    const int ng = ln >> 4, ni = ln & 15;
                    for (int k0 = 0; k0 < K; k0 += Kt) {
                        const int kc = std::min(Kt, K - k0);
                        const int k_grps = kc >> 5;
                        uint16_t * slice = dst_base + kt_off;
                        for (int kg = 0; kg < k_grps; ++kg) {
                            const size_t idx = ((static_cast<size_t>(ng) * k_grps + kg) * 16 + ni) * 32;
                            std::memcpy(slice + idx, row_bf16.data() + k0 + kg * 32, 64);
                        }
                        kt_off += static_cast<size_t>(nc) * static_cast<size_t>(kc);
                    }
                } else {
                    dequant_row_fast_neon(dt, rp, K, row_f32.data());
                    if (use_fwht) fwht256_row_neon(row_f32.data(), K);
                    const float sc = quantize_row_i8_neon(row_f32.data(), row_i8.data(), K);
                    entry.b_scales[sc_idx] = sc * fwht_div;

                    auto * dst_base = static_cast<int8_t *>(entry.boB[core].cpu);
                    size_t kt_off = 0;
                    const int ng = ln >> 5, ni = ln & 31;
                    for (int k0 = 0; k0 < K; k0 += Kt) {
                        const int kc = std::min(Kt, K - k0);
                        const int k_grps = kc >> 5;
                        int8_t * slice = dst_base + kt_off;
                        for (int kg = 0; kg < k_grps; ++kg) {
                            const size_t idx = ((static_cast<size_t>(ng) * k_grps + kg) * 32 + ni) * 32;
                            std::memcpy(slice + idx, row_i8.data() + k0 + kg * 32, 32);
                        }
                        kt_off += static_cast<size_t>(nc) * static_cast<size_t>(kc);
                    }
                }
            };

            for (int r = f0; r < f1; ++r) {
                int core = 0, lf = r;
                if (ncores == 3) {
                    if (r >= core_f_off[2])      { core = 2; lf = r - core_f_off[2]; }
                    else if (r >= core_f_off[1]) { core = 1; lf = r - core_f_off[1]; }
                }
                const int fc = fs[core];
                pack_one(core, lf,      g_raw + static_cast<size_t>(r) * g_row_b, Wg.dtype, core_s_off[core] + lf);
                pack_one(core, lf + fc, u_raw + static_cast<size_t>(r) * u_row_b, Wu.dtype, core_s_off[core] + lf + fc);
            }
        });

        for (int c = 0; c < ncores; ++c) {
            bo_sync(fd, entry.boB[c], RKNPU_MEM_SYNC_TO_DEVICE);
        }

        lru.push_front(std::move(entry));
        cache[key] = lru.begin();
        resident_bytes += alloc_tot;
        domains[dom].used_weight_bytes += alloc_tot;

        st.pack_w_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.resident_bytes = resident_bytes;
        return &(*lru.begin());
    }

    // Prepare activations X[T, K] either directly into dst_bo_ptr (zero-copy!) or into host buffer
    void prepare_activations_into(ThreadPool * pool, const float * x, int T, int K,
                                  bool use_bf16, bool use_fwht, void * direct_dst) {
        const auto t0 = std::chrono::steady_clock::now();
        if (use_bf16) {
            uint16_t * dst = nullptr;
            if (direct_dst) {
                dst = static_cast<uint16_t *>(direct_dst);
            } else {
                a_bf16_host.resize(static_cast<size_t>(T) * K);
                dst = a_bf16_host.data();
            }
            run_parallel_work(pool, T, 8, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    f32_to_bf16_row_neon(x + static_cast<size_t>(r) * K, dst + static_cast<size_t>(r) * K, K);
                }
            });
        } else {
            int8_t * dst = nullptr;
            if (direct_dst) {
                dst = static_cast<int8_t *>(direct_dst);
            } else {
                a_i8_host.resize(static_cast<size_t>(T) * K);
                dst = a_i8_host.data();
            }
            a_scales.resize(static_cast<size_t>(T));
            float * scs = a_scales.data();
            run_parallel_work(pool, T, 8, [&](int r0, int r1) {
                std::vector<float> tmp(use_fwht ? static_cast<size_t>(K) : 0);
                for (int r = r0; r < r1; ++r) {
                    const float * src = x + static_cast<size_t>(r) * K;
                    if (use_fwht) {
                        std::memcpy(tmp.data(), src, static_cast<size_t>(K) * sizeof(float));
                        fwht256_row_neon(tmp.data(), K);
                        scs[r] = quantize_row_i8_neon(tmp.data(), dst + static_cast<size_t>(r) * K, K);
                    } else {
                        scs[r] = quantize_row_i8_neon(src, dst + static_cast<size_t>(r) * K, K);
                    }
                }
            });
        }
        st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Core NPU single-K-pass runner: executes cw against already-synced ds.boA, leaving raw results in ds.boC[0..ncores-1]!
    bool run_npu_single_k_raw(const CachedWeight & cw, int T) {
        const int K      = cw.K;
        const int ncores = cw.ncores;
        const int dom    = cw.domain;
        const bool bf16  = cw.use_bf16;
        const size_t a_eb = bf16 ? 2ULL : 1ULL;
        const int max_m  = bf16 ? max_mt_bf16(K) : max_mt_int8(K);
        const int n_mt   = (T + max_m - 1) / max_m;
        const int Mt     = (T + n_mt - 1) / n_mt;

        auto & ds = domains[dom];
        const auto ts0 = std::chrono::steady_clock::now();
        for (int m0 = 0; m0 < T; m0 += Mt) {
            const int mc = std::min(Mt, T - m0);
            auto * regs = static_cast<uint64_t *>(ds.boReg.cpu);
            auto * tk   = static_cast<RknpuTask *>(ds.boTk.cpu);
            std::memset(regs, 0, static_cast<size_t>(ncores) * 64 * sizeof(uint64_t));
            std::memset(tk,   0, 4096);

            const uint32_t a_addr = static_cast<uint32_t>(ds.boA.dma_addr + static_cast<uint64_t>(m0) * K * a_eb);
            for (int c = 0; c < ncores; ++c) {
                int regcfg = 0;
                const uint32_t b_addr = static_cast<uint32_t>(cw.boB[c].dma_addr);
                const uint32_t c_addr = static_cast<uint32_t>(ds.boC[c].dma_addr + static_cast<uint64_t>(m0) * cw.ns[c] * 4ULL);
                if (bf16) encode_bf16_regcmd(mc, K, cw.ns[c], a_addr, b_addr, c_addr, regs + c * 64, regcfg);
                else      encode_int8_regcmd(mc, K, cw.ns[c], a_addr, b_addr, c_addr, regs + c * 64, regcfg);

                tk[c].enable_mask   = 0xdu;
                tk[c].int_mask      = 0x300u;
                tk[c].int_clear     = 0x1ffffu;
                tk[c].int_status    = 0x100u;
                tk[c].regcfg_amount = static_cast<uint32_t>(regcfg);
                tk[c].regcmd_addr   = ds.boReg.dma_addr + static_cast<uint64_t>(c * 64 * 8);
            }
            bo_sync(fd, ds.boReg, RKNPU_MEM_SYNC_TO_DEVICE, static_cast<uint64_t>(ncores) * 64 * 8);
            bo_sync(fd, ds.boTk,  RKNPU_MEM_SYNC_TO_DEVICE, 4096);

            RknpuSubmit s{};
            s.flags           = RKNPU_JOB_PC | RKNPU_JOB_PINGPONG;
            s.timeout         = 5000;
            s.task_obj_addr   = ds.boTk.obj_addr;
            s.iommu_domain_id = static_cast<uint32_t>(dom);
            s.task_base_addr  = 0;
            s.task_number     = static_cast<uint32_t>(ncores);
            s.fence_fd        = -1;
            if (ncores == 3) {
                s.core_mask = RKNPU_CORE_ALL;
                for (int c = 0; c < 3; ++c) s.subcore_task[c + 2] = {static_cast<uint32_t>(c), 1u};
            } else {
                s.core_mask = RKNPU_CORE0_MASK;
                s.subcore_task[0] = {0u, 1u};
            }
            if (ioctl(fd, RKNPU_IOCTL_SUBMIT, &s) != 0) {
                std::fprintf(stderr, "[rknpu] submit(%s %dx%dx%d) failed: %s\n",
                             bf16 ? "bf16" : "int8", mc, K, cw.N, strerror(errno));
                if (++fail_streak >= 3) degraded = true;
                return false;
            }
        }
        fail_streak = 0;
        for (int c = 0; c < ncores; ++c) {
            bo_sync(fd, ds.boC[c], RKNPU_MEM_SYNC_FROM_DEVICE, static_cast<uint64_t>(T) * cw.ns[c] * 4ULL);
        }
        st.submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        ++st.calls;
        st.total_ops += 2ULL * static_cast<uint64_t>(T) * static_cast<uint64_t>(K) * static_cast<uint64_t>(cw.N);
        return true;
    }

    // Execute one cached weight against activations (either already in ds.boA or in a_i8_host/a_bf16_host)
    bool execute_cached(ThreadPool * pool, const CachedWeight & cw, float * out, int T,
                        bool & boA_ready_single_k, int & boA_ready_domain) {
        const int K      = cw.K;
        const int N      = cw.N;
        const int Kt     = cw.Kt;
        const int ncores = cw.ncores;
        const int dom    = cw.domain;
        const bool bf16  = cw.use_bf16;
        const size_t a_eb = bf16 ? 2ULL : 1ULL;
        const bool single_k = (Kt >= K);

        const int max_m = bf16 ? max_mt_bf16(Kt) : max_mt_int8(Kt);
        const int n_mt  = (T + max_m - 1) / max_m;
        const int Mt    = (T + n_mt - 1) / n_mt;

        const size_t a_need = single_k
            ? (static_cast<size_t>(T) * K * a_eb)
            : (static_cast<size_t>(Mt) * Kt * a_eb);
        size_t c_need[3] = {0, 0, 0};
        for (int c = 0; c < ncores; ++c) {
            c_need[c] = single_k
                ? (static_cast<size_t>(T) * cw.ns[c] * 4ULL)
                : (static_cast<size_t>(Mt) * cw.ns[c] * 4ULL);
        }
        if (!ensure_scratch_sizes(dom, a_need, c_need, ncores)) {
            return false;
        }
        auto & ds = domains[dom];

        if (single_k) {
            if (!boA_ready_single_k || boA_ready_domain != dom) {
                const auto ta0 = std::chrono::steady_clock::now();
                const size_t ab = static_cast<size_t>(T) * K * a_eb;
                if (bf16) std::memcpy(ds.boA.cpu, a_bf16_host.data(), ab);
                else      std::memcpy(ds.boA.cpu, a_i8_host.data(), ab);
                bo_sync(fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, ab);
                boA_ready_single_k = true;
                boA_ready_domain   = dom;
                st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            }

            if (!run_npu_single_k_raw(cw, T)) return false;

            const auto td0 = std::chrono::steady_clock::now();
            const int c_col[3] = {0, cw.ns[0], cw.ns[0] + cw.ns[1]};
            const float * a_sc = a_scales.data();
            const float * b_sc = cw.b_scales.data();

            run_parallel_work(pool, T, 8, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    float * dst_row = out + static_cast<size_t>(r) * N;
                    if (bf16) {
                        for (int c = 0; c < ncores; ++c) {
                            const int col0 = c_col[c];
                            if (col0 >= N) break;
                            const int cn = std::min(cw.ns[c], N - col0);
                            const auto * src = static_cast<const float *>(ds.boC[c].cpu) + static_cast<size_t>(r) * cw.ns[c];
                            std::memcpy(dst_row + col0, src, static_cast<size_t>(cn) * sizeof(float));
                        }
                    } else {
                        const float32x4_t vas = vdupq_n_f32(a_sc[r]);
                        for (int c = 0; c < ncores; ++c) {
                            const int nc   = cw.ns[c];
                            const int col0 = c_col[c];
                            const auto * src = static_cast<const int32_t *>(ds.boC[c].cpu) + static_cast<size_t>(r) * nc;
                            const float * bs = b_sc + col0;
                            float * dst      = dst_row + col0;
                            int j = 0;
                            for (; j + 8 <= nc; j += 8) {
                                float32x4_t f0 = vcvtq_f32_s32(vld1q_s32(src + j));
                                float32x4_t f1 = vcvtq_f32_s32(vld1q_s32(src + j + 4));
                                vst1q_f32(dst + j,     vmulq_f32(f0, vmulq_f32(vas, vld1q_f32(bs + j))));
                                vst1q_f32(dst + j + 4, vmulq_f32(f1, vmulq_f32(vas, vld1q_f32(bs + j + 4))));
                            }
                            for (; j < nc; ++j) {
                                dst[j] = static_cast<float>(src[j]) * a_sc[r] * bs[j];
                            }
                        }
                    }
                }
            });
            st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        } else {
            // Multi-K-pass tiled execution (e.g., K=6144 or K=10240)
            boA_ready_single_k = false;
            if (!bf16) c_i32_accum.resize(static_cast<size_t>(Mt) * N);
            const int c_col[3] = {0, cw.ns[0], cw.ns[0] + cw.ns[1]};
            const float * a_sc = a_scales.data();
            const float * b_sc = cw.b_scales.data();

            for (int m0 = 0; m0 < T; m0 += Mt) {
                const int mc = std::min(Mt, T - m0);
                size_t b_byte_off[3] = {0, 0, 0};

                for (int k0 = 0; k0 < K; k0 += Kt) {
                    const int kc = std::min(Kt, K - k0);
                    const bool is_first = (k0 == 0);
                    const bool is_last  = (k0 + kc >= K);

                    const auto ta0 = std::chrono::steady_clock::now();
                    const size_t a_tile_b = static_cast<size_t>(mc) * kc * a_eb;
                    if (bf16) {
                        auto * adst = static_cast<uint16_t *>(ds.boA.cpu);
                        run_parallel_work(pool, mc, 16, [&](int r0, int r1) {
                            for (int r = r0; r < r1; ++r) {
                                std::memcpy(adst + static_cast<size_t>(r) * kc,
                                            a_bf16_host.data() + static_cast<size_t>(m0 + r) * K + k0,
                                            static_cast<size_t>(kc) * 2ULL);
                            }
                        });
                    } else {
                        auto * adst = static_cast<int8_t *>(ds.boA.cpu);
                        run_parallel_work(pool, mc, 16, [&](int r0, int r1) {
                            for (int r = r0; r < r1; ++r) {
                                std::memcpy(adst + static_cast<size_t>(r) * kc,
                                            a_i8_host.data() + static_cast<size_t>(m0 + r) * K + k0,
                                            static_cast<size_t>(kc));
                            }
                        });
                    }
                    bo_sync(fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, a_tile_b);
                    st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();

                    const auto ts0 = std::chrono::steady_clock::now();
                    auto * regs = static_cast<uint64_t *>(ds.boReg.cpu);
                    auto * tk   = static_cast<RknpuTask *>(ds.boTk.cpu);
                    std::memset(regs, 0, static_cast<size_t>(ncores) * 64 * sizeof(uint64_t));
                    std::memset(tk,   0, 4096);
                    for (int c = 0; c < ncores; ++c) {
                        int regcfg = 0;
                        const uint32_t a_addr = static_cast<uint32_t>(ds.boA.dma_addr);
                        const uint32_t b_addr = static_cast<uint32_t>(cw.boB[c].dma_addr + b_byte_off[c]);
                        const uint32_t c_addr = static_cast<uint32_t>(ds.boC[c].dma_addr);
                        if (bf16) encode_bf16_regcmd(mc, kc, cw.ns[c], a_addr, b_addr, c_addr, regs + c * 64, regcfg);
                        else      encode_int8_regcmd(mc, kc, cw.ns[c], a_addr, b_addr, c_addr, regs + c * 64, regcfg);

                        tk[c].enable_mask   = 0xdu;
                        tk[c].int_mask      = 0x300u;
                        tk[c].int_clear     = 0x1ffffu;
                        tk[c].int_status    = 0x100u;
                        tk[c].regcfg_amount = static_cast<uint32_t>(regcfg);
                        tk[c].regcmd_addr   = ds.boReg.dma_addr + static_cast<uint64_t>(c * 64 * 8);
                        b_byte_off[c] += static_cast<size_t>(cw.ns[c]) * kc * a_eb;
                    }
                    bo_sync(fd, ds.boReg, RKNPU_MEM_SYNC_TO_DEVICE, static_cast<uint64_t>(ncores) * 64 * 8);
                    bo_sync(fd, ds.boTk,  RKNPU_MEM_SYNC_TO_DEVICE, 4096);

                    RknpuSubmit s{};
                    s.flags           = RKNPU_JOB_PC | RKNPU_JOB_PINGPONG;
                    s.timeout         = 5000;
                    s.task_obj_addr   = ds.boTk.obj_addr;
                    s.iommu_domain_id = static_cast<uint32_t>(dom);
                    s.task_base_addr  = 0;
                    s.task_number     = static_cast<uint32_t>(ncores);
                    s.fence_fd        = -1;
                    if (ncores == 3) {
                        s.core_mask = RKNPU_CORE_ALL;
                        for (int c = 0; c < 3; ++c) s.subcore_task[c + 2] = {static_cast<uint32_t>(c), 1u};
                    } else {
                        s.core_mask = RKNPU_CORE0_MASK;
                        s.subcore_task[0] = {0u, 1u};
                    }
                    if (ioctl(fd, RKNPU_IOCTL_SUBMIT, &s) != 0) {
                        std::fprintf(stderr, "[rknpu] tiled submit(%s %dx%dx%d) failed: %s\n",
                                     bf16 ? "bf16" : "int8", mc, kc, N, strerror(errno));
                        if (++fail_streak >= 3) degraded = true;
                        return false;
                    }
                    fail_streak = 0;
                    for (int c = 0; c < ncores; ++c) {
                        bo_sync(fd, ds.boC[c], RKNPU_MEM_SYNC_FROM_DEVICE, static_cast<uint64_t>(mc) * cw.ns[c] * 4ULL);
                    }
                    st.submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

                    const auto td0 = std::chrono::steady_clock::now();
                    int32_t * acc_i32 = bf16 ? nullptr : c_i32_accum.data();
                    run_parallel_work(pool, mc, 8, [&](int r0, int r1) {
                        for (int r = r0; r < r1; ++r) {
                            float * dst_row = out + static_cast<size_t>(m0 + r) * N;
                            if (bf16) {
                                for (int c = 0; c < ncores; ++c) {
                                    const int col0 = c_col[c];
                                    if (col0 >= N) break;
                                    const int nc   = cw.ns[c];
                                    const int cn   = std::min(nc, N - col0);
                                    const auto * src = static_cast<const float *>(ds.boC[c].cpu) + static_cast<size_t>(r) * nc;
                                    float * dst      = dst_row + col0;
                                    if (is_first) {
                                        std::memcpy(dst, src, static_cast<size_t>(cn) * sizeof(float));
                                    } else {
                                        int j = 0;
                                        for (; j + 8 <= cn; j += 8) {
                                            vst1q_f32(dst + j,     vaddq_f32(vld1q_f32(dst + j),     vld1q_f32(src + j)));
                                            vst1q_f32(dst + j + 4, vaddq_f32(vld1q_f32(dst + j + 4), vld1q_f32(src + j + 4)));
                                        }
                                        for (; j < cn; ++j) dst[j] += src[j];
                                    }
                                }
                            } else {
                                int32_t * acc = acc_i32 + static_cast<size_t>(r) * N;
                                const float32x4_t vas = vdupq_n_f32(a_sc[m0 + r]);
                                for (int c = 0; c < ncores; ++c) {
                                    const int nc   = cw.ns[c];
                                    const int col0 = c_col[c];
                                    const auto * src = static_cast<const int32_t *>(ds.boC[c].cpu) + static_cast<size_t>(r) * nc;
                                    int32_t * ar     = acc + col0;
                                    if (is_first && !is_last) {
                                        std::memcpy(ar, src, static_cast<size_t>(nc) * sizeof(int32_t));
                                    } else if (!is_last) {
                                        int j = 0;
                                        for (; j + 8 <= nc; j += 8) {
                                            vst1q_s32(ar + j,     vaddq_s32(vld1q_s32(ar + j),     vld1q_s32(src + j)));
                                            vst1q_s32(ar + j + 4, vaddq_s32(vld1q_s32(ar + j + 4), vld1q_s32(src + j + 4)));
                                        }
                                        for (; j < nc; ++j) ar[j] += src[j];
                                    } else {
                                        const float * bs = b_sc + col0;
                                        float * dst      = dst_row + col0;
                                        int j = 0;
                                        for (; j + 8 <= nc; j += 8) {
                                            int32x4_t s0 = vaddq_s32(vld1q_s32(ar + j),     vld1q_s32(src + j));
                                            int32x4_t s1 = vaddq_s32(vld1q_s32(ar + j + 4), vld1q_s32(src + j + 4));
                                            vst1q_f32(dst + j,     vmulq_f32(vcvtq_f32_s32(s0), vmulq_f32(vas, vld1q_f32(bs + j))));
                                            vst1q_f32(dst + j + 4, vmulq_f32(vcvtq_f32_s32(s1), vmulq_f32(vas, vld1q_f32(bs + j + 4))));
                                        }
                                        for (; j < nc; ++j) {
                                            dst[j] = static_cast<float>(ar[j] + src[j]) * a_sc[m0 + r] * bs[j];
                                        }
                                    }
                                }
                            }
                        }
                    });
                    st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                }
            }
            ++st.calls;
            st.total_ops += 2ULL * static_cast<uint64_t>(T) * static_cast<uint64_t>(K) * static_cast<uint64_t>(N);
        }
        return true;
    }

    void print_stats_unlocked() const {
        const double tot_ms = st.submit_ms + st.act_prep_ms + st.out_dequant_ms;
        const double gops   = (tot_ms > 0.0) ? (static_cast<double>(st.total_ops) / (tot_ms * 1e6)) : 0.0;
        std::printf("[rknpu] stats: calls=%llu (hits=%llu misses=%llu evicts=%llu) resident=%.1f/%.1f MiB domains=%d\n"
                    "        time: submit=%.1f ms act=%.1f ms deq=%.1f ms (pack_w=%.1f ms) | eff=%.1f GOPS\n",
                    static_cast<unsigned long long>(st.calls),
                    static_cast<unsigned long long>(st.cache_hits),
                    static_cast<unsigned long long>(st.cache_misses),
                    static_cast<unsigned long long>(st.cache_evicts),
                    static_cast<double>(st.resident_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(st.budget_bytes) / (1024.0 * 1024.0),
                    st.active_domains,
                    st.submit_ms, st.act_prep_ms, st.out_dequant_ms, st.pack_w_ms, gops);
        std::fflush(stdout);
    }
};

RknpuEngine::RknpuEngine() : impl_(new Impl()) {}
RknpuEngine::~RknpuEngine() { delete impl_; }

RknpuEngine & RknpuEngine::instance() {
    static RknpuEngine eng;
    return eng;
}

bool RknpuEngine::available() const noexcept {
    return impl_ != nullptr && impl_->avail && !impl_->degraded;
}

int RknpuEngine::min_batch() const noexcept {
    return (impl_ != nullptr) ? impl_->min_m : 999999;
}

bool RknpuEngine::should_offload(const CpuTensor & W, int T) const noexcept {
    if (!available()) return false;
    if (T < impl_->min_m) return false;
    if (!W.valid()) return false;
    const int K = static_cast<int>(W.ne[0]);
    const int N = static_cast<int>(W.ne[1]);
    if (K < 128 || N < 128) return false;
    if (static_cast<int64_t>(K) * static_cast<int64_t>(N) < 65536) return false;
    if ((K & 31) != 0) return false;
    if (N > 24576) return false;
    const bool use_bf16 = impl_->decide_bf16(W);
    if (use_bf16) {
        if ((N & 15) != 0) return false;
    } else {
        if ((N & 31) != 0) return false;
    }
    return true;
}

bool RknpuEngine::linear(ThreadPool & pool, const CpuTensor & W, const float * x, float * y, int T) {
    if (!should_offload(W, T)) return false;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->degraded) return false;

    const int K = static_cast<int>(W.ne[0]);
    const bool use_bf16 = impl_->decide_bf16(W);
    const bool use_fwht = !use_bf16 && impl_->fwht_enabled && ((K & 255) == 0);

    CachedWeight * cw = impl_->get_or_pack_weight(&pool, W, use_bf16, use_fwht);
    if (!cw) return false;

    const bool single_k = (cw->Kt >= K);
    const size_t a_eb = use_bf16 ? 2ULL : 1ULL;
    bool boA_ready = false;
    int  boA_dom   = -1;

    if (single_k) {
        // Zero-copy: quantize/rotate X directly into ds.boA.cpu!
        size_t c_need[3] = {0, 0, 0};
        for (int c = 0; c < cw->ncores; ++c) c_need[c] = static_cast<size_t>(T) * cw->ns[c] * 4ULL;
        const size_t a_bytes = static_cast<size_t>(T) * K * a_eb;
        if (!impl_->ensure_scratch_sizes(cw->domain, a_bytes, c_need, cw->ncores)) return false;
        auto & ds = impl_->domains[cw->domain];
        impl_->prepare_activations_into(&pool, x, T, K, use_bf16, use_fwht, ds.boA.cpu);
        const auto ts0 = std::chrono::steady_clock::now();
        bo_sync(impl_->fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, a_bytes);
        impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        boA_ready = true;
        boA_dom   = cw->domain;
    } else {
        impl_->prepare_activations_into(&pool, x, T, K, use_bf16, use_fwht, nullptr);
    }

    return impl_->execute_cached(&pool, *cw, y, T, boA_ready, boA_dom);
}

bool RknpuEngine::linear_multi(ThreadPool & pool, const LinearSpec * specs, int n_specs, const float * x, int T) {
    if (n_specs <= 0 || !available() || T < impl_->min_m) return false;
    if (n_specs > 16) return false;
    const int K = static_cast<int>(specs[0].W->ne[0]);

    int npu_idx[16];
    int n_npu = 0;
    bool use_bf16 = false;
    for (int i = 0; i < n_specs; ++i) {
        if (static_cast<int>(specs[i].W->ne[0]) != K) return false;
        if (!should_offload(*specs[i].W, T)) continue;
        const bool b = impl_->decide_bf16(*specs[i].W);
        if (n_npu == 0) {
            use_bf16 = b;
            npu_idx[n_npu++] = i;
        } else if (b == use_bf16) {
            npu_idx[n_npu++] = i;
        }
    }
    if (n_npu == 0) return false;

    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (impl_->degraded) return false;

        const bool use_fwht = !use_bf16 && impl_->fwht_enabled && ((K & 255) == 0);
        CachedWeight * cws[16];
        bool all_same_dom_single_k = true;
        int  shared_dom = -1;
        for (int j = 0; j < n_npu; ++j) {
            cws[j] = impl_->get_or_pack_weight(&pool, *specs[npu_idx[j]].W, use_bf16, use_fwht);
            if (!cws[j]) return false;
            if (cws[j]->Kt < K) all_same_dom_single_k = false;
            if (j == 0) shared_dom = cws[j]->domain;
            else if (cws[j]->domain != shared_dom) all_same_dom_single_k = false;
        }

        const size_t a_eb = use_bf16 ? 2ULL : 1ULL;
        bool boA_ready = false;
        int  boA_dom   = -1;

        if (all_same_dom_single_k && shared_dom >= 0) {
            size_t c_need[3] = {0, 0, 0};
            int max_ncores = 1;
            for (int j = 0; j < n_npu; ++j) {
                max_ncores = std::max(max_ncores, cws[j]->ncores);
                for (int c = 0; c < cws[j]->ncores; ++c) {
                    c_need[c] = std::max(c_need[c], static_cast<size_t>(T) * static_cast<size_t>(cws[j]->ns[c]) * size_t{4});
                }
            }
            const size_t a_bytes = static_cast<size_t>(T) * K * a_eb;
            if (!impl_->ensure_scratch_sizes(shared_dom, a_bytes, c_need, max_ncores)) return false;
            auto & ds = impl_->domains[shared_dom];
            impl_->prepare_activations_into(&pool, x, T, K, use_bf16, use_fwht, ds.boA.cpu);
            const auto ts0 = std::chrono::steady_clock::now();
            bo_sync(impl_->fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, a_bytes);
            impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            boA_ready = true;
            boA_dom   = shared_dom;
        } else {
            impl_->prepare_activations_into(&pool, x, T, K, use_bf16, use_fwht, nullptr);
        }

        for (int j = 0; j < n_npu; ++j) {
            if (!impl_->execute_cached(&pool, *cws[j], specs[npu_idx[j]].y, T, boA_ready, boA_dom)) {
                return false;
            }
        }
    }

    if (n_npu < n_specs) {
        for (int i = 0; i < n_specs; ++i) {
            bool done = false;
            for (int j = 0; j < n_npu; ++j) if (npu_idx[j] == i) { done = true; break; }
            if (!done) rookery::cpu::linear(pool, *specs[i].W, x, nullptr, nullptr, specs[i].y, T);
        }
    }
    return true;
}

bool RknpuEngine::gated_ffn(ThreadPool * pool,
                            const CpuTensor & W_gate,
                            const CpuTensor & W_up,
                            const CpuTensor & W_down,
                            const float * x,
                            float * out,
                            int T,
                            bool is_geglu,
                            float swiglu_clamp,
                            int min_m_override) {
    const int eff_min_m = (min_m_override > 0) ? min_m_override : impl_->min_m;
    if (!available() || T < eff_min_m) return false;
    if (!W_gate.valid() || !W_up.valid() || !W_down.valid()) return false;
    const int H = static_cast<int>(W_gate.ne[0]);
    const int F = static_cast<int>(W_gate.ne[1]);
    if (static_cast<int>(W_up.ne[0]) != H || static_cast<int>(W_up.ne[1]) != F) return false;
    if (static_cast<int>(W_down.ne[0]) != F || static_cast<int>(W_down.ne[1]) != H) return false;
    if (H < 256 || F < 256 || 2 * F > 24576 || H > 24576) return false;
    if ((H & 31) != 0 || (F & 31) != 0) return false;
    if (H > 4096) return false; // require single-K-pass for gate+up fused path

    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->degraded) return false;

    const bool bf16_gu   = impl_->decide_bf16(W_gate) || impl_->decide_bf16(W_up);
    const bool bf16_down = impl_->decide_bf16(W_down);
    const bool fwht_gu   = !bf16_gu   && impl_->fwht_enabled && ((H & 255) == 0);
    const bool fwht_down = !bf16_down && impl_->fwht_enabled && ((F & 255) == 0);

    CachedWeight * cw_gu   = impl_->get_or_pack_pair(pool, W_gate, W_up, bf16_gu, fwht_gu);
    CachedWeight * cw_down = impl_->get_or_pack_weight(pool, W_down, bf16_down, fwht_down);
    if (!cw_gu || !cw_down) return false;
    if (cw_gu->Kt < H) return false;

    // 1. Zero-copy prepare input X[T, H] directly into cw_gu's domain boA
    const size_t a_gu_b = static_cast<size_t>(T) * H * (bf16_gu ? 2ULL : 1ULL);
    size_t c_gu_need[3] = {0, 0, 0};
    for (int c = 0; c < cw_gu->ncores; ++c) c_gu_need[c] = static_cast<size_t>(T) * cw_gu->ns[c] * 4ULL;
    if (!impl_->ensure_scratch_sizes(cw_gu->domain, a_gu_b, c_gu_need, cw_gu->ncores)) return false;

    auto & ds_gu = impl_->domains[cw_gu->domain];
    impl_->prepare_activations_into(pool, x, T, H, bf16_gu, fwht_gu, ds_gu.boA.cpu);
    {
        const auto ts0 = std::chrono::steady_clock::now();
        bo_sync(impl_->fd, ds_gu.boA, RKNPU_MEM_SYNC_TO_DEVICE, a_gu_b);
        impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    }

    // 2. Execute fused [W_gate; W_up] in ONE 3-core NPU dispatch!
    if (!impl_->run_npu_single_k_raw(*cw_gu, T)) return false;

    // 3. Fused L1d pass: dequant [gate | up] -> GeGLU/SwiGLU -> FWHT256 -> quantize directly into W_down input!
    const bool down_single_k = (cw_down->Kt >= F);
    const size_t a_dn_b = static_cast<size_t>(T) * F * (bf16_down ? 2ULL : 1ULL);
    bool boA_dn_ready = false;
    int  boA_dn_dom   = -1;

    void * dn_act_dst = nullptr;
    if (down_single_k) {
        size_t c_dn_need[3] = {0, 0, 0};
        for (int c = 0; c < cw_down->ncores; ++c) c_dn_need[c] = static_cast<size_t>(T) * cw_down->ns[c] * 4ULL;
        if (!impl_->ensure_scratch_sizes(cw_down->domain, a_dn_b, c_dn_need, cw_down->ncores)) return false;
        dn_act_dst = impl_->domains[cw_down->domain].boA.cpu;
    } else {
        if (bf16_down) { impl_->a_bf16_host.resize(static_cast<size_t>(T) * F); dn_act_dst = impl_->a_bf16_host.data(); }
        else           { impl_->a_i8_host.resize(static_cast<size_t>(T) * F);   dn_act_dst = impl_->a_i8_host.data(); }
    }

    {
        const auto tf0 = std::chrono::steady_clock::now();
        const int ncores = cw_gu->ncores;
        const int fs[3]  = {cw_gu->ns[0] >> 1, cw_gu->ns[1] >> 1, cw_gu->ns[2] >> 1};
        const int f_col[3] = {0, fs[0], fs[0] + fs[1]};
        const int s_off[3] = {0, cw_gu->ns[0], cw_gu->ns[0] + cw_gu->ns[1]};
        const float * gu_b_sc = cw_gu->b_scales.data();
        // Save input a_scales before overwriting with hidden-layer a_scales!
        std::vector<float> gu_a_sc_copy;
        if (!bf16_gu) gu_a_sc_copy = impl_->a_scales;
        if (!bf16_down) impl_->a_scales.resize(static_cast<size_t>(T));
        float * dn_a_sc = bf16_down ? nullptr : impl_->a_scales.data();

        run_parallel_work(pool, T, 8, [&](int r0, int r1) {
            std::vector<float> hid(static_cast<size_t>(F));
            for (int r = r0; r < r1; ++r) {
                const float32x4_t vas = bf16_gu ? vdupq_n_f32(1.0f) : vdupq_n_f32(gu_a_sc_copy[r]);
                for (int c = 0; c < ncores; ++c) {
                    const int fc  = fs[c];
                    const int nc  = cw_gu->ns[c]; // == 2 * fc
                    float * hdst  = hid.data() + f_col[c];
                    if (bf16_gu) {
                        const auto * src_g = static_cast<const float *>(ds_gu.boC[c].cpu) + static_cast<size_t>(r) * nc;
                        const auto * src_u = src_g + fc;
                        int j = 0;
                        if (is_geglu) {
                            for (; j + 4 <= fc; j += 4) {
                                vst1q_f32(hdst + j, npu_vgeglu_mul_f32(vld1q_f32(src_g + j), vld1q_f32(src_u + j)));
                            }
                        } else if (swiglu_clamp <= 0.0f) {
                            for (; j + 4 <= fc; j += 4) {
                                vst1q_f32(hdst + j, npu_vsilu_mul_f32(vld1q_f32(src_g + j), vld1q_f32(src_u + j)));
                            }
                        }
                        for (; j < fc; ++j) {
                            float g = src_g[j], u = src_u[j];
                            if (is_geglu) {
                                const float z = 0.7978845608f * (g + 0.044715f * g * g * g);
                                hdst[j] = 0.5f * g * (1.0f + std::tanh(z)) * u;
                            } else {
                                if (swiglu_clamp > 0.0f) {
                                    g = std::min(g, swiglu_clamp);
                                    u = std::max(-swiglu_clamp, std::min(swiglu_clamp, u));
                                }
                                hdst[j] = (g / (1.0f + std::exp(-g))) * u;
                            }
                        }
                    } else {
                        const auto * src_g = static_cast<const int32_t *>(ds_gu.boC[c].cpu) + static_cast<size_t>(r) * nc;
                        const auto * src_u = src_g + fc;
                        const float * bsg  = gu_b_sc + s_off[c];
                        const float * bsu  = bsg + fc;
                        int j = 0;
                        if (is_geglu) {
                            for (; j + 4 <= fc; j += 4) {
                                float32x4_t vg = vmulq_f32(vcvtq_f32_s32(vld1q_s32(src_g + j)), vmulq_f32(vas, vld1q_f32(bsg + j)));
                                float32x4_t vu = vmulq_f32(vcvtq_f32_s32(vld1q_s32(src_u + j)), vmulq_f32(vas, vld1q_f32(bsu + j)));
                                vst1q_f32(hdst + j, npu_vgeglu_mul_f32(vg, vu));
                            }
                        } else if (swiglu_clamp <= 0.0f) {
                            for (; j + 4 <= fc; j += 4) {
                                float32x4_t vg = vmulq_f32(vcvtq_f32_s32(vld1q_s32(src_g + j)), vmulq_f32(vas, vld1q_f32(bsg + j)));
                                float32x4_t vu = vmulq_f32(vcvtq_f32_s32(vld1q_s32(src_u + j)), vmulq_f32(vas, vld1q_f32(bsu + j)));
                                vst1q_f32(hdst + j, npu_vsilu_mul_f32(vg, vu));
                            }
                        }
                        for (; j < fc; ++j) {
                            float g = static_cast<float>(src_g[j]) * gu_a_sc_copy[r] * bsg[j];
                            float u = static_cast<float>(src_u[j]) * gu_a_sc_copy[r] * bsu[j];
                            if (is_geglu) {
                                const float z = 0.7978845608f * (g + 0.044715f * g * g * g);
                                hdst[j] = 0.5f * g * (1.0f + std::tanh(z)) * u;
                            } else {
                                if (swiglu_clamp > 0.0f) {
                                    g = std::min(g, swiglu_clamp);
                                    u = std::max(-swiglu_clamp, std::min(swiglu_clamp, u));
                                }
                                hdst[j] = (g / (1.0f + std::exp(-g))) * u;
                            }
                        }
                    }
                }
                // Rotate & quantize/convert L1d-hot `hid[0..F)` straight into W_down's input!
                if (bf16_down) {
                    f32_to_bf16_row_neon(hid.data(), static_cast<uint16_t *>(dn_act_dst) + static_cast<size_t>(r) * F, F);
                } else {
                    if (fwht_down) fwht256_row_neon(hid.data(), F);
                    dn_a_sc[r] = quantize_row_i8_neon(hid.data(), static_cast<int8_t *>(dn_act_dst) + static_cast<size_t>(r) * F, F);
                }
            }
        });

        if (down_single_k) {
            bo_sync(impl_->fd, impl_->domains[cw_down->domain].boA, RKNPU_MEM_SYNC_TO_DEVICE, a_dn_b);
            boA_dn_ready = true;
            boA_dn_dom   = cw_down->domain;
        }
        impl_->st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
    }

    // 4. Execute W_down on 3-core NPU!
    return impl_->execute_cached(pool, *cw_down, out, T, boA_dn_ready, boA_dn_dom);
}

bool RknpuEngine::ensure_gated_ffn_cached(ThreadPool & pool,
                                          const CpuTensor & W_gate,
                                          const CpuTensor & W_up,
                                          const CpuTensor & W_down,
                                          size_t reserve_bytes) {
    if (!available()) return false;
    if (!W_gate.valid() || !W_up.valid() || !W_down.valid()) return false;
    const int H = static_cast<int>(W_gate.ne[0]);
    const int F = static_cast<int>(W_gate.ne[1]);
    if (static_cast<int>(W_up.ne[0]) != H || static_cast<int>(W_up.ne[1]) != F) return false;
    if (static_cast<int>(W_down.ne[0]) != F || static_cast<int>(W_down.ne[1]) != H) return false;
    if (H < 256 || F < 256 || 2 * F > 24576 || H > 4096 || (H & 31) != 0 || (F & 31) != 0) return false;

    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->degraded) return false;

    const bool bf16_gu   = impl_->decide_bf16(W_gate) || impl_->decide_bf16(W_up);
    const bool bf16_down = impl_->decide_bf16(W_down);
    const bool fwht_gu   = !bf16_gu   && impl_->fwht_enabled && ((H & 255) == 0);
    const bool fwht_down = !bf16_down && impl_->fwht_enabled && ((F & 255) == 0);

    const uint64_t fp_gu = hash_weight_content(W_gate) ^ (hash_weight_content(W_up) * 0x9e3779b97f4a7c15ULL);
    WeightKey key_gu{W_gate.ptr, W_up.ptr, 2 * F, H, W_gate.dtype, bf16_gu, fwht_gu, fp_gu};
    WeightKey key_dn{W_down.ptr, nullptr, H, F, W_down.dtype, bf16_down, fwht_down, hash_weight_content(W_down)};

    const bool has_gu = (impl_->cache.find(key_gu) != impl_->cache.end());
    const bool has_dn = (impl_->cache.find(key_dn) != impl_->cache.end());
    if (has_gu && has_dn) return true;

    const size_t need_gu = has_gu ? 0 : static_cast<size_t>(2 * F) * H * (bf16_gu ? 2ULL : 1ULL);
    const size_t need_dn = has_dn ? 0 : static_cast<size_t>(H) * F * (bf16_down ? 2ULL : 1ULL);
    if (impl_->resident_bytes + need_gu + need_dn + reserve_bytes > impl_->budget_bytes) {
        return false;
    }

    if (!has_gu && !impl_->get_or_pack_pair(&pool, W_gate, W_up, bf16_gu, fwht_gu)) return false;
    if (!has_dn && !impl_->get_or_pack_weight(&pool, W_down, bf16_down, fwht_down)) return false;
    return true;
}

namespace {

static inline uint16_t f32_to_bf16_scalar(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline uint16x4_t f32x4_to_bf16x4_rne(float32x4_t v) noexcept {
    const uint32x4_t u    = vreinterpretq_u32_f32(v);
    const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u)));
    return vmovn_u32(vshrq_n_u32(vaddq_u32(u, bias), 16));
}

static inline void f32_scale_to_bf16_row_neon(const float * src, float scale, uint16_t * dst, int K) noexcept {
    int i = 0;
    if (scale == 1.0f) {
        for (; i + 8 <= K; i += 8) {
            const uint16x4_t lo = f32x4_to_bf16x4_rne(vld1q_f32(src + i + 0));
            const uint16x4_t hi = f32x4_to_bf16x4_rne(vld1q_f32(src + i + 4));
            vst1q_u16(dst + i, vcombine_u16(lo, hi));
        }
        for (; i < K; ++i) dst[i] = f32_to_bf16_scalar(src[i]);
    } else {
        const float32x4_t vsc = vdupq_n_f32(scale);
        for (; i + 8 <= K; i += 8) {
            const uint16x4_t lo = f32x4_to_bf16x4_rne(vmulq_f32(vld1q_f32(src + i + 0), vsc));
            const uint16x4_t hi = f32x4_to_bf16x4_rne(vmulq_f32(vld1q_f32(src + i + 4), vsc));
            vst1q_u16(dst + i, vcombine_u16(lo, hi));
        }
        for (; i < K; ++i) dst[i] = f32_to_bf16_scalar(src[i] * scale);
    }
}

static inline void dequant_q8_kv_to_bf16(const int8_t * qs, const uint16_t * d_f16, int D, uint16_t * dst) noexcept {
    const int nb = D >> 5;
    for (int b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(f16_to_f32(d_f16[b]));
        const int8_t * s = qs + (b << 5);
        uint16_t * o = dst + (b << 5);
        for (int h = 0; h < 2; ++h) {
            const int8x16_t v  = vld1q_s8(s + h * 16);
            const int16x8_t lo = vmovl_s8(vget_low_s8(v));
            const int16x8_t hi = vmovl_s8(vget_high_s8(v));
            const uint16x4_t b0 = f32x4_to_bf16x4_rne(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vd));
            const uint16x4_t b1 = f32x4_to_bf16x4_rne(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vd));
            const uint16x4_t b2 = f32x4_to_bf16x4_rne(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vd));
            const uint16x4_t b3 = f32x4_to_bf16x4_rne(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vd));
            vst1q_u16(o + h * 16 + 0, vcombine_u16(b0, b1));
            vst1q_u16(o + h * 16 + 8, vcombine_u16(b2, b3));
        }
    }
}

static inline void dequant_q4_kv_to_bf16(const uint8_t * qs, const uint16_t * d_f16, int D, uint16_t * dst) noexcept {
    const int nb = D >> 5;
    const uint8x16_t m4 = vdupq_n_u8(0x0Fu);
    const int8x16_t  b8 = vdupq_n_s8(8);
    for (int b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(f16_to_f32(d_f16[b]));
        const uint8x16_t raw = vld1q_u8(qs + (b << 4));
        const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4)), b8);
        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), b8);
        uint16_t * o = dst + (b << 5);
        for (int h = 0; h < 2; ++h) {
            const int8x16_t v  = (h == 0) ? q0 : q1;
            const int16x8_t lo = vmovl_s8(vget_low_s8(v));
            const int16x8_t hi = vmovl_s8(vget_high_s8(v));
            const uint16x4_t r0 = f32x4_to_bf16x4_rne(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vd));
            const uint16x4_t r1 = f32x4_to_bf16x4_rne(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vd));
            const uint16x4_t r2 = f32x4_to_bf16x4_rne(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vd));
            const uint16x4_t r3 = f32x4_to_bf16x4_rne(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vd));
            vst1q_u16(o + h * 16 + 0, vcombine_u16(r0, r1));
            vst1q_u16(o + h * 16 + 8, vcombine_u16(r2, r3));
        }
    }
}

static inline void dequant_f16_kv_to_bf16(const uint16_t * src, int D, uint16_t * dst) noexcept {
    for (int i = 0; i < D; ++i) dst[i] = f32_to_bf16_scalar(f16_to_f32(src[i]));
}

static inline void dequant_q8_kv_to_f32(const int8_t * qs, const uint16_t * d_f16, int D, float * dst) noexcept {
    const int nb = D >> 5;
    for (int b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(f16_to_f32(d_f16[b]));
        const int8_t * s = qs + (b << 5);
        float * o = dst + (b << 5);
        for (int h = 0; h < 2; ++h) {
            const int8x16_t v  = vld1q_s8(s + h * 16);
            const int16x8_t lo = vmovl_s8(vget_low_s8(v));
            const int16x8_t hi = vmovl_s8(vget_high_s8(v));
            vst1q_f32(o + h * 16 +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vd));
            vst1q_f32(o + h * 16 +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vd));
            vst1q_f32(o + h * 16 +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vd));
            vst1q_f32(o + h * 16 + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vd));
        }
    }
}

static inline void dequant_q4_kv_to_f32(const uint8_t * qs, const uint16_t * d_f16, int D, float * dst) noexcept {
    const int nb = D >> 5;
    const uint8x16_t m4 = vdupq_n_u8(0x0Fu);
    const int8x16_t  b8 = vdupq_n_s8(8);
    for (int b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(f16_to_f32(d_f16[b]));
        const uint8x16_t raw = vld1q_u8(qs + (b << 4));
        const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4)), b8);
        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), b8);
        float * o = dst + (b << 5);
        for (int h = 0; h < 2; ++h) {
            const int8x16_t v  = (h == 0) ? q0 : q1;
            const int16x8_t lo = vmovl_s8(vget_low_s8(v));
            const int16x8_t hi = vmovl_s8(vget_high_s8(v));
            vst1q_f32(o + h * 16 +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vd));
            vst1q_f32(o + h * 16 +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vd));
            vst1q_f32(o + h * 16 +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vd));
            vst1q_f32(o + h * 16 + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vd));
        }
    }
}

static inline void dequant_f16_kv_to_f32(const uint16_t * src, int D, float * dst) noexcept {
    for (int i = 0; i < D; ++i) dst[i] = f16_to_f32(src[i]);
}

static inline size_t npu_g4_kv_q8_stride(int head_dim) noexcept {
    const size_t d_bytes = static_cast<size_t>(head_dim >> 5) * sizeof(uint16_t);
    return static_cast<size_t>(head_dim) + ((d_bytes + 31u) & ~size_t(31));
}

static inline size_t npu_g4_kv_q4_stride(int head_dim) noexcept {
    const size_t d_bytes = static_cast<size_t>(head_dim >> 5) * sizeof(uint16_t);
    return static_cast<size_t>(head_dim >> 1) + ((d_bytes + 31u) & ~size_t(31));
}

} // namespace

bool RknpuEngine::batched_head_proj(ThreadPool & pool,
                                    const CpuTensor & W,
                                    const float * x,
                                    float * y,
                                    int T) {
    if (!available() || !impl_->head_proj_enabled || T < impl_->min_m) return false;
    if (!W.valid()) return false;
    const int K       = static_cast<int>(W.ne[0]);
    const int M       = static_cast<int>(W.ne[1]);
    const int n_heads = static_cast<int>(W.ne[2]);
    if (K < 128 || M < 128 || (K & 31) != 0 || (M & 15) != 0 || M > 8192 || n_heads < 1 || n_heads > 128) return false;
    if (static_cast<int64_t>(K) * static_cast<int64_t>(M) < 65536) return false;

    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->degraded) return false;

    // BF16 for attention head projections (K, M <= 512): tiny weight footprint (~12-48 MiB) and 100% lossless!
    const bool use_bf16 = (K <= 512 && M <= 512) || (K < 256) || ((M & 31) != 0) || impl_->decide_bf16(W);
    const bool use_fwht = !use_bf16 && impl_->fwht_enabled && ((K & 255) == 0);

    const auto tr = dtype_traits(W.dtype);
    const size_t head_bytes = (static_cast<size_t>(K) / tr.block_elems) * tr.block_bytes * M;
    const auto * base = static_cast<const uint8_t *>(W.ptr);

    CachedWeight * cws[128];
    for (int h = 0; h < n_heads; ++h) {
        CpuTensor Wh{base + static_cast<size_t>(h) * head_bytes, W.dtype,
                     {static_cast<uint64_t>(K), static_cast<uint64_t>(M), 1, 1}, head_bytes};
        cws[h] = impl_->get_or_pack_weight(&pool, Wh, use_bf16, use_fwht);
        if (!cws[h] || cws[h]->Kt < K) return false;
    }

    const size_t a_eb = use_bf16 ? 2ULL : 1ULL;
    const size_t a_bytes = static_cast<size_t>(T) * K * a_eb;

    for (int h = 0; h < n_heads; ++h) {
        const CachedWeight & cw = *cws[h];
        size_t c_need[3] = {0, 0, 0};
        for (int c = 0; c < cw.ncores; ++c) c_need[c] = static_cast<size_t>(T) * static_cast<size_t>(cw.ns[c]) * size_t{4};
        if (!impl_->ensure_scratch_sizes(cw.domain, a_bytes, c_need, cw.ncores)) return false;
        auto & ds = impl_->domains[cw.domain];

        // Gather head h's [T, K] directly into ds.boA.cpu!
        const auto ta0 = std::chrono::steady_clock::now();
        if (use_bf16) {
            auto * dst = static_cast<uint16_t *>(ds.boA.cpu);
            run_parallel_work(&pool, T, 16, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    const float * src = x + (static_cast<size_t>(t) * n_heads + h) * K;
                    f32_to_bf16_row_neon(src, dst + static_cast<size_t>(t) * K, K);
                }
            });
        } else {
            auto * dst = static_cast<int8_t *>(ds.boA.cpu);
            impl_->a_scales.resize(static_cast<size_t>(T));
            float * scs = impl_->a_scales.data();
            run_parallel_work(&pool, T, 16, [&](int t0, int t1) {
                std::vector<float> tmp(use_fwht ? static_cast<size_t>(K) : 0);
                for (int t = t0; t < t1; ++t) {
                    const float * src = x + (static_cast<size_t>(t) * n_heads + h) * K;
                    if (use_fwht) {
                        std::memcpy(tmp.data(), src, static_cast<size_t>(K) * sizeof(float));
                        fwht256_row_neon(tmp.data(), K);
                        scs[t] = quantize_row_i8_neon(tmp.data(), dst + static_cast<size_t>(t) * K, K);
                    } else {
                        scs[t] = quantize_row_i8_neon(src, dst + static_cast<size_t>(t) * K, K);
                    }
                }
            });
        }
        bo_sync(impl_->fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, a_bytes);
        impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();

        if (!impl_->run_npu_single_k_raw(cw, T)) return false;

        // Scatter head h's [T, M] directly to y[(t * n_heads + h) * M]!
        const auto td0 = std::chrono::steady_clock::now();
        const int core_off[3] = {0, cw.ns[0], cw.ns[0] + cw.ns[1]};
        if (use_bf16) {
            run_parallel_work(&pool, T, 16, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float * yd = y + (static_cast<size_t>(t) * n_heads + h) * M;
                    for (int c = 0; c < cw.ncores; ++c) {
                        const auto * src = static_cast<const float *>(ds.boC[c].cpu) + static_cast<size_t>(t) * cw.ns[c];
                        std::memcpy(yd + core_off[c], src, static_cast<size_t>(cw.ns[c]) * sizeof(float));
                    }
                }
            });
        } else {
            const float * a_scs = impl_->a_scales.data();
            const float * b_scs = cw.b_scales.data();
            run_parallel_work(&pool, T, 16, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    const float32x4_t va = vdupq_n_f32(a_scs[t]);
                    float * yd = y + (static_cast<size_t>(t) * n_heads + h) * M;
                    for (int c = 0; c < cw.ncores; ++c) {
                        const auto * src = static_cast<const int32_t *>(ds.boC[c].cpu) + static_cast<size_t>(t) * cw.ns[c];
                        const float * bs = b_scs + core_off[c];
                        float * dst      = yd + core_off[c];
                        const int nc     = cw.ns[c];
                        for (int j = 0; j < nc; j += 8) {
                            const float32x4_t f0 = vcvtq_f32_s32(vld1q_s32(src + j + 0));
                            const float32x4_t f1 = vcvtq_f32_s32(vld1q_s32(src + j + 4));
                            vst1q_f32(dst + j + 0, vmulq_f32(vmulq_f32(f0, va), vld1q_f32(bs + j + 0)));
                            vst1q_f32(dst + j + 4, vmulq_f32(vmulq_f32(f1, va), vld1q_f32(bs + j + 4)));
                        }
                    }
                }
            });
        }
        impl_->st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }
    return true;
}

bool RknpuEngine::flash_attn_mla(ThreadPool & pool,
                                 const float * q576,
                                 const void * kv_cache,
                                 KvCacheType kv_type,
                                 const int32_t * pos,
                                 float * out,
                                 int T,
                                 int n_heads,
                                 float scale) {
    if (!available() || !impl_->attn_enabled || T < 16 || n_heads < 1) return false;
    if (kv_type != KvCacheType::Q8_0 && kv_type != KvCacheType::Q4_0 && kv_type != KvCacheType::F16) return false;

    int kv_max = 0;
    for (int t = 0; t < T; ++t) kv_max = std::max(kv_max, pos[t] + 1);
    if (kv_max < 48) return false;

    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->degraded) return false;

    constexpr int D_K        = 576;
    constexpr int D_V        = 512;
    constexpr int KV_BLK     = 256;  // 96+96+64 INT8 K or 96+80+80 BF16 K; 256 INT8 P*V
    constexpr int MAX_SUPER  = 8;    // up to 2048 KV positions pre-packed -> t0 outer, L3-resident out_tile!
    constexpr int KV_SUPER   = KV_BLK * MAX_SUPER;
    const int T_BLK          = std::max(1, 512 / n_heads);
    const int M_max          = std::min(T, T_BLK) * n_heads;
    const bool use_i8_qk     = impl_->attn_int8_qk && (impl_->prec_mode != RknpuPrec::Bf16);

    int nv_cores = 3, ns_v[3] = {192, 160, 160};
    Impl::split_n_int8(D_V, nv_cores, ns_v);
    const int v_off[3] = {0, ns_v[0], ns_v[0] + ns_v[1]};

    const uint64_t k_blk_b[3] = {
        use_i8_qk ? (96ULL * D_K) : (96ULL * D_K * 2ULL),
        use_i8_qk ? (96ULL * D_K) : (80ULL * D_K * 2ULL),
        use_i8_qk ? (64ULL * D_K) : (80ULL * D_K * 2ULL)
    };
    const uint64_t v_blk_b[3] = {
        static_cast<uint64_t>(ns_v[0]) * KV_BLK,
        static_cast<uint64_t>(ns_v[1]) * KV_BLK,
        static_cast<uint64_t>(ns_v[2]) * KV_BLK
    };
    const size_t k_need[3] = {
        static_cast<size_t>(k_blk_b[0] * MAX_SUPER),
        static_cast<size_t>(k_blk_b[1] * MAX_SUPER),
        static_cast<size_t>(k_blk_b[2] * MAX_SUPER)
    };
    const size_t v_need[3] = {
        static_cast<size_t>(v_blk_b[0] * MAX_SUPER),
        static_cast<size_t>(v_blk_b[1] * MAX_SUPER),
        static_cast<size_t>(v_blk_b[2] * MAX_SUPER)
    };
    const size_t a_need = static_cast<size_t>(M_max) * D_K * (use_i8_qk ? 1ULL : 2ULL);
    const size_t c_need[3] = {
        static_cast<size_t>(M_max) * static_cast<size_t>(std::max(ns_v[0], 96)) * 4ULL,
        static_cast<size_t>(M_max) * static_cast<size_t>(std::max(ns_v[1], 96)) * 4ULL,
        static_cast<size_t>(M_max) * static_cast<size_t>(std::max(ns_v[2], 80)) * 4ULL
    };
    if (!impl_->ensure_scratch_sizes(0, a_need, c_need, 3)) return false;
    if (!impl_->ensure_attn_bos(k_need, 3, v_need, nv_cores)) return false;

    auto & ds         = impl_->domains[0];
    const int total_rows = T * n_heads;
    const bool single_super = (kv_max <= KV_SUPER);

    auto & q_bf16    = impl_->att_q_bf16;
    auto & q_i8      = impl_->att_q_i8;
    auto & q_scales  = impl_->att_q_scales;
    auto & k_scales  = impl_->att_k_scales;
    auto & v_f32     = impl_->att_v_f32;
    auto & v_scales  = impl_->att_v_scales;
    auto & p_scales  = impl_->att_p_scales;
    auto & out_tile  = impl_->att_out_tile;
    auto & m_i       = impl_->att_m_i;
    auto & l_i       = impl_->att_l_i;

    const int q_rows_alloc = single_super ? M_max : total_rows;
    if (use_i8_qk) {
        q_i8.resize(static_cast<size_t>(q_rows_alloc) * D_K);
        q_scales.resize(static_cast<size_t>(q_rows_alloc));
        k_scales.resize(static_cast<size_t>(MAX_SUPER) * KV_BLK);
    } else {
        q_bf16.resize(static_cast<size_t>(q_rows_alloc) * D_K);
    }
    p_scales.resize(static_cast<size_t>(M_max));
    out_tile.resize(static_cast<size_t>(M_max) * D_V);
    v_scales.resize(static_cast<size_t>(MAX_SUPER) * D_V);
    if (!single_super) {
        m_i.assign(static_cast<size_t>(total_rows), -FLT_MAX);
        l_i.assign(static_cast<size_t>(total_rows), 0.0f);
        std::memset(out, 0, static_cast<size_t>(total_rows) * D_V * sizeof(float));
        // Long context (>2048 KV): convert all Q rows ONCE across all super-blocks!
        const auto tq_all0 = std::chrono::steady_clock::now();
        if (use_i8_qk) {
            int8_t * qi = q_i8.data();
            float * qs  = q_scales.data();
            run_parallel_work(&pool, total_rows, 32, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    qs[r] = quantize_row_i8_neon(q576 + static_cast<size_t>(r) * D_K,
                                                 qi + static_cast<size_t>(r) * D_K, D_K) * scale;
                }
            });
        } else {
            uint16_t * qb = q_bf16.data();
            run_parallel_work(&pool, total_rows, 32, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    f32_scale_to_bf16_row_neon(q576 + static_cast<size_t>(r) * D_K, scale,
                                               qb + static_cast<size_t>(r) * D_K, D_K);
                }
            });
        }
        impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq_all0).count();
    } else {
        m_i.resize(static_cast<size_t>(M_max));
        l_i.resize(static_cast<size_t>(M_max));
    }

    const auto * kvc_q8  = (kv_type == KvCacheType::Q8_0) ? static_cast<const CpuMlaKv576Q8Pos *>(kv_cache) : nullptr;
    const auto * kvc_q4  = (kv_type == KvCacheType::Q4_0) ? static_cast<const CpuMlaKv576Q4Pos *>(kv_cache) : nullptr;
    const auto * kvc_f16 = (kv_type == KvCacheType::F16)  ? static_cast<const uint16_t *>(kv_cache) : nullptr;
    constexpr int k_grps_k = D_K >> 5; // 18

    struct KbMeta {
        int kb, np, kp, nk_cores;
        int ns_k[3];
        int k_off[3];
        uint64_t k_bo_off[3];
        uint64_t v_bo_off[3];
    };

    for (int kb_sup = 0; kb_sup < kv_max; kb_sup += KV_SUPER) {
        const bool is_last_super = (kb_sup + KV_SUPER >= kv_max);
        KbMeta metas[MAX_SUPER];
        int n_kb = 0;

        // 1. Pre-pack all KV blocks in this super-block ONCE (INT8 or BF16 K + per-channel INT8 V!)
        const auto tp0 = std::chrono::steady_clock::now();
        for (int kb = kb_sup; kb < std::min(kv_max, kb_sup + KV_SUPER); kb += KV_BLK) {
            KbMeta & bm = metas[n_kb];
            bm.kb = kb;
            bm.np = std::min(KV_BLK, kv_max - kb);
            bm.kp = std::max(32, (bm.np + 31) & ~31);
            if (use_i8_qk) Impl::split_n_int8(bm.kp, bm.nk_cores, bm.ns_k);
            else           Impl::split_n_bf16(bm.kp, bm.nk_cores, bm.ns_k);
            bm.k_off[0] = 0; bm.k_off[1] = bm.ns_k[0]; bm.k_off[2] = bm.ns_k[0] + bm.ns_k[1];
            for (int c = 0; c < 3; ++c) {
                bm.k_bo_off[c] = static_cast<uint64_t>(n_kb) * k_blk_b[c];
                bm.v_bo_off[c] = static_cast<uint64_t>(n_kb) * v_blk_b[c];
            }

            v_f32.resize(static_cast<size_t>(bm.np) * D_V);
            float * vf_p = v_f32.data();
            float * ksc_blk = use_i8_qk ? (k_scales.data() + static_cast<size_t>(n_kb) * KV_BLK) : nullptr;
            run_parallel_work(&pool, bm.kp, 16, [&](int p0, int p1) {
                alignas(64) float    row_f[D_K];
                alignas(64) uint16_t row_bf[D_K];
                alignas(64) int8_t   row_i8[D_K];
                for (int p = p0; p < p1; ++p) {
                    int core = 0, ln = p;
                    if (bm.nk_cores == 3) {
                        if (p >= bm.k_off[2])      { core = 2; ln = p - bm.k_off[2]; }
                        else if (p >= bm.k_off[1]) { core = 1; ln = p - bm.k_off[1]; }
                    }
                    if (use_i8_qk) {
                        auto * dst_base = static_cast<int8_t *>(impl_->boAttK[core].cpu) + bm.k_bo_off[core];
                        const int ng = ln >> 5, ni = ln & 31;
                        if (p < bm.np) {
                            const int pos_idx = kb + p;
                            if (kvc_q8)      dequant_q8_kv_to_f32(kvc_q8[pos_idx].qs, kvc_q8[pos_idx].d, D_K, row_f);
                            else if (kvc_q4) dequant_q4_kv_to_f32(kvc_q4[pos_idx].qs, kvc_q4[pos_idx].d, D_K, row_f);
                            else             dequant_f16_kv_to_f32(kvc_f16 + static_cast<size_t>(pos_idx) * D_K, D_K, row_f);
                            ksc_blk[p] = quantize_row_i8_neon(row_f, row_i8, D_K);
                            for (int kg = 0; kg < k_grps_k; ++kg) {
                                const size_t idx = ((static_cast<size_t>(ng) * k_grps_k + kg) * 32 + ni) * 32;
                                std::memcpy(dst_base + idx, row_i8 + kg * 32, 32);
                            }
                            std::memcpy(vf_p + static_cast<size_t>(p) * D_V, row_f, D_V * sizeof(float));
                        } else {
                            ksc_blk[p] = 0.0f;
                            for (int kg = 0; kg < k_grps_k; ++kg) {
                                const size_t idx = ((static_cast<size_t>(ng) * k_grps_k + kg) * 32 + ni) * 32;
                                std::memset(dst_base + idx, 0, 32);
                            }
                        }
                    } else {
                        auto * dst_base = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(impl_->boAttK[core].cpu) + bm.k_bo_off[core]);
                        const int ng = ln >> 4, ni = ln & 15;
                        if (p < bm.np) {
                            const int pos_idx = kb + p;
                            if (kvc_q8)      dequant_q8_kv_to_f32(kvc_q8[pos_idx].qs, kvc_q8[pos_idx].d, D_K, row_f);
                            else if (kvc_q4) dequant_q4_kv_to_f32(kvc_q4[pos_idx].qs, kvc_q4[pos_idx].d, D_K, row_f);
                            else             dequant_f16_kv_to_f32(kvc_f16 + static_cast<size_t>(pos_idx) * D_K, D_K, row_f);
                            f32_scale_to_bf16_row_neon(row_f, 1.0f, row_bf, D_K);
                            for (int kg = 0; kg < k_grps_k; ++kg) {
                                const size_t idx = ((static_cast<size_t>(ng) * k_grps_k + kg) * 16 + ni) * 32;
                                std::memcpy(dst_base + idx, row_bf + kg * 32, 64);
                            }
                            std::memcpy(vf_p + static_cast<size_t>(p) * D_V, row_f, D_V * sizeof(float));
                        } else {
                            for (int kg = 0; kg < k_grps_k; ++kg) {
                                const size_t idx = ((static_cast<size_t>(ng) * k_grps_k + kg) * 16 + ni) * 32;
                                std::memset(dst_base + idx, 0, 64);
                            }
                        }
                    }
                }
            });

            // Pack transposed V[D_V=512, kp] into INT8 (N/32, K/32, 32, 32) + per-channel scale!
            const int k_grps_v = bm.kp >> 5;
            float * vsc_blk = v_scales.data() + static_cast<size_t>(n_kb) * D_V;
            run_parallel_work(&pool, D_V / 32, 2, [&](int g0, int g1) {
                alignas(64) float col_buf[KV_BLK];
                for (int dg = g0; dg < g1; ++dg) {
                    const int d_base = dg * 32;
                    int core = 0, ln_base = d_base;
                    if (nv_cores == 3) {
                        if (d_base >= v_off[2])      { core = 2; ln_base = d_base - v_off[2]; }
                        else if (d_base >= v_off[1]) { core = 1; ln_base = d_base - v_off[1]; }
                    }
                    const int ng = ln_base >> 5;
                    auto * dst_base = static_cast<int8_t *>(impl_->boAttV[core].cpu) + bm.v_bo_off[core];
                    for (int ni = 0; ni < 32; ++ni) {
                        const int d = d_base + ni;
                        float amax = 0.0f;
                        for (int p = 0; p < bm.np; ++p) {
                            const float v = vf_p[static_cast<size_t>(p) * D_V + d];
                            col_buf[p] = v;
                            const float av = std::fabs(v);
                            if (av > amax) amax = av;
                        }
                        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                        vsc_blk[d] = amax / 127.0f;
                        const float32x4_t vinv = vdupq_n_f32(inv);
                        for (int kg = 0; kg < k_grps_v; ++kg) {
                            const int p_base = kg * 32;
                            int8_t * row_d = dst_base + ((static_cast<size_t>(ng) * k_grps_v + kg) * 32 + ni) * 32;
                            const int p_lim = std::min(32, bm.np - p_base);
                            int ki = 0;
                            for (; ki + 16 <= p_lim; ki += 16) {
                                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col_buf + p_base + ki +  0), vinv));
                                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col_buf + p_base + ki +  4), vinv));
                                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col_buf + p_base + ki +  8), vinv));
                                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col_buf + p_base + ki + 12), vinv));
                                int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                                int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                                vst1q_s8(row_d + ki, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                            }
                            for (; ki < p_lim; ++ki) {
                                int qv = static_cast<int>(std::lrintf(col_buf[p_base + ki] * inv));
                                row_d[ki] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
                            }
                            for (; ki < 32; ++ki) row_d[ki] = 0;
                        }
                    }
                }
            });
            ++n_kb;
        }
        for (int c = 0; c < 3; ++c) {
            bo_sync(impl_->fd, impl_->boAttK[c], RKNPU_MEM_SYNC_TO_DEVICE, static_cast<uint64_t>(n_kb) * k_blk_b[c]);
        }
        for (int c = 0; c < nv_cores; ++c) {
            bo_sync(impl_->fd, impl_->boAttV[c], RKNPU_MEM_SYNC_TO_DEVICE, static_cast<uint64_t>(n_kb) * v_blk_b[c]);
        }
        impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        // 2. Query-outer loop: keeps out_tile[M, 512] (1 MiB) and Q_tile (288-576 KiB) 100% L3-resident!
        float * out_tile_p  = out_tile.data();
        float * psc_p       = p_scales.data();

        for (int t0 = 0; t0 < T; t0 += T_BLK) {
            const int nt = std::min(T_BLK, T - t0);
            int max_pos_blk = -1;
            for (int t = t0; t < t0 + nt; ++t) max_pos_blk = std::max(max_pos_blk, pos[t]);
            if (max_pos_blk < kb_sup) {
                if (is_last_super && !single_super) {
                    const int M = nt * n_heads;
                    const int row_base = t0 * n_heads;
                    const float * li_p = l_i.data();
                    run_parallel_work(&pool, M, 32, [&](int r0, int r1) {
                        for (int r = r0; r < r1; ++r) {
                            const float inv = (li_p[row_base + r] > 0.0f) ? (1.0f / li_p[row_base + r]) : 0.0f;
                            const float32x4_t vinv = vdupq_n_f32(inv);
                            float * op = out + static_cast<size_t>(row_base + r) * D_V;
                            for (int d = 0; d < D_V; d += 8) {
                                vst1q_f32(op + d + 0, vmulq_f32(vld1q_f32(op + d + 0), vinv));
                                vst1q_f32(op + d + 4, vmulq_f32(vld1q_f32(op + d + 4), vinv));
                            }
                        }
                    });
                }
                continue;
            }

            const int M = nt * n_heads;
            const int row_base = t0 * n_heads;
            const size_t q_bytes = static_cast<size_t>(M) * D_K * (use_i8_qk ? 1ULL : 2ULL);

            uint16_t * q_tile_p = use_i8_qk ? nullptr : (single_super ? q_bf16.data() : (q_bf16.data() + static_cast<size_t>(row_base) * D_K));
            int8_t *   q_i8_p   = use_i8_qk ? (single_super ? q_i8.data() : (q_i8.data() + static_cast<size_t>(row_base) * D_K)) : nullptr;
            float *    qsc_p    = use_i8_qk ? (single_super ? q_scales.data() : (q_scales.data() + row_base)) : nullptr;

            if (single_super) {
                // Convert Q for this t0 tile ONCE (288-576 KiB, stays in L2/L3 across all bi!)
                const auto tq0 = std::chrono::steady_clock::now();
                if (use_i8_qk) {
                    run_parallel_work(&pool, M, 32, [&](int r0, int r1) {
                        for (int r = r0; r < r1; ++r) {
                            qsc_p[r] = quantize_row_i8_neon(q576 + static_cast<size_t>(row_base + r) * D_K,
                                                            q_i8_p + static_cast<size_t>(r) * D_K, D_K) * scale;
                        }
                    });
                } else {
                    run_parallel_work(&pool, M, 32, [&](int r0, int r1) {
                        for (int r = r0; r < r1; ++r) {
                            f32_scale_to_bf16_row_neon(q576 + static_cast<size_t>(row_base + r) * D_K, scale,
                                                       q_tile_p + static_cast<size_t>(r) * D_K, D_K);
                        }
                    });
                }
                impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
            }

            float * mi_p = single_super ? m_i.data() : (m_i.data() + row_base);
            float * li_p = single_super ? l_i.data() : (l_i.data() + row_base);
            if (single_super) {
                for (int r = 0; r < M; ++r) { mi_p[r] = -FLT_MAX; li_p[r] = 0.0f; }
                std::memset(out_tile_p, 0, static_cast<size_t>(M) * D_V * sizeof(float));
            } else {
                std::memcpy(out_tile_p, out + static_cast<size_t>(row_base) * D_V, static_cast<size_t>(M) * D_V * sizeof(float));
            }

            for (int bi = 0; bi < n_kb; ++bi) {
                const KbMeta & bm = metas[bi];
                if (max_pos_blk < bm.kb) break;

                const auto tc0 = std::chrono::steady_clock::now();
                std::memcpy(ds.boA.cpu, use_i8_qk ? static_cast<const void *>(q_i8_p) : static_cast<const void *>(q_tile_p), q_bytes);
                bo_sync(impl_->fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, q_bytes);
                impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

                // 2a. NPU Q * K^T -> scores in ds.boC[0..nk_cores-1] (INT8 single-submit @ 2.2 TOPS or BF16!)
                if (use_i8_qk) {
                    if (!impl_->run_npu_int8_raw(0, M, D_K, bm.nk_cores, bm.ns_k, impl_->boAttK, bm.k_bo_off)) return false;
                } else {
                    if (!impl_->run_npu_bf16_raw(0, M, D_K, bm.nk_cores, bm.ns_k, impl_->boAttK, bm.k_bo_off)) return false;
                }

                // 2b. 8-core NEON causal mask + online softmax + direct INT8 P into ds.boA.cpu!
                const auto ts0 = std::chrono::steady_clock::now();
                auto * p_dst_all = static_cast<int8_t *>(ds.boA.cpu);
                const float * ksc_blk = use_i8_qk ? (k_scales.data() + static_cast<size_t>(bi) * KV_BLK) : nullptr;
                run_parallel_work(&pool, M, 16, [&](int r0, int r1) {
                    alignas(64) float sc[KV_BLK];
                    for (int r = r0; r < r1; ++r) {
                        const int t    = t0 + r / n_heads;
                        const int v_np = std::min(bm.np, pos[t] - bm.kb + 1);
                        int8_t * pd    = p_dst_all + static_cast<size_t>(r) * bm.kp;
                        if (v_np <= 0) {
                            psc_p[r] = 0.0f;
                            std::memset(pd, 0, static_cast<size_t>(bm.kp));
                            continue;
                        }
                        float m_tile = -FLT_MAX;
                        if (use_i8_qk) {
                            const float qs = qsc_p[r];
                            const float32x4_t vqs = vdupq_n_f32(qs);
                            for (int c = 0; c < bm.nk_cores; ++c) {
                                const int c0 = bm.k_off[c];
                                if (c0 >= v_np) break;
                                const int cn = std::min(bm.ns_k[c], v_np - c0);
                                const auto * src = static_cast<const int32_t *>(ds.boC[c].cpu) + static_cast<size_t>(r) * bm.ns_k[c];
                                const float * ks = ksc_blk + c0;
                                int j = 0;
                                float32x4_t vmax = vdupq_n_f32(-FLT_MAX);
                                for (; j + 4 <= cn; j += 4) {
                                    const float32x4_t v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(src + j)), vmulq_f32(vqs, vld1q_f32(ks + j)));
                                    vst1q_f32(sc + c0 + j, v);
                                    vmax = vmaxq_f32(vmax, v);
                                }
                                m_tile = std::max(m_tile, vmaxvq_f32(vmax));
                                for (; j < cn; ++j) {
                                    const float v = static_cast<float>(src[j]) * qs * ks[j];
                                    sc[c0 + j] = v;
                                    if (v > m_tile) m_tile = v;
                                }
                            }
                        } else {
                            for (int c = 0; c < bm.nk_cores; ++c) {
                                const int c0 = bm.k_off[c];
                                if (c0 >= v_np) break;
                                const int cn = std::min(bm.ns_k[c], v_np - c0);
                                const auto * src = static_cast<const float *>(ds.boC[c].cpu) + static_cast<size_t>(r) * bm.ns_k[c];
                                int j = 0;
                                float32x4_t vmax = vdupq_n_f32(-FLT_MAX);
                                for (; j + 4 <= cn; j += 4) {
                                    const float32x4_t v = vld1q_f32(src + j);
                                    vst1q_f32(sc + c0 + j, v);
                                    vmax = vmaxq_f32(vmax, v);
                                }
                                m_tile = std::max(m_tile, vmaxvq_f32(vmax));
                                for (; j < cn; ++j) {
                                    sc[c0 + j] = src[j];
                                    if (src[j] > m_tile) m_tile = src[j];
                                }
                            }
                        }

                        const float m_old = mi_p[r];
                        const float m_new = std::max(m_old, m_tile);
                        if (m_old != -FLT_MAX) {
                            const float alpha = std::exp(m_old - m_new);
                            li_p[r] *= alpha;
                            if (alpha != 1.0f) {
                                const float32x4_t va = vdupq_n_f32(alpha);
                                float * op = out_tile_p + static_cast<size_t>(r) * D_V;
                                for (int d = 0; d < D_V; d += 8) {
                                    vst1q_f32(op + d + 0, vmulq_f32(vld1q_f32(op + d + 0), va));
                                    vst1q_f32(op + d + 4, vmulq_f32(vld1q_f32(op + d + 4), va));
                                }
                            }
                        }

                        const float max_p = std::exp(m_tile - m_new);
                        const float inv_p = (max_p > 1e-30f) ? (127.0f / max_p) : 0.0f;
                        psc_p[r] = max_p / 127.0f;
                        const float32x4_t vmn   = vdupq_n_f32(m_new);
                        const float32x4_t vinvp = vdupq_n_f32(inv_p);
                        float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
                        int p = 0;
                        for (; p + 16 <= v_np; p += 16) {
                            const float32x4_t e0 = npu_vexpq_f32(vsubq_f32(vld1q_f32(sc + p +  0), vmn));
                            const float32x4_t e1 = npu_vexpq_f32(vsubq_f32(vld1q_f32(sc + p +  4), vmn));
                            const float32x4_t e2 = npu_vexpq_f32(vsubq_f32(vld1q_f32(sc + p +  8), vmn));
                            const float32x4_t e3 = npu_vexpq_f32(vsubq_f32(vld1q_f32(sc + p + 12), vmn));
                            vsum0 = vaddq_f32(vsum0, vaddq_f32(e0, e1));
                            vsum1 = vaddq_f32(vsum1, vaddq_f32(e2, e3));
                            int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e0, vinvp))),
                                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e1, vinvp))));
                            int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e2, vinvp))),
                                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e3, vinvp))));
                            vst1q_s8(pd + p, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                        }
                        float l_tile = vaddvq_f32(vaddq_f32(vsum0, vsum1));
                        for (; p < v_np; ++p) {
                            const float e = std::exp(sc[p] - m_new);
                            l_tile += e;
                            int qv = static_cast<int>(std::lrintf(e * inv_p));
                            pd[p] = static_cast<int8_t>(std::max(0, std::min(127, qv)));
                        }
                        if (v_np < bm.kp) std::memset(pd + v_np, 0, static_cast<size_t>(bm.kp - v_np));
                        li_p[r] += l_tile;
                        mi_p[r]  = m_new;
                    }
                });
                const size_t p_bytes = static_cast<size_t>(M) * bm.kp;
                bo_sync(impl_->fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, p_bytes);
                impl_->st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

                // 2c. NPU INT8 P * V -> INT32 dO in ds.boC[0..nv_cores-1] (2.3 TOPS, 1 single submit!)
                if (!impl_->run_npu_int8_raw(0, M, bm.kp, nv_cores, ns_v, impl_->boAttV, bm.v_bo_off)) return false;

                // 2d. 8-core NEON dequant + accumulate into L3-resident out_tile!
                const auto td0 = std::chrono::steady_clock::now();
                const float * vsc_blk = v_scales.data() + static_cast<size_t>(bi) * D_V;
                run_parallel_work(&pool, M, 16, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const float ps = psc_p[r];
                        if (ps == 0.0f) continue;
                        const float32x4_t vps = vdupq_n_f32(ps);
                        float * op = out_tile_p + static_cast<size_t>(r) * D_V;
                        for (int c = 0; c < nv_cores; ++c) {
                            const auto * src = static_cast<const int32_t *>(ds.boC[c].cpu) + static_cast<size_t>(r) * ns_v[c];
                            const float * vs = vsc_blk + v_off[c];
                            float * dst = op + v_off[c];
                            const int nc = ns_v[c];
                            for (int d = 0; d < nc; d += 8) {
                                const float32x4_t f0 = vcvtq_f32_s32(vld1q_s32(src + d + 0));
                                const float32x4_t f1 = vcvtq_f32_s32(vld1q_s32(src + d + 4));
                                vst1q_f32(dst + d + 0, vfmaq_f32(vld1q_f32(dst + d + 0), f0, vmulq_f32(vps, vld1q_f32(vs + d + 0))));
                                vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), f1, vmulq_f32(vps, vld1q_f32(vs + d + 4))));
                            }
                        }
                    }
                });
                impl_->st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            }

            // Write out_tile back to out (fusing final 1/l_i normalize on last super-block!)
            const auto tn0 = std::chrono::steady_clock::now();
            if (is_last_super) {
                run_parallel_work(&pool, M, 32, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const float inv = (li_p[r] > 0.0f) ? (1.0f / li_p[r]) : 0.0f;
                        const float32x4_t vinv = vdupq_n_f32(inv);
                        const float * src = out_tile_p + static_cast<size_t>(r) * D_V;
                        float * dst       = out + static_cast<size_t>(row_base + r) * D_V;
                        for (int d = 0; d < D_V; d += 8) {
                            vst1q_f32(dst + d + 0, vmulq_f32(vld1q_f32(src + d + 0), vinv));
                            vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(src + d + 4), vinv));
                        }
                    }
                });
            } else {
                std::memcpy(out + static_cast<size_t>(row_base) * D_V, out_tile_p, static_cast<size_t>(M) * D_V * sizeof(float));
            }
            impl_->st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
        }
    }
    return true;
}

bool RknpuEngine::flash_attn_gqa(ThreadPool & pool,
                                 const float * q,
                                 const void * k_cache,
                                 const void * v_cache,
                                 KvCacheType kv_type,
                                 const int32_t * pos,
                                 float * out,
                                 int T,
                                 int n_head,
                                 int n_kv,
                                 int head_dim,
                                 int max_slots,
                                 int swa_window) {
    if (!available() || !impl_->attn_enabled || T < 16) return false;
    if (head_dim < 64 || head_dim > 512 || (head_dim & 31) != 0) return false;
    if (n_kv < 1 || n_head < n_kv || (n_head % n_kv) != 0) return false;
    if (kv_type != KvCacheType::Q8_0 && kv_type != KvCacheType::Q4_0 && kv_type != KvCacheType::F16) return false;

    const bool is_swa = (swa_window > 0);
    int pos_min = pos[0], pos_max = pos[0];
    for (int t = 1; t < T; ++t) {
        if (pos[t] < pos_min) pos_min = pos[t];
        if (pos[t] > pos_max) pos_max = pos[t];
    }
    const int p_start = (is_swa && pos_min - swa_window + 1 > 0) ? (pos_min - swa_window + 1) : 0;
    const int p_end   = pos_max + 1;
    const int kv_span = p_end - p_start;
    if (kv_span < 48) return false;

    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->degraded) return false;

    const int gqa            = n_head / n_kv;
    constexpr int KV_BLK     = 256;
    constexpr int MAX_SUPER  = 8;
    constexpr int KV_SUPER   = KV_BLK * MAX_SUPER;
    const int T_BLK          = std::max(1, 512 / gqa);
    const int M_max          = std::min(T, T_BLK) * gqa;
    const bool use_i8_qk     = impl_->attn_int8_qk && (impl_->prec_mode != RknpuPrec::Bf16);

    int nv_cores = 3, ns_v[3] = {0, 0, 0};
    Impl::split_n_int8(head_dim, nv_cores, ns_v);
    const int v_off[3] = {0, ns_v[0], ns_v[0] + ns_v[1]};

    const uint64_t k_blk_b[3] = {
        use_i8_qk ? (96ULL * static_cast<uint64_t>(head_dim)) : (96ULL * static_cast<uint64_t>(head_dim) * 2ULL),
        use_i8_qk ? (96ULL * static_cast<uint64_t>(head_dim)) : (80ULL * static_cast<uint64_t>(head_dim) * 2ULL),
        use_i8_qk ? (64ULL * static_cast<uint64_t>(head_dim)) : (80ULL * static_cast<uint64_t>(head_dim) * 2ULL)
    };
    const uint64_t v_blk_b[3] = {
        static_cast<uint64_t>(ns_v[0]) * KV_BLK,
        static_cast<uint64_t>(ns_v[1]) * KV_BLK,
        static_cast<uint64_t>(ns_v[2]) * KV_BLK
    };
    const size_t k_need[3] = {
        static_cast<size_t>(k_blk_b[0] * MAX_SUPER),
        static_cast<size_t>(k_blk_b[1] * MAX_SUPER),
        static_cast<size_t>(k_blk_b[2] * MAX_SUPER)
    };
    const size_t v_need[3] = {
        static_cast<size_t>(v_blk_b[0] * MAX_SUPER),
        static_cast<size_t>(v_blk_b[1] * MAX_SUPER),
        static_cast<size_t>(v_blk_b[2] * MAX_SUPER)
    };
    const size_t a_need = static_cast<size_t>(M_max) * static_cast<size_t>(std::max(head_dim, KV_BLK)) * (use_i8_qk ? 1ULL : 2ULL);
    const size_t c_need[3] = {
        static_cast<size_t>(M_max) * static_cast<size_t>(std::max(ns_v[0], 96)) * 4ULL,
        static_cast<size_t>(M_max) * static_cast<size_t>(std::max(ns_v[1], 96)) * 4ULL,
        static_cast<size_t>(M_max) * static_cast<size_t>(std::max(ns_v[2], 80)) * 4ULL
    };
    if (!impl_->ensure_scratch_sizes(0, a_need, c_need, 3)) return false;
    if (!impl_->ensure_attn_bos(k_need, 3, v_need, nv_cores)) return false;

    auto & ds              = impl_->domains[0];
    const size_t q8_stride = npu_g4_kv_q8_stride(head_dim);
    const size_t q4_stride = npu_g4_kv_q4_stride(head_dim);
    const int half_hd      = head_dim >> 1;
    const auto * kb_u8     = static_cast<const uint8_t *>(k_cache);
    const auto * vb_u8     = static_cast<const uint8_t *>(v_cache);
    const auto * kb_f16    = static_cast<const uint16_t *>(k_cache);
    const auto * vb_f16    = static_cast<const uint16_t *>(v_cache);
    const int k_grps_k     = head_dim >> 5;
    const int rows_per_kv  = T * gqa;
    const bool single_super = (kv_span <= KV_SUPER);

    auto & q_bf16   = impl_->att_q_bf16;
    auto & q_i8     = impl_->att_q_i8;
    auto & q_scales = impl_->att_q_scales;
    auto & k_scales = impl_->att_k_scales;
    auto & v_f32    = impl_->att_v_f32;
    auto & v_scales = impl_->att_v_scales;
    auto & p_scales = impl_->att_p_scales;
    auto & out_tile = impl_->att_out_tile;
    auto & m_i      = impl_->att_m_i;
    auto & l_i      = impl_->att_l_i;

    const int q_rows_alloc = single_super ? M_max : rows_per_kv;
    if (use_i8_qk) {
        q_i8.resize(static_cast<size_t>(q_rows_alloc) * head_dim);
        q_scales.resize(static_cast<size_t>(q_rows_alloc));
        k_scales.resize(static_cast<size_t>(MAX_SUPER) * KV_BLK);
    } else {
        q_bf16.resize(static_cast<size_t>(q_rows_alloc) * head_dim);
    }
    p_scales.resize(static_cast<size_t>(M_max));
    out_tile.resize(static_cast<size_t>(M_max) * head_dim);
    v_scales.resize(static_cast<size_t>(MAX_SUPER) * head_dim);

    struct KbMeta {
        int kb, np, kp, nk_cores;
        int ns_k[3];
        int k_off[3];
        uint64_t k_bo_off[3];
        uint64_t v_bo_off[3];
    };

    if (!single_super) {
        std::memset(out, 0, static_cast<size_t>(T) * n_head * head_dim * sizeof(float));
    }

    for (int kvh = 0; kvh < n_kv; ++kvh) {
        if (!single_super) {
            m_i.assign(static_cast<size_t>(rows_per_kv), -FLT_MAX);
            l_i.assign(static_cast<size_t>(rows_per_kv), 0.0f);
            // Long context (>2048 KV): convert all Q rows for this KV head ONCE across all super-blocks!
            const auto tq_all0 = std::chrono::steady_clock::now();
            if (use_i8_qk) {
                int8_t * qi = q_i8.data();
                float * qs  = q_scales.data();
                run_parallel_work(&pool, rows_per_kv, 32, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const int t  = r / gqa;
                        const int gi = r % gqa;
                        const float * qrow = q + (static_cast<size_t>(t) * n_head + (kvh * gqa + gi)) * head_dim;
                        qs[r] = quantize_row_i8_neon(qrow, qi + static_cast<size_t>(r) * head_dim, head_dim);
                    }
                });
            } else {
                uint16_t * qb = q_bf16.data();
                run_parallel_work(&pool, T, 16, [&](int it0, int it1) {
                    for (int it = it0; it < it1; ++it) {
                        const float * qbase = q + (static_cast<size_t>(it) * n_head + kvh * gqa) * head_dim;
                        f32_scale_to_bf16_row_neon(qbase, 1.0f, qb + static_cast<size_t>(it) * gqa * head_dim, gqa * head_dim);
                    }
                });
            }
            impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq_all0).count();
        } else {
            m_i.resize(static_cast<size_t>(M_max));
            l_i.resize(static_cast<size_t>(M_max));
        }

        for (int kb_sup = p_start; kb_sup < p_end; kb_sup += KV_SUPER) {
            const bool is_last_super = (kb_sup + KV_SUPER >= p_end);
            KbMeta metas[MAX_SUPER];
            int n_kb = 0;

            const auto tp0 = std::chrono::steady_clock::now();
            for (int kb = kb_sup; kb < std::min(p_end, kb_sup + KV_SUPER); kb += KV_BLK) {
                KbMeta & bm = metas[n_kb];
                bm.kb = kb;
                bm.np = std::min(KV_BLK, p_end - kb);
                bm.kp = std::max(32, (bm.np + 31) & ~31);
                if (use_i8_qk) Impl::split_n_int8(bm.kp, bm.nk_cores, bm.ns_k);
                else           Impl::split_n_bf16(bm.kp, bm.nk_cores, bm.ns_k);
                bm.k_off[0] = 0; bm.k_off[1] = bm.ns_k[0]; bm.k_off[2] = bm.ns_k[0] + bm.ns_k[1];
                for (int c = 0; c < 3; ++c) {
                    bm.k_bo_off[c] = static_cast<uint64_t>(n_kb) * k_blk_b[c];
                    bm.v_bo_off[c] = static_cast<uint64_t>(n_kb) * v_blk_b[c];
                }

                v_f32.resize(static_cast<size_t>(bm.np) * head_dim);
                float * vf_p = v_f32.data();
                float * ksc_blk = use_i8_qk ? (k_scales.data() + static_cast<size_t>(n_kb) * KV_BLK) : nullptr;
                run_parallel_work(&pool, bm.kp, 16, [&](int p0, int p1) {
                    alignas(64) float    k_f32[512];
                    alignas(64) uint16_t k_bf[512];
                    alignas(64) int8_t   k_i8[512];
                    for (int p = p0; p < p1; ++p) {
                        int core = 0, ln = p;
                        if (bm.nk_cores == 3) {
                            if (p >= bm.k_off[2])      { core = 2; ln = p - bm.k_off[2]; }
                            else if (p >= bm.k_off[1]) { core = 1; ln = p - bm.k_off[1]; }
                        }
                        if (use_i8_qk) {
                            auto * dst_base = static_cast<int8_t *>(impl_->boAttK[core].cpu) + bm.k_bo_off[core];
                            const int ng = ln >> 5, ni = ln & 31;
                            if (p < bm.np) {
                                const int slot = is_swa ? ((kb + p) % max_slots) : (kb + p);
                                const size_t h_idx = static_cast<size_t>(slot) * n_kv + kvh;
                                float * v_dst = vf_p + static_cast<size_t>(p) * head_dim;
                                if (kv_type == KvCacheType::Q8_0) {
                                    dequant_q8_kv_to_f32(reinterpret_cast<const int8_t *>(kb_u8 + h_idx * q8_stride),
                                                         reinterpret_cast<const uint16_t *>(kb_u8 + h_idx * q8_stride + head_dim),
                                                         head_dim, k_f32);
                                    dequant_q8_kv_to_f32(reinterpret_cast<const int8_t *>(vb_u8 + h_idx * q8_stride),
                                                         reinterpret_cast<const uint16_t *>(vb_u8 + h_idx * q8_stride + head_dim),
                                                         head_dim, v_dst);
                                } else if (kv_type == KvCacheType::Q4_0) {
                                    dequant_q4_kv_to_f32(kb_u8 + h_idx * q4_stride,
                                                         reinterpret_cast<const uint16_t *>(kb_u8 + h_idx * q4_stride + half_hd),
                                                         head_dim, k_f32);
                                    dequant_q4_kv_to_f32(vb_u8 + h_idx * q4_stride,
                                                         reinterpret_cast<const uint16_t *>(vb_u8 + h_idx * q4_stride + half_hd),
                                                         head_dim, v_dst);
                                } else {
                                    dequant_f16_kv_to_f32(kb_f16 + h_idx * head_dim, head_dim, k_f32);
                                    dequant_f16_kv_to_f32(vb_f16 + h_idx * head_dim, head_dim, v_dst);
                                }
                                ksc_blk[p] = quantize_row_i8_neon(k_f32, k_i8, head_dim);
                                for (int kg = 0; kg < k_grps_k; ++kg) {
                                    const size_t idx = ((static_cast<size_t>(ng) * k_grps_k + kg) * 32 + ni) * 32;
                                    std::memcpy(dst_base + idx, k_i8 + kg * 32, 32);
                                }
                            } else {
                                ksc_blk[p] = 0.0f;
                                for (int kg = 0; kg < k_grps_k; ++kg) {
                                    const size_t idx = ((static_cast<size_t>(ng) * k_grps_k + kg) * 32 + ni) * 32;
                                    std::memset(dst_base + idx, 0, 32);
                                }
                            }
                        } else {
                            auto * dst_base = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(impl_->boAttK[core].cpu) + bm.k_bo_off[core]);
                            const int ng = ln >> 4, ni = ln & 15;
                            if (p < bm.np) {
                                const int slot = is_swa ? ((kb + p) % max_slots) : (kb + p);
                                const size_t h_idx = static_cast<size_t>(slot) * n_kv + kvh;
                                float * v_dst = vf_p + static_cast<size_t>(p) * head_dim;
                                if (kv_type == KvCacheType::Q8_0) {
                                    dequant_q8_kv_to_bf16(reinterpret_cast<const int8_t *>(kb_u8 + h_idx * q8_stride),
                                                          reinterpret_cast<const uint16_t *>(kb_u8 + h_idx * q8_stride + head_dim),
                                                          head_dim, k_bf);
                                    dequant_q8_kv_to_f32(reinterpret_cast<const int8_t *>(vb_u8 + h_idx * q8_stride),
                                                         reinterpret_cast<const uint16_t *>(vb_u8 + h_idx * q8_stride + head_dim),
                                                         head_dim, v_dst);
                                } else if (kv_type == KvCacheType::Q4_0) {
                                    dequant_q4_kv_to_bf16(kb_u8 + h_idx * q4_stride,
                                                          reinterpret_cast<const uint16_t *>(kb_u8 + h_idx * q4_stride + half_hd),
                                                          head_dim, k_bf);
                                    dequant_q4_kv_to_f32(vb_u8 + h_idx * q4_stride,
                                                         reinterpret_cast<const uint16_t *>(vb_u8 + h_idx * q4_stride + half_hd),
                                                         head_dim, v_dst);
                                } else {
                                    dequant_f16_kv_to_bf16(kb_f16 + h_idx * head_dim, head_dim, k_bf);
                                    dequant_f16_kv_to_f32(vb_f16 + h_idx * head_dim, head_dim, v_dst);
                                }
                                for (int kg = 0; kg < k_grps_k; ++kg) {
                                    const size_t idx = ((static_cast<size_t>(ng) * k_grps_k + kg) * 16 + ni) * 32;
                                    std::memcpy(dst_base + idx, k_bf + kg * 32, 64);
                                }
                            } else {
                                for (int kg = 0; kg < k_grps_k; ++kg) {
                                    const size_t idx = ((static_cast<size_t>(ng) * k_grps_k + kg) * 16 + ni) * 32;
                                    std::memset(dst_base + idx, 0, 64);
                                }
                            }
                        }
                    }
                });

                const int k_grps_v = bm.kp >> 5;
                float * vsc_blk = v_scales.data() + static_cast<size_t>(n_kb) * head_dim;
                run_parallel_work(&pool, head_dim / 32, 2, [&](int g0, int g1) {
                    alignas(64) float col_buf[KV_BLK];
                    for (int dg = g0; dg < g1; ++dg) {
                        const int d_base = dg * 32;
                        int core = 0, ln_base = d_base;
                        if (nv_cores == 3) {
                            if (d_base >= v_off[2])      { core = 2; ln_base = d_base - v_off[2]; }
                            else if (d_base >= v_off[1]) { core = 1; ln_base = d_base - v_off[1]; }
                        }
                        const int ng = ln_base >> 5;
                        auto * dst_base = static_cast<int8_t *>(impl_->boAttV[core].cpu) + bm.v_bo_off[core];
                        for (int ni = 0; ni < 32; ++ni) {
                            const int d = d_base + ni;
                            float amax = 0.0f;
                            for (int p = 0; p < bm.np; ++p) {
                                const float v = vf_p[static_cast<size_t>(p) * head_dim + d];
                                col_buf[p] = v;
                                const float av = std::fabs(v);
                                if (av > amax) amax = av;
                            }
                            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                            vsc_blk[d] = amax / 127.0f;
                            const float32x4_t vinv = vdupq_n_f32(inv);
                            for (int kg = 0; kg < k_grps_v; ++kg) {
                                const int p_base = kg * 32;
                                int8_t * row_d = dst_base + ((static_cast<size_t>(ng) * k_grps_v + kg) * 32 + ni) * 32;
                                const int p_lim = std::min(32, bm.np - p_base);
                                int ki = 0;
                                for (; ki + 16 <= p_lim; ki += 16) {
                                    int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col_buf + p_base + ki +  0), vinv));
                                    int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col_buf + p_base + ki +  4), vinv));
                                    int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col_buf + p_base + ki +  8), vinv));
                                    int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(col_buf + p_base + ki + 12), vinv));
                                    int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                                    int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                                    vst1q_s8(row_d + ki, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                                }
                                for (; ki < p_lim; ++ki) {
                                    int qv = static_cast<int>(std::lrintf(col_buf[p_base + ki] * inv));
                                    row_d[ki] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
                                }
                                for (; ki < 32; ++ki) row_d[ki] = 0;
                            }
                        }
                    }
                });
                ++n_kb;
            }
            for (int c = 0; c < 3; ++c) {
                bo_sync(impl_->fd, impl_->boAttK[c], RKNPU_MEM_SYNC_TO_DEVICE, static_cast<uint64_t>(n_kb) * k_blk_b[c]);
            }
            for (int c = 0; c < nv_cores; ++c) {
                bo_sync(impl_->fd, impl_->boAttV[c], RKNPU_MEM_SYNC_TO_DEVICE, static_cast<uint64_t>(n_kb) * v_blk_b[c]);
            }
            impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

            float * out_tile_p  = out_tile.data();
            float * psc_p       = p_scales.data();

            for (int t0 = 0; t0 < T; t0 += T_BLK) {
                const int nt = std::min(T_BLK, T - t0);
                bool any_sup = false;
                for (int t = t0; t < t0 + nt; ++t) {
                    const int qp = pos[t];
                    const int p_lo = is_swa ? std::max(0, qp - swa_window + 1) : 0;
                    if (qp >= kb_sup && p_lo < std::min(p_end, kb_sup + KV_SUPER)) { any_sup = true; break; }
                }
                const int M = nt * gqa;
                const int row_base = t0 * gqa;
                if (!any_sup) {
                    if (is_last_super && !single_super) {
                        const float * li_p = l_i.data() + row_base;
                        run_parallel_work(&pool, M, 32, [&](int r0, int r1) {
                            for (int r = r0; r < r1; ++r) {
                                const int t  = t0 + r / gqa;
                                const int gi = r % gqa;
                                const float inv = (li_p[r] > 0.0f) ? (1.0f / li_p[r]) : 0.0f;
                                const float32x4_t vinv = vdupq_n_f32(inv);
                                float * op = out + (static_cast<size_t>(t) * n_head + (kvh * gqa + gi)) * head_dim;
                                for (int d = 0; d < head_dim; d += 8) {
                                    vst1q_f32(op + d + 0, vmulq_f32(vld1q_f32(op + d + 0), vinv));
                                    vst1q_f32(op + d + 4, vmulq_f32(vld1q_f32(op + d + 4), vinv));
                                }
                            }
                        });
                    }
                    continue;
                }

                const size_t q_bytes = static_cast<size_t>(M) * head_dim * (use_i8_qk ? 1ULL : 2ULL);
                uint16_t * q_tile_p = use_i8_qk ? nullptr : (single_super ? q_bf16.data() : (q_bf16.data() + static_cast<size_t>(row_base) * head_dim));
                int8_t *   q_i8_p   = use_i8_qk ? (single_super ? q_i8.data() : (q_i8.data() + static_cast<size_t>(row_base) * head_dim)) : nullptr;
                float *    qsc_p    = use_i8_qk ? (single_super ? q_scales.data() : (q_scales.data() + row_base)) : nullptr;

                if (single_super) {
                    const auto tq0 = std::chrono::steady_clock::now();
                    if (use_i8_qk) {
                        run_parallel_work(&pool, M, 32, [&](int r0, int r1) {
                            for (int r = r0; r < r1; ++r) {
                                const int t  = t0 + r / gqa;
                                const int gi = r % gqa;
                                const float * qrow = q + (static_cast<size_t>(t) * n_head + (kvh * gqa + gi)) * head_dim;
                                qsc_p[r] = quantize_row_i8_neon(qrow, q_i8_p + static_cast<size_t>(r) * head_dim, head_dim);
                            }
                        });
                    } else {
                        run_parallel_work(&pool, nt, 16, [&](int it0, int it1) {
                            for (int it = it0; it < it1; ++it) {
                                const float * qbase = q + (static_cast<size_t>(t0 + it) * n_head + kvh * gqa) * head_dim;
                                f32_scale_to_bf16_row_neon(qbase, 1.0f, q_tile_p + static_cast<size_t>(it) * gqa * head_dim, gqa * head_dim);
                            }
                        });
                    }
                    impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
                }

                float * mi_p = single_super ? m_i.data() : (m_i.data() + row_base);
                float * li_p = single_super ? l_i.data() : (l_i.data() + row_base);
                if (single_super) {
                    for (int r = 0; r < M; ++r) { mi_p[r] = -FLT_MAX; li_p[r] = 0.0f; }
                    std::memset(out_tile_p, 0, static_cast<size_t>(M) * head_dim * sizeof(float));
                } else {
                    for (int it = 0; it < nt; ++it) {
                        std::memcpy(out_tile_p + static_cast<size_t>(it) * gqa * head_dim,
                                    out + (static_cast<size_t>(t0 + it) * n_head + kvh * gqa) * head_dim,
                                    static_cast<size_t>(gqa) * head_dim * sizeof(float));
                    }
                }

                for (int bi = 0; bi < n_kb; ++bi) {
                    const KbMeta & bm = metas[bi];
                    bool any_active = false;
                    for (int t = t0; t < t0 + nt; ++t) {
                        const int qp = pos[t];
                        const int p_lo = is_swa ? std::max(0, qp - swa_window + 1) : 0;
                        if (qp >= bm.kb && p_lo < bm.kb + bm.np) { any_active = true; break; }
                    }
                    if (!any_active) continue;

                    const auto tc0 = std::chrono::steady_clock::now();
                    std::memcpy(ds.boA.cpu, use_i8_qk ? static_cast<const void *>(q_i8_p) : static_cast<const void *>(q_tile_p), q_bytes);
                    bo_sync(impl_->fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, q_bytes);
                    impl_->st.act_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

                    if (use_i8_qk) {
                        if (!impl_->run_npu_int8_raw(0, M, head_dim, bm.nk_cores, bm.ns_k, impl_->boAttK, bm.k_bo_off)) return false;
                    } else {
                        if (!impl_->run_npu_bf16_raw(0, M, head_dim, bm.nk_cores, bm.ns_k, impl_->boAttK, bm.k_bo_off)) return false;
                    }

                    const auto ts0 = std::chrono::steady_clock::now();
                    auto * p_dst_all = static_cast<int8_t *>(ds.boA.cpu);
                    const float * ksc_blk = use_i8_qk ? (k_scales.data() + static_cast<size_t>(bi) * KV_BLK) : nullptr;
                    run_parallel_work(&pool, M, 16, [&](int r0, int r1) {
                        alignas(64) float sc[KV_BLK];
                        for (int r = r0; r < r1; ++r) {
                            const int t    = t0 + r / gqa;
                            const int qp   = pos[t];
                            const int p_lo = std::max(0, (is_swa ? std::max(0, qp - swa_window + 1) : 0) - bm.kb);
                            const int p_hi = std::min(bm.np, qp - bm.kb + 1);
                            int8_t * pd    = p_dst_all + static_cast<size_t>(r) * bm.kp;
                            if (p_lo >= p_hi) {
                                psc_p[r] = 0.0f;
                                std::memset(pd, 0, static_cast<size_t>(bm.kp));
                                continue;
                            }
                            float m_tile = -FLT_MAX;
                            if (use_i8_qk) {
                                const float qs = qsc_p[r];
                                const float32x4_t vqs = vdupq_n_f32(qs);
                                for (int c = 0; c < bm.nk_cores; ++c) {
                                    const int c0 = bm.k_off[c];
                                    const int c1 = c0 + bm.ns_k[c];
                                    const int lo = std::max(c0, p_lo);
                                    const int hi = std::min(c1, p_hi);
                                    if (lo >= hi) continue;
                                    const auto * src = static_cast<const int32_t *>(ds.boC[c].cpu) + static_cast<size_t>(r) * bm.ns_k[c] + (lo - c0);
                                    const float * ks = ksc_blk + lo;
                                    const int cn = hi - lo;
                                    int j = 0;
                                    float32x4_t vmax = vdupq_n_f32(-FLT_MAX);
                                    for (; j + 4 <= cn; j += 4) {
                                        const float32x4_t v = vmulq_f32(vcvtq_f32_s32(vld1q_s32(src + j)), vmulq_f32(vqs, vld1q_f32(ks + j)));
                                        vst1q_f32(sc + lo + j, v);
                                        vmax = vmaxq_f32(vmax, v);
                                    }
                                    m_tile = std::max(m_tile, vmaxvq_f32(vmax));
                                    for (; j < cn; ++j) {
                                        const float v = static_cast<float>(src[j]) * qs * ks[j];
                                        sc[lo + j] = v;
                                        if (v > m_tile) m_tile = v;
                                    }
                                }
                            } else {
                                for (int c = 0; c < bm.nk_cores; ++c) {
                                    const int c0 = bm.k_off[c];
                                    const int c1 = c0 + bm.ns_k[c];
                                    const int lo = std::max(c0, p_lo);
                                    const int hi = std::min(c1, p_hi);
                                    if (lo >= hi) continue;
                                    const auto * src = static_cast<const float *>(ds.boC[c].cpu) + static_cast<size_t>(r) * bm.ns_k[c] + (lo - c0);
                                    const int cn = hi - lo;
                                    int j = 0;
                                    float32x4_t vmax = vdupq_n_f32(-FLT_MAX);
                                    for (; j + 4 <= cn; j += 4) {
                                        const float32x4_t v = vld1q_f32(src + j);
                                        vst1q_f32(sc + lo + j, v);
                                        vmax = vmaxq_f32(vmax, v);
                                    }
                                    m_tile = std::max(m_tile, vmaxvq_f32(vmax));
                                    for (; j < cn; ++j) {
                                        sc[lo + j] = src[j];
                                        if (src[j] > m_tile) m_tile = src[j];
                                    }
                                }
                            }

                            const float m_old = mi_p[r];
                            const float m_new = std::max(m_old, m_tile);
                            if (m_old != -FLT_MAX) {
                                const float alpha = std::exp(m_old - m_new);
                                li_p[r] *= alpha;
                                if (alpha != 1.0f) {
                                    const float32x4_t va = vdupq_n_f32(alpha);
                                    float * op = out_tile_p + static_cast<size_t>(r) * head_dim;
                                    for (int d = 0; d < head_dim; d += 8) {
                                        vst1q_f32(op + d + 0, vmulq_f32(vld1q_f32(op + d + 0), va));
                                        vst1q_f32(op + d + 4, vmulq_f32(vld1q_f32(op + d + 4), va));
                                    }
                                }
                            }

                            if (p_lo > 0) std::memset(pd, 0, static_cast<size_t>(p_lo));
                            const float max_p = std::exp(m_tile - m_new);
                            const float inv_p = (max_p > 1e-30f) ? (127.0f / max_p) : 0.0f;
                            psc_p[r] = max_p / 127.0f;
                            const float32x4_t vmn   = vdupq_n_f32(m_new);
                            const float32x4_t vinvp = vdupq_n_f32(inv_p);
                            float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
                            int p = p_lo;
                            for (; p + 16 <= p_hi; p += 16) {
                                const float32x4_t e0 = npu_vexpq_f32(vsubq_f32(vld1q_f32(sc + p +  0), vmn));
                                const float32x4_t e1 = npu_vexpq_f32(vsubq_f32(vld1q_f32(sc + p +  4), vmn));
                                const float32x4_t e2 = npu_vexpq_f32(vsubq_f32(vld1q_f32(sc + p +  8), vmn));
                                const float32x4_t e3 = npu_vexpq_f32(vsubq_f32(vld1q_f32(sc + p + 12), vmn));
                                vsum0 = vaddq_f32(vsum0, vaddq_f32(e0, e1));
                                vsum1 = vaddq_f32(vsum1, vaddq_f32(e2, e3));
                                int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e0, vinvp))),
                                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e1, vinvp))));
                                int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e2, vinvp))),
                                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(e3, vinvp))));
                                vst1q_s8(pd + p, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                            }
                            float l_tile = vaddvq_f32(vaddq_f32(vsum0, vsum1));
                            for (; p < p_hi; ++p) {
                                const float e = std::exp(sc[p] - m_new);
                                l_tile += e;
                                int qv = static_cast<int>(std::lrintf(e * inv_p));
                                pd[p] = static_cast<int8_t>(std::max(0, std::min(127, qv)));
                            }
                            if (p_hi < bm.kp) std::memset(pd + p_hi, 0, static_cast<size_t>(bm.kp - p_hi));
                            li_p[r] += l_tile;
                            mi_p[r]  = m_new;
                        }
                    });
                    const size_t p_bytes = static_cast<size_t>(M) * bm.kp;
                    bo_sync(impl_->fd, ds.boA, RKNPU_MEM_SYNC_TO_DEVICE, p_bytes);
                    impl_->st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

                    if (!impl_->run_npu_int8_raw(0, M, bm.kp, nv_cores, ns_v, impl_->boAttV, bm.v_bo_off)) return false;

                    const auto td0 = std::chrono::steady_clock::now();
                    const float * vsc_blk = v_scales.data() + static_cast<size_t>(bi) * head_dim;
                    run_parallel_work(&pool, M, 16, [&](int r0, int r1) {
                        for (int r = r0; r < r1; ++r) {
                            const float ps = psc_p[r];
                            if (ps == 0.0f) continue;
                            const float32x4_t vps = vdupq_n_f32(ps);
                            float * op = out_tile_p + static_cast<size_t>(r) * head_dim;
                            for (int c = 0; c < nv_cores; ++c) {
                                const auto * src = static_cast<const int32_t *>(ds.boC[c].cpu) + static_cast<size_t>(r) * ns_v[c];
                                const float * vs = vsc_blk + v_off[c];
                                float * dst = op + v_off[c];
                                const int nc = ns_v[c];
                                for (int d = 0; d < nc; d += 8) {
                                    const float32x4_t f0 = vcvtq_f32_s32(vld1q_s32(src + d + 0));
                                    const float32x4_t f1 = vcvtq_f32_s32(vld1q_s32(src + d + 4));
                                    vst1q_f32(dst + d + 0, vfmaq_f32(vld1q_f32(dst + d + 0), f0, vmulq_f32(vps, vld1q_f32(vs + d + 0))));
                                    vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), f1, vmulq_f32(vps, vld1q_f32(vs + d + 4))));
                                }
                            }
                        }
                    });
                    impl_->st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                }

                // Write out_tile back to out (fusing 1/l_i normalize on final super-block!)
                const auto tn0 = std::chrono::steady_clock::now();
                if (is_last_super) {
                    run_parallel_work(&pool, M, 32, [&](int r0, int r1) {
                        for (int r = r0; r < r1; ++r) {
                            const int t  = t0 + r / gqa;
                            const int gi = r % gqa;
                            const float inv = (li_p[r] > 0.0f) ? (1.0f / li_p[r]) : 0.0f;
                            const float32x4_t vinv = vdupq_n_f32(inv);
                            const float * src = out_tile_p + static_cast<size_t>(r) * head_dim;
                            float * dst       = out + (static_cast<size_t>(t) * n_head + (kvh * gqa + gi)) * head_dim;
                            for (int d = 0; d < head_dim; d += 8) {
                                vst1q_f32(dst + d + 0, vmulq_f32(vld1q_f32(src + d + 0), vinv));
                                vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(src + d + 4), vinv));
                            }
                        }
                    });
                } else {
                    for (int it = 0; it < nt; ++it) {
                        std::memcpy(out + (static_cast<size_t>(t0 + it) * n_head + kvh * gqa) * head_dim,
                                    out_tile_p + static_cast<size_t>(it) * gqa * head_dim,
                                    static_cast<size_t>(gqa) * head_dim * sizeof(float));
                    }
                }
                impl_->st.out_dequant_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
            }
        }
    }
    return true;
}

void RknpuEngine::clear_cache() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->clear_cache_unlocked();
}

RknpuStats RknpuEngine::stats() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->st;
}

void RknpuEngine::print_stats() const {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->print_stats_unlocked();
}

} // namespace rookery::cpu

#else // Non-Linux or non-aarch64 stub (zero dependencies, zero overhead)

namespace rookery::cpu {

struct RknpuEngine::Impl {};

RknpuEngine::RknpuEngine() : impl_(nullptr) {}
RknpuEngine::~RknpuEngine() = default;

RknpuEngine & RknpuEngine::instance() {
    static RknpuEngine eng;
    return eng;
}

bool RknpuEngine::available() const noexcept { return false; }
int  RknpuEngine::min_batch() const noexcept { return 999999; }
bool RknpuEngine::should_offload(const CpuTensor &, int) const noexcept { return false; }
bool RknpuEngine::linear(ThreadPool &, const CpuTensor &, const float *, float *, int) { return false; }
bool RknpuEngine::linear_multi(ThreadPool &, const LinearSpec *, int, const float *, int) { return false; }
bool RknpuEngine::gated_ffn(ThreadPool *, const CpuTensor &, const CpuTensor &, const CpuTensor &,
                            const float *, float *, int, bool, float, int) { return false; }
bool RknpuEngine::ensure_gated_ffn_cached(ThreadPool &, const CpuTensor &, const CpuTensor &, const CpuTensor &, size_t) { return false; }
bool RknpuEngine::batched_head_proj(ThreadPool &, const CpuTensor &, const float *, float *, int) { return false; }
bool RknpuEngine::flash_attn_mla(ThreadPool &, const float *, const void *, KvCacheType, const int32_t *,
                                 float *, int, int, float) { return false; }
bool RknpuEngine::flash_attn_gqa(ThreadPool &, const float *, const void *, const void *, KvCacheType,
                                 const int32_t *, float *, int, int, int, int, int, int) { return false; }
void RknpuEngine::clear_cache() {}
RknpuStats RknpuEngine::stats() const { return {}; }
void RknpuEngine::print_stats() const {}

} // namespace rookery::cpu

#endif
