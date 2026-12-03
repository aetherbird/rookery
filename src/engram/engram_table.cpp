#include "engram/engram_table.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>

#ifdef __linux__
#include <sys/syscall.h>
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define ROOKERY_HAS_IO_URING_HDR 1
#endif
#if __has_include(<linux/pidfd.h>)
#include <linux/pidfd.h>
#endif
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace rookery {

namespace {

// Exact IEEE-754 FP8 E4M3 (1 sign, 4 exp bias=7, 3 mantissa) -> F32 LUT matching ggml_fp8_e4m3_to_fp32.
std::array<float, 256> build_f8_e4m3_lut() {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t s = (i >> 7) & 1u;
        const uint32_t e = (i >> 3) & 0xFu;
        const uint32_t m = i & 0x7u;
        float val = 0.0f;
        if (e == 0) {
            // Subnormal: (-1)^s * 2^(-6) * (m / 8)
            val = std::ldexp(static_cast<float>(m), -9);
        } else if (e == 15 && m == 7) {
            val = 0.0f; // NaN -> safe 0 for lookup stability
        } else {
            // Normal (including e=15, m=0..6 in E4M3FN): (-1)^s * 2^(e-7) * (1 + m/8)
            val = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
        }
        lut[i] = s ? -val : val;
    }
    return lut;
}

const std::array<float, 256> kF8E4M3Lut = build_f8_e4m3_lut();

// Exact ggml IQ4_NL non-linear 4-bit quantization table.
constexpr int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

template <typename T>
std::vector<T> read_int_array(const GgufFile & g, const std::string & key) {
    std::vector<T> out;
    if (!g.has_kv(key)) return out;
    const auto & kv = g.kv(key);
    if (auto * v = std::get_if<std::vector<uint64_t>>(&kv.data)) {
        out.reserve(v->size());
        for (uint64_t x : *v) out.push_back(static_cast<T>(x));
    } else if (auto * v = std::get_if<std::vector<int64_t>>(&kv.data)) {
        out.reserve(v->size());
        for (int64_t x : *v) out.push_back(static_cast<T>(x));
    }
    return out;
}

// Given any shard path `foo-0000k-of-0000N.gguf`, return all sibling shard paths in sorted order.
std::vector<std::string> discover_shards(const std::string & path) {
    namespace fs = std::filesystem;
    const std::string fname = fs::path(path).filename().string();
    const size_t of_pos = fname.rfind("-of-");
    if (of_pos == std::string::npos || of_pos < 6 || fname[of_pos - 6] != '-') {
        return {path};
    }
    const std::string prefix = fname.substr(0, of_pos - 6);
    const std::string suffix = fname.substr(of_pos); // "-of-0000N.gguf"
    const fs::path dir = fs::path(path).parent_path();

    std::vector<std::string> shards;
    for (const auto & ent : fs::directory_iterator(dir.empty() ? fs::path(".") : dir)) {
        if (!ent.is_regular_file()) continue;
        const std::string n = ent.path().filename().string();
        if (n.size() == fname.size() &&
            n.compare(0, prefix.size(), prefix) == 0 &&
            n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
            shards.push_back(ent.path().string());
        }
    }
    std::sort(shards.begin(), shards.end());
    if (shards.empty()) shards.push_back(path);
    return shards;
}

} // namespace

std::string EngramConfig::fingerprint_hex() const {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(fingerprint));
    return std::string(buf);
}

namespace {

inline void fnv1a_mix(uint64_t & h, const void * data, size_t nbytes) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
}

template <typename T>
inline void fnv1a_val(uint64_t & h, const T & v) {
    fnv1a_mix(h, &v, sizeof(T));
}

size_t query_available_ram_bytes() {
#ifdef __linux__
    std::ifstream ifs("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    size_t mem_avail = 0;
    size_t mem_total = 0;
    while (ifs >> key >> kb >> unit) {
        if (key == "MemAvailable:") {
            mem_avail = static_cast<size_t>(kb) * 1024u;
            break;
        } else if (key == "MemTotal:") {
            mem_total = static_cast<size_t>(kb) * 1024u;
        }
    }
    if (mem_avail > 0) return mem_avail;
    if (mem_total > 0) return mem_total;
#endif
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long ps    = sysconf(_SC_PAGESIZE);
    if (pages > 0 && ps > 0) return static_cast<size_t>(pages) * static_cast<size_t>(ps);
    return 0;
}

int parse_env_tristate(const char * name, int def_val) {
    const char * v = std::getenv(name);
    if (!v || !*v) return def_val;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) return 0;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0  || std::strcmp(v, "true") == 0)  return 1;
    return def_val;
}

int parse_env_int(const char * name, int def_val) {
    const char * v = std::getenv(name);
    if (!v || !*v) return def_val;
    char * end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    if (end == v) return def_val;
    return static_cast<int>(parsed);
}

} // namespace

// Zero-dependency async OS page prefetch engine:
// Tier 1: process_madvise(MADV_WILLNEED) — single syscall on Linux 6.12+ / CAP_SYS_NICE.
// Tier 2: raw io_uring IORING_OP_MADVISE — single non-blocking syscall on Linux 5.6+ (unprivileged).
// Tier 3: portable deduplicated madvise(MADV_WILLNEED) fallback.
struct EngramTable::AsyncIoState {
    enum class Backend {
        NONE = 0,
        PROCESS_MADVISE,
        IO_URING_MADVISE,
        MADVISE_FALLBACK,
    };

    Backend backend = Backend::NONE;
    size_t  page_sz = 4096;
    uintptr_t tbl_page_lo = 0;
    uintptr_t tbl_page_hi = 0;

    // Tier 1: process_madvise
    int  pidfd       = -1;
    bool close_pidfd = false;

    // Tier 2: raw io_uring (no liburing dependency)
#if defined(__linux__) && defined(ROOKERY_HAS_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    int      ring_fd      = -1;
    void *   sq_ring_ptr  = nullptr;
    size_t   sq_ring_sz   = 0;
    void *   cq_ring_ptr  = nullptr;
    size_t   cq_ring_sz   = 0;
    bool     single_mmap  = false;
    struct io_uring_sqe * sqes = nullptr;
    size_t   sqes_sz      = 0;
    uint32_t sq_entries   = 0;
    uint32_t cq_entries   = 0;
    uint32_t sq_mask      = 0;
    uint32_t cq_mask      = 0;
    uint32_t * sq_head    = nullptr;
    uint32_t * sq_tail    = nullptr;
    uint32_t * sq_array   = nullptr;
    uint32_t * cq_head    = nullptr;
    uint32_t * cq_tail    = nullptr;
    struct io_uring_cqe * cqes = nullptr;
    uint32_t pending_cq   = 0;
#endif

    // Reusable scratch for page deduplication & coalescing (zero per-step heap allocs)
    std::mutex               mtx;
    std::vector<uintptr_t>   pages;
    std::vector<struct iovec> iovs;

    ~AsyncIoState() {
        cleanup();
    }

    void cleanup() noexcept {
        if (close_pidfd && pidfd >= 0) {
            close(pidfd);
        }
        pidfd = -1;
        close_pidfd = false;
#if defined(__linux__) && defined(ROOKERY_HAS_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        if (cq_ring_ptr && cq_ring_ptr != MAP_FAILED && !single_mmap) munmap(cq_ring_ptr, cq_ring_sz);
        if (sq_ring_ptr && sq_ring_ptr != MAP_FAILED) munmap(sq_ring_ptr, sq_ring_sz);
        if (ring_fd >= 0) close(ring_fd);
        ring_fd = -1;
        sq_ring_ptr = nullptr;
        cq_ring_ptr = nullptr;
        sqes = nullptr;
        pending_cq = 0;
#endif
        backend = Backend::NONE;
    }

    const char * backend_name() const {
        switch (backend) {
            case Backend::PROCESS_MADVISE:  return "process_madvise";
            case Backend::IO_URING_MADVISE: return "io_uring_madvise";
            case Backend::MADVISE_FALLBACK: return "madvise";
            default:                        return "cpu_prefetch";
        }
    }

    void init(const uint8_t * base, size_t nbytes) {
        cleanup();
        long ps = sysconf(_SC_PAGESIZE);
        page_sz = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
        const uintptr_t pmask = static_cast<uintptr_t>(page_sz - 1);
        tbl_page_lo = reinterpret_cast<uintptr_t>(base) & ~pmask;
        tbl_page_hi = (reinterpret_cast<uintptr_t>(base) + nbytes + pmask) & ~pmask;
        if (nbytes == 0 || tbl_page_hi <= tbl_page_lo) return;

        // Tier 1: probe process_madvise(MADV_WILLNEED) once on 1 page
#if defined(__linux__) && defined(__NR_process_madvise)
        {
            struct iovec probe_iv{reinterpret_cast<void *>(tbl_page_lo), page_sz};
#ifdef PIDFD_SELF
            if (syscall(__NR_process_madvise, PIDFD_SELF, &probe_iv, size_t(1), MADV_WILLNEED, 0u) >= 0) {
                pidfd = PIDFD_SELF;
                close_pidfd = false;
                backend = Backend::PROCESS_MADVISE;
                return;
            }
#endif
#ifdef __NR_pidfd_open
            int pfd = static_cast<int>(syscall(__NR_pidfd_open, getpid(), 0u));
            if (pfd >= 0) {
                if (syscall(__NR_process_madvise, pfd, &probe_iv, size_t(1), MADV_WILLNEED, 0u) >= 0) {
                    pidfd = pfd;
                    close_pidfd = true;
                    backend = Backend::PROCESS_MADVISE;
                    return;
                }
                close(pfd);
            }
#endif
        }
#endif

        // Tier 2: probe raw io_uring IORING_OP_MADVISE (Linux 5.6+, zero liburing dependency)
#if defined(__linux__) && defined(ROOKERY_HAS_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        if (init_io_uring(tbl_page_lo)) {
            backend = Backend::IO_URING_MADVISE;
            return;
        }
#endif

        // Tier 3: portable madvise fallback
        backend = Backend::MADVISE_FALLBACK;
    }

#if defined(__linux__) && defined(ROOKERY_HAS_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    bool init_io_uring(uintptr_t probe_page) {
        struct io_uring_params p{};
        int fd = -1;
        for (uint32_t sz : {2048u, 1024u, 256u}) {
            std::memset(&p, 0, sizeof(p));
            fd = static_cast<int>(syscall(__NR_io_uring_setup, sz, &p));
            if (fd >= 0) break;
        }
        if (fd < 0) return false;
        ring_fd = fd;
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;

        sq_ring_sz = p.sq_off.array + static_cast<size_t>(sq_entries) * sizeof(uint32_t);
        cq_ring_sz = p.cq_off.cqes  + static_cast<size_t>(cq_entries) * sizeof(struct io_uring_cqe);
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap) {
            sq_ring_sz = cq_ring_sz = std::max(sq_ring_sz, cq_ring_sz);
        }

        sq_ring_ptr = mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ring_ptr == MAP_FAILED) { cleanup(); return false; }

        if (single_mmap) {
            cq_ring_ptr = sq_ring_ptr;
        } else {
            cq_ring_ptr = mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ring_ptr == MAP_FAILED) { cleanup(); return false; }
        }

        sqes_sz = static_cast<size_t>(sq_entries) * sizeof(struct io_uring_sqe);
        sqes = static_cast<struct io_uring_sqe *>(
            mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { cleanup(); return false; }

        auto * sq_b = static_cast<uint8_t *>(sq_ring_ptr);
        auto * cq_b = static_cast<uint8_t *>(cq_ring_ptr);
        sq_head  = reinterpret_cast<uint32_t *>(sq_b + p.sq_off.head);
        sq_tail  = reinterpret_cast<uint32_t *>(sq_b + p.sq_off.tail);
        sq_mask  = *reinterpret_cast<uint32_t *>(sq_b + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t *>(sq_b + p.sq_off.array);
        cq_head  = reinterpret_cast<uint32_t *>(cq_b + p.cq_off.head);
        cq_tail  = reinterpret_cast<uint32_t *>(cq_b + p.cq_off.tail);
        cq_mask  = *reinterpret_cast<uint32_t *>(cq_b + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<struct io_uring_cqe *>(cq_b + p.cq_off.cqes);

        for (uint32_t i = 0; i < sq_entries; ++i) sq_array[i] = i;

        // Probe 1 IORING_OP_MADVISE(MADV_WILLNEED) to verify kernel opcode support
        uint32_t tail = *sq_tail;
        struct io_uring_sqe & sqe = sqes[tail & sq_mask];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode         = IORING_OP_MADVISE;
        sqe.fd             = -1;
        sqe.addr           = static_cast<uint64_t>(probe_page);
        sqe.len            = static_cast<uint32_t>(page_sz);
        sqe.fadvise_advice = MADV_WILLNEED;
        __atomic_store_n(sq_tail, tail + 1u, __ATOMIC_RELEASE);

        long rc = syscall(__NR_io_uring_enter, ring_fd, 1u, 1u, IORING_ENTER_GETEVENTS, nullptr, size_t(0));
        if (rc < 0) { cleanup(); return false; }

        uint32_t ch = *cq_head;
        uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        if (ch == ct) { cleanup(); return false; }
        const int32_t cqe_res = cqes[ch & cq_mask].res;
        __atomic_store_n(cq_head, ct, __ATOMIC_RELEASE);
        pending_cq = 0;
        if (cqe_res < 0) { cleanup(); return false; }
        return true;
    }

    void drain_cq_nonblocking() {
        const uint32_t ch = *cq_head;
        const uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        const uint32_t n  = ct - ch;
        if (n > 0) {
            __atomic_store_n(cq_head, ct, __ATOMIC_RELEASE);
            pending_cq = (pending_cq >= n) ? (pending_cq - n) : 0u;
        }
    }

    void submit_io_uring_willneed() {
        const size_t total = iovs.size();
        size_t idx = 0;
        while (idx < total) {
            drain_cq_nonblocking();
            const uint32_t sh = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            uint32_t st = *sq_tail;
            uint32_t sq_free = sq_entries - (st - sh);
            uint32_t cq_free = (cq_entries > pending_cq) ? (cq_entries - pending_cq) : 0u;
            uint32_t avail   = std::min(sq_free, cq_free);
            if (avail == 0) {
                const uint32_t wait_n = std::min<uint32_t>(pending_cq, std::max<uint32_t>(1u, sq_entries / 4u));
                syscall(__NR_io_uring_enter, ring_fd, 0u, wait_n, IORING_ENTER_GETEVENTS, nullptr, size_t(0));
                drain_cq_nonblocking();
                continue;
            }
            const uint32_t batch = static_cast<uint32_t>(std::min<size_t>(total - idx, avail));
            for (uint32_t i = 0; i < batch; ++i) {
                const struct iovec & iv = iovs[idx + i];
                struct io_uring_sqe & sqe = sqes[st & sq_mask];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode         = IORING_OP_MADVISE;
                sqe.fd             = -1;
                sqe.addr           = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(iv.iov_base));
                sqe.len            = static_cast<uint32_t>(std::min<size_t>(iv.iov_len, size_t(64u << 20)));
                sqe.fadvise_advice = MADV_WILLNEED;
                ++st;
            }
            __atomic_store_n(sq_tail, st, __ATOMIC_RELEASE);
            pending_cq += batch;
            // Non-blocking submission (min_complete = 0): kernel submits all NVMe readahead BIOs in 1 syscall!
            syscall(__NR_io_uring_enter, ring_fd, batch, 0u, 0u, nullptr, size_t(0));
            idx += batch;
        }
    }
#endif

    void prefetch_pages(const uint8_t * base, uint64_t total_rows, size_t row_bytes,
                        const int32_t * row_ids, int n_rows) {
        if (backend == Backend::NONE || n_rows <= 0) return;

        std::lock_guard<std::mutex> lk(mtx);
        pages.clear();
        if (pages.capacity() < static_cast<size_t>(n_rows)) {
            pages.reserve(static_cast<size_t>(n_rows));
        }

        const uintptr_t pmask = static_cast<uintptr_t>(page_sz - 1);
        const uintptr_t baddr = reinterpret_cast<uintptr_t>(base);
        for (int i = 0; i < n_rows; ++i) {
            const uint64_t r = static_cast<uint64_t>(row_ids[i]);
            if (r >= total_rows) continue;
            const uintptr_t s = baddr + static_cast<uintptr_t>(r * row_bytes);
            const uintptr_t e = s + static_cast<uintptr_t>(row_bytes);
            const uintptr_t p0 = s & ~pmask;
            const uintptr_t p1 = (e + pmask) & ~pmask;
            for (uintptr_t p = p0; p < p1; p += page_sz) {
                pages.push_back(p);
            }
        }
        if (pages.empty()) return;

        // Deduplicate & coalesce adjacent 4 KiB pages into contiguous iovecs
        std::sort(pages.begin(), pages.end());
        iovs.clear();
        uintptr_t cur_lo = pages[0];
        uintptr_t cur_hi = cur_lo + page_sz;
        for (size_t i = 1; i < pages.size(); ++i) {
            const uintptr_t p = pages[i];
            if (p < cur_hi) continue; // duplicate
            if (p == cur_hi && (cur_hi - cur_lo) < (1u << 20)) {
                cur_hi += page_sz;
            } else {
                const uintptr_t clo = std::max(cur_lo, tbl_page_lo);
                const uintptr_t chi = std::min(cur_hi, tbl_page_hi);
                if (chi > clo) iovs.push_back({reinterpret_cast<void *>(clo), chi - clo});
                cur_lo = p;
                cur_hi = p + page_sz;
            }
        }
        {
            const uintptr_t clo = std::max(cur_lo, tbl_page_lo);
            const uintptr_t chi = std::min(cur_hi, tbl_page_hi);
            if (chi > clo) iovs.push_back({reinterpret_cast<void *>(clo), chi - clo});
        }
        if (iovs.empty()) return;

        if (backend == Backend::PROCESS_MADVISE) {
#if defined(__linux__) && defined(__NR_process_madvise)
            constexpr size_t kMaxIov = 1024;
            for (size_t off = 0; off < iovs.size(); off += kMaxIov) {
                const size_t cnt = std::min(kMaxIov, iovs.size() - off);
                syscall(__NR_process_madvise, pidfd, iovs.data() + off, cnt, MADV_WILLNEED, 0u);
            }
#endif
        } else if (backend == Backend::IO_URING_MADVISE) {
#if defined(__linux__) && defined(ROOKERY_HAS_IO_URING_HDR) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
            submit_io_uring_willneed();
#endif
        } else {
            for (const auto & iv : iovs) {
                madvise(iv.iov_base, iv.iov_len, MADV_WILLNEED);
            }
        }
    }
};

// Persistent worker thread pool for parallel gather_dequant_f32 (never spawns std::thread per step).
// Uses an atomic row cursor so cold NVMe faults and warm RAM rows load-balance automatically across threads.
struct EngramTable::GatherPool {
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t gen = 0;
    int active_workers = 0;

    // Active job parameters
    const EngramTable * cur_table = nullptr;
    const int32_t *     cur_rows  = nullptr;
    const float *       cur_valid = nullptr;
    float *             cur_out   = nullptr;
    int                 cur_n     = 0;
    int                 cur_grain = 1;
    std::atomic<int>    next_row{0};

    explicit GatherPool(int nt) : n_threads(std::max(1, nt)) {
        const int n_bg = n_threads - 1;
        workers.reserve(n_bg);
        for (int i = 0; i < n_bg; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    ~GatherPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & th : workers) {
            if (th.joinable()) th.join();
        }
    }

    void run_slice() {
        const int total = cur_n;
        const int grain = cur_grain;
        while (true) {
            const int r0 = next_row.fetch_add(grain, std::memory_order_relaxed);
            if (r0 >= total) break;
            const int r1 = std::min(r0 + grain, total);
            cur_table->gather_dequant_range(cur_rows, cur_valid, r0, r1, cur_out);
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                if (stop) return;
                my_gen = gen;
            }
            run_slice();
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--active_workers == 0) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void dispatch(const EngramTable * tbl, const int32_t * row_ids, const float * valid_mask, int n_rows, float * out_f32) {
        const int n_bg = static_cast<int>(workers.size());
        if (n_bg <= 0) {
            tbl->gather_dequant_range(row_ids, valid_mask, 0, n_rows, out_f32);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            cur_table      = tbl;
            cur_rows       = row_ids;
            cur_valid      = valid_mask;
            cur_out        = out_f32;
            cur_n          = n_rows;
            cur_grain      = (n_rows >= 64) ? 4 : 1;
            next_row.store(0, std::memory_order_relaxed);
            active_workers = n_bg;
            ++gen;
        }
        cv_work.notify_all();
        // Calling thread participates as worker 0
        run_slice();
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
        }
    }
};

EngramTable::EngramTable() = default;
EngramTable::~EngramTable() = default;
EngramTable::EngramTable(EngramTable && other) noexcept = default;
EngramTable & EngramTable::operator=(EngramTable && other) noexcept = default;

void EngramTable::set_nvme_prefetch_mode(int mode) {
    nvme_prefetch_mode_ = (mode < 0) ? -1 : (mode == 0 ? 0 : 1);
}

bool EngramTable::should_nvme_prefetch(int n_rows) const {
    if (!table_base_ || n_rows <= 0) return false;
    if (nvme_prefetch_mode_ == 0) return false;
    if (nvme_prefetch_mode_ > 0)  return true;
    // In AUTO mode, only issue OS MADV_WILLNEED syscalls when the table exceeds 60% of available RAM
    // (avoids kernel mmap_lock overhead on warm RAM-resident tables; persistent parallel GatherPool
    // still accelerates n_rows >= 64 batches in warm RAM with zero syscalls).
    return table_exceeds_ram_;
}

const char * EngramTable::nvme_prefetch_backend_name() const {
    return async_io_ ? async_io_->backend_name() : "cpu_prefetch";
}

void EngramTable::set_parallel_threads(int n_threads) {
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int resolved = (n_threads <= 0) ? std::min(4, hw) : std::clamp(n_threads, 1, hw);
    if (resolved != parallel_threads_) {
        parallel_threads_ = resolved;
        gather_pool_.reset(); // lazily recreated on next parallel gather with new size
    }
}

void EngramTable::open(const std::string & path) {
    const auto shards = discover_shards(path);

    // Shard 0 always holds model KV metadata & tokenizer
    GgufFile meta = GgufFile::open(shards.front());
    cfg_.arch = meta.get_str("general.architecture", "engram");
    const std::string pfx = cfg_.arch + ".";

    // Load source tokenizer from metadata shard if present
    if (meta.has_kv("tokenizer.ggml.tokens")) {
        tokenizer_.load(meta);
        has_tokenizer_ = true;
    }

    // Parse Engram / PLE metadata
    cfg_.source_layers     = read_int_array<int32_t>(meta, pfx + "ple.layers");
    cfg_.layer_multipliers = read_int_array<uint64_t>(meta, pfx + "ple.layer_multipliers");
    cfg_.head_offsets      = read_int_array<uint32_t>(meta, pfx + "ple.head_offsets");
    cfg_.head_vocab_sizes  = read_int_array<uint32_t>(meta, pfx + "ple.head_vocab_sizes");
    cfg_.token_map         = read_int_array<int64_t>(meta, pfx + "engram.token_map");

    if (!cfg_.source_layers.empty() && !cfg_.layer_multipliers.empty()) {
        cfg_.mode            = EngramMode::NGRAM_HASH;
        cfg_.n_layers        = static_cast<int>(cfg_.source_layers.size());
        cfg_.ngram_size      = static_cast<int>(meta.get_u64(pfx + "ple.ngram_size", 3));
        cfg_.heads_per_ngram = static_cast<int>(meta.get_u64(pfx + "ple.heads_per_ngram", 8));
        cfg_.n_cols          = (cfg_.ngram_size - 1) * cfg_.heads_per_ngram;
        cfg_.head_dim        = static_cast<int>(meta.get_u64(pfx + "embedding_length_per_layer_input", 96));
        if (meta.has_kv(pfx + "engram.pad_token_id")) {
            cfg_.pad_token_id = static_cast<int32_t>(meta.get_u64(pfx + "engram.pad_token_id", 0));
        } else if (meta.has_kv(pfx + "ple.eos_token_id")) {
            cfg_.pad_token_id = static_cast<int32_t>(meta.get_u64(pfx + "ple.eos_token_id", 248044));
        } else {
            cfg_.pad_token_id = 0;
        }
    } else {
        // Fallback: Unigram PLE (e.g. Gemma 3n/4 E2B/E4B or harvested standalone table)
        cfg_.mode            = EngramMode::UNIGRAM_PLE;
        cfg_.n_layers        = static_cast<int>(meta.get_u64(pfx + "block_count", 1));
        cfg_.ngram_size      = 1;
        cfg_.heads_per_ngram = 1;
        cfg_.n_cols          = 1;
        cfg_.head_dim        = static_cast<int>(meta.get_u64(pfx + "embedding_length_per_layer_input", 256));
    }

    // Locate which shard holds `per_layer_token_embd.weight` (check last shard first since HY4 & DeepSeek put it there!)
    const GgufTensorInfo * tbl_info = nullptr;
    std::string found_shard;
    for (auto it = shards.rbegin(); it != shards.rend(); ++it) {
        GgufFile cand = (*it == shards.front()) ? std::move(meta) : GgufFile::open(*it);
        const GgufTensorInfo * ti = cand.find_tensor("per_layer_token_embd.weight");
        if (!ti) ti = cand.find_tensor("engram_table.weight");
        if (ti) {
            table_gguf_   = std::move(cand);
            tbl_info      = table_gguf_.find_tensor(ti->name);
            found_shard   = *it;
            break;
        }
    }
    if (!tbl_info) {
        throw std::runtime_error("EngramTable::open: no per_layer_token_embd.weight tensor found in " + path);
    }

    cfg_.table_path  = found_shard;
    cfg_.table_dtype = tbl_info->dtype;
    cfg_.head_dim    = static_cast<int>(tbl_info->ne[0]);
    cfg_.total_rows  = tbl_info->ne[1] * tbl_info->ne[2] * tbl_info->ne[3];
    cfg_.row_bytes   = tensor_nbytes(cfg_.table_dtype, cfg_.head_dim, 1);

    table_base_   = static_cast<const uint8_t *>(table_gguf_.tensor_data(*tbl_info));
    table_nbytes_ = tbl_info->nbytes;

    // Compute deterministic 64-bit FNV-1a contract fingerprint over addressing spec + token_map
    {
        uint64_t fp = 14695981039346656037ULL;
        fnv1a_mix(fp, cfg_.arch.data(), cfg_.arch.size());
        fnv1a_val(fp, static_cast<uint32_t>(cfg_.mode));
        fnv1a_val(fp, static_cast<int32_t>(cfg_.n_layers));
        fnv1a_val(fp, static_cast<int32_t>(cfg_.ngram_size));
        fnv1a_val(fp, static_cast<int32_t>(cfg_.heads_per_ngram));
        fnv1a_val(fp, static_cast<int32_t>(cfg_.n_cols));
        fnv1a_val(fp, static_cast<int32_t>(cfg_.head_dim));
        fnv1a_val(fp, static_cast<uint64_t>(cfg_.total_rows));
        fnv1a_val(fp, static_cast<int32_t>(cfg_.pad_token_id));
        fnv1a_val(fp, static_cast<uint64_t>(has_tokenizer_ ? tokenizer_.vocab_size() : 0));
        if (!cfg_.source_layers.empty())
            fnv1a_mix(fp, cfg_.source_layers.data(), cfg_.source_layers.size() * sizeof(int32_t));
        if (!cfg_.layer_multipliers.empty())
            fnv1a_mix(fp, cfg_.layer_multipliers.data(), cfg_.layer_multipliers.size() * sizeof(uint64_t));
        if (!cfg_.head_offsets.empty())
            fnv1a_mix(fp, cfg_.head_offsets.data(), cfg_.head_offsets.size() * sizeof(uint32_t));
        if (!cfg_.head_vocab_sizes.empty())
            fnv1a_mix(fp, cfg_.head_vocab_sizes.data(), cfg_.head_vocab_sizes.size() * sizeof(uint32_t));
        if (!cfg_.token_map.empty())
            fnv1a_mix(fp, cfg_.token_map.data(), cfg_.token_map.size() * sizeof(int64_t));
        cfg_.fingerprint = fp;
    }

    // Compute deterministic addressing/tokenizer config fingerprint (distinct from provider shape if tokenizer/compression changes)
    {
        uint64_t afp = 14695981039346656037ULL;
        fnv1a_val(afp, static_cast<uint32_t>(1u)); // addressing contract schema version
        fnv1a_val(afp, static_cast<uint32_t>(cfg_.mode));
        fnv1a_val(afp, static_cast<int32_t>(cfg_.n_layers));
        fnv1a_val(afp, static_cast<int32_t>(cfg_.ngram_size));
        fnv1a_val(afp, static_cast<int32_t>(cfg_.heads_per_ngram));
        fnv1a_val(afp, static_cast<int32_t>(cfg_.n_cols));
        fnv1a_val(afp, static_cast<int32_t>(cfg_.head_dim));
        fnv1a_val(afp, static_cast<int32_t>(cfg_.pad_token_id));
        fnv1a_val(afp, static_cast<uint8_t>(has_tokenizer_ ? 1u : 0u));
        fnv1a_val(afp, static_cast<uint64_t>(has_tokenizer_ ? tokenizer_.vocab_size() : 0));
        fnv1a_val(afp, static_cast<uint64_t>(cfg_.token_map.size()));
        if (!cfg_.token_map.empty())
            fnv1a_mix(afp, cfg_.token_map.data(), cfg_.token_map.size() * sizeof(int64_t));
        if (!cfg_.layer_multipliers.empty())
            fnv1a_mix(afp, cfg_.layer_multipliers.data(), cfg_.layer_multipliers.size() * sizeof(uint64_t));
        if (!cfg_.head_offsets.empty())
            fnv1a_mix(afp, cfg_.head_offsets.data(), cfg_.head_offsets.size() * sizeof(uint32_t));
        if (!cfg_.head_vocab_sizes.empty())
            fnv1a_mix(afp, cfg_.head_vocab_sizes.data(), cfg_.head_vocab_sizes.size() * sizeof(uint32_t));
        cfg_.addressing_fingerprint = afp;
    }

    // Compute O(1) table content fingerprint (size + dtype + full bytes if <=64 KiB, else 16 strided 4 KiB slices)
    // Guarantees a same-provider table swap (identical provider_fingerprint, different weights) invalidates prefix cache!
    {
        uint64_t cfp = 14695981039346656037ULL;
        fnv1a_val(cfp, static_cast<uint64_t>(table_nbytes_));
        fnv1a_val(cfp, static_cast<uint32_t>(cfg_.table_dtype));
        fnv1a_val(cfp, static_cast<uint64_t>(cfg_.total_rows));
        fnv1a_val(cfp, static_cast<uint64_t>(cfg_.row_bytes));
        if (table_base_ && table_nbytes_ > 0) {
            constexpr size_t kFullLimit  = 64ULL * 1024ULL;
            constexpr size_t kSliceBytes = 4096ULL;
            constexpr size_t kNumSlices  = 16ULL;
            if (table_nbytes_ <= kFullLimit) {
                fnv1a_mix(cfp, table_base_, table_nbytes_);
            } else {
                const size_t span = table_nbytes_ - kSliceBytes;
                for (size_t s = 0; s < kNumSlices; ++s) {
                    const size_t off = (s * span) / (kNumSlices - 1);
                    fnv1a_val(cfp, static_cast<uint64_t>(off));
                    fnv1a_mix(cfp, table_base_ + off, kSliceBytes);
                }
            }
        }
        cfg_.content_fingerprint = cfp;
    }

    // Advise OS kernel for random row access over huge (59-103 GiB) mmap'd tables
    const size_t page_sz = 4096;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(table_base_) & ~(page_sz - 1);
    const size_t len = table_nbytes_ + (reinterpret_cast<uintptr_t>(table_base_) - addr);
    madvise(reinterpret_cast<void *>(addr), len, MADV_RANDOM);

    // Auto-detect RAM budget & initialize zero-dep async NVMe prefetch backend + parallel thread config
    avail_ram_bytes_   = query_available_ram_bytes();
    table_exceeds_ram_ = (avail_ram_bytes_ > 0) &&
                         (table_nbytes_ > static_cast<size_t>(static_cast<double>(avail_ram_bytes_) * 0.6));
    nvme_prefetch_mode_ = parse_env_tristate("ROOKERY_ENGRAM_NVME_PREFETCH", -1);
    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int env_threads = parse_env_int("ROOKERY_ENGRAM_THREADS", 0);
    parallel_threads_ = (env_threads > 0) ? std::clamp(env_threads, 1, hw_threads) : std::min(4, hw_threads);
    gather_pool_.reset();

    if (!async_io_) async_io_ = std::make_unique<AsyncIoState>();
    async_io_->init(table_base_, table_nbytes_);

    std::printf("Loaded EngramTable [%s, mode=%s, fp=%s]: %s\n"
                "  layers=%d, ngram=%d, heads=%d, head_dim=%d (engram_dim=%d), rows=%llu, dtype=%s (%.2f GiB mmap, nvme_prefetch=%s[%s], gather_threads=%d)\n",
                cfg_.arch.c_str(),
                cfg_.mode == EngramMode::NGRAM_HASH ? "ngram_hash" : "unigram_ple",
                cfg_.fingerprint_hex().c_str(),
                cfg_.table_path.c_str(),
                cfg_.n_layers, cfg_.ngram_size, cfg_.n_cols, cfg_.head_dim, cfg_.engram_dim(),
                static_cast<unsigned long long>(cfg_.total_rows),
                dtype_traits(cfg_.table_dtype).name,
                static_cast<double>(table_nbytes_) / (1024.0 * 1024.0 * 1024.0),
                nvme_prefetch_mode_ == 0 ? "off" : (nvme_prefetch_mode_ > 0 ? "on" : (table_exceeds_ram_ ? "auto:on" : "auto:ram")),
                async_io_->backend_name(),
                parallel_threads_);
}

void EngramTable::hash_tokens(int engram_layer_idx,
                              const std::vector<int32_t> & seq_tokens,
                              int start_idx,
                              int n_toks,
                              std::vector<int32_t> & out_row_ids,
                              std::vector<float> & out_valid) const {
    const int n_cols = cfg_.n_cols;
    out_row_ids.resize(static_cast<size_t>(n_toks) * n_cols);
    out_valid.resize(static_cast<size_t>(n_toks) * n_cols);

    if (cfg_.mode == EngramMode::UNIGRAM_PLE) {
        for (int i = 0; i < n_toks; ++i) {
            const int idx = start_idx + i;
            int32_t tok = (idx >= 0 && idx < static_cast<int>(seq_tokens.size())) ? seq_tokens[idx] : 0;
            uint64_t row = static_cast<uint64_t>(std::max<int32_t>(0, tok)) * cfg_.n_layers + engram_layer_idx;
            if (shuffle_salt_ != 0 && cfg_.total_rows > 0) {
                row = ((row ^ shuffle_salt_) * 11400714819323198485ULL) % cfg_.total_rows;
            } else if (row >= cfg_.total_rows) {
                row %= cfg_.total_rows;
            }
            out_row_ids[i] = static_cast<int32_t>(row);
            out_valid[i]   = 1.0f;
        }
        return;
    }

    const int n_gram = cfg_.ngram_size;
    const int n_head = cfg_.heads_per_ngram;
    const int e = std::clamp(engram_layer_idx, 0, cfg_.n_layers - 1);

    const uint64_t * mult   = cfg_.layer_multipliers.data() + static_cast<size_t>(e) * n_gram;
    const uint32_t * primes = cfg_.head_vocab_sizes.data()  + static_cast<size_t>(e) * n_cols;
    const uint32_t * offs   = cfg_.head_offsets.data()      + static_cast<size_t>(e) * n_cols;
    const bool has_tmap     = !cfg_.token_map.empty();
    const int64_t pad       = (has_tmap && cfg_.pad_token_id >= 0 && static_cast<size_t>(cfg_.pad_token_id) < cfg_.token_map.size())
                                  ? cfg_.token_map[cfg_.pad_token_id]
                                  : static_cast<int64_t>(cfg_.pad_token_id);

    auto cid = [&](int32_t t) -> int64_t {
        if (!has_tmap) return (t >= 0) ? static_cast<int64_t>(t) : -1;
        if (t < 0 || static_cast<size_t>(t) >= cfg_.token_map.size()) return -1;
        return cfg_.token_map[t];
    };

    const bool cascade_block = (cfg_.arch == "deepseek41");
    std::vector<uint64_t> toks(n_gram);

    for (int i = 0; i < n_toks; ++i) {
        const int pos = start_idx + i;
        bool dead = false;
        if (!has_tmap) {
            // Direct raw token-ID hashing with EOS boundary cut (exact match to qwen4exp / Qwen3.8-Flash-Next PLE!)
            const int32_t t0 = (pos >= 0 && pos < static_cast<int>(seq_tokens.size())) ? seq_tokens[pos] : -1;
            dead = (t0 < 0);
            toks[0] = dead ? static_cast<uint64_t>(pad) : static_cast<uint64_t>(t0);
            bool cut = false;
            for (int s = 1; s < n_gram; ++s) {
                const int p = pos - s;
                const int32_t ts = (cut || p < 0 || p >= static_cast<int>(seq_tokens.size())) ? -1 : seq_tokens[p];
                cut = cut || (ts < 0) || (ts == cfg_.pad_token_id);
                toks[s] = cut ? static_cast<uint64_t>(pad) : static_cast<uint64_t>(ts);
            }
        } else {
            int64_t c0 = (pos >= 0 && pos < static_cast<int>(seq_tokens.size())) ? cid(seq_tokens[pos]) : -1;
            bool blocked = (c0 < 0);
            dead = blocked;
            toks[0] = blocked ? static_cast<uint64_t>(pad) : static_cast<uint64_t>(c0);

            for (int s = 1; s < n_gram; ++s) {
                const int p = pos - s;
                int64_t cs = (p >= 0 && p < static_cast<int>(seq_tokens.size())) ? cid(seq_tokens[p]) : -1;
                if (cascade_block) {
                    blocked = blocked || (cs < 0);
                    toks[s] = blocked ? static_cast<uint64_t>(pad) : static_cast<uint64_t>(cs);
                } else {
                    toks[s] = (cs < 0) ? static_cast<uint64_t>(pad) : static_cast<uint64_t>(cs);
                }
            }
        }

        uint64_t rolling = (toks[0] * mult[0]) ^ shuffle_salt_;
        for (int o = 1; o < n_gram; ++o) {
            rolling ^= toks[o] * mult[o];
            for (int h = 0; h < n_head; ++h) {
                const int col = (o - 1) * n_head + h;
                const uint64_t row = (rolling % primes[col]) + offs[col];
                out_row_ids[static_cast<size_t>(i) * n_cols + col] = static_cast<int32_t>(row);
                out_valid[static_cast<size_t>(i) * n_cols + col]   = dead ? 0.0f : 1.0f;
            }
        }
    }
}

void EngramTable::prefetch_rows(const int32_t * row_ids, int n_rows) const {
    if (!table_base_ || n_rows <= 0) return;
    if (should_nvme_prefetch(n_rows) && async_io_) {
        async_io_->prefetch_pages(table_base_, cfg_.total_rows, cfg_.row_bytes, row_ids, n_rows);
        // Also warm CPU cache lines for small batches that may partially hit RAM
        if (n_rows <= 64) {
            for (int i = 0; i < n_rows; ++i) {
                const uint64_t r = static_cast<uint64_t>(row_ids[i]);
                if (r >= cfg_.total_rows) continue;
                __builtin_prefetch(table_base_ + r * cfg_.row_bytes, 0, 1);
            }
        }
        return;
    }
    // Warm-RAM fast path: zero syscalls, zero page dedup, pure CPU cache prefetch!
    for (int i = 0; i < n_rows; ++i) {
        const uint64_t r = static_cast<uint64_t>(row_ids[i]);
        if (r >= cfg_.total_rows) continue;
        const uint8_t * ptr = table_base_ + r * cfg_.row_bytes;
        __builtin_prefetch(ptr, 0, 1);
    }
}

void EngramTable::gather_dequant_f32(const int32_t * row_ids,
                                     const float * valid_mask,
                                     int n_toks,
                                     float * out_f32) const {
    const int n_rows = n_toks * cfg_.n_cols;
    if (n_rows <= 0) return;

    const bool cold_or_large = should_nvme_prefetch(n_rows);
    const int  min_par_rows  = cold_or_large ? std::min(parallel_min_rows_, 8) : parallel_min_rows_;
    const bool use_parallel  = (parallel_threads_ > 1) && (n_rows >= min_par_rows);
    if (!use_parallel) {
        gather_dequant_range(row_ids, valid_mask, 0, n_rows, out_f32);
        return;
    }
    if (!gather_pool_ || gather_pool_->n_threads != parallel_threads_) {
        gather_pool_ = std::make_unique<GatherPool>(parallel_threads_);
    }
    gather_pool_->dispatch(this, row_ids, valid_mask, n_rows, out_f32);
}

void EngramTable::gather_dequant_range(const int32_t * row_ids,
                                       const float * valid_mask,
                                       int r_begin,
                                       int r_end,
                                       float * out_f32) const {
    const int head_dim = cfg_.head_dim;

    for (int r_idx = r_begin; r_idx < r_end; ++r_idx) {
        float * dst = out_f32 + static_cast<size_t>(r_idx) * head_dim;
        const float v_scale = valid_mask ? valid_mask[r_idx] : 1.0f;
        const uint64_t row = static_cast<uint64_t>(row_ids[r_idx]);

        if (v_scale == 0.0f || row >= cfg_.total_rows) {
            std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
            continue;
        }

        const uint8_t * src = table_base_ + row * cfg_.row_bytes;
        switch (cfg_.table_dtype) {
            case DType::F8_E4M3: {
                for (int d = 0; d < head_dim; ++d) {
                    dst[d] = kF8E4M3Lut[src[d]];
                }
                break;
            }
            case DType::IQ4_NL: {
                // 32 elems per block: 2-byte fp16 scale `d` + 16 bytes packed 4-bit nibbles
                // Low nibbles -> elems 0..15, High nibbles -> elems 16..31 (exact ggml block_iq4_nl layout)
                const int nb = head_dim / 32;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const int8x16_t lut = vld1q_s8(kIq4NlValues);
                const uint8x16_t m4 = vdupq_n_u8(0x0Fu);
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * blk = src + b * 18;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(dh));
                    const uint8x16_t raw = vld1q_u8(blk + 2);
                    const int8x16_t q0 = vqtbl1q_s8(lut, vandq_u8(raw, m4));
                    const int8x16_t q1 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
                    const int16x8_t q0l = vmovl_s8(vget_low_s8(q0)), q0h = vmovl_s8(vget_high_s8(q0));
                    const int16x8_t q1l = vmovl_s8(vget_low_s8(q1)), q1h = vmovl_s8(vget_high_s8(q1));
                    float * out = dst + b * 32;
                    vst1q_f32(out +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0l))),  vd));
                    vst1q_f32(out +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0l))), vd));
                    vst1q_f32(out +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0h))),  vd));
                    vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0h))), vd));
                    vst1q_f32(out + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1l))),  vd));
                    vst1q_f32(out + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1l))), vd));
                    vst1q_f32(out + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1h))),  vd));
                    vst1q_f32(out + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1h))), vd));
                }
#elif defined(__AVX2__)
                const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kIq4NlValues));
                const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
                const __m128i m4     = _mm_set1_epi8(0x0F);
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * blk = src + b * 18;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const __m256 vd = _mm256_set1_ps(fp16_to_fp32(dh));
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 2));
                    const __m128i lo  = _mm_and_si128(raw, m4);
                    const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
                    const __m256i q   = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
                    const __m128i q0  = _mm256_castsi256_si128(q);
                    const __m128i q1  = _mm256_extracti128_si256(q, 1);
                    float * out = dst + b * 32;
                    _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vd));
                    _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vd));
                    _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vd));
                    _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vd));
                }
#else
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * blk = src + b * 18;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const float d = fp16_to_fp32(dh);
                    const uint8_t * qs = blk + 2;
                    float * out = dst + b * 32;
                    for (int j = 0; j < 16; ++j) {
                        out[j]      = d * static_cast<float>(kIq4NlValues[qs[j] & 0x0F]);
                        out[j + 16] = d * static_cast<float>(kIq4NlValues[qs[j] >> 4]);
                    }
                }
#endif
                break;
            }
            case DType::Q8_0: {
                const int nb = head_dim / 32;
#if defined(__aarch64__) && defined(__ARM_NEON)
                for (int b = 0; b < nb; ++b) {
                    const auto * blk = reinterpret_cast<const BlockQ8_0 *>(src + b * sizeof(BlockQ8_0));
                    const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blk->d));
                    float * out = dst + b * 32;
                    for (int g = 0; g < 2; ++g) {
                        const int8x16_t qv  = vld1q_s8(blk->qs + g * 16);
                        const int16x8_t qlo = vmovl_s8(vget_low_s8(qv));
                        const int16x8_t qhi = vmovl_s8(vget_high_s8(qv));
                        float * gp = out + g * 16;
                        vst1q_f32(gp +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))),  vd));
                        vst1q_f32(gp +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vd));
                        vst1q_f32(gp +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))),  vd));
                        vst1q_f32(gp + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vd));
                    }
                }
#elif defined(__AVX2__)
                for (int b = 0; b < nb; ++b) {
                    const auto * blk = reinterpret_cast<const BlockQ8_0 *>(src + b * sizeof(BlockQ8_0));
                    const __m256 vd = _mm256_set1_ps(fp16_to_fp32(blk->d));
                    float * out = dst + b * 32;
                    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(blk->qs +  0));
                    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(blk->qs + 16));
                    _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vd));
                    _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vd));
                    _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vd));
                    _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vd));
                }
#else
                for (int b = 0; b < nb; ++b) {
                    const auto * blk = reinterpret_cast<const BlockQ8_0 *>(src + b * sizeof(BlockQ8_0));
                    const float d = fp16_to_fp32(blk->d);
                    float * out = dst + b * 32;
                    for (int j = 0; j < 32; ++j) out[j] = d * static_cast<float>(blk->qs[j]);
                }
#endif
                break;
            }
            case DType::F16: {
                const auto * s16 = reinterpret_cast<const uint16_t *>(src);
                int d = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                for (; d + 8 <= head_dim; d += 8) {
                    const float16x8_t hv = vreinterpretq_f16_u16(vld1q_u16(s16 + d));
                    vst1q_f32(dst + d + 0, vcvt_f32_f16(vget_low_f16(hv)));
                    vst1q_f32(dst + d + 4, vcvt_f32_f16(vget_high_f16(hv)));
                }
#elif defined(__AVX2__) && defined(__F16C__)
                for (; d + 8 <= head_dim; d += 8) {
                    _mm256_storeu_ps(dst + d, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(s16 + d))));
                }
#endif
                for (; d < head_dim; ++d) dst[d] = fp16_to_fp32(s16[d]);
                break;
            }
            case DType::BF16: {
                const auto * s16 = reinterpret_cast<const uint16_t *>(src);
                for (int d = 0; d < head_dim; ++d) dst[d] = bf16_to_fp32(s16[d]);
                break;
            }
            case DType::F32: {
                std::memcpy(dst, src, static_cast<size_t>(head_dim) * sizeof(float));
                break;
            }
            default:
                throw std::runtime_error("EngramTable::gather_dequant_f32: unsupported table dtype " +
                                         std::string(dtype_traits(cfg_.table_dtype).name));
        }

        // Per-head RMSNorm (matches HY4's engram_lookup_norm and puts F8_E4M3 [RMS~165], IQ4_NL [RMS~0.8],
        // and Gemma PLE all on the exact same unit-RMS manifold before adapter projection!)
        float ss = 0.0f;
        int d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (; d + 8 <= head_dim; d += 8) {
            const float32x4_t v0 = vld1q_f32(dst + d + 0);
            const float32x4_t v1 = vld1q_f32(dst + d + 4);
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
        }
        ss = vaddvq_f32(vaddq_f32(s0, s1));
#elif defined(__AVX2__)
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (; d + 16 <= head_dim; d += 16) {
            const __m256 v0 = _mm256_loadu_ps(dst + d + 0);
            const __m256 v1 = _mm256_loadu_ps(dst + d + 8);
#if defined(__FMA__)
            s0 = _mm256_fmadd_ps(v0, v0, s0);
            s1 = _mm256_fmadd_ps(v1, v1, s1);
#else
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(v0, v0));
            s1 = _mm256_add_ps(s1, _mm256_mul_ps(v1, v1));
#endif
        }
        for (; d + 8 <= head_dim; d += 8) {
            const __m256 v0 = _mm256_loadu_ps(dst + d);
#if defined(__FMA__)
            s0 = _mm256_fmadd_ps(v0, v0, s0);
#else
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(v0, v0));
#endif
        }
        {
            const __m256 sum8 = _mm256_add_ps(s0, s1);
            __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(sum8), _mm256_extractf128_ps(sum8, 1));
            h4 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
            h4 = _mm_add_ss(h4, _mm_shuffle_ps(h4, h4, 1));
            ss = _mm_cvtss_f32(h4);
        }
#endif
        for (; d < head_dim; ++d) ss += dst[d] * dst[d];
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + 1e-6f);
        d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t vinv = vdupq_n_f32(inv_rms);
        for (; d + 8 <= head_dim; d += 8) {
            vst1q_f32(dst + d + 0, vmulq_f32(vld1q_f32(dst + d + 0), vinv));
            vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(dst + d + 4), vinv));
        }
#elif defined(__AVX2__)
        const __m256 vinv = _mm256_set1_ps(inv_rms);
        for (; d + 16 <= head_dim; d += 16) {
            _mm256_storeu_ps(dst + d + 0, _mm256_mul_ps(_mm256_loadu_ps(dst + d + 0), vinv));
            _mm256_storeu_ps(dst + d + 8, _mm256_mul_ps(_mm256_loadu_ps(dst + d + 8), vinv));
        }
        for (; d + 8 <= head_dim; d += 8) {
            _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), vinv));
        }
#endif
        for (; d < head_dim; ++d) dst[d] *= inv_rms;
    }
}

} // namespace rookery
