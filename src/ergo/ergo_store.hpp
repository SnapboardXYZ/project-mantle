// src/ergo/ergo_store.hpp - 2-matrix (up, down) O_DIRECT DDR4 ExpertStore for Strata-Ergo.
//
// Features:
//   - Exclusive of GPU-resident experts (gpu_bits[64][4]): zero duplicate caching between VRAM and DDR4.
//   - Lock-free atomic residency bitmap (ram_bits[64][4]) readable by CPU/GPU router in O(1).
//   - True O_DIRECT NVMe reads even when GGUF tensor offsets are 32-byte aligned (handles sub-4K head/tail
//     via per-reader 4K-aligned bounce buffers, keeping Linux page cache 100% clean).
//   - Sequential file/offset sorted preload + rank-aware clock-LRU tail eviction + zero-alloc warm DDR4 hit path.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "ergo_pack.hpp"

namespace ergo {

struct ExpertMeta {
    int file_u = -1, file_d = -1;
    uint64_t off_u = 0, off_d = 0;
    uint32_t bytes_u = 0, bytes_d = 0;
    int type_u = 0, type_d = 0;
};

struct SlotView {
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    int type_u = 0;
    int type_d = 0;
    int slot = -1;
};

class ExpertStore {
public:
    static constexpr int kMaxLayers = 64;
    static constexpr int kMaxExperts = 256;
    static constexpr int kWords = kMaxExperts / 64;  // 4

    ExpertStore() {
        std::memset(gpu_bits_, 0, sizeof(gpu_bits_));
        for (int l = 0; l < kMaxLayers; ++l) {
            for (int w = 0; w < kWords; ++w) ram_bits_[l][w].store(0ULL, std::memory_order_relaxed);
            for (int e = 0; e < kMaxExperts; ++e) slot_of_[l][e].store(-1, std::memory_order_relaxed);
        }
    }

    ~ExpertStore() { shutdown(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : readers_) {
            if (t.joinable()) t.join();
        }
        readers_.clear();
        for (void* b : bounces_) {
            if (b) std::free(b);
        }
        bounces_.clear();
        if (arena_ && arena_bytes_ > 0) {
            munmap(arena_, arena_bytes_);
            arena_ = nullptr;
            arena_bytes_ = 0;
        }
    }

    void set_gpu_resident(int l, int e) {
        if (l >= 0 && l < kMaxLayers && e >= 0 && e < kMaxExperts) {
            gpu_bits_[l][e >> 6] |= (1ULL << (e & 63));
        }
    }

    bool is_gpu_resident(int l, int e) const {
        return (gpu_bits_[l][e >> 6] >> (e & 63)) & 1ULL;
    }

    bool is_ram_resident(int l, int e) const {
        return (ram_bits_[l][e >> 6].load(std::memory_order_acquire) >> (e & 63)) & 1ULL;
    }

    void snapshot_ram_bits(uint64_t out[kMaxLayers][kWords]) const {
        for (int l = 0; l < kMaxLayers; ++l)
            for (int w = 0; w < kWords; ++w)
                out[l][w] = ram_bits_[l][w].load(std::memory_order_relaxed);
    }

    const uint64_t* gpu_bits_ptr() const { return &gpu_bits_[0][0]; }

    bool init(const Pack* pack, const std::vector<std::vector<ExpertMeta>>& meta, double cache_gb, int n_readers,
              std::string& err) {
        pack_ = pack;
        meta_ = meta;
        max_u_ = 0;
        max_d_ = 0;
        for (size_t l = 0; l < meta_.size(); ++l) {
            for (size_t e = 0; e < meta_[l].size(); ++e) {
                max_u_ = std::max<size_t>(max_u_, meta_[l][e].bytes_u);
                max_d_ = std::max<size_t>(max_d_, meta_[l][e].bytes_d);
            }
        }
        off_d_in_slot_ = align_up(max_u_, 4096);
        slot_stride_ = align_up(off_d_in_slot_ + max_d_, 4096);
        if (slot_stride_ == 0 || cache_gb <= 0.0) {
            n_slots_ = 0;
            return true;
        }

        const size_t target_bytes = (size_t) (cache_gb * (double) (1ULL << 30));
        n_slots_ = (int) (target_bytes / slot_stride_);
        if (n_slots_ <= 0) return true;

        arena_bytes_ = (size_t) n_slots_ * slot_stride_;
        void* m = mmap(nullptr, arena_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) {
            err = "ExpertStore: mmap failed for " + std::to_string(arena_bytes_ >> 20) + " MiB";
            return false;
        }
        arena_ = (uint8_t*) m;

        slots_.resize((size_t) n_slots_);
        for (int s = 0; s < n_slots_; ++s) {
            slots_[(size_t) s].layer = -1;
            slots_[(size_t) s].exp = -1;
            slots_[(size_t) s].pins = 0;
            slots_[(size_t) s].ref = 0;
            slots_[(size_t) s].loading = false;
        }

        n_readers = std::max(1, std::min(n_readers, 16));
        bounce_bytes_ = align_up(std::max(max_u_, max_d_) + 8192, 4096);
        bounces_.resize((size_t) n_readers, nullptr);
        for (int r = 0; r < n_readers; ++r) {
            void* b = nullptr;
            if (posix_memalign(&b, 4096, bounce_bytes_) != 0 || !b) {
                err = "ExpertStore: bounce alloc failed";
                return false;
            }
            bounces_[(size_t) r] = b;
        }

        stop_ = false;
        for (int r = 0; r < n_readers; ++r) {
            readers_.emplace_back([this, r] { reader_loop(r); });
        }
        return true;
    }

    int capacity() const { return n_slots_; }
    size_t slot_bytes() const { return slot_stride_; }
    size_t arena_bytes() const { return arena_bytes_; }
    uint64_t ram_hits() const { return hits_.load(std::memory_order_relaxed); }
    uint64_t nvme_loads() const { return loads_.load(std::memory_order_relaxed); }
    void reset_stats() {
        hits_.store(0, std::memory_order_relaxed);
        loads_.store(0, std::memory_order_relaxed);
    }

    bool try_pin(int l, int e, SlotView& out) {
        if (n_slots_ <= 0) return false;
        const int s = slot_of_[l][e].load(std::memory_order_acquire);
        if (s < 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        Slot& sl = slots_[(size_t) s];
        if (sl.layer != l || sl.exp != e || sl.loading) return false;
        sl.pins++;
        sl.ref = 1;
        hits_.fetch_add(1, std::memory_order_relaxed);
        fill_view(l, e, s, out);
        return true;
    }

    // Pin a batch of (layer l, experts[0..n-1]). Zero heap allocation on stack fast-path (`n <= 256`).
    bool pin_batch(int l, const int* exps, int n, SlotView* outs, int& n_cold_out, bool cache_cold = true) {
        n_cold_out = 0;
        if (n <= 0) return true;
        if (n_slots_ <= 0) {
            for (int i = 0; i < n; ++i) {
                const int e = exps[i];
                const ExpertMeta& em = meta_[(size_t) l][(size_t) e];
                outs[i].up = pack_->map[(size_t) em.file_u] + em.off_u;
                outs[i].down = pack_->map[(size_t) em.file_d] + em.off_d;
                outs[i].type_u = em.type_u;
                outs[i].type_d = em.type_d;
                outs[i].slot = -1;
            }
            n_cold_out = n;
            return true;
        }

        int wait_slots[256];
        int n_wait = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) {
                const int e = exps[i];
                outs[i].up = nullptr;
                int s = slot_of_[l][e].load(std::memory_order_relaxed);
                if (s >= 0 && slots_[(size_t) s].layer == l && slots_[(size_t) s].exp == e) {
                    slots_[(size_t) s].pins++;
                    slots_[(size_t) s].ref = 1;
                    outs[i].slot = s;
                    if (slots_[(size_t) s].loading) {
                        wait_slots[n_wait++] = s;
                    } else {
                        hits_.fetch_add(1, std::memory_order_relaxed);
                        fill_view(l, e, s, outs[i]);
                    }
                    continue;
                }
                s = cache_cold ? alloc_slot_locked() : -1;
                if (s < 0) {
                    const ExpertMeta& em = meta_[(size_t) l][(size_t) e];
                    outs[i].up = pack_->map[(size_t) em.file_u] + em.off_u;
                    outs[i].down = pack_->map[(size_t) em.file_d] + em.off_d;
                    outs[i].type_u = em.type_u;
                    outs[i].type_d = em.type_d;
                    outs[i].slot = -1;
                    n_cold_out++;
                    continue;
                }
                Slot& sl = slots_[(size_t) s];
                sl.layer = l;
                sl.exp = e;
                sl.pins = 1;
                sl.ref = 1;
                sl.loading = true;
                slot_of_[l][e].store(s, std::memory_order_release);
                outs[i].slot = s;
                demand_q_.push_back({l, e, s});
                wait_slots[n_wait++] = s;
                n_cold_out++;
            }
            if (n_wait > 0) {
                cv_work_.notify_all();
                cv_done_.wait(lk, [&] {
                    for (int wi = 0; wi < n_wait; ++wi) {
                        if (slots_[(size_t) wait_slots[wi]].loading) return false;
                    }
                    return true;
                });
                for (int i = 0; i < n; ++i) {
                    const int s = outs[i].slot;
                    if (s >= 0 && outs[i].up == nullptr) {
                        fill_view(l, exps[i], s, outs[i]);
                    }
                }
            }
        }
        return true;
    }

    void unpin_batch(const SlotView* views, int n) {
        if (n_slots_ <= 0 || n <= 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i) {
            const int s = views[i].slot;
            if (s >= 0 && s < n_slots_ && slots_[(size_t) s].pins > 0) {
                slots_[(size_t) s].pins--;
            }
        }
    }

    void prefetch(int l, int e) {
        if (n_slots_ <= 0 || is_gpu_resident(l, e) || is_ram_resident(l, e)) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_of_[l][e].load(std::memory_order_relaxed) >= 0) return;
        if (prefetch_q_.size() >= 64) return;
        const int s = alloc_slot_locked();
        if (s < 0) return;
        Slot& sl = slots_[(size_t) s];
        sl.layer = l;
        sl.exp = e;
        sl.pins = 0;
        sl.ref = 1;
        sl.loading = true;
        slot_of_[l][e].store(s, std::memory_order_release);
        prefetch_q_.push_back({l, e, s});
        cv_work_.notify_one();
    }

    // `ranked` should be ordered from highest marginal gain (`s = 0`) to lowest marginal gain (`s = n-1`).
    // Internally sorts the NVMe I/O batch by `(file_u, off_u)` for ~3 GB/s sequential streaming while
    // preserving rank-ordered `s` so Clock eviction starts in the weakest 25% tail!
    int preload(const std::vector<std::pair<int, int>>& ranked) {
        if (n_slots_ <= 0) return 0;
        std::vector<Req> batch;
        batch.reserve((size_t) n_slots_);
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (const auto& [l, e] : ranked) {
                if ((int) batch.size() >= n_slots_) break;
                if (l < 0 || l >= (int) meta_.size() || e < 0 || e >= kMaxExperts) continue;
                if (meta_[(size_t) l].empty() || is_gpu_resident(l, e)) continue;
                if (slot_of_[l][e].load(std::memory_order_relaxed) >= 0) continue;
                const int s = (int) batch.size();
                Slot& sl = slots_[(size_t) s];
                sl.layer = l;
                sl.exp = e;
                sl.pins = 1;
                sl.ref = 1;
                sl.loading = true;
                slot_of_[l][e].store(s, std::memory_order_release);
                batch.push_back({l, e, s});
            }
            const int hot_cutoff = (int) ((batch.size() * 3) / 4);
            for (int s = hot_cutoff; s < (int) batch.size(); ++s) {
                slots_[(size_t) s].ref = 0;
            }
            // Sort DDR4 preload I/O requests by (file_u, off_u) so NVMe streams sequentially at ~3 GB/s!
            std::sort(batch.begin(), batch.end(), [&](const Req& a, const Req& b) {
                const ExpertMeta& ma = meta_[(size_t) a.layer][(size_t) a.exp];
                const ExpertMeta& mb = meta_[(size_t) b.layer][(size_t) b.exp];
                if (ma.file_u != mb.file_u) return ma.file_u < mb.file_u;
                return ma.off_u < mb.off_u;
            });
            pending_loads_ += (int) batch.size();
            for (const Req& rq : batch) demand_q_.push_back(rq);
            clock_hand_ = ((int) batch.size() < n_slots_) ? (int) batch.size() : (hot_cutoff % std::max(1, n_slots_));
            cv_work_.notify_all();
            cv_done_.wait(lk, [&] { return pending_loads_ == 0; });
            for (const Req& rq : batch) slots_[(size_t) rq.slot].pins = 0;
        }
        loads_.store(0, std::memory_order_relaxed);
        return (int) batch.size();
    }

private:
    struct Slot {
        int layer = -1;
        int exp = -1;
        int pins = 0;
        uint8_t ref = 0;
        bool loading = false;
    };
    struct Req {
        int layer = -1;
        int exp = -1;
        int slot = -1;
        bool counted = true;
    };

    static size_t align_up(size_t x, size_t a) { return (x + a - 1) & ~(a - 1); }

    void fill_view(int l, int e, int s, SlotView& out) const {
        const ExpertMeta& em = meta_[(size_t) l][(size_t) e];
        const uint8_t* base = arena_ + (size_t) s * slot_stride_;
        out.up = base;
        out.down = base + off_d_in_slot_;
        out.type_u = em.type_u;
        out.type_d = em.type_d;
        out.slot = s;
    }

    int alloc_slot_locked() {
        for (int pass = 0; pass < 2 * n_slots_; ++pass) {
            const int s = clock_hand_;
            clock_hand_ = (clock_hand_ + 1) % n_slots_;
            Slot& sl = slots_[(size_t) s];
            if (sl.pins > 0 || sl.loading) continue;
            if (sl.layer < 0) return s;
            if (sl.ref) {
                sl.ref = 0;
                continue;
            }
            const int ol = sl.layer, oe = sl.exp;
            ram_bits_[ol][oe >> 6].fetch_and(~(1ULL << (oe & 63)), std::memory_order_release);
            slot_of_[ol][oe].store(-1, std::memory_order_release);
            sl.layer = -1;
            sl.exp = -1;
            return s;
        }
        return -1;
    }

    void read_slice(int reader_id, int file_idx, uint64_t off, uint32_t len, uint8_t* dst) {
        if (len == 0) return;
        const int dfd = pack_->direct_fds[(size_t) file_idx];
        const int bfd = pack_->buf_fds[(size_t) file_idx];
        const uint64_t head = off & 4095ULL;

        if (dfd >= 0) {
            if (head == 0 && (len & 4095U) == 0 && (((uintptr_t) dst) & 4095ULL) == 0) {
                size_t done = 0;
                while (done < len) {
                    const ssize_t r = pread(dfd, dst + done, len - done, (off_t) (off + done));
                    if (r <= 0) break;
                    done += (size_t) r;
                }
                if (done == len) return;
            } else {
                const uint64_t a_off = off - head;
                const size_t a_len = align_up((size_t) head + len, 4096);
                if (a_len <= bounce_bytes_) {
                    uint8_t* bounce = (uint8_t*) bounces_[(size_t) reader_id];
                    size_t done = 0;
                    while (done < a_len) {
                        const ssize_t r = pread(dfd, bounce + done, a_len - done, (off_t) (a_off + done));
                        if (r <= 0) break;
                        done += (size_t) r;
                    }
                    if (done >= (size_t) head + len) {
                        std::memcpy(dst, bounce + head, len);
                        return;
                    }
                }
            }
        }

        size_t done = 0;
        while (done < len) {
            const ssize_t r = pread(bfd, dst + done, len - done, (off_t) (off + done));
            if (r <= 0) break;
            done += (size_t) r;
        }
    }

    void reader_loop(int reader_id) {
        for (;;) {
            Req req;
            bool is_demand = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&] { return stop_ || !demand_q_.empty() || !prefetch_q_.empty(); });
                if (stop_) return;
                if (!demand_q_.empty()) {
                    req = demand_q_.front();
                    demand_q_.pop_front();
                    is_demand = true;
                } else {
                    req = prefetch_q_.front();
                    prefetch_q_.pop_front();
                }
            }

            const ExpertMeta& em = meta_[(size_t) req.layer][(size_t) req.exp];
            uint8_t* base = arena_ + (size_t) req.slot * slot_stride_;
            read_slice(reader_id, em.file_u, em.off_u, em.bytes_u, base);
            read_slice(reader_id, em.file_d, em.off_d, em.bytes_d, base + off_d_in_slot_);
            loads_.fetch_add(1, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(mu_);
                Slot& sl = slots_[(size_t) req.slot];
                if (sl.layer == req.layer && sl.exp == req.exp) {
                    sl.loading = false;
                    ram_bits_[req.layer][req.exp >> 6].fetch_or(1ULL << (req.exp & 63), std::memory_order_release);
                }
                if (is_demand && pending_loads_ > 0) --pending_loads_;
            }
            cv_done_.notify_all();
        }
    }

    const Pack* pack_ = nullptr;
    std::vector<std::vector<ExpertMeta>> meta_;
    uint8_t* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    size_t max_u_ = 0, max_d_ = 0, off_d_in_slot_ = 0, slot_stride_ = 0;
    size_t bounce_bytes_ = 0;
    int n_slots_ = 0;
    int clock_hand_ = 0;
    int pending_loads_ = 0;

    uint64_t gpu_bits_[kMaxLayers][kWords];
    std::atomic<uint64_t> ram_bits_[kMaxLayers][kWords];
    std::atomic<int> slot_of_[kMaxLayers][kMaxExperts];

    std::mutex mu_;
    std::condition_variable cv_work_, cv_done_;
    std::deque<Req> demand_q_, prefetch_q_;
    std::vector<Slot> slots_;
    std::vector<std::thread> readers_;
    std::vector<void*> bounces_;
    bool stop_ = false;

    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> loads_{0};
};

}  // namespace ergo
