// tests/ergo_cpu_test.cpp - Host-only verification & benchmark of Strata-Ergo O_DIRECT ExpertStore,
// Cache-Aware Router, and 8-core AVX2 IQ2_S ReLU^2 CPU Expert Lane on real Shard 1 Ergo weights!
#include "../src/ergo/ergo_cpu.hpp"
#include "../src/ergo/ergo_pack.hpp"
#include "../src/ergo/ergo_store.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "--selftest") == 0) {
        // Synthetic pack-free self-test so `ctest` verifies router + CpuExpertLane init without a 314 GB pack.
        std::vector<float> logits(256, -2.0f), bias(256, 0.0f);
        logits[0] = 3.0f; logits[1] = 2.8f; logits[2] = 2.6f; logits[3] = 2.4f;
        logits[4] = 2.2f; logits[5] = 2.0f; logits[6] = 1.8f; logits[7] = 1.6f;
        int g0[256], g1[256];
        for (int e = 0; e < 256; ++e) {
            g0[e] = (e < 32 && (e % 2 == 0)) ? (e / 2) : -1;
            g1[e] = (e < 32 && (e % 2 == 1)) ? (e / 2) : -1;
        }
        ergo::RouterConfig rcfg;
        ergo::LayerRoutePlan plan;
        ergo::route_layer(1, logits.data(), 1, bias.data(), 2.5f, g0, g1, nullptr, rcfg, plan);
        ergo::CpuExpertLane lane;
        std::string err;
        if (!lane.init(2, 8192, 4096, 1e-6f, err) || plan.gpu[0].size() != 4 || plan.gpu[1].size() != 4) {
            std::fprintf(stderr, "Self-test failed: %s (g0=%zu g1=%zu)\n", err.c_str(), plan.gpu[0].size(), plan.gpu[1].size());
            return 1;
        }
        std::printf("ergo_cpu_test --selftest PASS (gpu0=%zu gpu1=%zu; pass <pack_dir> for O_DIRECT pack benchmark)\n",
                    plan.gpu[0].size(), plan.gpu[1].size());
        return 0;
    }

    ergo::Pack pk;
    std::string err;
    if (!pk.load(argv[1], err)) {
        std::fprintf(stderr, "Pack load failed: %s\n", err.c_str());
        return 1;
    }
    ergo::Geo g;
    if (!g.read(pk, err)) {
        std::fprintf(stderr, "Geo read failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("Loaded Ergo Geo: dim=%d layers=%d ff_exp=%d vocab=%d eos=%d\n",
                g.dim, g.n_layers, g.ff_exp, g.vocab, g.eos);

    // Load Layer 1 metadata (present in Shard 1!)
    std::vector<std::vector<ergo::ExpertMeta>> meta(64);
    meta[1].resize(256);
    for (int e = 0; e < 256; ++e) {
        const auto* tu = pk.get("layers.1.experts." + std::to_string(e) + ".up.weight");
        const auto* td = pk.get("layers.1.experts." + std::to_string(e) + ".down.weight");
        if (!tu || !td) {
            std::fprintf(stderr, "Missing L1 E%d in shard1 pack\n", e);
            return 1;
        }
        ergo::ExpertMeta em{};
        em.file_u = tu->file;
        em.off_u = tu->off;
        em.bytes_u = (uint32_t) tu->bytes;
        em.type_u = 22;  // IQ2_S
        em.file_d = td->file;
        em.off_d = td->off;
        em.bytes_d = (uint32_t) td->bytes;
        em.type_d = 22;  // IQ2_S
        meta[1][(size_t) e] = em;
    }

    const auto* tpn = pk.get("layers.1.moe.post_exp_norm.weight");
    const auto* tb = pk.get("layers.1.moe.router_bias.weight");
    if (!tpn || !tb) {
        std::fprintf(stderr, "Missing L1 post_exp_norm or router_bias\n");
        return 1;
    }
    const float* post_exp_norm = (const float*) pk.data(*tpn);
    const float* router_bias = (const float*) pk.data(*tb);

    // Initialize tiny 0.5 GiB (~24 slots) O_DIRECT ExpertStore so it adds zero RAM pressure while DeepSeek runs!
    ergo::ExpertStore store;
    for (int e = 0; e < 32; ++e) store.set_gpu_resident(1, e);
    if (!store.init(&pk, meta, 0.50, 4, err)) {
        std::fprintf(stderr, "ExpertStore init failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<std::pair<int, int>> rank_list;
    for (int e = 32; e < 64; ++e) rank_list.push_back({1, e});
    const int n_pre = store.preload(rank_list);
    std::printf("ExpertStore O_DIRECT preload: %d / %d slots (slot=%zu KiB, L1 E0 off_u mod 4096 = %llu)\n",
                n_pre, store.capacity(), store.slot_bytes() >> 10,
                (unsigned long long) (meta[1][0].off_u & 4095ULL));

    ergo::CpuExpertLane lane;
    if (!lane.init(8, g.dim, g.ff_exp, g.eps, err)) {
        std::fprintf(stderr, "CpuExpertLane init failed: %s\n", err.c_str());
        return 1;
    }

    // Test router + warm DDR4 execution
    std::vector<float> logits(256, -2.0f);
    logits[33] = 2.5f;  // warm in DDR4
    logits[34] = 2.1f;  // warm in DDR4
    logits[0] = 3.0f;   // in GPU0
    logits[1] = 2.8f;   // in GPU1
    logits[2] = 2.6f;   // in GPU0
    logits[3] = 2.4f;   // in GPU1
    logits[4] = 2.2f;   // in GPU0
    logits[200] = 0.1f; // cold tail rank 7!

    int gpu0_slot[256], gpu1_slot[256];
    for (int e = 0; e < 256; ++e) {
        gpu0_slot[e] = (e < 32 && (e % 2 == 0)) ? (e / 2) : -1;
        gpu1_slot[e] = (e < 32 && (e % 2 == 1)) ? (e / 2) : -1;
    }

    ergo::RouterConfig rcfg;
    rcfg.cold_mode = ergo::kColdSubstitute;
    ergo::LayerRoutePlan plan;
    ergo::route_layer(1, logits.data(), 1, router_bias, g.routed_scale, gpu0_slot, gpu1_slot, &store, rcfg, plan);
    std::printf("Route test (Substitute): gpu0=%zu gpu1=%zu cpu=%zu (ram_hits=%d cold=%d sub=%d)\n",
                plan.gpu[0].size(), plan.gpu[1].size(), plan.cpu.size(),
                plan.n_ram_hits, plan.n_cold_hits, plan.n_substituted);

    std::vector<float> x((size_t) g.dim), y((size_t) g.dim);
    for (int d = 0; d < g.dim; ++d) x[(size_t) d] = std::sin((float) d * 0.013f) * 0.25f;

    int n_cold = 0;
    if (!lane.run(1, x.data(), 1, plan.cpu, post_exp_norm, &store, y.data(), n_cold, err)) {
        std::fprintf(stderr, "CpuExpertLane run failed: %s\n", err.c_str());
        return 1;
    }

    double l2 = 0.0;
    int nans = 0;
    for (int d = 0; d < g.dim; ++d) {
        if (!std::isfinite(y[(size_t) d])) ++nans;
        else l2 += (double) y[(size_t) d] * (double) y[(size_t) d];
    }
    std::printf("Output check: finite=%s, rms=%.6f, cold_loads=%d\n",
                nans == 0 ? "PASS" : "FAIL", std::sqrt(l2 / g.dim), n_cold);
    if (nans != 0 || l2 == 0.0) return 1;

    // Benchmark 1-expert and 2-expert warm DDR4 AVX2 latency
    std::vector<ergo::RouteEntry> one_exp = {{0, 33, -1, 0.5f}};
    std::vector<ergo::RouteEntry> two_exp = {{0, 33, -1, 0.5f}, {0, 34, -1, 0.5f}};
    lane.run(1, x.data(), 1, one_exp, post_exp_norm, &store, y.data(), n_cold, err);

    const int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        lane.run(1, x.data(), 1, one_exp, post_exp_norm, &store, y.data(), n_cold, err);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        lane.run(1, x.data(), 1, two_exp, post_exp_norm, &store, y.data(), n_cold, err);
    }
    auto t2 = std::chrono::steady_clock::now();

    const double ms1 = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double ms2 = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
    std::printf("AVX2 DDR4 IQ2_S ReLU^2 Expert Latency: 1-exp = %.3f ms, 2-exp = %.3f ms\n", ms1, ms2);
    return 0;
}
