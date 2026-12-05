// src/ergo/ergo_main.cpp - Strata-Ergo (`maya-ergo`) CLI & `serve/server.py` Engine Entrypoint (v3.5 Exact L2-Matched).
#include "ergo_engine.hpp"

#include "../ds4/ds4_os.hpp"
#include "../mm3/mm3_sample.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace mm3::sample;

double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int> parse_ids(const std::string& arg) {
    std::string s = arg;
    if (!arg.empty() && arg[0] == '@') {
        std::ifstream f(arg.substr(1));
        std::stringstream ss;
        ss << f.rdbuf();
        s = ss.str();
    }
    for (char& c : s)
        if (c == ',') c = ' ';
    std::vector<int> v;
    std::istringstream is(s);
    for (long x; is >> x;) v.push_back((int) x);
    return v;
}

std::vector<int> parse_int_list(const std::string& arg) {
    std::vector<int> v;
    std::istringstream is(arg);
    for (std::string tok; std::getline(is, tok, ',');) {
        if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    }
    return v;
}

struct StdinReader {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    std::atomic<bool> stop{false};
    std::atomic<bool> wrap{false};
    bool eof = false;
    std::thread th;

    void start() {
        th = std::thread([this] {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.rfind("STOP", 0) == 0) {
                    stop.store(true);
                    continue;
                }
                if (line.rfind("WRAP", 0) == 0) {
                    wrap.store(true);
                    continue;
                }
                std::lock_guard<std::mutex> lk(mu);
                q.push_back(std::move(line));
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
    }

    ~StdinReader() {
        if (th.joinable()) th.detach();
    }

    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
};

struct GenOverrides {
    int max_draft = -1;
    float draft_cost = -1.0f;
    bool no_reuse = false;
    ergo::RouterConfig rcfg;
};

bool parse_gen_line(const std::string& line, Req& r, const ergo::RouterConfig& base_rcfg, GenOverrides& ov) {
    r = Req{};
    ov = GenOverrides{};
    ov.rcfg = base_rcfg;
    std::istringstream is(line);
    std::string cmd;
    is >> cmd >> r.max_new;
    if (cmd != "GEN" || r.max_new <= 0) return false;
    std::vector<std::string> toks;
    for (std::string w; is >> w;) toks.push_back(std::move(w));
    if (toks.empty()) return false;
    r.ids = parse_ids(toks.back());
    toks.pop_back();
    for (const std::string& kv : toks) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "think_budget") r.think_budget = std::atoll(v.c_str());
        else if (k == "think_end") r.think_end = std::atoi(v.c_str());
        else if (k == "spec") r.spec = std::atoi(v.c_str()) != 0;
        else if (k == "dspark_conf" || k == "spec_min_p") r.conf = std::strtof(v.c_str(), nullptr);
        else if (k == "max_draft" || k == "spec_max_draft") ov.max_draft = std::max(1, std::min(8, std::atoi(v.c_str())));
        else if (k == "draft_cost") ov.draft_cost = std::strtof(v.c_str(), nullptr);
        else if (k == "no_reuse") ov.no_reuse = (std::atoi(v.c_str()) != 0);
        else if (k == "cold_mode") {
            if (v == "strata" || v == "3") ov.rcfg.cold_mode = ergo::kColdStrata;
            else if (v == "prune" || v == "2") ov.rcfg.cold_mode = ergo::kColdPrune;
            else if (v == "sub" || v == "1") ov.rcfg.cold_mode = ergo::kColdSubstitute;
            else if (v == "exact" || v == "0") ov.rcfg.cold_mode = ergo::kColdExact;
        } else if (k == "sub_keep") ov.rcfg.sub_keep = std::max(0, std::min(8, std::atoi(v.c_str())));
        else if (k == "ram_keep") ov.rcfg.ram_keep = std::max(0, std::min(8, std::atoi(v.c_str())));
        else if (k == "early_keep") ov.rcfg.early_keep = std::max(0, std::min(8, std::atoi(v.c_str())));
        else if (k == "min_keep") ov.rcfg.min_keep = std::max(0, std::min(8, std::atoi(v.c_str())));
        else if (k == "r0_share") ov.rcfg.r0_ram_share = std::strtof(v.c_str(), nullptr);
        else if (k == "vram_strict") ov.rcfg.vram_strict = (std::atoi(v.c_str()) != 0);
        else if (k == "exact_ctrl") ov.rcfg.exact_ctrl = (std::atoi(v.c_str()) != 0);
        else if (k == "sub_kc") ov.rcfg.sub_kc = std::max(8, std::min(64, std::atoi(v.c_str())));
        else if (k == "ddr4_layer_cap") ov.rcfg.ddr4_layer_cap = std::max(0, std::min(256, std::atoi(v.c_str())));
        else if (k == "ddr4_tok_cap") ov.rcfg.ddr4_tok_cap = std::max(0, std::min(8, std::atoi(v.c_str())));
        else if (k == "ddr4_min_share") ov.rcfg.ddr4_min_share = std::strtof(v.c_str(), nullptr);
        else if (k == "ddr4_heavy_share") ov.rcfg.ddr4_heavy_share = std::strtof(v.c_str(), nullptr);
        else if (k == "allow_sub") ov.rcfg.allow_sub = (std::atoi(v.c_str()) != 0);
        else if (k == "sub_min_ratio") ov.rcfg.sub_min_ratio = std::strtof(v.c_str(), nullptr);
        else if (k == "sub_drop") ov.rcfg.sub_max_drop = std::strtof(v.c_str(), nullptr);
        else if (k == "norm_mode") ov.rcfg.norm_mode = std::atoi(v.c_str());
        else if (k == "l2_boost") ov.rcfg.l2_max_boost = std::strtof(v.c_str(), nullptr);
        else if (k == "cold_w") ov.rcfg.cold_exact_w = std::strtof(v.c_str(), nullptr);
        else if (k == "gpu_aff") ov.rcfg.gpu_affinity = std::strtof(v.c_str(), nullptr);
        else if (k == "gpu_aff_low") ov.rcfg.gpu_affinity_low = std::strtof(v.c_str(), nullptr);
        else if (k == "aff_min_vram") ov.rcfg.aff_min_vram = std::max(0, std::atoi(v.c_str()));
        else if (k == "ram_aff") ov.rcfg.ram_affinity = std::strtof(v.c_str(), nullptr);
    }
    return !r.ids.empty();
}

std::vector<int> collect_extra_ids(const Req& r, const std::vector<int>& hist, const std::vector<int>& more) {
    std::vector<int> extra;
    if (!penalised(r)) return extra;
    const size_t n = (r.pen_n < 0) ? std::min<size_t>(hist.size(), 128) : std::min<size_t>(hist.size(), (size_t) r.pen_n);
    for (size_t i = hist.size() - n; i < hist.size(); ++i) {
        if ((int) extra.size() >= mm3::k::kCandExtra) break;
        if (std::find(extra.begin(), extra.end(), hist[i]) == extra.end()) extra.push_back(hist[i]);
    }
    for (int t : more) {
        if ((int) extra.size() >= mm3::k::kCandExtra) break;
        if (std::find(extra.begin(), extra.end(), t) == extra.end()) extra.push_back(t);
    }
    return extra;
}

std::vector<std::pair<int, double>> cand_row_dist(const mm3::k::CandRow& cr, const std::vector<int>& extra,
                                                  const Req& r, const std::vector<int>& hist) {
    const int cnt = (cr.n < 0) ? mm3::k::kCandCap : std::min(cr.n, mm3::k::kCandCap);
    std::vector<std::pair<int, float>> c((size_t) cnt);
    for (int i = 0; i < cnt; ++i) c[(size_t) i] = {cr.id[i], cr.v[i]};
    std::vector<float> ex(extra.size());
    for (size_t i = 0; i < extra.size(); ++i) ex[i] = cr.ex[i];
    return dist_c(std::move(c), extra, ex, r, hist);
}

int run_serve(ergo::ErgoEngine& eng, bool spec_on, bool suffix_on, float conf_floor, float draft_cost, int max_draft_def,
              const std::string& profile_out) {
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    const ergo::RouterConfig init_rcfg = eng.router_config();
    ergo::RouterConfig base_rcfg = init_rcfg;

    for (const std::string& l : eng.info_lines()) {
        std::printf("NOTE %s\n", l.c_str());
        std::fprintf(stderr, "maya-ergo: %s\n", l.c_str());
    }
    const auto st0 = eng.stats();
    std::printf("INFO engine=ergo engine_kind=ergo model=Amazon-Ergo experts_vram=%d experts=%d "
                "expert_slots=%d ram_slots=%d dspark=%d kv=f16 cpu_threads=8 ctx=%d\n",
                st0.vram_experts_total, 63 * 256, st0.vram_experts_total, st0.ram_experts_cap,
                (eng.has_dspark() && spec_on) ? 1 : 0, eng.max_ctx());
    std::printf("INFO vision=off\n");
    std::printf("READY %d stop\n", eng.max_ctx());
    std::fflush(stdout);

    const std::vector<int> eos_ids = {eng.eos(), eng.eos_alt()};
    StdinReader in;
    in.start();

    std::vector<int> state;
    std::string last_gear_spec;
    strata::spec::SuffixDrafter suffix(4, 32);
    unsigned long long req_counter = 0;
    std::string line, err;

    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.rfind("GEAR ", 0) == 0) {
            const std::string spec = line.substr(5);
            Req gr;
            GenOverrides gov;
            if (parse_gen_line("GEN 1 " + spec + " 1", gr, init_rcfg, gov)) {
                base_rcfg = gov.rcfg;
                eng.router_config() = base_rcfg;
                if (spec != last_gear_spec) {
                    last_gear_spec = spec;
                    state.clear();
                }
                if (gov.max_draft > 0) max_draft_def = gov.max_draft;
                if (gr.conf >= 0.0f) conf_floor = gr.conf;
                if (gov.draft_cost >= 0.0f) draft_cost = gov.draft_cost;
                std::fprintf(stderr, "mantle-ergo: live gear updated (%s)\n", spec.c_str());
            }
            continue;
        }
        Req r;
        GenOverrides ov;
        if (!parse_gen_line(line, r, base_rcfg, ov)) {
            std::printf("ERR invalid GEN command\n");
            std::fflush(stdout);
            continue;
        }
        eng.router_config() = ov.rcfg;

        in.stop.store(false);
        in.wrap.store(false);
        ++req_counter;

        std::mt19937_64 rng(r.seed ? r.seed : (0x9e3779b97f4a7c15ULL ^ req_counter));

        const size_t old_state_len = state.size();
        size_t reused = 0;
        if (!ov.no_reuse && r.ids.size() > 1) {
            const size_t lim = std::min(old_state_len, r.ids.size() - 1);
            while (reused < lim && state[reused] == r.ids[reused]) ++reused;
            const int swa_ring = std::min(eng.max_ctx(), std::max(2048, eng.geo().swa_win + 256));
            if (reused > 0 && (int) old_state_len > swa_ring) {
                const int win_start = std::max(0, (int) reused - eng.geo().swa_win);
                const int intact_from = (int) old_state_len - swa_ring;
                if (win_start < intact_from) reused = 0;
            }
        }
        state.resize(reused);

        suffix.reset();
        if (suffix_on) suffix.append(r.ids.data(), r.ids.size());

        const double t0 = now_sec() * 1e3;
        const size_t to_read = r.ids.size() - reused;
        std::vector<int> extra = collect_extra_ids(r, r.ids, {});
        std::vector<mm3::k::CandRow> cands;

        auto on_pp = [&](int done_in_call) -> bool {
            if (in.stop.load()) return false;
            const double dt = now_sec() * 1e3 - t0;
            const double tps = dt > 0.0 ? 1000.0 * (double) done_in_call / dt : 0.0;
            std::printf("PP %d %zu %.1f %.1f %zu\n", done_in_call, to_read, dt, tps, reused);
            std::fflush(stdout);
            return true;
        };

        if (!eng.forward(r.ids.data() + reused, (int) to_read, (int) reused, 1, extra.data(), (int) extra.size(),
                         cands, nullptr, err, on_pp)) {
            if (err == "cancelled") {
                std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", r.ids.size(), now_sec() * 1e3 - t0, reused);
            } else {
                std::printf("ERR %s\n", err.c_str());
                state.clear();
            }
            std::fflush(stdout);
            continue;
        }

        state.insert(state.end(), r.ids.begin() + (long) reused, r.ids.end());
        const double t1 = now_sec() * 1e3;
        eng.reset_decode_stats();

        int tok = draw(cand_row_dist(cands[0], extra, r, state), rng);
        long long produced = 0, d_acc = 0, d_off = 0;
        const char* finish = "length";
        bool in_think = (r.think_budget > 0 && r.think_end >= 0);

        const int B_cap = std::min(eng.draft_block(), ov.max_draft > 0 ? ov.max_draft : max_draft_def);
        const bool use_spec = (r.spec < 0 ? spec_on : r.spec != 0) && (eng.has_dspark() || suffix_on);
        const float floor = (r.conf >= 0.0f) ? r.conf : conf_floor;
        const float eff_dcost = (ov.draft_cost >= 0.0f) ? ov.draft_cost : draft_cost;

        auto stat_line = [&]() {
            const auto s = eng.stats();
            const double ms = now_sec() * 1e3 - t1;
            const double vhit = s.total_lookups > 0 ? (double) s.gpu_hits / (double) s.total_lookups : 1.0;
            const double per = produced > 0 ? 1.0 / (double) produced : 0.0;
            std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f vram_used=%d ram_used=%d "
                        "ram_fetch=%.3f disk=%.3f\n",
                        ms > 0 ? 1000.0 * (double) produced / ms : 0.0,
                        produced > 0 ? ms / (double) produced : 0.0,
                        vhit, (double) (s.ram_hits + s.cold_loads) * per,
                        s.vram_experts_total, s.ram_experts_cap,
                        (double) s.ram_hits * per, (double) s.cold_loads * per);
        };

        auto emit = [&](int t) -> bool {
            std::printf("T %d\n", t);
            ++produced;
            if (suffix_on) suffix.append(t);
            if (in_think && t == r.think_end) in_think = false;
            if (produced % 8 == 0) stat_line();
            std::fflush(stdout);
            for (int e : eos_ids) {
                if (t == e) {
                    finish = "stop";
                    return false;
                }
            }
            return produced < r.max_new && (int) state.size() < eng.max_ctx() - 1;
        };

        std::vector<int> drafts;
        std::vector<float> confs;

        for (;;) {
            if (in.stop.load()) {
                finish = "cancel";
                break;
            }
            if (in_think && (produced >= r.think_budget || in.wrap.load()) && tok != r.think_end) {
                tok = r.think_end;
            }
            if (!emit(tok)) break;

            const int pos = (int) state.size();
            int k = 0;
            drafts.clear();
            confs.clear();

            if (use_spec) {
                long long room = std::min<long long>(r.max_new - produced, (long long) eng.max_ctx() - pos - 2);
                if (in_think) room = std::min<long long>(room, r.think_budget - produced);
                const int eff_cap = std::max(1, B_cap);
                if (room > 0) {
                    int s_buf[8];
                    const int ns = (suffix_on && r.temperature <= 0.0f)
                                       ? suffix.propose((int) std::min<long long>(eff_cap, room), s_buf)
                                       : 0;
                    if (ns >= 3) {
                        drafts.assign(s_buf, s_buf + ns);
                        k = ns;
                    } else if (eng.has_dspark() && B_cap > 0) {
                        if (!eng.draft_propose(tok, pos, (int) std::min<long long>(B_cap, room), drafts, confs, nullptr,
                                               nullptr, nullptr, err)) {
                            std::printf("ERR %s\n", err.c_str());
                            finish = "cancel";
                            break;
                        }
                        double surv = 1.0;
                        while (k < (int) drafts.size() && k < room && confs[(size_t) k] >= floor) {
                            surv *= confs[(size_t) k];
                            if (eff_dcost > 0.0f && surv < eff_dcost) break;
                            ++k;
                        }
                    }
                }
            }

            std::vector<int> win(1, tok);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            extra = collect_extra_ids(r, state, win);

            if (!eng.forward(win.data(), k + 1, pos, k + 1, extra.data(), (int) extra.size(), cands, nullptr, err)) {
                std::printf("ERR %s\n", err.c_str());
                finish = "cancel";
                state.clear();
                break;
            }

            state.push_back(tok);
            if (k == 0) {
                tok = draw(cand_row_dist(cands[0], extra, r, state), rng);
                continue;
            }

            d_off += k;
            bool keep_going = true;
            int next_tok = -1;
            for (int i = 0; i <= k && keep_going; ++i) {
                const auto dist_i = cand_row_dist(cands[(size_t) i], extra, r, state);
                if (i == k) {
                    next_tok = draw(dist_i, rng);
                    break;
                }
                const int d_tok = drafts[(size_t) i];
                double px = 0.0;
                for (const auto& [tid, prob] : dist_i) {
                    if (tid == d_tok) px = prob;
                }
                const bool accepted = (r.temperature > 0.0f)
                                          ? (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < px)
                                          : (dist_i[0].first == d_tok);
                if (!accepted) {
                    next_tok = (r.temperature > 0.0f) ? draw(dist_i, rng, d_tok) : dist_i[0].first;
                    break;
                }
                ++d_acc;
                if (in.stop.load()) {
                    finish = "cancel";
                    keep_going = false;
                    break;
                }
                keep_going = emit(d_tok);
                state.push_back(d_tok);
            }
            if (!keep_going) break;
            tok = next_tok;
        }

        stat_line();
        const double t2 = now_sec() * 1e3;
        const auto se = eng.stats();
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu %llu %llu\n",
                    produced, r.ids.size(), t1 - t0, t2 - t1, finish, d_acc, d_off, reused,
                    (unsigned long long) se.gpu_hits, (unsigned long long) se.total_lookups);
        std::fflush(stdout);

        if (!profile_out.empty()) {
            std::string perr;
            const std::string tmp = profile_out + ".tmp";
            if (eng.save_profile(tmp, perr)) strata::ds4::os::replace_file(tmp, profile_out);
        }

        std::fprintf(stderr,
                     "maya-ergo serve: prompt=%zu (%zu reused + %zu read in %.0f ms), gen=%lld in %.0f ms (%.2f tok/s), "
                     "drafts=%lld/%lld, steps=%llu (fwd=%.0f ms, cpu=%.0f ms, draft=%.0f ms), "
                     "VRAM=%.1f%% DDR4=%.1f%% NVMe=%.2f%% (sub=%llu prune=%llu)\n",
                     r.ids.size(), reused, to_read, t1 - t0, produced, t2 - t1,
                     t2 > t1 ? 1000.0 * (double) produced / (t2 - t1) : 0.0,
                     d_acc, d_off,
                     (unsigned long long) se.fwd_steps, se.fwd_ms, se.cpu_ms, se.dspark_ms,
                     se.total_lookups ? 100.0 * (double) se.gpu_hits / se.total_lookups : 0.0,
                     se.total_lookups ? 100.0 * (double) se.ram_hits / se.total_lookups : 0.0,
                     se.total_lookups ? 100.0 * (double) se.cold_loads / se.total_lookups : 0.0,
                     (unsigned long long) se.substituted, (unsigned long long) se.pruned);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    ergo::EngineOptions opt;
    bool serve_mode = false;
    bool spec_on = true;
    bool suffix_on = true;
    float conf_floor = 0.26f;
    float draft_cost = 0.12f;
    int max_draft = 5;
    if (const char* v = std::getenv("ERGO_MAX_DRAFT")) max_draft = std::max(1, std::min(8, std::atoi(v)));
    if (const char* v = std::getenv("ERGO_CONF_FLOOR")) conf_floor = std::strtof(v, nullptr);
    if (const char* v = std::getenv("ERGO_DRAFT_COST")) draft_cost = std::strtof(v, nullptr);

    std::string ids_arg;
    int gen_n = 0;
    std::string dump_logits;
    int dump_last = 1;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "maya-ergo: missing value after %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--pack") opt.pack_dir = need();
        else if (a == "--gpus") opt.tp_gpus = parse_int_list(need());
        else if (a == "--draft-gpu") opt.draft_gpu = std::atoi(need().c_str());
        else if (a == "--no-dspark") opt.use_dspark = false;
        else if (a == "--no-spec") spec_on = false;
        else if (a == "--no-suffix") suffix_on = false;
        else if (a == "--conf-floor") conf_floor = std::strtof(need().c_str(), nullptr);
        else if (a == "--draft-cost") draft_cost = std::strtof(need().c_str(), nullptr);
        else if (a == "--max-draft") max_draft = std::max(1, std::min(8, std::atoi(need().c_str())));
        else if (a == "--max-context" || a == "--ctx" || a == "--max-seq-len") opt.max_ctx = std::atoi(need().c_str());
        else if (a == "--layer-split") (void) need();
        else if (a == "--chunk") opt.chunk = std::atoi(need().c_str());
        else if (a == "--reserve-gb") opt.reserve_gb = std::atof(need().c_str());
        else if (a == "--ssd-cache") opt.ssd_cache_gb = std::atof(need().c_str());
        else if (a == "--threads" || a == "--cpu-threads") opt.cpu_threads = std::atoi(need().c_str());
        else if (a == "--io-threads") opt.io_threads = std::atoi(need().c_str());
        else if (a == "--profile") opt.profile_in = need();
        else if (a == "--profile-out") opt.profile_out = need();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--ids") ids_arg = need();
        else if (a == "--gen") gen_n = std::atoi(need().c_str());
        else if (a == "--dump-logits") dump_logits = need();
        else if (a == "--last") dump_last = std::atoi(need().c_str());
        else {
            std::fprintf(stderr, "maya-ergo: unknown flag %s\n", a.c_str());
            return 2;
        }
    }

    if (opt.pack_dir.empty()) {
        std::fprintf(stderr, "Usage: maya-ergo --pack <pack_dir> [--serve | --ids <ids|@file> --gen N] [options]\n");
        return 2;
    }

    const double t_load0 = now_sec();
    ergo::ErgoEngine eng;
    std::string err;
    if (!eng.load(opt, err)) {
        std::fprintf(stderr, "maya-ergo load failed: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "maya-ergo loaded in %.2f s\n", now_sec() - t_load0);

    if (serve_mode) {
        return run_serve(eng, spec_on, suffix_on, conf_floor, draft_cost, max_draft, opt.profile_out);
    }

    for (const auto& l : eng.info_lines()) std::fprintf(stderr, "  %s\n", l.c_str());

    if (ids_arg.empty()) return 0;
    std::vector<int> ids = parse_ids(ids_arg);
    if (ids.empty()) {
        std::fprintf(stderr, "maya-ergo: --ids parsed 0 tokens\n");
        return 1;
    }

    const int want = !dump_logits.empty() ? std::max(1, std::min(dump_last, (int) ids.size())) : 1;
    std::vector<float> full_lg(!dump_logits.empty() ? (size_t) want * eng.vocab() : 0);
    std::vector<mm3::k::CandRow> cands;

    const double tp0 = now_sec();
    if (!eng.forward(ids.data(), (int) ids.size(), 0, want, nullptr, 0, cands,
                     full_lg.empty() ? nullptr : full_lg.data(), err)) {
        std::fprintf(stderr, "maya-ergo forward failed: %s\n", err.c_str());
        return 1;
    }
    const double tp_ms = (now_sec() - tp0) * 1e3;
    std::fprintf(stderr, "Prefill: %zu tokens in %.1f ms (%.2f tok/s)\n", ids.size(), tp_ms,
                 1000.0 * (double) ids.size() / tp_ms);

    if (!dump_logits.empty()) {
        std::ofstream out(dump_logits, std::ios::binary);
        const char magic[4] = {'E', 'R', 'G', 'L'};
        const int32_t rows = want, V = eng.vocab(), n_ids = (int32_t) ids.size();
        out.write(magic, 4);
        out.write((const char*) &rows, 4);
        out.write((const char*) &V, 4);
        out.write((const char*) &n_ids, 4);
        out.write((const char*) ids.data(), (std::streamsize) ids.size() * 4);
        out.write((const char*) full_lg.data(), (std::streamsize) full_lg.size() * 4);
        std::fprintf(stderr, "Wrote %d logit rows to %s\n", rows, dump_logits.c_str());
    }

    if (gen_n > 0) {
        eng.reset_decode_stats();
        std::vector<int> state = ids;
        strata::spec::SuffixDrafter suffix(4, 32);
        if (suffix_on) suffix.append(ids.data(), ids.size());

        int tok = cands.back().id[0];
        std::vector<int> out_toks;
        long long d_acc = 0, d_off = 0, n_steps = 0;
        const int B_cap = std::min(eng.draft_block(), max_draft);
        std::vector<int> drafts;
        std::vector<float> confs;

        const double td0 = now_sec();
        while ((int) out_toks.size() < gen_n) {
            out_toks.push_back(tok);
            if (suffix_on) suffix.append(tok);
            if (tok == eng.eos() || tok == eng.eos_alt()) break;
            if ((int) out_toks.size() >= gen_n) break;

            const int pos = (int) state.size();
            const int room = std::min(gen_n - (int) out_toks.size(), eng.max_ctx() - pos - 2);
            int k = 0;
            drafts.clear();
            confs.clear();

            if (spec_on && room > 0) {
                int s_buf[8];
                const int ns = suffix_on ? suffix.propose(std::min(std::max(1, B_cap), room), s_buf) : 0;
                if (ns >= 3) {
                    drafts.assign(s_buf, s_buf + ns);
                    k = ns;
                } else if (eng.has_dspark() && B_cap > 0) {
                    if (!eng.draft_propose(tok, pos, std::min(B_cap, room), drafts, confs, nullptr, nullptr, nullptr, err)) {
                        std::fprintf(stderr, "dspark error: %s\n", err.c_str());
                        return 1;
                    }
                    double surv = 1.0;
                    while (k < (int) drafts.size() && k < room && confs[(size_t) k] >= conf_floor) {
                        surv *= confs[(size_t) k];
                        if (draft_cost > 0.0f && surv < draft_cost) break;
                        ++k;
                    }
                }
            }

            std::vector<int> win(1, tok);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            if (!eng.forward(win.data(), k + 1, pos, k + 1, nullptr, 0, cands, nullptr, err)) {
                std::fprintf(stderr, "decode forward error: %s\n", err.c_str());
                return 1;
            }
            ++n_steps;
            state.push_back(tok);

            if (k == 0) {
                tok = cands[0].id[0];
                continue;
            }
            d_off += k;
            int next_tok = -1;
            bool stop_hit = false;
            for (int i = 0; i <= k; ++i) {
                const int pred = cands[(size_t) i].id[0];
                if (i == k) {
                    next_tok = pred;
                    break;
                }
                if (pred != drafts[(size_t) i]) {
                    next_tok = pred;
                    break;
                }
                ++d_acc;
                const int acc_tok = drafts[(size_t) i];
                out_toks.push_back(acc_tok);
                if (suffix_on) suffix.append(acc_tok);
                state.push_back(acc_tok);
                if (acc_tok == eng.eos() || acc_tok == eng.eos_alt() || (int) out_toks.size() >= gen_n) {
                    stop_hit = true;
                    break;
                }
            }
            if (stop_hit) break;
            tok = next_tok;
        }
        const double td_ms = (now_sec() - td0) * 1e3;
        const auto se = eng.stats();

        for (size_t i = 0; i < out_toks.size(); ++i) {
            std::printf("%s%d", i ? " " : "", out_toks[i]);
        }
        std::printf("\n");
        std::fprintf(stderr,
                     "Decode: %zu tokens in %.1f ms = %.2f tok/s (drafts %lld/%lld across %lld steps = %.2f tok/step) | "
                     "fwd=%.0f ms cpu=%.0f ms draft=%.0f ms | VRAM=%.1f%% DDR4=%.1f%% NVMe_cold=%llu (sub=%llu prune=%llu)\n",
                     out_toks.size(), td_ms, 1000.0 * (double) out_toks.size() / td_ms,
                     d_acc, d_off, n_steps, n_steps > 0 ? (double) out_toks.size() / (double) n_steps : 1.0,
                     se.fwd_ms, se.cpu_ms, se.dspark_ms,
                     se.total_lookups ? 100.0 * (double) se.gpu_hits / se.total_lookups : 0.0,
                     se.total_lookups ? 100.0 * (double) se.ram_hits / se.total_lookups : 0.0,
                     (unsigned long long) se.cold_loads,
                     (unsigned long long) se.substituted,
                     (unsigned long long) se.pruned);
    }

    if (!opt.profile_out.empty()) {
        if (!eng.save_profile(opt.profile_out, err)) {
            std::fprintf(stderr, "profile save failed: %s\n", err.c_str());
        }
    }
    return 0;
}
