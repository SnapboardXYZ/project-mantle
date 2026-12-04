// src/ergo/ergo_pack.hpp - Zero-copy GGUF + SafeTensors pack & geometry loader for Strata-Ergo (maya-ergo).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace ergo {

struct Tensor {
    std::string name, dtype;
    int file = -1;
    uint64_t off = 0, bytes = 0;
    std::vector<int64_t> shape;
};

struct Pack {
    std::string dir, model_dir;
    std::map<std::string, std::string> kv;
    std::map<std::string, Tensor> t;
    std::vector<std::string> files;
    std::vector<std::string> full_paths;
    std::vector<const uint8_t*> map;
    std::vector<size_t> map_bytes;
    std::vector<int> buf_fds;     // buffered fds
    std::vector<int> direct_fds;  // O_DIRECT fds for NVMe expert streaming

    ~Pack() {
        for (size_t i = 0; i < map.size(); ++i) {
            if (map[i] && map_bytes[i] > 0) munmap((void*) map[i], map_bytes[i]);
        }
        for (int fd : buf_fds) if (fd >= 0) close(fd);
        for (int fd : direct_fds) if (fd >= 0) close(fd);
    }

    bool load(const std::string& pack_dir, std::string& err) {
        dir = pack_dir;
        std::ifstream g(dir + "/ergo.txt");
        if (!g) {
            err = dir + "/ergo.txt: cannot open (run tools/ergo/pack_ergo.py first)";
            return false;
        }
        for (std::string line; std::getline(g, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t sp = line.find(' ');
            if (sp != std::string::npos) kv[line.substr(0, sp)] = line.substr(sp + 1);
        }
        model_dir = str("model_dir", dir);

        std::ifstream f(dir + "/tensors.txt");
        if (!f) {
            err = dir + "/tensors.txt: cannot open";
            return false;
        }
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::istringstream is(line);
            std::string tag;
            is >> tag;
            if (tag == "file") {
                int idx = -1;
                std::string p;
                is >> idx >> p;
                if (idx != (int) files.size()) {
                    err = "tensors.txt: file index out of order";
                    return false;
                }
                files.push_back(p);
            } else if (tag == "t") {
                Tensor x;
                is >> x.name >> x.dtype >> x.file >> x.off >> x.bytes;
                for (int64_t d; is >> d;) x.shape.push_back(d);
                t[x.name] = std::move(x);
            }
        }

        const size_t nf = files.size();
        full_paths.resize(nf);
        map.assign(nf, nullptr);
        map_bytes.assign(nf, 0);
        buf_fds.assign(nf, -1);
        direct_fds.assign(nf, -1);

        for (size_t i = 0; i < nf; ++i) {
            const std::string p = (!files[i].empty() && files[i][0] == '/') ? files[i] : (model_dir + "/" + files[i]);
            full_paths[i] = p;
            int fd = open(p.c_str(), O_RDONLY);
            if (fd < 0) {
                err = p + ": open failed";
                return false;
            }
            struct stat st{};
            if (fstat(fd, &st) != 0 || st.st_size <= 0) {
                close(fd);
                err = p + ": fstat failed";
                return false;
            }
            void* m = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m == MAP_FAILED) {
                close(fd);
                err = p + ": mmap failed";
                return false;
            }
            // Prevent Linux page cache readahead thrashing on 336 GiB GGUF shards
            madvise(m, (size_t) st.st_size, MADV_RANDOM);
            buf_fds[i] = fd;
            map[i] = (const uint8_t*) m;
            map_bytes[i] = (size_t) st.st_size;

#ifdef O_DIRECT
            int dfd = open(p.c_str(), O_RDONLY | O_DIRECT);
            direct_fds[i] = dfd;  // may be -1 on tmpfs; fallback to buf_fds[i]
#endif
        }

        for (const auto& [n, x] : t) {
            if (x.file < 0 || (size_t) x.file >= nf || x.off + x.bytes > map_bytes[(size_t) x.file]) {
                err = n + ": tensor slice exceeds shard bounds";
                return false;
            }
        }
        return true;
    }

    // Advise DONTNEED on already-uploaded non-routed ranges or whole shards after init
    void drop_page_cache() const {
        for (size_t i = 0; i < map.size(); ++i) {
            if (map[i] && map_bytes[i] > 0) {
                madvise((void*) map[i], map_bytes[i], MADV_DONTNEED);
            }
        }
    }

    bool has(const std::string& k) const { return kv.count(k) != 0; }
    std::string str(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    double num(const std::string& k, double def = 0.0) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : std::atof(it->second.c_str());
    }
    std::vector<int> ints(const std::string& k) const {
        std::string s = str(k);
        for (char& c : s) if (c == ',') c = ' ';
        std::vector<int> v;
        std::istringstream is(s);
        for (int x; is >> x;) v.push_back(x);
        return v;
    }
    const Tensor* get(const std::string& n) const {
        auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
    }
    const uint8_t* data(const Tensor& x) const { return map[(size_t) x.file] + x.off; }
};

struct Geo {
    int dim = 8192;
    int n_layers = 64;
    int n_dense = 1;
    int ff_dense = 32768;
    int n_head = 64;
    int n_kv = 8;
    int hd = 128;
    int swa_win = 512;
    std::vector<int> is_swa;  // length n_layers: 1 = SWA(512)+RoPE, 0 = Global+NoPE
    int n_exp = 256;
    int k_exp = 8;
    int ff_exp = 4096;
    int ff_shared = 8192;
    float routed_scale = 2.828427125f;
    float eps = 1e-12f;
    float theta = 1000000.0f;
    int vocab = 262144;
    int bos = 2;
    int eos = 248;
    int eos_alt = 1;

    bool read(const Pack& p, std::string& err) {
        dim = (int) p.num("hidden_size", 8192);
        n_layers = (int) p.num("num_hidden_layers", 64);
        n_dense = (int) p.num("num_dense_blocks", 1);
        ff_dense = (int) p.num("first_dense_intermediate_size", 32768);
        n_head = (int) p.num("num_attention_heads", 64);
        n_kv = (int) p.num("num_key_value_heads", 8);
        hd = (int) p.num("head_dim", 128);
        swa_win = (int) p.num("local_attention_window", 512);
        is_swa = p.ints("swa_pattern");
        if ((int) is_swa.size() != n_layers) {
            is_swa.resize((size_t) n_layers);
            for (int i = 0; i < n_layers; ++i) is_swa[(size_t) i] = ((i + 1) % 4 != 0) ? 1 : 0;
        }
        n_exp = (int) p.num("num_experts", 256);
        k_exp = (int) p.num("num_experts_per_tok", 8);
        ff_exp = (int) p.num("moe_intermediate_size", 4096);
        ff_shared = (int) p.num("shared_intermediate_size", 8192);
        routed_scale = (float) p.num("routed_scaling_factor", 2.828427125);
        eps = (float) p.num("rms_norm_eps", 1e-12);
        theta = (float) p.num("rope_theta", 1000000.0);
        vocab = (int) p.num("vocab_size", 262144);
        bos = (int) p.num("bos_token_id", 2);
        eos = (int) p.num("eos_token_id", 248);
        eos_alt = (int) p.num("eos_token_id_alt", 1);

        if (dim != 8192 || hd != 128 || n_head != 64 || n_kv != 8) {
            err = "Ergo geometry mismatch (expected dim=8192, hd=128, 64Q/8KV)";
            return false;
        }
        if (n_exp != 256 || k_exp != 8) {
            err = "Ergo MoE geometry mismatch (expected 256 experts, top-8)";
            return false;
        }
        return true;
    }
};

struct DraftGeo {
    bool present = false;
    int dim = 8192;
    int n_layers = 5;
    int n_head = 64;
    int n_kv = 8;
    int hd = 128;
    int ff = 16384;
    int vocab = 262144;
    int block = 8;
    int window = 32768;
    int rank = 256;
    int mask_id = 4;
    float eps = 1e-12f;
    float theta = 1000000.0f;
    std::vector<int> taps;

    bool read(const Pack& p) {
        present = (int) p.num("dspark.present", 0) != 0;
        if (!present) return false;
        dim = (int) p.num("dspark.hidden_size", 8192);
        n_layers = (int) p.num("dspark.num_hidden_layers", 5);
        n_head = (int) p.num("dspark.num_attention_heads", 64);
        n_kv = (int) p.num("dspark.num_key_value_heads", 8);
        hd = (int) p.num("dspark.head_dim", 128);
        ff = (int) p.num("dspark.intermediate_size", 16384);
        vocab = (int) p.num("dspark.vocab_size", 262144);
        block = (int) p.num("dspark.block_size", 8);
        window = (int) p.num("dspark.sliding_window", 32768);
        rank = (int) p.num("dspark.markov_rank", 256);
        mask_id = (int) p.num("dspark.mask_token_id", 4);
        eps = (float) p.num("dspark.rms_norm_eps", 1e-12);
        theta = (float) p.num("dspark.rope_theta", 1000000.0);
        taps = p.ints("dspark.target_layer_ids");
        if (taps.empty()) taps = {1, 16, 31, 46, 61};
        return true;
    }
};

}  // namespace ergo
