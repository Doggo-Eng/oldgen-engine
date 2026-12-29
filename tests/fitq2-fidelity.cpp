// OG-FITQ-2B: KLD/cosine head-to-head, local FITQ2 sidecar vs
// OG-4.2 IQ2_XXS/IQ3_XXS on the identical DS-1214 L04 top-32 MXFP4 weights.
#include "fitq2-codec.h"
#include "ggml.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// ---------------- GGUF (same reader as the encoder) ----------------
struct GgufTensor { std::string name; uint32_t type = 0, nd = 0; uint64_t dims[4] = {1,1,1,1}; uint64_t offset = 0; };
struct GgufShard { std::string path; const uint8_t * map = nullptr; size_t map_len = 0; uint64_t data_offset = 0; std::vector<GgufTensor> tensors; };
static uint32_t rd_u32(FILE * f) { uint32_t v = 0; if (fread(&v, 4, 1, f) != 1) exit(2); return v; }
static uint64_t rd_u64(FILE * f) { uint64_t v = 0; if (fread(&v, 8, 1, f) != 1) exit(2); return v; }
static uint16_t rd_u16(FILE * f) { uint16_t v = 0; if (fread(&v, 2, 1, f) != 1) exit(2); return v; }
static uint8_t rd_u8(FILE * f) { uint8_t v = 0; if (fread(&v, 1, 1, f) != 1) exit(2); return v; }
static std::string rd_str(FILE * f) { uint64_t n = rd_u64(f); std::string s(n, '\0'); if (n && fread(&s[0], 1, n, f) != n) exit(2); return s; }
static bool parse_shard(const std::string & path, GgufShard & sh) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(f); return false; }
    rd_u32(f);
    const uint64_t n_tens = rd_u64(f), n_kv = rd_u64(f);
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = rd_str(f);
        const uint32_t vt = rd_u32(f);
        switch (vt) {
            case 0: case 1: case 7: rd_u8(f); break;
            case 2: case 3: rd_u16(f); break;
            case 4: case 5: case 6: { uint32_t v = rd_u32(f); if (k == "general.alignment") alignment = v; break; }
            case 8: rd_str(f); break;
            case 9: {
                const uint32_t at = rd_u32(f); const uint64_t n = rd_u64(f);
                if (at == 8) { for (uint64_t j = 0; j < n; ++j) rd_str(f); }
                else { size_t sz = (at == 2 || at == 3) ? 2 : (at == 4 || at == 5 || at == 6) ? 4 : (at >= 10 && at <= 12) ? 8 : 1; fseek(f, (long) (n * sz), SEEK_CUR); }
                break;
            }
            case 10: case 11: case 12: rd_u64(f); break;
            default: fclose(f); return false;
        }
    }
    sh.tensors.clear(); sh.tensors.reserve(n_tens);
    for (uint64_t i = 0; i < n_tens; ++i) {
        GgufTensor t; t.name = rd_str(f); t.nd = rd_u32(f);
        for (uint32_t d = 0; d < t.nd; ++d) t.dims[d] = rd_u64(f);
        t.type = rd_u32(f); t.offset = rd_u64(f); sh.tensors.push_back(std::move(t));
    }
    const long pos = ftell(f);
    sh.data_offset = (uint64_t) (((pos + alignment - 1) / alignment) * alignment);
    fclose(f);
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st; if (fstat(fd, &st) != 0) { close(fd); return false; }
    void * m = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd); if (m == MAP_FAILED) return false;
    sh.map = (const uint8_t *) m; sh.map_len = (size_t) st.st_size; sh.path = path;
    return true;
}
static const int8_t KV_MXFP4[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
static inline float e8m0_half(uint8_t x) { uint32_t b = x < 2 ? 0x00200000u << x : (uint32_t)(x - 1) << 23; float f; memcpy(&f, &b, 4); return f; }
static void dequant_mxfp4(const uint8_t * src, float * dst, int64_t n) {
    const int nb = (int) (n / 32);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nb; ++i) {
        const uint8_t * blk = src + (size_t) i * 17;
        const float d = e8m0_half(blk[0]);
        const uint8_t * qs = blk + 1;
        for (int j = 0; j < 16; ++j) {
            dst[i * 32 + j] = KV_MXFP4[qs[j] & 0xF] * d;
            dst[i * 32 + j + 16] = KV_MXFP4[qs[j] >> 4] * d;
        }
    }
}
struct EW { int e; double E; };
static std::vector<EW> select_experts(const std::string & path, int layer, int topn) {
    std::map<int, double> em;
    FILE * f = fopen(path.c_str(), "r"); if (!f) exit(1);
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char nm[256], pr[32]; int e, l; double E, N;
        if (sscanf(line, "%255s %d %31s %d %lf %lf", nm, &e, pr, &l, &E, &N) != 6) continue;
        if (l != layer) continue;
        auto it = em.find(e); if (it == em.end() || E > it->second) em[e] = E;
    }
    fclose(f);
    std::vector<EW> v; for (auto & kv : em) v.push_back({kv.first, kv.second});
    std::sort(v.begin(), v.end(), [](const EW & a, const EW & b) { return a.E != b.E ? a.E > b.E : a.e < b.e; });
    if ((int) v.size() > topn) v.resize(topn);
    return v;
}
static uint32_t xs(uint32_t & s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

struct Acc { double wcos = 0, ocos = 0, kld = 0, wsum = 0; int n = 0; };
static void metrics(const std::vector<float> & W, const std::vector<float> & R,
                    int N, int K, double weight, Acc & acc, uint32_t seed) {
    double dot = 0, na = 0, nb = 0;
    #pragma omp parallel for reduction(+:dot,na,nb) schedule(static)
    for (int64_t i = 0; i < (int64_t) N * K; ++i) {
        dot += (double) W[i] * R[i]; na += (double) W[i] * W[i]; nb += (double) R[i] * R[i];
    }
    const double wcos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    // Output-space KLD/cosine on 4 fixed Gaussian probes.
    double kld = 0, ocs = 0;
    std::vector<float> x(K), y(N), yr(N);
    for (int v = 0; v < 4; ++v) {
        uint32_t s = seed + v * 0x9E3779B9u;
        for (int k = 0; k < K; ++k) {
            uint32_t a = xs(s), b = xs(s);
            float u1 = (a >> 8) / 16777216.0f, u2 = (b >> 8) / 16777216.0f;
            x[k] = sqrtf(-2.0f * logf(u1 + 1e-12f)) * cosf(6.2831853f * u2);
        }
        #pragma omp parallel for schedule(static)
        for (int n = 0; n < N; ++n) {
            double s0 = 0, s1 = 0;
            const float * wr = &W[(size_t) n * K];
            const float * rr = &R[(size_t) n * K];
            for (int k = 0; k < K; ++k) { s0 += (double) wr[k] * x[k]; s1 += (double) rr[k] * x[k]; }
            y[n] = (float) s0; yr[n] = (float) s1;
        }
        double mx = -1e30, mr = -1e30;
        for (int n = 0; n < N; ++n) { mx = std::max(mx, (double) y[n]); mr = std::max(mr, (double) yr[n]); }
        double zp = 0, zq = 0;
        std::vector<double> p(N), q(N);
        for (int n = 0; n < N; ++n) { p[n] = exp((double) y[n] - mx); q[n] = exp((double) yr[n] - mr); zp += p[n]; zq += q[n]; }
        double kl = 0, d = 0, pa = 0, pb = 0;
        for (int n = 0; n < N; ++n) {
            double pv = p[n] / zp, qv = q[n] / zq;
            kl += pv * (log(pv + 1e-300) - log(qv + 1e-300));
            d += (double) y[n] * yr[n]; pa += (double) y[n] * y[n]; pb += (double) yr[n] * yr[n];
        }
        kld += kl / 4.0;
        ocs += (d / (sqrt(pa) * sqrt(pb) + 1e-30)) / 4.0;
    }
    acc.wcos += weight * wcos; acc.ocos += weight * ocs; acc.kld += weight * kld; acc.wsum += weight; acc.n++;
}

int main(int argc, char ** argv) {
    std::string gguf_dir = "/models/DeepSeek-V4.1-Flash-1214/UD-Q8_K_XL";
    std::string energy = "/models/og33/energy.tsv", fitq_dir, code_name = "fq1p75", iq_name = "iq2_xxs";
    int layer = 4, topn = 32;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--gguf-dir") gguf_dir = nx();
        else if (a == "--energy") energy = nx();
        else if (a == "--fitq-dir") fitq_dir = nx();
        else if (a == "--code") code_name = nx();
        else if (a == "--iq") iq_name = nx();
        else if (a == "--layer") layer = atoi(nx().c_str());
        else if (a == "--experts") topn = atoi(nx().c_str());
        else { fprintf(stderr, "bad arg %s\n", a.c_str()); return 2; }
    }
    const enum ggml_type iq_type = iq_name == "iq3_xxs" ? GGML_TYPE_IQ3_XXS : GGML_TYPE_IQ2_XXS;
    ggml_quantize_init(iq_type);
    fitq2::Container c;
    fitq2::OpenOptions opts; opts.roles = {"experts", "signs"};
    std::string err;
    if (!fitq2::open_dir(fitq_dir, c, err, opts)) { printf("FITQ2B_FIDELITY: FAIL open %s\n", err.c_str()); return 1; }
    std::vector<std::string> paths;
    DIR * dd = opendir(gguf_dir.c_str());
    for (struct dirent * e = readdir(dd); e; e = readdir(dd)) {
        std::string n = e->d_name;
        if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf") paths.push_back(gguf_dir + "/" + n);
    }
    closedir(dd); std::sort(paths.begin(), paths.end());
    std::vector<GgufShard> shards;
    for (auto & p : paths) { GgufShard sh; if (parse_shard(p, sh)) shards.push_back(std::move(sh)); }
    const GgufTensor * tg = nullptr, * tu = nullptr, * td = nullptr;
    const GgufShard * sg = nullptr, * su = nullptr, * sd = nullptr;
    const std::string ng = "blk." + std::to_string(layer) + ".ffn_gate_exps.weight";
    const std::string nu = "blk." + std::to_string(layer) + ".ffn_up_exps.weight";
    const std::string nd = "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
    for (auto & sh : shards) for (auto & t : sh.tensors) {
        if (t.name == ng) { tg = &t; sg = &sh; }
        if (t.name == nu) { tu = &t; su = &sh; }
        if (t.name == nd) { td = &t; sd = &sh; }
    }
    if (!tg || !tu || !td) { printf("FITQ2B_FIDELITY: FAIL tensors\n"); return 1; }
    const int N_g = 2304, K_g = 5120, N_d = 5120, K_d = 2304;
    const size_t eb_g = (size_t) N_g * (K_g / 32) * 17, eb_d = (size_t) N_d * (K_d / 32) * 17;
    auto experts = select_experts(energy, layer, topn);
    Acc af, ai;
    for (size_t ei = 0; ei < experts.size(); ++ei) {
        const int e = experts[ei].e;
        struct M { const char * proj; const GgufTensor * t; const GgufShard * sh; int N, K; size_t eb; };
        const M ms[3] = {{"gate",tg,sg,N_g,K_g,eb_g},{"up",tu,su,N_g,K_g,eb_g},{"down",td,sd,N_d,K_d,eb_d}};
        for (auto & m : ms) {
            const std::string base = "model.language_model.layers." + std::to_string(layer) +
                                     ".mlp.experts." + std::to_string(e) + "." + m.proj;
            const fitq2::Record * r = c.find(base);
            if (!r || !r->bound) { printf("FITQ2B_FIDELITY: FAIL missing %s\n", base.c_str()); return 1; }
            std::vector<float> W((size_t) m.N * m.K);
            dequant_mxfp4(m.sh->map + m.sh->data_offset + m.t->offset + (uint64_t) e * m.eb, W.data(), (int64_t) m.N * m.K);
            std::vector<float> F((size_t) m.N * m.K);
            fitq2_decode_matrix_rotated(r->code_type, r->part("streams")->data,
                                        (const float *) r->part("s_row")->data,
                                        m.N, m.K, r->unit, F.data());
            const uint32_t * si = nullptr, * os = nullptr;
            if (!r->sign_in.empty()) { const fitq2::Record * sr = c.find(r->sign_in); if (sr && sr->bound) si = (const uint32_t *) sr->part("bits")->data; }
            if (const fitq2::Part * op = r->part("out_signs")) os = (const uint32_t *) op->data;
            fitq2_unrotate_original(F.data(), m.N, m.K, r->rot_in, si, r->rot_out, os);
            const size_t rs = ggml_row_size(iq_type, m.K);
            std::vector<uint8_t> qb(rs * m.N);
            std::vector<float> im(m.K, 1.0f);
            ggml_quantize_chunk(iq_type, W.data(), qb.data(), 0, m.N, m.K, im.data());
            std::vector<float> Q((size_t) m.N * m.K);
            for (int n = 0; n < m.N; ++n) {
                if (iq_type == GGML_TYPE_IQ2_XXS) dequantize_row_iq2_xxs((const block_iq2_xxs *) (qb.data() + (size_t) n * rs), Q.data() + (size_t) n * m.K, m.K);
                else dequantize_row_iq3_xxs((const block_iq3_xxs *) (qb.data() + (size_t) n * rs), Q.data() + (size_t) n * m.K, m.K);
            }
            const double wt = experts[ei].E;
            metrics(W, F, m.N, m.K, wt, af, 0x1234u + e * 7 + (m.proj[0] == 'u' ? 1 : m.proj[0] == 'd' ? 2 : 0));
            metrics(W, Q, m.N, m.K, wt, ai, 0x1234u + e * 7 + (m.proj[0] == 'u' ? 1 : m.proj[0] == 'd' ? 2 : 0));
            fprintf(stderr, "FIDELITY expert=%d proj=%s fitq_cos=%.6f iq_cos=%.6f\n", e, m.proj,
                    af.wcos / af.wsum, ai.wcos / ai.wsum);
        }
    }
    printf("FITQ2B_FIDELITY: code=%s vs=%s matrices=%d weight_cosine=%.6f output_cosine=%.6f kld=%.8g\n",
           code_name.c_str(), iq_name.c_str(), af.n, af.wcos / af.wsum, af.ocos / af.wsum, af.kld / af.wsum);
    printf("FITQ2B_FIDELITY: code=%s vs=%s matrices=%d weight_cosine=%.6f output_cosine=%.6f kld=%.8g\n",
           iq_name.c_str(), code_name.c_str(), ai.n, ai.wcos / ai.wsum, ai.ocos / ai.wsum, ai.kld / ai.wsum);
    return 0;
}