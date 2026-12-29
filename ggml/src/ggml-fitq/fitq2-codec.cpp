// OG-FITQ-2: FITQ 2.0 codec + container reader.
//
// Portable scalar reference for the normative FITQ 2.0 format (Apache-2.0,
// Morrowmake / ashhart TensorFold PR #11425). The engine is MIT.
#include "fitq2-codec.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.hpp"

extern "C" {
#include "sha256.h"
}

using ordered_json = nlohmann::ordered_json;

const fitq2_code_type FITQ2_CODE_TYPES[15] = {
    // name     V   L  kS   W  f_bits fam          sc delta centre256 unit_bits  q_max
    {"fq0p5",  16, 32,  8,  4, 0, FITQ2_V16_LIN,  1, 0,    384, 0x3F40BFF2u,   3},
    {"fq0p75", 16, 32, 12,  6, 0, FITQ2_V16_TERN, 1, 0,    256, 0x3FA43882u,   2},
    {"fq1",     8, 32,  8,  8, 0, FITQ2_U4_V8,    1, 0,   1920, 0x3E56958Au,  15},
    {"fq1p25",  8, 32, 10, 10, 0, FITQ2_Q2_V8,    1, 0,   3840, 0x3E18AD25u,  30},
    {"fq1p5",   8, 32, 12, 12, 0, FITQ2_Q2_V8,    1, 0,   3840, 0x3E19EED5u,  30},
    {"fq1p75",  4, 32,  7, 14, 0, FITQ2_Q2,       1, 0,   3840, 0x3E24ED9Bu,  30},
    {"fq2",     4, 32,  8, 16, 0, FITQ2_Q3,       1, 0,   5760, 0x3E004030u,  45},
    {"fq2p5",   4, 32, 10, 20, 0, FITQ2_Q3,       1, 0,   5760, 0x3E05617Au,  45},
    {"fq3",     4, 32,  8, 24, 1, FITQ2_Q2,       1, 8,   4864, 0x3E18A01Cu,  38},
    {"fq3p5",   4, 24,  6, 28, 2, FITQ2_Q2,       1, 4,   5376, 0x3E14F4B8u,  42},
    {"fq4",     4, 32,  8, 32, 2, FITQ2_Q3,       1, 4,   7296, 0x3DF62ACFu,  57},
    {"fq4p5",   4, 32, 10, 36, 2, FITQ2_Q3,       1, 4,   7296, 0x3DFCE181u,  57},
    {"fq5",     4, 32,  8, 40, 3, FITQ2_Q3,       4, 7,  29312, 0x3D073D59u, 229},
    {"fq5p5",   4, 24,  6, 44, 4, FITQ2_Q3,       3, 4,  24960, 0x3D1DDC2Bu, 195},
    {"fq6",     4, 32,  8, 48, 4, FITQ2_Q4,       3, 4,  30720, 0x3D116618u, 240},
};

const fitq2_code_type * fitq2_code_type_by_name(const char * name) {
    if (!name) return nullptr;
    for (int i = 0; i < 15; ++i) {
        const char * a = FITQ2_CODE_TYPES[i].name;
        const char * b = name;
        while (*a && *a == *b) { ++a; ++b; }
        if (*a == 0 && *b == 0) return &FITQ2_CODE_TYPES[i];
    }
    return nullptr;
}

int fitq2_code_qmax(const fitq2_code_type * c) { return c ? c->q_max : 0; }

static inline uint32_t rd_u32(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint32_t word_at(const uint8_t * bytes, size_t i) {
    return rd_u32(bytes + 4 * i);
}

static const uint32_t FITQ2_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static const uint32_t FITQ2_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

static inline uint32_t nib(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

static inline uint32_t fine_word(const uint8_t * wf, int t, int f_bits) {
    switch (f_bits) {
        case 0: return 0;
        case 1: return (word_at(wf, (size_t) (t >> 3)) >> (t & 7)) & 0x01010101u;
        case 2: return (word_at(wf, (size_t) (t >> 2)) >> (2 * (t & 3))) & 0x03030303u;
        case 3: {
            const int g = t >> 3, s = t & 7;
            const uint32_t w0 = word_at(wf, (size_t) (3 * g));
            const uint32_t w1 = word_at(wf, (size_t) (3 * g + 1));
            const uint32_t w2 = s >= 4 ? word_at(wf, (size_t) (3 * g + 2)) : 0;
            switch (s) {
                case 0: return w0 & 0x07070707u;
                case 1: return (w0 >> 3) & 0x07070707u;
                case 2: return w1 & 0x07070707u;
                case 3: return (w1 >> 3) & 0x07070707u;
                case 4: return w2 & 0x07070707u;
                case 5: return (w2 >> 3) & 0x07070707u;
                case 6: return ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
                default: return ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
            }
        }
        default: {
            const uint32_t u = word_at(wf, (size_t) (t >> 1));
            return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
        }
    }
}

void fitq2_decode_tile(const fitq2_code_type * c, const uint8_t * tile_bytes, uint8_t q[256]) {
    const int steps = 256 / c->V;
    const int wc = (steps * c->kS) / 32;
    const uint8_t * wf = tile_bytes + 4 * wc;
    const uint32_t mask_l = c->L == 32 ? 0xFFFFFFFFu : ((1u << c->L) - 1);
    for (int t = 0; t < steps; ++t) {
        const int e = (t + 1) * c->kS;
        const int w = (e - 1) >> 5;
        const int wp = w == 0 ? wc - 1 : w - 1;
        const uint32_t p_w = word_at(tile_bytes, (size_t) wp);
        const uint32_t c_w = word_at(tile_bytes, (size_t) w);
        const int shift = 32 * (w + 1) - e;
        const uint32_t x = (uint32_t) ((((uint64_t) p_w << 32) | c_w) >> shift) & mask_l;
        const uint32_t a = x * FITQ2_K0[t & 3];
        const uint32_t b = x * FITQ2_K1[t & 3];
        if (c->fam == FITQ2_Q2 || c->fam == FITQ2_Q3 || c->fam == FITQ2_Q4) {
            uint32_t cv;
            if (c->fam == FITQ2_Q2) cv = nib(a);
            else if (c->fam == FITQ2_Q3) cv = nib(a) + (b & 0x0F0F0F0Fu);
            else cv = nib(a) + nib(b);
            const uint32_t fv = fine_word(wf, t, c->f_bits);
            const uint32_t r = (uint32_t) c->sc * cv + (uint32_t) c->delta * fv;
            q[4 * t + 0] = (uint8_t) (r);
            q[4 * t + 1] = (uint8_t) (r >> 8);
            q[4 * t + 2] = (uint8_t) (r >> 16);
            q[4 * t + 3] = (uint8_t) (r >> 24);
        } else if (c->fam == FITQ2_U4_V8 || c->fam == FITQ2_Q2_V8) {
            uint32_t ws[2];
            if (c->fam == FITQ2_U4_V8) {
                ws[0] = a & 0x0F0F0F0Fu;
                ws[1] = (a >> 4) & 0x0F0F0F0Fu;
            } else {
                ws[0] = nib(a);
                ws[1] = nib(b);
            }
            for (int qi = 0; qi < 2; ++qi) {
                const uint32_t r = (uint32_t) c->sc * ws[qi];
                q[8 * t + 4 * qi + 0] = (uint8_t) (r);
                q[8 * t + 4 * qi + 1] = (uint8_t) (r >> 8);
                q[8 * t + 4 * qi + 2] = (uint8_t) (r >> 16);
                q[8 * t + 4 * qi + 3] = (uint8_t) (r >> 24);
            }
        } else {
            const uint32_t src = c->fam == FITQ2_V16_TERN
                                     ? a - ((a >> 1) & 0x55555555u)
                                     : a;
            for (int qi = 0; qi < 4; ++qi) {
                const uint32_t r = (uint32_t) c->sc * ((src >> (2 * qi)) & 0x03030303u);
                q[16 * t + 4 * qi + 0] = (uint8_t) (r);
                q[16 * t + 4 * qi + 1] = (uint8_t) (r >> 8);
                q[16 * t + 4 * qi + 2] = (uint8_t) (r >> 16);
                q[16 * t + 4 * qi + 3] = (uint8_t) (r >> 24);
            }
        }
    }
}

void fitq2_decode_matrix_rotated(const fitq2_code_type * c, const uint8_t * streams,
                                 const float * s_row, int N, int K, float unit, float * out) {
    const int tn = N / 16, tk = K / 16;
    const size_t tile_bytes = (size_t) c->W * 4;
    uint8_t tile[256];
    for (int tki = 0; tki < tk; ++tki) {
        for (int tni = 0; tni < tn; ++tni) {
            const uint8_t * tp = streams + ((size_t) tki * tn + tni) * tile_bytes;
            fitq2_decode_tile(c, tp, tile);
            for (int r = 0; r < 16; ++r) {
                const int row = 16 * tni + r;
                const float sr = s_row[row];
                float * dst = out + (size_t) row * K + 16 * tki;
                const uint8_t * src = tile + 16 * r;
                for (int j = 0; j < 16; ++j) {
                    const float uq = ((float) src[j] - (float) (c->centre256 / 256.0f)) * unit;
                    dst[j] = uq * sr;
                }
            }
        }
    }
}

void fitq2_decode_plain8_rotated(const uint8_t * u8, const float * s_row,
                                 int N, int K, float * out) {
    for (int row = 0; row < N; ++row) {
        const float sr = s_row[row];
        for (int col = 0; col < K; ++col) {
            out[(size_t) row * K + col] = sr * ((float) u8[(size_t) row * K + col] - 128.0f);
        }
    }
}

int fitq2_sign_bit(const uint32_t * bits, size_t i) {
    return (int) ((bits[i / 32] >> (i % 32)) & 1u);
}

static void hadamard_f64(double * x, int b, int stride) {
    for (int h = 1; h < b; h *= 2) {
        for (int i = 0; i < b; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const double a = x[(size_t) j * stride];
                const double d = x[(size_t) (j + h) * stride];
                x[(size_t) j * stride] = a + d;
                x[(size_t) (j + h) * stride] = a - d;
            }
        }
    }
    const double root = sqrt((double) b);
    for (int j = 0; j < b; ++j) x[(size_t) j * stride] /= root;
}

void fitq2_unrotate_original(float * out, int N, int K, int rot_in,
                             const uint32_t * sign_in_bits, int rot_out,
                             const uint32_t * out_signs_bits) {
    std::vector<double> x((size_t) N * K);
    for (size_t i = 0; i < (size_t) N * K; ++i) x[i] = out[i];
    if (rot_in > 1) {
        for (int i = 0; i < N; ++i) {
            double * row = x.data() + (size_t) i * K;
            for (int j = 0; j < K; j += rot_in) hadamard_f64(row + j, rot_in, 1);
            if (sign_in_bits) {
                for (int col = 0; col < K; ++col) {
                    if (fitq2_sign_bit(sign_in_bits, (size_t) col)) row[col] = -row[col];
                }
            }
        }
    }
    if (rot_out > 1) {
        for (int i = 0; i < N; i += rot_out) {
            for (int col = 0; col < K; ++col) {
                hadamard_f64(x.data() + (size_t) i * K + col, rot_out, K);
            }
        }
        if (out_signs_bits) {
            for (int row = 0; row < N; ++row) {
                if (fitq2_sign_bit(out_signs_bits, (size_t) row)) {
                    for (int col = 0; col < K; ++col) x[(size_t) row * K + col] = -x[(size_t) row * K + col];
                }
            }
        }
    }
    for (size_t i = 0; i < (size_t) N * K; ++i) out[i] = (float) x[i];
}

void fitq2_post_gemv(float * out, int N, int rot_out, const uint32_t * out_signs_bits) {
    if (rot_out <= 1) return;
    const float sc = 1.0f / sqrtf((float) rot_out);
    for (int base = 0; base < N; base += rot_out) {
        float * y = out + base;
        for (int h = 1; h < rot_out; h *= 2) {
            for (int i = 0; i < rot_out; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const float a = y[j], b = y[j + h];
                    y[j] = a + b;
                    y[j + h] = a - b;
                }
            }
        }
        for (int j = 0; j < rot_out; ++j) y[j] *= sc;
    }
    if (out_signs_bits) {
        for (int row = 0; row < N; ++row) {
            if (fitq2_sign_bit(out_signs_bits, (size_t) row)) out[row] = -out[row];
        }
    }
}

// --------------------------------------------------------------- container
namespace fitq2 {

static std::string hex_of(const unsigned char * d, size_t n) {
    static const char * h = "0123456789abcdef";
    std::string s;
    s.resize(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s[2 * i] = h[d[i] >> 4];
        s[2 * i + 1] = h[d[i] & 15];
    }
    return s;
}

std::string sha256_hex(const void * data, size_t n) {
    unsigned char d[32];
    sha256_hash(d, (const unsigned char *) data, n);
    return hex_of(d, 32);
}

std::string sha256_hex_parts(const std::vector<Part> & parts) {
    sha256_t s;
    sha256_init(&s);
    for (const Part & p : parts) {
        size_t off = 0;
        while (off < p.size) {
            size_t chunk = std::min<size_t>(p.size - off, 1u << 24);
            sha256_update(&s, p.data + off, chunk);
            off += chunk;
        }
    }
    unsigned char d[32];
    sha256_final(&s, d);
    return hex_of(d, 32);
}

Container::~Container() {
    for (Shard & s : shards) {
        if (s.map && s.map != MAP_FAILED) munmap((void *) s.map, (size_t) s.bytes);
        if (s.fd >= 0) close(s.fd);
    }
}

// fitq_manifest.json is untrusted input: a sidecar pack is downloaded like any
// other quantized model file.
static const size_t kMaxManifestBytes = 64u * 1024u * 1024u;
static const int    kMaxRot           = 8192;

static bool read_file(const std::string & path, std::vector<uint8_t> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    const off_t n = ftello(f);
    if (n <= 0 || (uint64_t) n > (uint64_t) kMaxManifestBytes) { fclose(f); return false; }
    if (fseeko(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
    out.resize((size_t) n);
    const bool ok = fread(out.data(), 1, (size_t) n, f) == (size_t) n;
    fclose(f);
    return ok;
}

static bool role_in(const std::vector<std::string> & roles, const std::string & r) {
    return std::find(roles.begin(), roles.end(), r) != roles.end();
}

static std::string jstr(const ordered_json & j, const char * key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return std::string();
    return it->get<std::string>();
}

static bool parse_safetensors(Shard & sh, std::string & err) {
    if (sh.bytes < 8) { err = sh.file + ": short safetensors"; return false; }
    uint64_t hlen = 0;
    memcpy(&hlen, sh.map, 8);
    if (hlen > sh.bytes - 8 || 8 + hlen != sh.data_offset) {
        err = sh.file + ": header/data_offset mismatch";
        return false;
    }
    ordered_json hdr;
    try {
        hdr = ordered_json::parse(sh.map + 8, sh.map + 8 + hlen);
    } catch (const std::exception & e) {
        err = sh.file + std::string(": safetensors header JSON: ") + e.what();
        return false;
    }
    const uint64_t data_len = sh.bytes - sh.data_offset;
    for (auto it = hdr.begin(); it != hdr.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto & v = it.value();
        if (!v.is_object() || !v.contains("data_offsets")) {
            err = sh.file + ": bad entry " + it.key();
            return false;
        }
        const auto & offs = v["data_offsets"];
        if (!offs.is_array() || offs.size() != 2) {
            err = sh.file + ": bad data_offsets for " + it.key();
            return false;
        }
        const uint64_t b = offs[0].get<uint64_t>(), e = offs[1].get<uint64_t>();
        if (b > e || e > data_len) {
            err = sh.file + ": entry out of range " + it.key();
            return false;
        }
        sh.entries[it.key()] = std::make_pair(b, e);
    }
    return true;
}

static bool check_part_geometry(const Record & r, const Part & p, const Shard & sh,
                                std::string & err) {
    auto it = sh.entries.find(p.st_name);
    if (it == sh.entries.end()) {
        err = "tensor '" + r.name + "': part '" + p.st_name + "' missing in " + sh.file;
        return false;
    }
    const uint64_t nbytes = it->second.second - it->second.first;
    const int64_t N = r.shape.size() > 0 ? r.shape[0] : 0;
    const int64_t K = r.shape.size() > 1 ? r.shape[1] : 0;
    if (r.kind == "packed" || r.kind == "plain8") {
        if (N <= 0 || K <= 0 || N > INT_MAX || K > INT_MAX) {
            err = "tensor '" + r.name + "': shape out of range";
            return false;
        }
    }
    if (r.kind == "packed" && ((N % 16) != 0 || (K % 16) != 0)) {
        err = "tensor '" + r.name + "': packed shape must be a multiple of 16";
        return false;
    }
    if (r.kind == "signs" && (r.n <= 0 || r.n > INT_MAX)) {
        err = "tensor '" + r.name + "': signs n out of range";
        return false;
    }
    bool ok = true;
    if (r.kind == "packed") {
        if (p.logical == "streams") {
            ok = r.code_type && nbytes == (uint64_t) (K / 16) * (N / 16) * r.code_type->W * 4;
        } else if (p.logical == "s_row") {
            ok = nbytes == (uint64_t) N * 4;
        } else if (p.logical == "out_signs") {
            ok = nbytes == (uint64_t) ((N + 31) / 32) * 4;
        }
    } else if (r.kind == "plain8") {
        if (p.logical == "u8") ok = nbytes == (uint64_t) N * K;
        else if (p.logical == "s_row") ok = nbytes == (uint64_t) N * 4;
        else if (p.logical == "out_signs") ok = nbytes == (uint64_t) ((N + 31) / 32) * 4;
    } else if (r.kind == "signs") {
        if (p.logical == "bits") ok = nbytes == (uint64_t) ((r.n + 31) / 32) * 4;
    }
    if (!ok) {
        err = "tensor '" + r.name + "' part '" + p.logical + "': byte size mismatch";
        return false;
    }
    return true;
}

// Every shard file must be a plain relative name that resolves inside dir: the
// manifest is untrusted input, so `..`, absolute paths, backslashes and symlink
// escapes outside the sidecar directory are refused.
static bool shard_path_under_dir(const std::string & dir, const std::string & file, std::string & err) {
    if (file.empty() || file[0] == '/' || file[0] == '\\' ||
        file.find('\\') != std::string::npos || file.find("..") != std::string::npos ||
        file.find('\0') != std::string::npos) {
        err = "meta.shards: shard path escapes the sidecar directory";
        return false;
    }
    char * dreal = realpath(dir.c_str(), nullptr);
    if (!dreal) {
        err = "meta.shards: cannot resolve the sidecar directory";
        return false;
    }
    const std::string prefix = std::string(dreal) + "/";
    free(dreal);
    const std::string path = dir + "/" + file;
    char * freal = realpath(path.c_str(), nullptr);
    if (!freal) {
        // A missing shard is handled by the open loop, which decides whether it
        // is skippable. A present path that cannot be resolved is refused.
        struct stat st;
        if (stat(path.c_str(), &st) != 0) return true;
        err = "meta.shards: cannot resolve shard '" + file + "'";
        return false;
    }
    const std::string real_path(freal);
    free(freal);
    if (real_path.compare(0, prefix.size(), prefix) != 0) {
        err = "meta.shards: shard '" + file + "' escapes the sidecar directory";
        return false;
    }
    return true;
}

bool open_dir(const std::string & dir, Container & out, std::string & err,
              const OpenOptions & opts) {
    out = Container();
    out.dir = dir;
    std::vector<uint8_t> text;
    const std::string mpath = dir + "/fitq_manifest.json";
    if (!read_file(mpath, text) || text.empty()) {
        err = "fitq_manifest.json: missing or empty";
        return false;
    }
    ordered_json root;
    try {
        root = ordered_json::parse(text.begin(), text.end());
    } catch (const std::exception & e) {
        err = std::string("manifest JSON: ") + e.what();
        return false;
    }
    if (!root.is_object() || root.value("format", "") != "FITQ" ||
        root.value("version", 0) != 2 || root.value("tile_order", "") != "input_major") {
        err = "manifest: not FITQ version 2 input_major";
        return false;
    }
    if (!root.contains("meta") || !root.contains("tensors")) {
        err = "manifest: missing meta/tensors";
        return false;
    }
    const auto & meta = root["meta"];
    out.snapshot = jstr(meta, "snapshot");
    out.signature = meta.value("signature", "");
    out.weights_sha256 = meta.value("weights_sha256", "");
    out.signature_present = out.signature.size() == 64;
    if (meta.contains("tensor_sha256") && meta["tensor_sha256"].is_object()) {
        for (auto it = meta["tensor_sha256"].begin(); it != meta["tensor_sha256"].end(); ++it) {
            out.tensor_sha256[it.key()] = it.value().get<std::string>();
        }
    }
    // Parse shards.
    if (!meta.contains("shards") || !meta["shards"].is_array() || meta["shards"].empty()) {
        err = "meta.shards: missing or empty";
        return false;
    }
    for (const auto & s : meta["shards"]) {
        Shard sh;
        sh.file = s.value("file", "");
        sh.group = s.value("group", "");
        sh.sha256 = s.value("sha256", "");
        sh.bytes = s.value("bytes", (uint64_t) 0);
        sh.data_offset = s.value("data_offset", (uint64_t) 0);
        if (sh.file.empty() || sh.bytes < 8 || sh.data_offset < 8 || sh.data_offset > sh.bytes) {
            err = "meta.shards: invalid entry";
            return false;
        }
        if (!shard_path_under_dir(dir, sh.file, err)) return false;
        out.shards.push_back(std::move(sh));
    }
    const std::vector<std::string> default_skip = {"experts", "linear_attn", "shared", "signs"};
    const std::vector<std::string> & skip_roles = opts.skip_roles.empty() ? default_skip : opts.skip_roles;
    // Parse records.
    for (auto it = root["tensors"].begin(); it != root["tensors"].end(); ++it) {
        const auto & v = it.value();
        Record r;
        r.name = it.key();
        r.kind = v.value("kind", "");
        r.role = v.value("role", "");
        r.layer = v.value("layer", 0);
        r.shard = v.value("shard", -1);
        if (v.contains("shape")) {
            for (const auto & d : v["shape"]) r.shape.push_back(d.get<int64_t>());
        }
        if (v.contains("parts") && v["parts"].is_object()) {
            for (auto p = v["parts"].begin(); p != v["parts"].end(); ++p) {
                Part part;
                part.logical = p.key();
                part.st_name = p.value().get<std::string>();
                r.parts.push_back(std::move(part));
            }
        }
        if (r.kind == "packed") {
            r.code = v.value("code", "");
            r.code_type = fitq2_code_type_by_name(r.code.c_str());
            if (!r.code_type) { err = "tensor '" + r.name + "': unknown code " + r.code; return false; }
            r.unit = v.value("unit", 0.0f);
            r.rot_in = v.value("rot_in", 1);
            r.rot_out = v.value("rot_out", 1);
            r.sign_in = jstr(v, "sign_in");
        } else if (r.kind == "plain8") {
            r.rot_in = v.value("rot_in", 1);
            r.rot_out = v.value("rot_out", 1);
            r.sign_in = jstr(v, "sign_in");
        } else if (r.kind == "signs") {
            r.n = v.value("n", 0);
            r.block = v.value("block", 0);
        } else if (r.kind == "exact") {
            r.dtype = v.value("dtype", "");
        } else {
            // FITQ 2.0 readers skip unknown future kinds unless every=true;
            // they are never needed for expert decode.
            out.by_name[r.name] = out.records.size();
            out.records.push_back(std::move(r));
            continue;
        }
        out.by_name[r.name] = out.records.size();
        out.records.push_back(std::move(r));
        if ((out.records.back().kind == "packed" || out.records.back().kind == "plain8") &&
            (out.records.back().rot_in < 1 || out.records.back().rot_in > kMaxRot ||
             (out.records.back().rot_in & (out.records.back().rot_in - 1)) != 0 ||
             out.records.back().rot_out < 1 || out.records.back().rot_out > kMaxRot ||
             (out.records.back().rot_out & (out.records.back().rot_out - 1)) != 0)) {
            err = "tensor '" + out.records.back().name + "': rot_in/rot_out must be powers of two in [1, 8192]";
            return false;
        }
    }
    // Open available shards; missing ones are allowed only if all wanted
    // records that need them have a skippable role.
    std::vector<bool> shard_needed(out.shards.size(), false);
    for (const Record & r : out.records) {
        if (!opts.roles.empty() && !role_in(opts.roles, r.role)) continue;
        if (r.shard >= 0 && (size_t) r.shard < shard_needed.size()) shard_needed[(size_t) r.shard] = true;
    }
    for (size_t si = 0; si < out.shards.size(); ++si) {
        Shard & sh = out.shards[si];
        const std::string path = dir + "/" + sh.file;
        struct stat st;
        if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            bool only_skippable = true;
            for (const Record & r : out.records) {
                if (r.shard != (int) si) continue;
                if (!opts.roles.empty() && !role_in(opts.roles, r.role)) continue;
                if (!role_in(skip_roles, r.role)) { only_skippable = false; break; }
            }
            if (shard_needed[si] && !only_skippable) {
                err = "shard " + sh.file + ": missing and required by a non-skippable role";
                return false;
            }
            for (const Record & r : out.records) {
                if (r.shard == (int) si) out.skipped.push_back(r.name);
            }
            continue;
        }
        if ((uint64_t) st.st_size != sh.bytes) {
            err = "shard " + sh.file + ": byte size mismatch";
            return false;
        }
        sh.fd = open(path.c_str(), O_RDONLY);
        if (sh.fd < 0) { err = "shard " + sh.file + ": open failed"; return false; }
        void * m = mmap(nullptr, (size_t) sh.bytes, PROT_READ, MAP_PRIVATE, sh.fd, 0);
        if (m == MAP_FAILED) { err = "shard " + sh.file + ": mmap failed"; return false; }
        sh.map = (const uint8_t *) m;
        sh.present = true;
        if (opts.verify_shard_sha) {
            const std::string got = sha256_hex(sh.map, (size_t) sh.bytes);
            sh.sha_ok = got == sh.sha256;
            if (!sh.sha_ok) { err = "shard " + sh.file + ": sha256 mismatch"; return false; }
        }
        if (!parse_safetensors(sh, err)) return false;
    }
    // Bind wanted records whose shards are present.
    for (Record & r : out.records) {
        if (!opts.roles.empty() && !role_in(opts.roles, r.role)) continue;
        if (r.kind != "packed" && r.kind != "plain8" && r.kind != "exact" && r.kind != "signs") {
            out.skipped.push_back(r.name);
            continue;
        }
        if (r.shard < 0 || (size_t) r.shard >= out.shards.size()) {
            err = "tensor '" + r.name + "': bad shard index";
            return false;
        }
        Shard & sh = out.shards[(size_t) r.shard];
        if (!sh.present) continue; // already recorded as skipped
        for (Part & p : r.parts) {
            auto it = sh.entries.find(p.st_name);
            if (it == sh.entries.end()) {
                err = "tensor '" + r.name + "': part '" + p.st_name + "' missing in " + sh.file;
                return false;
            }
            if (!check_part_geometry(r, p, sh, err)) return false;
            p.data = sh.map + sh.data_offset + it->second.first;
            p.size = (size_t) (it->second.second - it->second.first);
        }
        if (opts.verify_tensor_sha && !out.tensor_sha256.empty()) {
            auto it = out.tensor_sha256.find(r.name);
            if (it != out.tensor_sha256.end()) {
                const std::string got = sha256_hex_parts(r.parts);
                if (got != it->second) {
                    err = "tensor '" + r.name + "': tensor_sha256 mismatch";
                    return false;
                }
            }
        }
        r.bound = true;
    }
    return true;
}

} // namespace fitq2