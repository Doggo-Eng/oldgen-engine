// OG-FITQ-2: FITQ 2.0 conformance verifier.
//
//   fitq2-conformance --mixed16 DIR
//   fitq2-conformance --qwen4 DIR --label 1p75|2p75 [--spot N]
//   fitq2-conformance --list DIR [--role experts]
//
// mixed16: bit-exact rotated FP32 hashes against TensorFold's Apache-2.0
// golden fixture (differences=0), exact/signs pinned contents, FP64 unrotate
// round-trip.
// qwen4: shard SHA-256 verification + per-code spot decode/unrotate checks.
#include "fitq2-codec.h"
#include "fitq2-cpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

extern "C" {
#include "sha256.h"
}

static int g_fail = 0;
static long g_differences = 0;

static std::string sha_hex(const void * data, size_t n) {
    unsigned char d[32];
    sha256_hash(d, (const unsigned char *) data, n);
    static const char * h = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i] = h[d[i] >> 4];
        s[2 * i + 1] = h[d[i] & 15];
    }
    return s;
}

static std::vector<uint8_t> f32_le_bytes(const float * v, size_t n) {
    std::vector<uint8_t> b(n * 4);
    for (size_t i = 0; i < n; ++i) memcpy(&b[4 * i], &v[i], 4);
    return b;
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// Independent FP64 reference unrotator (test-local, not the codec path).
static void ref_hadamard(double * x, int b, int stride) {
    for (int h = 1; h < b; h <<= 1)
        for (int i = 0; i < b; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double u = x[(size_t) j * stride], v = x[(size_t) (j + h) * stride];
                x[(size_t) j * stride] = u + v;
                x[(size_t) (j + h) * stride] = u - v;
            }
    const double s = sqrt((double) b);
    for (int j = 0; j < b; ++j) x[(size_t) j * stride] /= s;
}

static void ref_unrotate(const float * rot, int N, int K, int rot_in,
                         const uint32_t * si, int rot_out, const uint32_t * os,
                         float * out) {
    std::vector<double> x((size_t) N * K);
    for (size_t i = 0; i < (size_t) N * K; ++i) x[i] = rot[i];
    if (rot_in > 1) {
        for (int r = 0; r < N; ++r) {
            double * row = &x[(size_t) r * K];
            for (int j = 0; j < K; j += rot_in) ref_hadamard(row + j, rot_in, 1);
            for (int c = 0; c < K; ++c)
                if (si && ((si[c / 32] >> (c % 32)) & 1u)) row[c] = -row[c];
        }
    }
    if (rot_out > 1) {
        for (int r = 0; r < N; r += rot_out)
            for (int c = 0; c < K; ++c) ref_hadamard(&x[(size_t) r * K + c], rot_out, K);
        if (os) {
            for (int r = 0; r < N; ++r)
                if ((os[r / 32] >> (r % 32)) & 1u)
                    for (int c = 0; c < K; ++c) x[(size_t) r * K + c] = -x[(size_t) r * K + c];
        }
    }
    for (size_t i = 0; i < (size_t) N * K; ++i) out[i] = (float) x[i];
}

struct GoldenMat {
    const char * name;
    const char * code; // null for plain8
    int n, k;
    const char * sha;
    uint32_t w0, w_last;
};

static const GoldenMat GOLDEN[] = {
    {"m.fq0p5", "fq0p5", 16, 16, "83e7bc46f6e9b0ffc2c793d83a69b3085a668d350bf114c8feedb5762eca52c7", 0xBE40BFF2, 0xBF0A89F6},
    {"m.fq2", "fq2", 16, 16, "ea73102c6153e342bb2fa3ac34273923e9ce28e3e96eeb8f70b434e4c9c93e9b", 0x3D406048, 0x3F900816},
    {"m.fq3p5", "fq3p5", 16, 16, "7d1d085c787c3d4d89eed28e3c313a4168bdb8d3fe1c520f07a4bfc11f64a5c5", 0xBF517822, 0x3F358A40},
    {"m.fq4", "fq4", 32, 32, "abdbc08257b4a2de7d5e6329bf8f013ac42725c7cfef9ea3a1e4f4ad309a6bd7", 0x3DD76575, 0x3E61F94B},
    {"m.fq6", "fq6", 16, 16, "dbea61ff51fab518a52c7f63ae4052b5be85138a3833ac44ed359734512beab1", 0xBD35BF9E, 0x3CD102C2},
    {"m.plain8", nullptr, 16, 16, "e9187e97737dc89d03ab341994e730939a6c3a9cdfe92227d14a29db7438315b", 0xC2000000, 0x42761000},
};

static int run_mixed16(const std::string & dir) {
    fitq2::Container c;
    std::string err;
    if (!fitq2::open_dir(dir, c, err)) {
        printf("FITQ2_MIXED16: FAIL open: %s\n", err.c_str());
        return 1;
    }
    int diffs = 0;
    const std::string want_wsha = "b279894994c437365027ac676d5f9665b0e1bf2481783a9d1b0d763b98804f63";
    const std::string want_sig = "30ea5878370ba0b183c51005eb53058b61618a0ba2818e7d148a48ca416032f9";
    if (c.weights_sha256 != want_wsha) { printf("weights_sha256 mismatch\n"); ++diffs; }
    if (c.signature != want_sig) { printf("signature mismatch\n"); ++diffs; }
    if (c.records.size() != 9) { printf("record count %zu != 9\n", c.records.size()); ++diffs; }
    const fitq2::Record * ex = c.find("x.exact");
    if (!ex || !ex->bound || ex->dtype != "BF16" || ex->shape != std::vector<int64_t>({2, 4})) {
        printf("x.exact missing/bad\n");
        ++diffs;
    } else {
        const fitq2::Part * d = ex->part("data");
        uint16_t first = 0, last = 0;
        memcpy(&first, d->data, 2);
        memcpy(&last, d->data + 14, 2);
        if (first != 0x3F00 || last != 0x40E0) { printf("x.exact pinned bytes bad\n"); ++diffs; }
    }
    const fitq2::Record * s16 = c.find("s.in16");
    const fitq2::Record * s32 = c.find("s.in32");
    if (!s16 || !s32) { printf("signs missing\n"); ++diffs; }
    else {
        uint32_t b16 = 0, b32 = 0;
        memcpy(&b16, s16->part("bits")->data, 4);
        memcpy(&b32, s32->part("bits")->data, 4);
        if (b16 != 0x0000A5A5u || b32 != 0xA5A55A5Au) { printf("sign bits bad\n"); ++diffs; }
    }
    std::vector<float> rot(32 * 32), orig(32 * 32);
    for (const GoldenMat & m : GOLDEN) {
        const fitq2::Record * r = c.find(m.name);
        if (!r || !r->bound) { printf("%s: missing/unbound\n", m.name); ++diffs; continue; }
        const int N = m.n, K = m.k;
        const float * sr = (const float *) r->part("s_row")->data;
        if (m.code) {
            fitq2_decode_matrix_rotated(r->code_type, r->part("streams")->data, sr, N, K,
                                        r->unit, rot.data());
        } else {
            fitq2_decode_plain8_rotated(r->part("u8")->data, sr, N, K, rot.data());
        }
        const std::vector<uint8_t> bytes = f32_le_bytes(rot.data(), (size_t) N * K);
        const std::string got = sha_hex(bytes.data(), bytes.size());
        if (got != m.sha) {
            printf("%s: rotated sha %s != %s\n", m.name, got.c_str(), m.sha);
            ++diffs;
        }
        if (f32_bits(rot[0]) != m.w0 || f32_bits(rot[N * K - 1]) != m.w_last) {
            printf("%s: corner bits %08x/%08x != %08x/%08x\n", m.name,
                   f32_bits(rot[0]), f32_bits(rot[N * K - 1]), m.w0, m.w_last);
            ++diffs;
        }
        if (N == 32) {
            const uint32_t * si = (const uint32_t *) s32->part("bits")->data;
            const fitq2::Part * osp = r->part("out_signs");
            const uint32_t * os = osp ? (const uint32_t *) osp->data : nullptr;
            ref_unrotate(rot.data(), N, K, r->rot_in, si, r->rot_out, os, orig.data());
            // Codec original path must agree with the independent reference.
            std::vector<float> codec_orig(rot.begin(), rot.end());
            fitq2_unrotate_original(codec_orig.data(), N, K, r->rot_in, si, r->rot_out, os);
            for (int i = 0; i < N * K; ++i) {
                if (f32_bits(codec_orig[i]) != f32_bits(orig[i])) {
                    printf("%s: original-basis mismatch at %d (%08x != %08x)\n", m.name,
                           i, f32_bits(codec_orig[i]), f32_bits(orig[i]));
                    ++diffs;
                    break;
                }
            }
            // Re-rotate original and compare to rotated (round-trip).
            std::vector<double> back(orig.begin(), orig.end());
            for (int r2 = 0; r2 < N; ++r2)
                if (os && ((os[r2 / 32] >> (r2 % 32)) & 1u))
                    for (int col = 0; col < K; ++col) back[(size_t) r2 * K + col] = -back[(size_t) r2 * K + col];
            for (int col = 0; col < K; ++col) ref_hadamard(&back[col], N, K);
            for (int r2 = 0; r2 < N; ++r2) {
                for (int col = 0; col < K; ++col)
                    if ((si[col / 32] >> (col % 32)) & 1u) back[(size_t) r2 * K + col] = -back[(size_t) r2 * K + col];
                for (int col = 0; col < K; col += r->rot_in) ref_hadamard(&back[(size_t) r2 * K + col], r->rot_in, 1);
            }
            for (int i = 0; i < N * K; ++i) {
                if (fabs((double) rot[i] - back[i]) > 1e-5) {
                    printf("%s: round-trip mismatch at %d\n", m.name, i);
                    ++diffs;
                    break;
                }
            }
        }
    }
    g_differences += diffs;
    printf("FITQ2_MIXED16: %s records=%zu tensors=%zu differences=%d\n",
           diffs == 0 ? "PASS" : "FAIL", c.records.size(), sizeof(GOLDEN) / sizeof(GOLDEN[0]), diffs);
    return diffs == 0 ? 0 : 1;
}

static int run_qwen4(const std::string & dir, const std::string & label, int spot_limit) {
    fitq2::Container c;
    fitq2::OpenOptions opts;
    opts.roles = {"experts", "signs"};
    std::string err;
    if (!fitq2::open_dir(dir, c, err, opts)) {
        printf("FITQ2_QWEN4: FAIL label=%s open: %s\n", label.c_str(), err.c_str());
        return 1;
    }
    int present = 0, sha_ok = 0;
    for (const fitq2::Shard & s : c.shards) {
        if (s.present) { ++present; if (s.sha_ok) ++sha_ok; }
    }
    if (present == 0 || sha_ok != present) {
        printf("FITQ2_QWEN4: FAIL label=%s shard sha %d/%d\n", label.c_str(), sha_ok, present);
        return 1;
    }
    // Deterministic per-code spot: first bound packed record of each code.
    std::vector<const fitq2::Record *> picks;
    for (int ci = 0; ci < 15 && (int) picks.size() < spot_limit; ++ci) {
        const char * want = FITQ2_CODE_TYPES[ci].name;
        for (const fitq2::Record & r : c.records) {
            if (r.bound && r.kind == "packed" && r.code == want) { picks.push_back(&r); break; }
        }
    }
    if (picks.empty()) {
        printf("FITQ2_QWEN4: FAIL label=%s no bound packed tensors\n", label.c_str());
        return 1;
    }
    int diffs = 0;
    double worst = 0.0;
    for (const fitq2::Record * r : picks) {
        const int N = (int) r->shape[0], K = (int) r->shape[1];
        const fitq2::Part * sp = r->part("streams");
        const fitq2::Part * srp = r->part("s_row");
        const fitq2::Part * osp = r->part("out_signs");
        const fitq2::Record * sir = r->sign_in.empty() ? nullptr : c.find(r->sign_in);
        const uint32_t * si = (sir && sir->bound) ? (const uint32_t *) sir->part("bits")->data : nullptr;
        const uint32_t * os = osp ? (const uint32_t *) osp->data : nullptr;
        std::vector<float> rot((size_t) N * K);
        fitq2_decode_matrix_rotated(r->code_type, sp->data, (const float *) srp->data,
                                    N, K, r->unit, rot.data());
        // Direct per-tile spot: decode tile (0,0) again and compare 16 values.
        {
            uint8_t tile[256];
            fitq2_decode_tile(r->code_type, sp->data, tile);
            const float * sr = (const float *) srp->data;
            for (int j = 0; j < 16; ++j) {
                const float want = ((float) tile[j] - (float) (r->code_type->centre256 / 256.0f))
                                   * r->unit * sr[0];
                if (f32_bits(want) != f32_bits(rot[j])) {
                    printf("%s: tile/direct mismatch at %d\n", r->name.c_str(), j);
                    ++diffs;
                    break;
                }
            }
        }
        std::vector<float> ref((size_t) N * K);
        ref_unrotate(rot.data(), N, K, r->rot_in, si, r->rot_out, os, ref.data());
        std::vector<float> got(rot);
        fitq2_unrotate_original(got.data(), N, K, r->rot_in, si, r->rot_out, os);
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = fabs((double) got[i] - (double) ref[i]);
            if (d > worst) worst = d;
            if (f32_bits(got[i]) != f32_bits(ref[i])) {
                if (diffs < 5) printf("%s: unrotate mismatch at %zu\n", r->name.c_str(), i);
                ++diffs;
                break;
            }
        }
    }
    printf("FITQ2_QWEN4: %s label=%s shards_sha=%d/%d skipped=%zu spot=%zu codes=%d worst_abs=%.3g differences=%d\n",
           diffs == 0 ? "PASS" : "FAIL", label.c_str(), sha_ok, present, c.skipped.size(),
           picks.size(), (int) picks.size(), worst, diffs);
    return diffs == 0 ? 0 : 1;
}

static int run_list(const std::string & dir, const std::string & role) {
    fitq2::Container c;
    fitq2::OpenOptions opts;
    opts.verify_shard_sha = false;
    opts.verify_tensor_sha = false;
    if (!role.empty()) opts.roles = {role};
    std::string err;
    if (!fitq2::open_dir(dir, c, err, opts)) {
        printf("LIST: FAIL %s\n", err.c_str());
        return 1;
    }
    for (const fitq2::Record & r : c.records) {
        if (!r.bound) continue;
        printf("%s\tkind=%s\trole=%s\tcode=%s\tshape=", r.name.c_str(), r.kind.c_str(),
               r.role.c_str(), r.code.c_str());
        for (size_t i = 0; i < r.shape.size(); ++i) printf("%s%lld", i ? "x" : "", (long long) r.shape[i]);
        printf("\trot=%d/%d\tshard=%d\n", r.rot_in, r.rot_out, r.shard);
    }
    return 0;
}

int main(int argc, char ** argv) {
    std::string mode, dir, label = "1p75", role;
    int spot = 15;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--mixed16") && i + 1 < argc) { mode = "mixed16"; dir = argv[++i]; }
        else if (!strcmp(argv[i], "--qwen4") && i + 1 < argc) { mode = "qwen4"; dir = argv[++i]; }
        else if (!strcmp(argv[i], "--list") && i + 1 < argc) { mode = "list"; dir = argv[++i]; }
        else if (!strcmp(argv[i], "--label") && i + 1 < argc) label = argv[++i];
        else if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if (!strcmp(argv[i], "--spot") && i + 1 < argc) spot = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (mode == "mixed16") return run_mixed16(dir);
    if (mode == "qwen4") return run_qwen4(dir, label, spot);
    if (mode == "list") return run_list(dir, role);
    fprintf(stderr, "usage: fitq2-conformance --mixed16 DIR | --qwen4 DIR [--label L] [--spot N] | --list DIR [--role R]\n");
    return 2;
}