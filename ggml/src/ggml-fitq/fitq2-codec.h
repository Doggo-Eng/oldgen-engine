// OG-FITQ-2: FITQ 2.0 (Apache-2.0) container reader + 15-code decoder.
//
// Normative reference: ashhart/TensorFold zig/src/core/fitq2.zig and
// fitq2_codes.zig (PR #11425, Apache-2.0). Engine code stays MIT; notices are
// preserved in THIRD_PARTY_PORTS.md.
#ifndef FITQ2_CODEC_H
#define FITQ2_CODEC_H

#include <stddef.h>
#include <stdint.h>

#include <map>
#include <string>
#include <vector>

#ifdef __cplusplus
extern "C" {
#endif

enum fitq2_family {
    FITQ2_V16_LIN = 0,
    FITQ2_V16_TERN,
    FITQ2_U4_V8,
    FITQ2_Q2_V8,
    FITQ2_Q2,
    FITQ2_Q3,
    FITQ2_Q4
};

typedef struct {
    const char * name;
    int V, L, kS, W;
    int f_bits;
    int fam;
    int sc, delta;
    int32_t centre256;
    uint32_t unit_bits;
    int q_max; // exact max decoded byte for the SIMD split decision
} fitq2_code_type;

extern const fitq2_code_type FITQ2_CODE_TYPES[15];
const fitq2_code_type * fitq2_code_type_by_name(const char * name);

static inline int fitq2_steps(const fitq2_code_type * c) { return 256 / c->V; }
static inline int fitq2_coarse_words(const fitq2_code_type * c) {
    return (fitq2_steps(c) * c->kS) / 32;
}
static inline int fitq2_fine_words(const fitq2_code_type * c) { return 8 * c->f_bits; }

// One 16x16 tile (4*W little-endian bytes) -> 256 row-major u8 codes.
void fitq2_decode_tile(const fitq2_code_type * c, const uint8_t * tile_bytes, uint8_t q[256]);

// Input-major [K/16, N/16, W] u32 stream words -> row-major rotated FP32 [N,K].
void fitq2_decode_matrix_rotated(const fitq2_code_type * c, const uint8_t * streams,
                                 const float * s_row, int N, int K, float unit, float * out);
// plain8 [N,K] u8 -> row-major rotated FP32 [N,K]: s_row * (u - 128).
void fitq2_decode_plain8_rotated(const uint8_t * u8, const float * s_row,
                                 int N, int K, float * out);

// LSB-first u32 sign streams (sign_in / out_signs).
int fitq2_sign_bit(const uint32_t * bits, size_t i);

// Original-basis reconstruction: rotated FP32 -> FP64 FWHT + signs -> FP32.
void fitq2_unrotate_original(float * out, int N, int K, int rot_in,
                             const uint32_t * sign_in_bits, int rot_out,
                             const uint32_t * out_signs_bits);
// Rotated dot-product post-step: out[1,N] blocks of rot_out FWHT + out_signs.
void fitq2_post_gemv(float * out, int N, int rot_out, const uint32_t * out_signs_bits);

#ifdef __cplusplus
}
#endif

// --------------------------------------------------------------- container
namespace fitq2 {

struct Part {
    std::string logical;
    std::string st_name;
    const uint8_t * data = nullptr;
    size_t size = 0;
};

struct Record {
    std::string name;
    std::string kind;   // packed, plain8, exact, signs
    std::string role;
    int layer = 0;
    std::vector<int64_t> shape;
    int shard = -1;
    std::string code;   // packed only
    float unit = 0.0f;
    int rot_in = 1, rot_out = 1;
    std::string sign_in; // logical signs record name (may be empty)
    std::string dtype;   // exact only
    int n = 0, block = 0; // signs only
    std::vector<Part> parts; // manifest order
    const fitq2_code_type * code_type = nullptr;
    bool bound = false;

    const Part * part(const char * logical) const {
        for (const Part & p : parts) if (p.logical == logical) return &p;
        return nullptr;
    }
};

struct Shard {
    std::string file, group, sha256;
    uint64_t bytes = 0, data_offset = 0;
    bool present = false;
    bool sha_ok = false;
    int fd = -1;
    const uint8_t * map = nullptr;
    std::map<std::string, std::pair<uint64_t, uint64_t>> entries; // name -> [begin,end)
};

struct Container {
    std::string dir;
    std::vector<Shard> shards;
    std::vector<Record> records; // manifest order
    std::map<std::string, size_t> by_name;
    std::map<std::string, std::string> tensor_sha256;
    std::string weights_sha256, signature, snapshot;
    std::vector<std::string> skipped; // records skipped due to unpulled shards
    bool weights_sha_ok = false;
    bool signature_present = false;

    ~Container();
    const Record * find(const std::string & name) const {
        auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &records[it->second];
    }
};

struct OpenOptions {
    // Roles to open. Empty = every role. When set, records of other roles are
    // not bound (and their missing shards never fail the open).
    std::vector<std::string> roles;
    // Missing shards may be skipped when every record that references them has
    // one of these roles (default: experts / linear_attn / shared / signs).
    std::vector<std::string> skip_roles;
    bool verify_shard_sha = true;
    bool verify_tensor_sha = true;
};

// Returns true on success; on failure fills err.
bool open_dir(const std::string & dir, Container & out, std::string & err,
              const OpenOptions & opts = OpenOptions());

// SHA-256 helpers (lowercase hex).
std::string sha256_hex(const void * data, size_t n);
std::string sha256_hex_parts(const std::vector<Part> & parts);

// Exact decoded max for a code (for assertions / SIMD split gates).
int fitq2_code_qmax(const fitq2_code_type * c);

} // namespace fitq2

#endif // FITQ2_CODEC_H