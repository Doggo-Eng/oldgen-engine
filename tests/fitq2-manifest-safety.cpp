// FITQ 2.0 sidecar manifest safety tests: a hostile or damaged manifest must
// fail open_dir() cleanly, with no crash and no out-of-bounds access.
//
// Standalone build (no ggml needed):
//   g++ -std=c++17 -fsanitize=address,undefined \
//       -I ggml/src/ggml-fitq -I vendor -I vendor/nlohmann \
//       -I vendor/hash -I vendor/hash/sha256 \
//       tests/fitq2-manifest-safety.cpp ggml/src/ggml-fitq/fitq2-codec.cpp \
//       vendor/hash/sha256/sha256.c -o fitq2-manifest-safety
#include "fitq2-codec.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.hpp"

using ordered_json = nlohmann::ordered_json;

static std::string g_root;
static int g_pass = 0;
static int g_fail = 0;

static void write_bytes(const std::string & path, const std::string & data) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(2);
    }
    if (!data.empty() && fwrite(data.data(), 1, data.size(), f) != data.size()) {
        fprintf(stderr, "short write %s\n", path.c_str());
        exit(2);
    }
    fclose(f);
}

static void make_dir(const std::string & path) {
    if (mkdir(path.c_str(), 0755) != 0 && access(path.c_str(), F_OK) != 0) {
        fprintf(stderr, "cannot mkdir %s\n", path.c_str());
        exit(2);
    }
}

// Builds a safetensors file whose header names every part with its byte range.
static std::string make_safetensors(const std::vector<std::pair<std::string, uint64_t>> & parts) {
    uint64_t off = 0;
    ordered_json hdr = ordered_json::object();
    for (const auto & pr : parts) {
        ordered_json e;
        e["dtype"] = "U8";
        e["shape"] = std::vector<int64_t>{ (int64_t) pr.second };
        e["data_offsets"] = std::vector<uint64_t>{ off, off + pr.second };
        hdr[pr.first] = e;
        off += pr.second + 8; // a gap keeps adjacent parts distinct
    }
    const std::string h = hdr.dump();
    const uint64_t hlen = (uint64_t) h.size();
    std::string out;
    out.reserve(8 + h.size() + (size_t) off);
    for (int i = 0; i < 8; ++i) {
        out.push_back((char) ((hlen >> (8 * i)) & 0xFF));
    }
    out += h;
    out.append((size_t) off, '\0');
    return out;
}

static uint64_t safetensors_data_offset(const std::string & blob) {
    uint64_t hlen = 0;
    memcpy(&hlen, blob.data(), 8);
    return 8 + hlen;
}

static ordered_json base_manifest(const std::string & shard_file, uint64_t bytes, uint64_t data_offset) {
    ordered_json m;
    m["format"] = "FITQ";
    m["version"] = 2;
    m["tile_order"] = "input_major";

    ordered_json shard;
    shard["file"] = shard_file;
    shard["bytes"] = bytes;
    shard["data_offset"] = data_offset;
    shard["sha256"] = std::string(64, '0');
    m["meta"]["shards"] = ordered_json::array({ shard });

    ordered_json t;
    t["kind"] = "packed";
    t["role"] = "experts";
    t["shape"] = std::vector<int64_t>{ 16, 16 };
    t["shard"] = 0;
    t["code"] = "fq2";
    t["unit"] = 1.0;
    t["rot_in"] = 1;
    t["rot_out"] = 1;
    t["parts"]["streams"] = "t_streams";
    t["parts"]["s_row"] = "t_srow";
    t["parts"]["out_signs"] = "t_out";
    m["tensors"]["model.language_model.layers.0.mlp.experts.0.gate_proj"] = t;

    ordered_json s;
    s["kind"] = "signs";
    s["role"] = "signs";
    s["shard"] = 0;
    s["n"] = 64;
    s["parts"]["bits"] = "t_bits";
    m["tensors"]["signs.0"] = s;
    return m;
}

static void write_manifest(const std::string & dir, const ordered_json & m) {
    write_bytes(dir + "/fitq_manifest.json", m.dump());
}

static bool run_case(const std::string & name, const std::string & dir, bool expect_ok) {
    fitq2::Container c;
    fitq2::OpenOptions opts;
    opts.verify_shard_sha = false;
    opts.verify_tensor_sha = false;
    std::string err;
    const bool ok = fitq2::open_dir(dir, c, err, opts);
    if (ok != expect_ok) {
        printf("FAIL %-28s open_dir=%d expected=%d err='%s'\n",
               name.c_str(), (int) ok, (int) expect_ok, err.c_str());
        g_fail++;
        return false;
    }
    if (!expect_ok && err.empty()) {
        printf("FAIL %-28s rejected without an error message\n", name.c_str());
        g_fail++;
        return false;
    }
    printf("ok   %-28s open_dir=%d err='%s'\n", name.c_str(), (int) ok,
           ok ? "" : err.c_str());
    g_pass++;
    return true;
}

struct GoodSidecar {
    std::string dir;
    ordered_json m;
};

// A sidecar directory with a valid shard and the base manifest.
static GoodSidecar make_good_dir(const std::string & name) {
    GoodSidecar g;
    g.dir = g_root + "/" + name;
    make_dir(g.dir);
    std::vector<std::pair<std::string, uint64_t>> parts = {
        {"t_streams", 64}, {"t_srow", 64}, {"t_out", 4}, {"t_bits", 8},
    };
    const std::string shard = make_safetensors(parts);
    write_bytes(g.dir + "/model.safetensors", shard);
    g.m = base_manifest("model.safetensors", (uint64_t) shard.size(),
                        safetensors_data_offset(shard));
    write_manifest(g.dir, g.m);
    return g;
}

int main(void) {
    char tmpl[] = "/tmp/fitq2-manifest-safety-XXXXXX";
    char * made = mkdtemp(tmpl);
    if (!made) {
        fprintf(stderr, "mkdtemp failed\n");
        return 2;
    }
    g_root = made;
    printf("FITQ2_MANIFEST_SAFETY root=%s\n", g_root.c_str());

    const char * tname = "model.language_model.layers.0.mlp.experts.0.gate_proj";

    // Positive controls: the base manifest and a power-of-two rotation must open.
    {
        const GoodSidecar g = make_good_dir("valid");
        run_case("valid", g.dir, true);
    }
    {
        GoodSidecar g = make_good_dir("valid_rot");
        g.m["tensors"][tname]["rot_in"] = 16;
        g.m["tensors"][tname]["rot_out"] = 16;
        write_manifest(g.dir, g.m);
        run_case("valid_rot16", g.dir, true);
    }

    // F-05: shard paths must resolve inside the sidecar directory.
    {
        GoodSidecar g = make_good_dir("trav_dotdot");
        g.m["meta"]["shards"][0]["file"] = "../escape.safetensors";
        write_manifest(g.dir, g.m);
        run_case("traversal_dotdot", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("trav_abs");
        g.m["meta"]["shards"][0]["file"] = "/etc/passwd";
        write_manifest(g.dir, g.m);
        run_case("traversal_absolute", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("trav_backslash");
        g.m["meta"]["shards"][0]["file"] = "sub\\model.safetensors";
        write_manifest(g.dir, g.m);
        run_case("traversal_backslash", g.dir, false);
    }
    {
        // A symlink inside the directory that points outside it must be refused.
        const std::string outside = g_root + "/outside.safetensors";
        std::vector<std::pair<std::string, uint64_t>> parts = {
            {"t_streams", 64}, {"t_srow", 64}, {"t_out", 4}, {"t_bits", 8},
        };
        const std::string shard = make_safetensors(parts);
        write_bytes(outside, shard);

        GoodSidecar g = make_good_dir("trav_symlink");
        if (symlink(outside.c_str(), (g.dir + "/link.safetensors").c_str()) != 0) {
            fprintf(stderr, "symlink failed\n");
            return 2;
        }
        g.m["meta"]["shards"][0]["file"] = "link.safetensors";
        g.m["meta"]["shards"][0]["bytes"] = (uint64_t) shard.size();
        g.m["meta"]["shards"][0]["data_offset"] = safetensors_data_offset(shard);
        write_manifest(g.dir, g.m);
        run_case("traversal_symlink", g.dir, false);
    }

    // CWE-787: rot_in / rot_out must be powers of two in [1, 8192].
    {
        GoodSidecar g = make_good_dir("rot_in_6");
        g.m["tensors"][tname]["rot_in"] = 6;
        write_manifest(g.dir, g.m);
        run_case("rot_in_6", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("rot_out_3");
        g.m["tensors"][tname]["rot_out"] = 3;
        write_manifest(g.dir, g.m);
        run_case("rot_out_3", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("rot_in_16384");
        g.m["tensors"][tname]["rot_in"] = 16384;
        write_manifest(g.dir, g.m);
        run_case("rot_in_16384", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("rot_in_0");
        g.m["tensors"][tname]["rot_in"] = 0;
        write_manifest(g.dir, g.m);
        run_case("rot_in_0", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("rot_out_negative");
        g.m["tensors"][tname]["rot_out"] = -8;
        write_manifest(g.dir, g.m);
        run_case("rot_out_negative", g.dir, false);
    }

    // Geometry: positive, INT_MAX-bounded, 16-aligned N and K for packed parts.
    {
        GoodSidecar g = make_good_dir("shape_n_24");
        g.m["tensors"][tname]["shape"] = std::vector<int64_t>{ 24, 16 };
        write_manifest(g.dir, g.m);
        run_case("shape_N_not_multiple_16", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("shape_k_24");
        g.m["tensors"][tname]["shape"] = std::vector<int64_t>{ 16, 24 };
        write_manifest(g.dir, g.m);
        run_case("shape_K_not_multiple_16", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("shape_n_zero");
        g.m["tensors"][tname]["shape"] = std::vector<int64_t>{ 0, 16 };
        write_manifest(g.dir, g.m);
        run_case("shape_N_zero", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("shape_n_negative");
        g.m["tensors"][tname]["shape"] = std::vector<int64_t>{ -16, 16 };
        write_manifest(g.dir, g.m);
        run_case("shape_N_negative", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("shape_k_intmax");
        g.m["tensors"][tname]["shape"] = std::vector<int64_t>{ 16, 2147483648LL };
        write_manifest(g.dir, g.m);
        run_case("shape_K_over_INT_MAX", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("signs_n_zero");
        g.m["tensors"]["signs.0"]["n"] = 0;
        write_manifest(g.dir, g.m);
        run_case("signs_n_zero", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("signs_n_negative");
        g.m["tensors"]["signs.0"]["n"] = -1;
        write_manifest(g.dir, g.m);
        run_case("signs_n_negative", g.dir, false);
    }
    {
        GoodSidecar g = make_good_dir("signs_n_huge");
        g.m["tensors"]["signs.0"]["n"] = 2147483648LL;
        write_manifest(g.dir, g.m);
        run_case("signs_n_over_INT_MAX", g.dir, false);
    }

    // Part byte sizes must still match the shape (baseline codec check).
    {
        GoodSidecar g = make_good_dir("streams_short");
        std::vector<std::pair<std::string, uint64_t>> parts = {
            {"t_streams", 60}, {"t_srow", 64}, {"t_out", 4}, {"t_bits", 8},
        };
        const std::string shard = make_safetensors(parts);
        write_bytes(g.dir + "/model.safetensors", shard);
        g.m["meta"]["shards"][0]["bytes"] = (uint64_t) shard.size();
        g.m["meta"]["shards"][0]["data_offset"] = safetensors_data_offset(shard);
        write_manifest(g.dir, g.m);
        run_case("streams_byte_mismatch", g.dir, false);
    }

    // Manifest file: missing, empty, and past the 64 MiB cap.
    {
        const std::string dir = g_root + "/manifest_missing";
        make_dir(dir);
        run_case("manifest_missing", dir, false);
    }
    {
        const std::string dir = g_root + "/manifest_empty";
        make_dir(dir);
        write_bytes(dir + "/fitq_manifest.json", "");
        run_case("manifest_empty", dir, false);
    }
    {
        const std::string dir = g_root + "/manifest_huge";
        make_dir(dir);
        const std::string path = dir + "/fitq_manifest.json";
        const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0 || ftruncate(fd, (off_t) (64u * 1024u * 1024u + 1u)) != 0) {
            fprintf(stderr, "cannot make the sparse manifest\n");
            return 2;
        }
        close(fd);
        run_case("manifest_over_64MiB", dir, false);
    }

    printf("FITQ2_MANIFEST_SAFETY: pass=%d fail=%d\n", g_pass, g_fail);
    printf("%s\n", g_fail == 0 ? "FITQ2_MANIFEST_SAFETY_PASS" : "FITQ2_MANIFEST_SAFETY_FAIL");
    return g_fail == 0 ? 0 : 1;
}
