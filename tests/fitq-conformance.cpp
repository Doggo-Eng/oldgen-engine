// OG-FITQ-1: FITQ conformance verifier.
//
// Two modes, both required to close the card:
//   --vectors FORMAT.md          section 6.8 code-type vectors (q, sum, check,
//                                pad bits, w[0:8] fp32 bits) for t2 .. t6
//   --check vectors/EXPECTED.json [--fitq-dir DIR]
//                                fitq-golden/1 per-tensor bit-exact checks for
//                                packed, plain8, int8row, packedrow, exact and
//                                signs records of rows.fitq, ends.fitq,
//                                drafter.fitq
//
// Exit 0 iff every check is bit-exact. The final stdout line is the gate line:
//   FITQ_CONFORMANCE: PASS t2=.. t2p5=.. t3=.. t3p5=.. t4=.. plain8=.. signs=..
#include "fitq-codec.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "json.hpp"

extern "C" {
#include "sha256.h"
}

using json = nlohmann::json;

static int g_fail = 0;
static long g_checks = 0;

static std::string sha_hex(const void * data, size_t n) {
    unsigned char d[32];
    sha256_hash(d, (const unsigned char *) data, n);
    static const char * h = "0123456789abcdef";
    std::string s;
    s.resize(64);
    for (int i = 0; i < 32; ++i) {
        s[2 * i] = h[d[i] >> 4];
        s[2 * i + 1] = h[d[i] & 15];
    }
    return s;
}

static std::vector<uint8_t> read_bytes(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return std::vector<uint8_t>();
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b((size_t) n);
    if (n && fread(b.data(), 1, (size_t) n, f) != (size_t) n) b.clear();
    fclose(f);
    return b;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static uint32_t parse_hex32(const char * s) {
    uint32_t v = 0;
    while (*s) {
        int h = hexval(*s++);
        if (h < 0) break;
        v = (v << 4) | (uint32_t) h;
    }
    return v;
}

static std::vector<uint8_t> b64_decode(const std::string & in) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) T[i] = -1;
        const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[(uint8_t) a[i]] = (int8_t) i;
        init = true;
    }
    std::vector<uint8_t> out;
    int val = 0, bits = -8;
    for (unsigned char c : in) {
        if (T[c] < 0) continue;
        val = (val << 6) | T[c];
        bits += 6;
        if (bits >= 0) {
            out.push_back((uint8_t) ((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

static bool json_f32_bits_equal(const json & arr, const std::vector<float> & got) {
    if (!arr.is_array() || arr.size() != got.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        float e;
        if (arr[i].is_number_integer()) e = (float) arr[i].get<double>();
        else e = (float) arr[i].get<double>();
        uint32_t a, b;
        memcpy(&a, &e, 4);
        memcpy(&b, &got[i], 4);
        if (a != b) return false;
    }
    return true;
}

static std::vector<float> first_n(const std::vector<float> & v, size_t n) {
    if (v.size() > n) return std::vector<float>(v.begin(), v.begin() + n);
    return v;
}

// ---------------------------------------------------------------- container
struct FitqFile {
    std::vector<uint8_t> bytes;
    std::string text;
    json hdr;
    size_t payload0 = 0;

    bool open(const std::string & path) {
        bytes = read_bytes(path);
        if (bytes.size() < 16) return false;
        if (memcmp(bytes.data(), "FITQ", 4) != 0) return false;
        uint32_t ver;
        memcpy(&ver, bytes.data() + 4, 4);
        if (ver != 1) return false;
        uint64_t H;
        memcpy(&H, bytes.data() + 8, 8);
        if ((16 + H) % 64 != 0 || 16 + H > bytes.size()) return false;
        size_t t = H;
        while (t > 0 && bytes[16 + t - 1] == 0x20) --t;
        text.assign((const char *) bytes.data() + 16, t);
        try {
            hdr = json::parse(text);
        } catch (...) {
            return false;
        }
        if (!hdr.is_object() || !hdr.contains("tensors")) return false;
        payload0 = 16 + H;
        return true;
    }

    const json & rec(const std::string & name) const { return hdr["tensors"][name]; }

    const uint8_t * part(const std::string & name, const std::string & pn, size_t * nbytes = NULL) const {
        const json & p = hdr["tensors"][name]["parts"][pn];
        uint64_t off = p[0].get<uint64_t>(), nb = p[1].get<uint64_t>();
        if (nbytes) *nbytes = (size_t) nb;
        return bytes.data() + payload0 + off;
    }
};

// ------------------------------------------------------------ section 6.8
struct VecItem {
    std::string name, code;
    int nvals = 256;
    std::vector<uint32_t> words;
    std::vector<int> q;
    long sum = -1;
    uint32_t check = 0;
    bool has_check = false, has_w = false;
    uint32_t unit_bits = 0;
    uint16_t srow = 0;
    std::vector<uint32_t> w;
};

static std::vector<VecItem> parse_vectors(const std::string & path) {
    std::vector<uint8_t> b = read_bytes(path);
    std::string s(b.begin(), b.end());
    size_t a = s.find("<!-- vectors:begin -->");
    size_t z = s.find("<!-- vectors:end -->");
    std::vector<VecItem> items;
    if (a == std::string::npos || z == std::string::npos) return items;
    s = s.substr(a, z - a);
    VecItem * cur = NULL;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t e = s.find('\n', pos);
        if (e == std::string::npos) e = s.size();
        std::string line = s.substr(pos, e - pos);
        pos = e + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty() || line[0] == '`' || line[0] == '<') continue;
        size_t sp = line.find(' ');
        std::string key = line.substr(0, sp);
        std::string rest = sp == std::string::npos ? "" : line.substr(sp + 1);
        if (key == "code") {
            items.push_back(VecItem());
            cur = &items.back();
            cur->name = rest;
            size_t p1 = rest.find(' ');
            cur->code = rest.substr(0, p1);
            cur->nvals = 256;
            if (p1 != std::string::npos) {
                size_t p2 = rest.find("ring ");
                if (p2 != std::string::npos) cur->nvals = atoi(rest.c_str() + p2 + 5);
            }
        } else if (!cur) {
            continue;
        } else if (key == "unit") {
            const char * c = strchr(rest.c_str(), ':');
            cur->unit_bits = parse_hex32(c ? c + 1 : rest.c_str());
        } else if (key == "srow") {
            cur->srow = (uint16_t) parse_hex32(rest.c_str());
        } else if (key == "words") {
            const char * p = rest.c_str();
            while (*p) {
                while (*p == ' ') ++p;
                if (!*p) break;
                cur->words.push_back(parse_hex32(p));
                while (*p && *p != ' ') ++p;
            }
        } else if (key == "q[0:64]" || key == "q[0:32]") {
            const char * p = rest.c_str();
            while (*p) {
                while (*p == ' ') ++p;
                if (!*p) break;
                cur->q.push_back(atoi(p));
                while (*p && *p != ' ') ++p;
            }
        } else if (key == "sum") {
            cur->sum = atol(rest.c_str());
        } else if (key == "check") {
            cur->check = parse_hex32(rest.c_str());
            cur->has_check = true;
        } else if (key == "w[0:8]") {
            const char * p = rest.c_str();
            while (*p) {
                while (*p == ' ') ++p;
                if (!*p) break;
                cur->w.push_back(parse_hex32(p));
                while (*p && *p != ' ') ++p;
            }
            cur->has_w = true;
        }
    }
    return items;
}

static int run_vectors(const std::string & path, bool seen[7]) {
    std::vector<VecItem> items = parse_vectors(path);
    if (items.empty()) {
        printf("FITQ_VECTORS: FAIL no vectors parsed from %s\n", path.c_str());
        return 1;
    }
    int bad = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const VecItem & it = items[i];
        const fitq_code_type * ct = fitq_code_type_by_name(it.code.c_str());
        if (!ct) { printf("FAIL %-22s unknown code %s\n", it.name.c_str(), it.code.c_str()); ++bad; continue; }
        for (int k = 0; k < 7; ++k) if (&FITQ_CODE_TYPES[k] == ct) seen[k] = true;
        std::vector<uint8_t> q((size_t) it.nvals);
        fitq_decode_ring(ct, it.words.data(), it.nvals, q.data());
        int fails = 0;
        size_t nq = it.q.size();
        for (size_t p = 0; p < nq; ++p) if ((int) q[p] != it.q[p]) { ++fails; break; }
        int64_t sum = 0;
        uint32_t chk = 0;
        for (int p = 0; p < it.nvals; ++p) {
            sum += q[p];
            chk += (uint32_t) (p + 1) * q[p];
        }
        if (it.sum >= 0 && sum != it.sum) ++fails;
        if (it.has_check && chk != it.check) ++fails;
        if (fitq_check_pad_bits(ct, it.words.data(), it.nvals) != 0) ++fails;
        if (it.has_w) {
            float unit;
            memcpy(&unit, &it.unit_bits, 4);
            float srow = fitq_f16_to_f32(it.srow);
            std::vector<float> w(8);
            fitq_q_to_weight(ct, q.data(), 8, unit, srow, w.data());
            for (int p = 0; p < 8 && p < (int) it.w.size(); ++p) {
                uint32_t got;
                memcpy(&got, &w[p], 4);
                if (got != it.w[p]) { ++fails; break; }
            }
        }
        ++g_checks;
        if (fails) { ++bad; ++g_fail; }
        printf("%-24s code=%-5s nvals=%3d q0=%3u sum=%ld %s\n", it.name.c_str(), it.code.c_str(),
               it.nvals, q[0], (long) sum, fails ? "DIFF" : "MATCH");
    }
    printf("FITQ_VECTORS: %s items=%zu differences=%d\n", bad ? "FAIL" : "PASS", items.size(), bad);
    return bad ? 1 : 0;
}

// ------------------------------------------------------------- golden file
static int g_seen_plain8 = 0, g_seen_signs = 0;

static bool rowwise_ok(const std::vector<float> & a, const std::vector<float> & ref,
                       int rows, int cols, double * margin_out) {
    if (a.size() != ref.size() || (size_t) rows * cols != ref.size()) return false;
    double worst = 0.0;
    for (int r = 0; r < rows; ++r) {
        double d = 0.0, m = 0.0;
        for (int j = 0; j < cols; ++j) {
            double av = a[(size_t) r * cols + j], rv = ref[(size_t) r * cols + j];
            if (!isfinite(av) || !isfinite(rv)) return false;
            double ad = fabs(av - rv);
            if (ad > d) d = ad;
            if (fabs(rv) > m) m = fabs(rv);
        }
        if (m == 0.0) { if (d > 0.0) return false; continue; }
        double mg = d / (ldexp(1.0, -22) * m);
        if (mg > worst) worst = mg;
    }
    *margin_out = worst;
    return worst <= 1.0;
}

static int check_tensor(const FitqFile & fq, const std::string & name, const json & e,
                        const std::string & file_key, bool seen[7]) {
    const json & rec = fq.rec(name);
    std::string kind = rec["kind"].get<std::string>();
    int bad = 0;
    const fitq_code_type * ct = NULL;
    std::vector<float> rotated, orig;
    std::vector<int> shape;
    for (auto & d : rec["shape"]) shape.push_back(d.get<int>());
    int rows = shape.size() == 2 ? shape[0] : 0;
    int cols = shape.size() == 2 ? shape[1] : 0;

    if (kind == "packed" || kind == "plain8") {
        float unit = 0.0f;
        std::vector<uint8_t> q((size_t) rows * cols);
        if (kind == "packed") {
            ct = fitq_code_type_by_name(rec["code"].get<std::string>().c_str());
            if (!ct) { printf("FAIL %s %s unknown code\n", file_key.c_str(), name.c_str()); return 1; }
            unit = (float) rec["unit"].get<double>();
            fitq_packed_to_q(ct, (const uint32_t *) fq.part(name, "streams"), rows, cols, q.data());
        } else {
            const uint8_t * u = fq.part(name, "u8");
            for (size_t i = 0; i < q.size(); ++i) q[i] = u[i];
        }
        const uint16_t * sr = (const uint16_t *) fq.part(name, "s_row");
        rotated.resize(q.size());
        for (int r = 0; r < rows; ++r) {
            float srow = fitq_f16_to_f32(sr[r]);
            if (kind == "packed") fitq_q_to_weight(ct, q.data() + (size_t) r * cols, cols, unit, srow, rotated.data() + (size_t) r * cols);
            else fitq_u8_to_weight(q.data() + (size_t) r * cols, cols, srow, rotated.data() + (size_t) r * cols);
        }
        int rot_in = rec["rot_in"].get<int>(), rot_out = rec["rot_out"].get<int>();
        orig = rotated;
        const uint8_t * si = NULL, * so = NULL;
        if (rot_in > 1) si = fq.part(rec["sign_in"].get<std::string>(), "bits");
        if (rot_out > 1) so = fq.part(name, "out_signs");
        fitq_unrotate(orig.data(), rows, cols, rot_in, si, rot_out, so);
        if (kind == "plain8") g_seen_plain8 = 1;
        for (int k = 0; k < 7; ++k) if (ct == &FITQ_CODE_TYPES[k]) seen[k] = true;
    } else if (kind == "int8row" || kind == "packedrow") {
        const uint16_t * sc = (const uint16_t *) fq.part(name, "scale");
        std::vector<uint8_t> q((size_t) rows * cols);
        const fitq_code_type * ct = NULL;
        float unit = 0.0f;
        if (kind == "packedrow") {
            ct = fitq_code_type_by_name(rec["code"].get<std::string>().c_str());
            if (!ct) { printf("FAIL %s %s unknown code\n", file_key.c_str(), name.c_str()); return 1; }
            unit = (float) rec["unit"].get<double>();
            fitq_packedrow_to_q(ct, (const uint32_t *) fq.part(name, "streams"), rows, cols, q.data());
            for (int k = 0; k < 7; ++k) if (ct == &FITQ_CODE_TYPES[k]) seen[k] = true;
        } else {
            const uint8_t * u = fq.part(name, "u8");
            for (size_t i = 0; i < q.size(); ++i) q[i] = u[i];
        }
        rotated.resize(q.size());
        for (int r = 0; r < rows; ++r) {
            float srow = fitq_f16_to_f32(sc[r]);
            if (kind == "packedrow") fitq_q_to_weight(ct, q.data() + (size_t) r * cols, cols, unit, srow, rotated.data() + (size_t) r * cols);
            else fitq_u8_to_weight(q.data() + (size_t) r * cols, cols, srow, rotated.data() + (size_t) r * cols);
        }
    } else if (kind == "signs") {
        g_seen_signs = 1;
        int n = rec["n"].get<int>();
        const uint8_t * bits = fq.part(name, "bits");
        std::vector<uint8_t> neg((size_t) n);
        for (int i = 0; i < n; ++i) neg[i] = (bits[i >> 3] >> (i & 7)) & 1;
        if (e.contains("n") && e["n"].get<int>() != n) { printf("FAIL %s %s n\n", file_key.c_str(), name.c_str()); ++bad; }
        if (e.contains("block") && e["block"].get<int>() != rec["block"].get<int>()) { printf("FAIL %s %s block\n", file_key.c_str(), name.c_str()); ++bad; }
        if (e.contains("neg_sha256") && e["neg_sha256"].get<std::string>() != sha_hex(neg.data(), neg.size())) {
            printf("FAIL %s %s neg_sha256\n", file_key.c_str(), name.c_str()); ++bad;
        }
        if (e.contains("first16_neg")) {
            std::vector<float> f;
            for (int i = 0; i < 16 && i < n; ++i) f.push_back((float) neg[i]);
            if (!json_f32_bits_equal(e["first16_neg"], f)) { printf("FAIL %s %s first16_neg\n", file_key.c_str(), name.c_str()); ++bad; }
        }
        ++g_checks;
        return bad;
    } else if (kind == "exact") {
        size_t nb = 0;
        const uint8_t * d = fq.part(name, "data", &nb);
        if (e.contains("dtype") && e["dtype"].get<std::string>() != rec["dtype"].get<std::string>()) {
            printf("FAIL %s %s dtype\n", file_key.c_str(), name.c_str()); ++bad;
        }
        if (e.contains("raw_sha256") && e["raw_sha256"].get<std::string>() != sha_hex(d, nb)) {
            printf("FAIL %s %s raw_sha256\n", file_key.c_str(), name.c_str()); ++bad;
        }
        ++g_checks;
        return bad;
    } else {
        printf("FAIL %s %s unknown kind %s\n", file_key.c_str(), name.c_str(), kind.c_str());
        return 1;
    }

    // Matrix / table expectations.
    if (e.contains("shape")) {
        std::vector<int> es;
        for (auto & d : e["shape"]) es.push_back(d.get<int>());
        if (es != shape) { printf("FAIL %s %s shape\n", file_key.c_str(), name.c_str()); ++bad; }
    }
    if (kind == "packed" || kind == "plain8") {
        std::string rsha = sha_hex(rotated.data(), rotated.size() * 4);
        if (e.contains("rotated_f32_sha256") && e["rotated_f32_sha256"].get<std::string>() != rsha) {
            printf("FAIL %s %s rotated_f32_sha256\n", file_key.c_str(), name.c_str()); ++bad;
        }
        if (e.contains("first16_rotated") && !json_f32_bits_equal(e["first16_rotated"], first_n(rotated, 16))) {
            printf("FAIL %s %s first16_rotated\n", file_key.c_str(), name.c_str()); ++bad;
        }
        if (e.contains("orig_f32_sha256") && e["orig_f32_sha256"].get<std::string>() != sha_hex(orig.data(), orig.size() * 4)) {
            // Section 7.4 rowwise fallback against orig_f32_b64.
            bool ok = false;
            double margin = 0.0;
            if (e.contains("orig_f32_b64")) {
                std::vector<uint8_t> raw = b64_decode(e["orig_f32_b64"].get<std::string>());
                std::vector<float> ref(raw.size() / 4);
                memcpy(ref.data(), raw.data(), ref.size() * 4);
                ok = rowwise_ok(orig, ref, rows, cols, &margin);
            }
            if (!ok) { printf("FAIL %s %s orig_f32_sha256 (rowwise margin %.3g)\n", file_key.c_str(), name.c_str(), margin); ++bad; }
            else printf("ok   %s %s: orig sha differs, rowwise margin %.3g (allowed, FORMAT.md 7.4)\n", file_key.c_str(), name.c_str(), margin);
        }
        if (e.contains("first16_orig") && !json_f32_bits_equal(e["first16_orig"], first_n(orig, 16))) {
            printf("FAIL %s %s first16_orig\n", file_key.c_str(), name.c_str()); ++bad;
        }
    } else {
        std::string vsha = sha_hex(rotated.data(), rotated.size() * 4);
        if (e.contains("code")) {
            std::string ec = e["code"].is_null() ? "" : e["code"].get<std::string>();
            std::string rc = rec.contains("code") ? rec["code"].get<std::string>() : "";
            if (ec != rc) { printf("FAIL %s %s code %s != %s\n", file_key.c_str(), name.c_str(), rc.c_str(), ec.c_str()); ++bad; }
        }
        if (e.contains("values_f32_sha256") && e["values_f32_sha256"].get<std::string>() != vsha) {
            printf("FAIL %s %s values_f32_sha256\n", file_key.c_str(), name.c_str()); ++bad;
        }
        if (e.contains("first16") && !json_f32_bits_equal(e["first16"], first_n(rotated, 16))) {
            printf("FAIL %s %s first16\n", file_key.c_str(), name.c_str()); ++bad;
        }
    }
    ++g_checks;
    return bad;
}

static int check_golden(const std::string & exp_path, const std::string & fitq_dir, bool seen[7]) {
    std::vector<uint8_t> b = read_bytes(exp_path);
    if (b.empty()) { printf("FITQ_CONFORMANCE: FAIL cannot read %s\n", exp_path.c_str()); return 1; }
    json g;
    try { g = json::parse(b.begin(), b.end()); } catch (...) { printf("FITQ_CONFORMANCE: FAIL bad json\n"); return 1; }
    if (!g.is_object() || g.value("format", "") != "fitq-golden/1" || !g["files"].is_object()) {
        printf("FITQ_CONFORMANCE: FAIL not fitq-golden/1\n");
        return 1;
    }
    int bad = 0;
    std::string base = fitq_dir.empty() ? exp_path.substr(0, exp_path.find_last_of('/') + 1) : fitq_dir;
    if (!base.empty() && base.back() != '/') base += '/';
    for (auto it = g["files"].begin(); it != g["files"].end(); ++it) {
        std::string key = it.key();
        const json & ent = it.value();
        FitqFile fq;
        if (!fq.open(base + key)) { printf("FAIL %s: cannot open/parse\n", key.c_str()); ++bad; ++g_fail; continue; }
        if (ent.contains("bytes") && ent["bytes"].get<uint64_t>() != fq.bytes.size()) {
            printf("FAIL %s: bytes %llu != %zu\n", key.c_str(), (unsigned long long) ent["bytes"].get<uint64_t>(), fq.bytes.size());
            ++bad;
        }
        if (ent.contains("file_sha256") && ent["file_sha256"].get<std::string>() != sha_hex(fq.bytes.data(), fq.bytes.size())) {
            printf("FAIL %s: file_sha256\n", key.c_str());
            ++bad;
        }
        int tbad = 0, nt = 0;
        for (auto ti = ent["tensors"].begin(); ti != ent["tensors"].end(); ++ti) {
            ++nt;
            if (!fq.hdr["tensors"].contains(ti.key())) {
                printf("FAIL %s %s: not in file\n", key.c_str(), ti.key().c_str());
                ++tbad;
                continue;
            }
            tbad += check_tensor(fq, ti.key(), ti.value(), key, seen);
        }
        if (tbad) ++bad;
        printf("%s %s: %d tensors checked, %d failing\n", tbad ? "FAIL" : "OK  ", key.c_str(), nt, tbad);
    }
    return bad;
}

int main(int argc, char ** argv) {
    std::string vectors_path, check_path, fitq_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--vectors" && i + 1 < argc) vectors_path = argv[++i];
        else if (a == "--check" && i + 1 < argc) check_path = argv[++i];
        else if (a == "--fitq-dir" && i + 1 < argc) fitq_dir = argv[++i];
        else { fprintf(stderr, "usage: %s --vectors FORMAT.md --check EXPECTED.json [--fitq-dir DIR]\n", argv[0]); return 2; }
    }
    bool seen[7] = {false, false, false, false, false, false, false};
    int bad = 0;
    if (!vectors_path.empty()) bad += run_vectors(vectors_path, seen);
    if (!check_path.empty()) bad += check_golden(check_path, fitq_dir, seen);
    if (vectors_path.empty() && check_path.empty()) { fprintf(stderr, "nothing to do\n"); return 2; }
    bool required = seen[0] && seen[1] && seen[2] && seen[3] && seen[4] && g_seen_plain8 && g_seen_signs;
    printf("FITQ_CONFORMANCE: %s checks=%ld t2=%d t2p5=%d t3=%d t3p5=%d t4=%d t5=%d t6=%d plain8=%d signs=%d differences=%d\n",
           (bad == 0 && required) ? "PASS" : "FAIL", g_checks,
           seen[0], seen[1], seen[2], seen[3], seen[4], seen[5], seen[6],
           g_seen_plain8, g_seen_signs, g_fail);
    return (bad == 0 && required) ? 0 : 1;
}