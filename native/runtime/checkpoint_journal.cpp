// SPDX-License-Identifier: Apache-2.0
#include "checkpoint_journal.h"

#include "third_party/nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace localtune::runtime {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr uint32_t kBinaryMagic = 0x31544C4AU;  // "JLT1" LE
constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
constexpr size_t kMaxBlobBytes = 256u * 1024u * 1024u;

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
void append_i64(std::vector<uint8_t>& buf, int64_t v) {
    append_u64(buf, static_cast<uint64_t>(v));
}
void append_bytes(std::vector<uint8_t>& buf, const void* ptr, size_t n) {
    if (n == 0) return;
    const auto* p = static_cast<const uint8_t*>(ptr);
    buf.insert(buf.end(), p, p + n);
}

bool read_u32(const uint8_t* data, size_t size, size_t& pos, uint32_t& out) {
    if (size - pos < 4) return false;
    out = 0;
    for (int i = 0; i < 4; ++i) out |= static_cast<uint32_t>(data[pos++]) << (i * 8);
    return true;
}
bool read_u64(const uint8_t* data, size_t size, size_t& pos, uint64_t& out) {
    if (size - pos < 8) return false;
    out = 0;
    for (int i = 0; i < 8; ++i) out |= static_cast<uint64_t>(data[pos++]) << (i * 8);
    return true;
}
bool read_string(const uint8_t* data, size_t size, size_t& pos, std::string& out) {
    uint32_t len = 0;
    if (!read_u32(data, size, pos, len) || len > 4096u || size - pos < len) return false;
    out.assign(reinterpret_cast<const char*>(data + pos), len);
    pos += len;
    return true;
}

std::vector<uint8_t> serialize_state(const JournalGeneration& gen) {
    std::vector<uint8_t> buf;
    append_u32(buf, kBinaryMagic);
    append_u32(buf, static_cast<uint32_t>(gen.adapter_tensors.size()));
    for (const auto& t : gen.adapter_tensors) {
        append_u32(buf, static_cast<uint32_t>(t.name.size()));
        append_bytes(buf, t.name.data(), t.name.size());
        append_u32(buf, static_cast<uint32_t>(t.shape.size()));
        for (int64_t d : t.shape) append_i64(buf, d);
        append_u64(buf, static_cast<uint64_t>(t.data.size()));
        append_bytes(buf, t.data.data(), t.data.size() * sizeof(float));
    }
    append_u32(buf, static_cast<uint32_t>(gen.adam_slots.size()));
    for (const auto& s : gen.adam_slots) {
        append_u32(buf, static_cast<uint32_t>(s.name.size()));
        append_bytes(buf, s.name.data(), s.name.size());
        append_u64(buf, static_cast<uint64_t>(s.m.size()));
        append_bytes(buf, s.m.data(), s.m.size() * sizeof(float));
        append_u64(buf, static_cast<uint64_t>(s.v.size()));
        append_bytes(buf, s.v.data(), s.v.size() * sizeof(float));
    }
    append_u64(buf, static_cast<uint64_t>(gen.sampler_order.size()));
    for (size_t idx : gen.sampler_order) append_u64(buf, static_cast<uint64_t>(idx));
    return buf;
}

bool deserialize_state(const std::vector<uint8_t>& raw, JournalGeneration& gen) {
    size_t pos = 0;
    uint32_t magic = 0;
    if (!read_u32(raw.data(), raw.size(), pos, magic) || magic != kBinaryMagic) return false;

    uint32_t n_tensors = 0;
    if (!read_u32(raw.data(), raw.size(), pos, n_tensors) || n_tensors > 100000u) return false;
    gen.adapter_tensors.clear();
    gen.adapter_tensors.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; ++i) {
        TensorSnapshot t;
        uint32_t ndim = 0;
        if (!read_string(raw.data(), raw.size(), pos, t.name) ||
            !read_u32(raw.data(), raw.size(), pos, ndim) || ndim > 8u) return false;
        t.shape.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            uint64_t dv = 0;
            if (!read_u64(raw.data(), raw.size(), pos, dv)) return false;
            t.shape[d] = static_cast<int64_t>(dv);
        }
        uint64_t count = 0;
        if (!read_u64(raw.data(), raw.size(), pos, count) ||
            count > (raw.size() - pos) / sizeof(float)) return false;
        t.data.resize(static_cast<size_t>(count));
        if (count > 0) {
            std::memcpy(t.data.data(), raw.data() + pos, static_cast<size_t>(count) * sizeof(float));
            pos += static_cast<size_t>(count) * sizeof(float);
        }
        gen.adapter_tensors.push_back(std::move(t));
    }

    uint32_t n_slots = 0;
    if (!read_u32(raw.data(), raw.size(), pos, n_slots) || n_slots > 100000u) return false;
    gen.adam_slots.clear();
    gen.adam_slots.reserve(n_slots);
    for (uint32_t i = 0; i < n_slots; ++i) {
        AdamSlotSnapshot s;
        if (!read_string(raw.data(), raw.size(), pos, s.name)) return false;
        uint64_t mc = 0;
        if (!read_u64(raw.data(), raw.size(), pos, mc) ||
            mc > (raw.size() - pos) / sizeof(float)) return false;
        s.m.resize(static_cast<size_t>(mc));
        if (mc > 0) {
            std::memcpy(s.m.data(), raw.data() + pos, static_cast<size_t>(mc) * sizeof(float));
            pos += static_cast<size_t>(mc) * sizeof(float);
        }
        uint64_t vc = 0;
        if (!read_u64(raw.data(), raw.size(), pos, vc) ||
            vc > (raw.size() - pos) / sizeof(float) || vc != mc) return false;
        s.v.resize(static_cast<size_t>(vc));
        if (vc > 0) {
            std::memcpy(s.v.data(), raw.data() + pos, static_cast<size_t>(vc) * sizeof(float));
            pos += static_cast<size_t>(vc) * sizeof(float);
        }
        gen.adam_slots.push_back(std::move(s));
    }

    uint64_t n_order = 0;
    if (!read_u64(raw.data(), raw.size(), pos, n_order) ||
        n_order > (raw.size() - pos) / sizeof(uint64_t)) return false;
    gen.sampler_order.resize(static_cast<size_t>(n_order));
    for (uint64_t i = 0; i < n_order; ++i) {
        uint64_t v = 0;
        if (!read_u64(raw.data(), raw.size(), pos, v)) return false;
        gen.sampler_order[static_cast<size_t>(i)] = static_cast<size_t>(v);
    }
    return pos == raw.size();
}

bool read_bytes_bounded(const fs::path& path, size_t max_bytes, std::vector<uint8_t>& out) {
    std::error_code ec;
    const auto st = fs::symlink_status(path, ec);
    if (ec || st.type() != fs::file_type::regular) return false;
    const auto fsz = fs::file_size(path, ec);
    if (ec || fsz > max_bytes) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.resize(static_cast<size_t>(fsz));
    if (fsz > 0 && !in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(fsz))) {
        return false;
    }
    return true;
}

fs::path gen_dir_path(const std::string& job_dir, uint64_t gen) {
    return fs::path(job_dir) / ("gen-" + std::to_string(gen));
}

bool read_pointer_file(const fs::path& path, uint64_t& active_gen, uint64_t& prev_active_gen) {
    std::vector<uint8_t> raw;
    if (!read_bytes_bounded(path, 65536u, raw)) return false;
    const std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
    const Json doc = Json::parse(text, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) return false;
    if (!doc.contains("schema") || doc["schema"] != "localtune.current.v1") return false;
    if (!doc.contains("generation") || !doc["generation"].is_number_unsigned()) return false;
    active_gen = doc["generation"].get<uint64_t>();
    prev_active_gen = doc.contains("previous_active") && doc["previous_active"].is_number_unsigned()
                          ? doc["previous_active"].get<uint64_t>()
                          : 0ULL;
    return true;
}

bool write_pointer_file(const fs::path& path, uint64_t gen, uint64_t prev_active, std::string& err) {
    Json doc = {
        {"schema", "localtune.current.v1"},
        {"generation", gen},
        {"previous_active", prev_active},
    };
    const std::string text = doc.dump(2) + "\n";
    return atomic_write_file(path.string(),
                             reinterpret_cast<const uint8_t*>(text.data()),
                             text.size(),
                             err);
}

void sync_directory_best_effort(const fs::path& dir) {
#ifndef _WIN32
    int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void)::fsync(fd);
        (void)::close(fd);
    }
#else
    (void)dir;
#endif
}

JournalResult fail_res(int code, std::string msg) {
    return JournalResult{false, code, std::move(msg)};
}

}  // namespace

std::string sha256_hex(const uint8_t* data, size_t size) {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    std::vector<uint8_t> msg(data, data + size);
    const uint64_t bit_len = static_cast<uint64_t>(size) * 8ULL;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));

    for (size_t offset = 0; offset < msg.size(); offset += 64u) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[offset + i * 4]) << 24) |
                   (static_cast<uint32_t>(msg[offset + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(msg[offset + i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(msg[offset + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> ((7 - j) * 4)) & 0xFu];
        }
    }
    return out;
}

std::string sha256_hex(const std::string& text) {
    return sha256_hex(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

bool atomic_write_file(const std::string& path,
                       const uint8_t* data,
                       size_t size,
                       std::string& out_error) {
    const fs::path target(path);
    const fs::path tmp = fs::path(path + ".tmp");
    std::error_code ec;
    fs::create_directories(target.parent_path(), ec);
    if (ec) {
        out_error = "failed to create parent directory";
        return false;
    }
#ifdef _WIN32
    HANDLE h = CreateFileW(tmp.wstring().c_str(), GENERIC_WRITE, 0, nullptr,
                           CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        out_error = "failed to open temp file for atomic write";
        return false;
    }
    size_t written_total = 0;
    while (written_total < size) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(size - written_total, 64u * 1024u * 1024u));
        DWORD written = 0;
        if (!WriteFile(h, data + written_total, chunk, &written, nullptr) || written != chunk) {
            CloseHandle(h);
            fs::remove(tmp, ec);
            out_error = "failed writing temp file";
            return false;
        }
        written_total += written;
    }
    if (!FlushFileBuffers(h)) {
        CloseHandle(h);
        fs::remove(tmp, ec);
        out_error = "failed flushing temp file";
        return false;
    }
    CloseHandle(h);
    if (!MoveFileExW(tmp.wstring().c_str(), target.wstring().c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        fs::remove(tmp, ec);
        out_error = "atomic rename failed";
        return false;
    }
    return true;
#else
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        out_error = "failed to open temp file for atomic write";
        return false;
    }
    size_t written_total = 0;
    while (written_total < size) {
        ssize_t w = ::write(fd, data + written_total, size - written_total);
        if (w <= 0) {
            ::close(fd);
            fs::remove(tmp, ec);
            out_error = "failed writing temp file";
            return false;
        }
        written_total += static_cast<size_t>(w);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        fs::remove(tmp, ec);
        out_error = "failed syncing temp file";
        return false;
    }
    ::close(fd);
    if (::rename(tmp.c_str(), target.c_str()) != 0) {
        fs::remove(tmp, ec);
        out_error = "atomic rename failed";
        return false;
    }
    sync_directory_best_effort(target.parent_path());
    return true;
#endif
}

CheckpointJournal::CheckpointJournal(std::string job_dir) : job_dir_(std::move(job_dir)) {}

JournalResult CheckpointJournal::initialize_and_recover(uint64_t& out_orphans_removed) {
    out_orphans_removed = 0;
    if (job_dir_.empty()) return fail_res(1, "job directory must not be empty");
    std::error_code ec;
    fs::create_directories(job_dir_, ec);
    if (ec) return fail_res(6, "failed to create job directory");

    for (const auto& entry : fs::directory_iterator(job_dir_, ec)) {
        if (ec) break;
        const std::string name = entry.path().filename().string();
        if (name.size() > 8 && name.rfind(".staging") == name.size() - 8) {
            fs::remove_all(entry.path(), ec);
            if (!ec) ++out_orphans_removed;
            ec.clear();
        }
    }
    return JournalResult{true, 0, {}};
}

JournalResult CheckpointJournal::commit_generation(const JournalGeneration& gen, bool promote_active) {
    if (gen.generation == 0 || gen.schema != "localtune.journal.v1") {
        return fail_res(10, "invalid journal generation or schema version");
    }
    const fs::path final_dir = gen_dir_path(job_dir_, gen.generation);
    const fs::path staging_dir = fs::path(job_dir_) / ("gen-" + std::to_string(gen.generation) + ".staging");
    std::error_code ec;
    fs::remove_all(staging_dir, ec);
    ec.clear();
    fs::create_directories(staging_dir, ec);
    if (ec) return fail_res(6, "failed to create staging generation directory");

    const std::vector<uint8_t> state_blob = serialize_state(gen);
    const std::string state_sha = sha256_hex(state_blob.data(), state_blob.size());
    std::string io_err;
    if (!atomic_write_file((staging_dir / "state.bin").string(), state_blob.data(), state_blob.size(), io_err)) {
        fs::remove_all(staging_dir, ec);
        return fail_res(6, io_err);
    }

    Json manifest = {
        {"schema", gen.schema},
        {"generation", gen.generation},
        {"parent_generation", gen.parent_generation},
        {"model_fingerprint", gen.model_fingerprint},
        {"objective", gen.objective},
        {"lifecycle", (promote_active && gen.lifecycle != "paused") ? "active" : gen.lifecycle},
        {"global_step", gen.global_step},
        {"epoch", gen.epoch},
        {"sampler_cursor", gen.sampler_cursor},
        {"rng_seed", gen.rng_seed},
        {"adam_step", gen.adam_step},
        {"grad_accumulation_steps", gen.grad_accumulation_steps},
        {"has_eval_loss", gen.has_eval_loss},
        {"eval_loss", gen.eval_loss},
        {"state_bytes", state_blob.size()},
        {"state_sha256", state_sha},
    };
    const std::string manifest_text = manifest.dump(2) + "\n";
    if (!atomic_write_file((staging_dir / "manifest.json").string(),
                           reinterpret_cast<const uint8_t*>(manifest_text.data()),
                           manifest_text.size(),
                           io_err)) {
        fs::remove_all(staging_dir, ec);
        return fail_res(6, io_err);
    }

    if (fs::exists(final_dir, ec)) {
        fs::remove_all(staging_dir, ec);
        return fail_res(5, "generation directory already exists");
    }
    fs::rename(staging_dir, final_dir, ec);
    if (ec) {
        fs::remove_all(staging_dir, ec);
        return fail_res(6, "failed finalizing generation directory");
    }
    sync_directory_best_effort(job_dir_);

    // Re-read and verify before promoting CURRENT pointer.
    JournalGeneration verify_gen;
    auto vr = load_generation(gen.generation, verify_gen, gen.model_fingerprint);
    if (!vr.ok) return vr;

    // Only promote CURRENT automatically when explicitly requested (or if no active generation exists yet).
    if (promote_active || !has_current()) {
        const uint64_t prev_active = promote_active ? current_generation() : 0ULL;
        if (!write_pointer_file(fs::path(job_dir_) / "CURRENT", gen.generation, prev_active, io_err)) {
            return fail_res(6, io_err);
        }
    }
    return JournalResult{true, 0, {}};
}

JournalResult CheckpointJournal::load_current(JournalGeneration& out_gen,
                                              const std::string& expected_model_fingerprint) {
    uint64_t cur = 0, prev = 0;
    if (!read_pointer_file(fs::path(job_dir_) / "CURRENT", cur, prev)) {
        return fail_res(5, "missing or corrupt CURRENT pointer");
    }
    return load_generation(cur, out_gen, expected_model_fingerprint);
}

JournalResult CheckpointJournal::load_generation(uint64_t generation,
                                                 JournalGeneration& out_gen,
                                                 const std::string& expected_model_fingerprint) {
    const fs::path gdir = gen_dir_path(job_dir_, generation);
    std::vector<uint8_t> mraw;
    if (!read_bytes_bounded(gdir / "manifest.json", kMaxManifestBytes, mraw)) {
        return fail_res(5, "missing or unreadable generation manifest");
    }
    const Json m = Json::parse(std::string(reinterpret_cast<const char*>(mraw.data()), mraw.size()), nullptr, false);
    if (m.is_discarded() || !m.is_object()) {
        return fail_res(5, "corrupt generation manifest JSON");
    }
    if (!m.contains("schema") || m["schema"] != "localtune.journal.v1") {
        return fail_res(10, "incompatible journal manifest version");
    }
    if (!m.contains("state_bytes") || !m.contains("state_sha256") ||
        !m["state_bytes"].is_number_unsigned() || !m["state_sha256"].is_string()) {
        return fail_res(5, "manifest missing state integrity metadata");
    }
    const std::string fp = m.value("model_fingerprint", std::string());
    if (!expected_model_fingerprint.empty() && fp != expected_model_fingerprint) {
        return fail_res(5, "checkpoint model fingerprint mismatch");
    }

    std::vector<uint8_t> sraw;
    if (!read_bytes_bounded(gdir / "state.bin", kMaxBlobBytes, sraw)) {
        return fail_res(5, "missing or unreadable generation state blob");
    }
    if (sraw.size() != m["state_bytes"].get<uint64_t>()) {
        return fail_res(5, "generation state byte size mismatch");
    }
    if (sha256_hex(sraw.data(), sraw.size()) != m["state_sha256"].get<std::string>()) {
        return fail_res(5, "generation state checksum mismatch");
    }

    JournalGeneration parsed;
    parsed.schema = m["schema"].get<std::string>();
    parsed.generation = m.value("generation", generation);
    parsed.parent_generation = m.value("parent_generation", 0ULL);
    parsed.model_fingerprint = fp;
    parsed.objective = m.value("objective", std::string());
    parsed.lifecycle = m.value("lifecycle", std::string("candidate"));
    parsed.global_step = m.value("global_step", 0ULL);
    parsed.epoch = m.value("epoch", 0ULL);
    parsed.sampler_cursor = m.value("sampler_cursor", 0ULL);
    parsed.rng_seed = m.value("rng_seed", 42ULL);
    parsed.adam_step = m.value("adam_step", 0ULL);
    parsed.grad_accumulation_steps = m.value("grad_accumulation_steps", 1);
    parsed.has_eval_loss = m.value("has_eval_loss", false);
    parsed.eval_loss = m.value("eval_loss", 0.0);

    if (!deserialize_state(sraw, parsed)) {
        return fail_res(5, "corrupt generation binary state payload");
    }
    out_gen = std::move(parsed);
    return JournalResult{true, 0, {}};
}

JournalResult CheckpointJournal::activate_generation(uint64_t generation) {
    JournalGeneration g;
    auto lr = load_generation(generation, g);
    if (!lr.ok) return lr;
    const uint64_t cur = current_generation();
    const uint64_t prev_active = (cur == generation) ? previous_active_generation() : cur;
    std::string err;
    if (!write_pointer_file(fs::path(job_dir_) / "CURRENT", generation, prev_active, err)) {
        return fail_res(6, err);
    }
    return JournalResult{true, 0, {}};
}

JournalResult CheckpointJournal::rollback() {
    uint64_t cur = 0, prev = 0;
    if (!read_pointer_file(fs::path(job_dir_) / "CURRENT", cur, prev) || prev == 0) {
        return fail_res(5, "no previous active generation available for rollback");
    }
    JournalGeneration g;
    auto lr = load_generation(prev, g);
    if (!lr.ok) return lr;
    std::string err;
    if (!write_pointer_file(fs::path(job_dir_) / "CURRENT", prev, 0, err)) {
        return fail_res(6, err);
    }
    return JournalResult{true, 0, {}};
}

JournalResult CheckpointJournal::erase(bool confirmed) {
    if (!confirmed) {
        return fail_res(1, "erase requires explicit confirmation");
    }
    std::error_code ec;
    const auto st = fs::symlink_status(job_dir_, ec);
    if (ec || st.type() == fs::file_type::not_found) {
        return fail_res(5, "job directory does not exist");
    }
    if (st.type() == fs::file_type::symlink) {
        return fail_res(1, "refusing to erase symbolic link");
    }
    fs::remove_all(job_dir_, ec);
    if (ec) return fail_res(6, "failed erasing job directory");
    return JournalResult{true, 0, {}};
}

bool CheckpointJournal::has_current() const {
    uint64_t cur = 0, prev = 0;
    return read_pointer_file(fs::path(job_dir_) / "CURRENT", cur, prev);
}

uint64_t CheckpointJournal::current_generation() const {
    uint64_t cur = 0, prev = 0;
    return read_pointer_file(fs::path(job_dir_) / "CURRENT", cur, prev) ? cur : 0ULL;
}

uint64_t CheckpointJournal::previous_active_generation() const {
    uint64_t cur = 0, prev = 0;
    return read_pointer_file(fs::path(job_dir_) / "CURRENT", cur, prev) ? prev : 0ULL;
}

}  // namespace localtune::runtime
