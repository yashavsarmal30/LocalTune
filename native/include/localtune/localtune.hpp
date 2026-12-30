// SPDX-License-Identifier: Apache-2.0
// Move-only C++17 RAII facade over the pure C ABI (<localtune/localtune.h>).
#ifndef LOCALTUNE_HPP
#define LOCALTUNE_HPP

#include "localtune/localtune.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace localtune {

class Error : public std::runtime_error {
public:
    Error(lt_status status, std::string message)
        : std::runtime_error(message.empty() ? lt_status_string(status) : std::move(message)),
          status_(status) {}

    lt_status status() const noexcept { return status_; }
    int exit_code() const noexcept { return lt_exit_code_for_status(status_); }

private:
    lt_status status_;
};

inline std::string last_error_copy() {
    size_t needed = lt_get_last_error(nullptr, 0);
    if (needed == 0) {
        return {};
    }
    std::string out(needed + 1, '\0');
    lt_get_last_error(&out[0], out.size());
    out.resize(needed);
    return out;
}

inline void throw_if_error(lt_status status) {
    if (status != LT_STATUS_OK) {
        throw Error(status, last_error_copy());
    }
}

inline uint32_t abi_version() noexcept { return lt_abi_version(); }
inline std::string version_string() { return lt_version_string(); }

inline lt_capabilities capabilities() {
    lt_capabilities caps{};
    caps.struct_size = sizeof(caps);
    caps.abi_version = LOCALTUNE_ABI_VERSION;
    throw_if_error(lt_get_capabilities(&caps));
    return caps;
}

class Session {
public:
    explicit Session(const lt_session_config* config = nullptr) {
        lt_session_config defaults = lt_session_default_config();
        lt_session* raw = nullptr;
        throw_if_error(lt_session_create(config ? config : &defaults, &raw));
        handle_ = raw;
    }

    ~Session() noexcept { close(); }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Session(Session&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Session& operator=(Session&& other) noexcept {
        if (this != &other) {
            close();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void close() noexcept {
        if (handle_ != nullptr) {
            lt_session_destroy(handle_);
            handle_ = nullptr;
        }
    }

    bool valid() const noexcept { return handle_ != nullptr; }
    lt_session* raw() noexcept { return handle_; }
    const lt_session* raw() const noexcept { return handle_; }

    lt_session_state state() const {
        lt_session_state st = LT_STATE_NEW;
        throw_if_error(lt_session_get_state(handle_, &st));
        return st;
    }

    lt_inspect_result inspect_model(const std::string& model_dir) {
        lt_inspect_result res{};
        res.struct_size = sizeof(res);
        res.abi_version = LOCALTUNE_ABI_VERSION;
        throw_if_error(lt_session_inspect_model(handle_, model_dir.c_str(), &res));
        return res;
    }

    std::string inspect_json(const std::string& model_dir) {
        size_t needed = 0;
        lt_status st = lt_session_inspect_json(handle_, model_dir.c_str(), nullptr, 0, &needed);
        if (st != LT_STATUS_BUFFER_TOO_SMALL && st != LT_STATUS_OK) {
            throw_if_error(st);
        }
        std::string buf(needed + 1, '\0');
        throw_if_error(lt_session_inspect_json(handle_, model_dir.c_str(), &buf[0], buf.size(), &needed));
        buf.resize(needed);
        return buf;
    }

    void plan(const lt_plan_config& cfg) {
        throw_if_error(lt_session_plan(handle_, &cfg));
    }

    void cancel() { throw_if_error(lt_session_cancel(handle_)); }
    void request_pause() { throw_if_error(lt_session_request_pause(handle_)); }
    bool is_cancelled() const noexcept { return lt_session_is_cancelled(handle_); }

    uint64_t overflow_count() const {
        uint64_t count = 0;
        throw_if_error(lt_session_overflow_count(handle_, &count));
        return count;
    }

    bool poll_event(lt_event& out_event) {
        out_event = {};
        out_event.struct_size = sizeof(out_event);
        out_event.abi_version = LOCALTUNE_ABI_VERSION;
        bool has_event = false;
        throw_if_error(lt_session_poll_event(handle_, &out_event, &has_event));
        return has_event;
    }

private:
    lt_session* handle_ = nullptr;
};

class Model {
public:
    static Model load_from_dir(const std::string& model_dir, const lt_model_params* params = nullptr) {
        lt_model_params defaults = lt_model_default_params();
        lt_model* raw = nullptr;
        throw_if_error(lt_model_load_from_dir(model_dir.c_str(), params ? params : &defaults, &raw));
        return Model(raw);
    }

    ~Model() noexcept { close(); }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Model& operator=(Model&& other) noexcept {
        if (this != &other) {
            close();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void close() noexcept {
        if (handle_ != nullptr) {
            lt_model_free(handle_);
            handle_ = nullptr;
        }
    }

    bool valid() const noexcept { return handle_ != nullptr; }
    lt_model_family family() const {
        lt_model_family fam = LT_MODEL_FAMILY_UNKNOWN;
        throw_if_error(lt_model_get_family(handle_, &fam));
        return fam;
    }
    void init_lora(const lt_lora_params* params = nullptr) {
        lt_lora_params defaults = lt_lora_default_params();
        throw_if_error(lt_model_init_lora(handle_, params ? params : &defaults));
    }
    size_t trainable_tensor_count() const {
        size_t count = 0;
        throw_if_error(lt_model_get_trainable_tensor_count(handle_, &count));
        return count;
    }

private:
    explicit Model(lt_model* raw) noexcept : handle_(raw) {}
    lt_model* handle_ = nullptr;
};

class Tokenizer {
public:
    static Tokenizer load_from_dir(const std::string& model_dir) {
        lt_tokenizer* raw = nullptr;
        throw_if_error(lt_tokenizer_load_from_dir(model_dir.c_str(), &raw));
        return Tokenizer(raw);
    }

    ~Tokenizer() noexcept { close(); }
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Tokenizer& operator=(Tokenizer&& other) noexcept {
        if (this != &other) {
            close();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void close() noexcept {
        if (handle_ != nullptr) {
            lt_tokenizer_free(handle_);
            handle_ = nullptr;
        }
    }

    bool valid() const noexcept { return handle_ != nullptr; }

    std::vector<int32_t> encode(const std::string& text, const lt_tokenizer_encode_params* params = nullptr) {
        lt_tokenizer_encode_params defaults = lt_tokenizer_encode_default_params();
        lt_string_view view{text.data(), text.size()};
        size_t needed = 0;
        lt_status st = lt_tokenizer_encode(handle_, view, params ? params : &defaults, nullptr, 0, &needed);
        if (st == LT_STATUS_OK && needed == 0) {
            return {};
        }
        if (st != LT_STATUS_BUFFER_TOO_SMALL && st != LT_STATUS_OK) {
            throw_if_error(st);
        }
        std::vector<int32_t> ids(needed);
        throw_if_error(lt_tokenizer_encode(handle_, view, params ? params : &defaults, ids.data(), ids.size(), &needed));
        ids.resize(needed);
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids, const lt_tokenizer_decode_params* params = nullptr) {
        lt_tokenizer_decode_params defaults = lt_tokenizer_decode_default_params();
        size_t needed = 0;
        lt_status st = lt_tokenizer_decode(handle_, ids.data(), ids.size(), params ? params : &defaults, nullptr, 0, &needed);
        if (st == LT_STATUS_OK && needed == 0) {
            return {};
        }
        if (st != LT_STATUS_BUFFER_TOO_SMALL && st != LT_STATUS_OK) {
            throw_if_error(st);
        }
        std::string out(needed + 1, '\0');
        throw_if_error(lt_tokenizer_decode(handle_, ids.data(), ids.size(), params ? params : &defaults, &out[0], out.size(), &needed));
        out.resize(needed);
        return out;
    }

private:
    explicit Tokenizer(lt_tokenizer* raw) noexcept : handle_(raw) {}
    lt_tokenizer* handle_ = nullptr;
};

}  // namespace localtune

#endif  // LOCALTUNE_HPP
