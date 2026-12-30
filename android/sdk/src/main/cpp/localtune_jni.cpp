/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified for LocalTune (2026): bridges dev.localtune.sdk.LocalTune strictly
 * to the pure C11 localtune.h ABI (lt_*), replaces raw pointers with an opaque
 * handle registry, enforces UTF-8/NUL/length/null checks, sanitizes error
 * strings, and prevents C++ exceptions from crossing JNI boundaries.
 */
#include <jni.h>

#include <localtune/localtune.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr jsize kMaxPathBytes = 4096;
constexpr size_t kMaxJsonBytes = 1024u * 1024u;
constexpr size_t kMaxTextBytes = 4u * 1024u * 1024u;
constexpr size_t kMaxTokens = 1024u * 1024u;
constexpr jsize kMaxTargetModules = 256;
constexpr jsize kMaxTargetModuleBytes = 128;
constexpr jsize kMaxSplitBytes = 128;
constexpr uint32_t kMaxEventQueue = 4096u;
constexpr uint32_t kMaxThreads = 16u;
constexpr jsize kCapabilityFlagCount = 8;
constexpr jsize kCapabilityMetaCount = 2;
constexpr jsize kInspectBoolCount = 9;
constexpr jsize kInspectLongCount = 10;
constexpr jsize kModelTypeBytes = 64;
constexpr jsize kEventIntCount = 4;
constexpr jsize kEventLongCount = 2;
constexpr jsize kEventMessageBytes = 160;
constexpr size_t kErrorBufferBytes = 512u;
constexpr size_t kMaxErrorOutputBytes = 240u;

struct SessionHandle {
    lt_session* session = nullptr;
    std::mutex asset_mutex;
    lt_model* model = nullptr;
    lt_tokenizer* tokenizer = nullptr;

    ~SessionHandle() {
        if (tokenizer != nullptr) {
            lt_tokenizer_free(tokenizer);
            tokenizer = nullptr;
        }
        if (model != nullptr) {
            lt_model_free(model);
            model = nullptr;
        }
        if (session != nullptr) {
            lt_session_destroy(session);
            session = nullptr;
        }
    }
};

// Opaque handle registry: Java never stores raw native pointers.
std::mutex g_registry_mutex;
std::unordered_map<jlong, std::shared_ptr<SessionHandle>> g_sessions;
jlong g_next_handle = 1;

class StringUtfCharsGuard {
public:
    StringUtfCharsGuard(JNIEnv* env, jstring value) noexcept
        : env_(env), value_(value) {
        if (env_ != nullptr && value_ != nullptr) {
            chars_ = env_->GetStringUTFChars(value_, nullptr);
        }
    }

    ~StringUtfCharsGuard() {
        if (env_ != nullptr && value_ != nullptr && chars_ != nullptr) {
            env_->ReleaseStringUTFChars(value_, chars_);
        }
    }

    StringUtfCharsGuard(const StringUtfCharsGuard&) = delete;
    StringUtfCharsGuard& operator=(const StringUtfCharsGuard&) = delete;

    const char* get() const noexcept { return chars_; }

private:
    JNIEnv* env_ = nullptr;
    jstring value_ = nullptr;
    const char* chars_ = nullptr;
};

void throw_java(JNIEnv* env, const char* class_name, const char* message) noexcept {
    if (env == nullptr || env->ExceptionCheck()) {
        return;
    }
    jclass clazz = env->FindClass(class_name);
    if (clazz == nullptr) {
        return;
    }
    env->ThrowNew(clazz, message != nullptr ? message : "Native LocalTune error");
    env->DeleteLocalRef(clazz);
}

bool contains_sensitive_path_chars(const std::string& text) noexcept {
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x20u || c == 0x7Fu) {
            return true;
        }
        if (c == '/' || c == '\\') {
            return true;
        }
        // Reject Windows drive-letter prefixes such as "C:".
        if (c == ':' && i >= 1) {
            const unsigned char prev = static_cast<unsigned char>(text[i - 1]);
            const bool is_alpha = (prev >= 'A' && prev <= 'Z') || (prev >= 'a' && prev <= 'z');
            if (is_alpha && (i == 1 || text[i - 2] == ' ' || text[i - 2] == '"' || text[i - 2] == '\'')) {
                return true;
            }
        }
    }
    return false;
}

std::string sanitize_error_text(const char* raw, size_t len) {
    if (raw == nullptr || len == 0) {
        return {};
    }
    const size_t clamped = std::min(len, kMaxErrorOutputBytes);
    std::string text(raw, strnlen(raw, clamped));
    if (text.empty()) {
        return {};
    }
    if (contains_sensitive_path_chars(text)) {
        return "native operation rejected (details redacted)";
    }
    return text;
}

std::string read_sanitized_last_error() {
    std::array<char, kErrorBufferBytes> buffer{};
    const size_t required = lt_get_last_error(buffer.data(), buffer.size());
    if (required == 0) {
        return {};
    }
    if (required >= buffer.size()) {
        return "native operation failed";
    }
    return sanitize_error_text(buffer.data(), required);
}

bool read_safe_jstring(JNIEnv* env, jstring value, jsize max_bytes, std::string& out) {
    out.clear();
    if (value == nullptr) {
        return false;
    }
    const jsize utf_len = env->GetStringUTFLength(value);
    if (env->ExceptionCheck() || utf_len <= 0 || utf_len > max_bytes) {
        return false;
    }
    StringUtfCharsGuard guard(env, value);
    const char* chars = guard.get();
    if (chars == nullptr) {
        return false;
    }
    const size_t len = static_cast<size_t>(utf_len);
    for (size_t i = 0; i < len; ++i) {
        const unsigned char b = static_cast<unsigned char>(chars[i]);
        if (b == 0u) {
            return false;
        }
        // Modified UTF-8 encodes embedded U+0000 as 0xC0 0x80.
        if (b == 0xC0u && i + 1u < len && static_cast<unsigned char>(chars[i + 1u]) == 0x80u) {
            return false;
        }
    }
    out.assign(chars, len);
    return true;
}

bool read_target_modules(
        JNIEnv* env,
        jobjectArray values,
        std::vector<std::string>& out_strings) {
    out_strings.clear();
    if (values == nullptr) {
        return true;
    }
    const jsize count = env->GetArrayLength(values);
    if (env->ExceptionCheck() || count < 0 || count > kMaxTargetModules) {
        return false;
    }
    out_strings.reserve(static_cast<size_t>(count));
    for (jsize i = 0; i < count; ++i) {
        jobject raw = env->GetObjectArrayElement(values, i);
        if (env->ExceptionCheck()) {
            return false;
        }
        auto item = static_cast<jstring>(raw);
        std::string module_name;
        const bool ok = item != nullptr && read_safe_jstring(env, item, kMaxTargetModuleBytes, module_name);
        if (item != nullptr) {
            env->DeleteLocalRef(item);
        }
        if (!ok || env->ExceptionCheck()) {
            out_strings.clear();
            return false;
        }
        out_strings.push_back(std::move(module_name));
    }
    return true;
}

bool check_array_min_len(JNIEnv* env, jarray array, jsize expected_len) noexcept {
    if (array == nullptr) {
        return false;
    }
    const jsize actual = env->GetArrayLength(array);
    return !env->ExceptionCheck() && actual >= expected_len;
}

std::shared_ptr<SessionHandle> lookup_session(jlong handle) {
    if (handle <= 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    const auto it = g_sessions.find(handle);
    if (it == g_sessions.end()) {
        return nullptr;
    }
    return it->second;
}

jlong register_session(std::shared_ptr<SessionHandle> session) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    if (g_next_handle <= 0 || g_next_handle == std::numeric_limits<jlong>::max()) {
        return 0;
    }
    const jlong id = g_next_handle++;
    g_sessions.emplace(id, std::move(session));
    return id;
}

void unregister_session(jlong handle) {
    std::shared_ptr<SessionHandle> removed;
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        const auto it = g_sessions.find(handle);
        if (it != g_sessions.end()) {
            removed = std::move(it->second);
            g_sessions.erase(it);
        }
    }
    // Destruction runs outside g_registry_mutex once all in-flight references drop.
    removed.reset();
}

void set_out_status(JNIEnv* env, jintArray out_status, lt_status status) noexcept {
    if (out_status == nullptr || env->ExceptionCheck()) {
        return;
    }
    if (!check_array_min_len(env, out_status, 1)) {
        return;
    }
    const jint code = static_cast<jint>(status);
    env->SetIntArrayRegion(out_status, 0, 1, &code);
}

jbyteArray make_byte_array(JNIEnv* env, const char* data, size_t size) {
    if (size > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        return nullptr;
    }
    jbyteArray out = env->NewByteArray(static_cast<jsize>(size));
    if (out == nullptr || env->ExceptionCheck()) {
        return nullptr;
    }
    if (size > 0 && data != nullptr) {
        env->SetByteArrayRegion(
                out,
                0,
                static_cast<jsize>(size),
                reinterpret_cast<const jbyte*>(data));
        if (env->ExceptionCheck()) {
            env->DeleteLocalRef(out);
            return nullptr;
        }
    }
    return out;
}

jintArray make_int_array(JNIEnv* env, const int32_t* data, size_t count) {
    if (count > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        return nullptr;
    }
    jintArray out = env->NewIntArray(static_cast<jsize>(count));
    if (out == nullptr || env->ExceptionCheck()) {
        return nullptr;
    }
    if (count > 0 && data != nullptr) {
        static_assert(sizeof(jint) == sizeof(int32_t), "jint must be 32-bit");
        env->SetIntArrayRegion(
                out,
                0,
                static_cast<jsize>(count),
                reinterpret_cast<const jint*>(data));
        if (env->ExceptionCheck()) {
            env->DeleteLocalRef(out);
            return nullptr;
        }
    }
    return out;
}

template <typename Body, typename Result>
Result jni_guard(JNIEnv* env, Body&& body, Result fallback) noexcept {
    try {
        return body();
    } catch (const std::invalid_argument&) {
        throw_java(env, "java/lang/IllegalArgumentException", "Invalid argument to LocalTune native call");
    } catch (const std::bad_alloc&) {
        throw_java(env, "java/lang/OutOfMemoryError", "Out of memory in LocalTune native runtime");
    } catch (const std::exception&) {
        throw_java(env, "java/lang/IllegalStateException", "LocalTune native operation failed");
    } catch (...) {
        throw_java(env, "java/lang/IllegalStateException", "Unknown LocalTune native error");
    }
    return fallback;
}

template <typename Body>
void jni_guard_void(JNIEnv* env, Body&& body) noexcept {
    try {
        body();
    } catch (const std::invalid_argument&) {
        throw_java(env, "java/lang/IllegalArgumentException", "Invalid argument to LocalTune native call");
    } catch (const std::bad_alloc&) {
        throw_java(env, "java/lang/OutOfMemoryError", "Out of memory in LocalTune native runtime");
    } catch (const std::exception&) {
        throw_java(env, "java/lang/IllegalStateException", "LocalTune native operation failed");
    } catch (...) {
        throw_java(env, "java/lang/IllegalStateException", "Unknown LocalTune native error");
    }
}

template <typename Fn>
jbyteArray call_json_api(JNIEnv* env, jintArray out_status, Fn&& fn) {
    size_t required = 0;
    lt_status status = fn(nullptr, 0, &required);
    if (status != LT_STATUS_BUFFER_TOO_SMALL && status != LT_STATUS_OK) {
        set_out_status(env, out_status, status);
        return nullptr;
    }
    if (required > kMaxJsonBytes) {
        set_out_status(env, out_status, LT_STATUS_BUDGET_REFUSED);
        return nullptr;
    }
    std::string buffer(required + 1u, '\0');
    size_t actual = 0;
    status = fn(buffer.data(), buffer.size(), &actual);
    if (status != LT_STATUS_OK) {
        set_out_status(env, out_status, status);
        return nullptr;
    }
    const size_t out_len = std::min(actual, required);
    jbyteArray result = make_byte_array(env, buffer.data(), out_len);
    set_out_status(env, out_status, result != nullptr ? LT_STATUS_OK : LT_STATUS_INTERNAL_ERROR);
    return result;
}

constexpr jboolean to_jbool(bool value) noexcept {
    return static_cast<jboolean>(value ? JNI_TRUE : JNI_FALSE);
}

bool valid_objective(jint code) noexcept {
    return code >= static_cast<jint>(LT_OBJECTIVE_UNKNOWN) &&
           code <= static_cast<jint>(LT_OBJECTIVE_KTO_LORA);
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeAbiVersion(JNIEnv* env, jclass) {
    return jni_guard(env, []() -> jint {
        return static_cast<jint>(lt_abi_version());
    }, static_cast<jint>(0));
}

JNIEXPORT jstring JNICALL
Java_dev_localtune_sdk_LocalTune_nativeVersionString(JNIEnv* env, jclass) {
    return jni_guard(env, [env]() -> jstring {
        const char* ver = lt_version_string();
        return env->NewStringUTF(ver != nullptr ? ver : "");
    }, static_cast<jstring>(nullptr));
}

JNIEXPORT jstring JNICALL
Java_dev_localtune_sdk_LocalTune_nativeStatusString(JNIEnv* env, jclass, jint status_code) {
    return jni_guard(env, [env, status_code]() -> jstring {
        const char* text = lt_status_string(static_cast<lt_status>(status_code));
        return env->NewStringUTF(text != nullptr ? text : "unknown");
    }, static_cast<jstring>(nullptr));
}

JNIEXPORT jstring JNICALL
Java_dev_localtune_sdk_LocalTune_nativeSessionStateString(JNIEnv* env, jclass, jint state_code) {
    return jni_guard(env, [env, state_code]() -> jstring {
        const char* text = lt_session_state_string(static_cast<lt_session_state>(state_code));
        return env->NewStringUTF(text != nullptr ? text : "unknown");
    }, static_cast<jstring>(nullptr));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeExitCodeForStatus(JNIEnv* env, jclass, jint status_code) {
    return jni_guard(env, [status_code]() -> jint {
        return static_cast<jint>(lt_exit_code_for_status(static_cast<lt_status>(status_code)));
    }, static_cast<jint>(5));
}

JNIEXPORT jstring JNICALL
Java_dev_localtune_sdk_LocalTune_nativeLastError(JNIEnv* env, jclass) {
    return jni_guard(env, [env]() -> jstring {
        const std::string sanitized = read_sanitized_last_error();
        return env->NewStringUTF(sanitized.c_str());
    }, static_cast<jstring>(nullptr));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeGetCapabilities(
        JNIEnv* env,
        jclass,
        jbooleanArray out_flags,
        jintArray out_meta) {
    return jni_guard(env, [env, out_flags, out_meta]() -> jint {
        if (!check_array_min_len(env, out_flags, kCapabilityFlagCount) ||
            !check_array_min_len(env, out_meta, kCapabilityMetaCount)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        lt_capabilities caps{};
        caps.struct_size = sizeof(caps);
        caps.abi_version = LOCALTUNE_ABI_VERSION;
        const lt_status status = lt_get_capabilities(&caps);
        if (status != LT_STATUS_OK) {
            return static_cast<jint>(status);
        }
        const std::array<jboolean, kCapabilityFlagCount> flags = {
            to_jbool(caps.has_inspect),
            to_jbool(caps.has_plan),
            to_jbool(caps.has_sft_lora),
            to_jbool(caps.has_dpo_lora),
            to_jbool(caps.has_kto_lora),
            to_jbool(caps.has_durable_resume),
            to_jbool(caps.has_blas),
            to_jbool(caps.has_autograd_engine)
        };
        const std::array<jint, kCapabilityMetaCount> meta = {
            static_cast<jint>(caps.struct_size),
            static_cast<jint>(caps.abi_version)
        };
        env->SetBooleanArrayRegion(out_flags, 0, kCapabilityFlagCount, flags.data());
        if (env->ExceptionCheck()) {
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        env->SetIntArrayRegion(out_meta, 0, kCapabilityMetaCount, meta.data());
        if (env->ExceptionCheck()) {
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        return static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeCreateSession(
        JNIEnv* env,
        jclass,
        jint max_event_queue,
        jint max_threads,
        jlongArray out_handle) {
    return jni_guard(env, [env, max_event_queue, max_threads, out_handle]() -> jint {
        if (!check_array_min_len(env, out_handle, 1)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        if (max_event_queue <= 0 || static_cast<uint32_t>(max_event_queue) > kMaxEventQueue ||
            max_threads <= 0 || static_cast<uint32_t>(max_threads) > kMaxThreads) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        lt_session_config cfg = lt_session_default_config();
        cfg.max_event_queue = static_cast<uint32_t>(max_event_queue);
        cfg.max_threads = static_cast<uint32_t>(max_threads);

        lt_session* raw_session = nullptr;
        const lt_status status = lt_session_create(&cfg, &raw_session);
        if (status != LT_STATUS_OK || raw_session == nullptr) {
            return static_cast<jint>(status == LT_STATUS_OK ? LT_STATUS_INTERNAL_ERROR : status);
        }
        auto holder = std::make_shared<SessionHandle>();
        holder->session = raw_session;
        const jlong id = register_session(std::move(holder));
        if (id <= 0) {
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        env->SetLongArrayRegion(out_handle, 0, 1, &id);
        if (env->ExceptionCheck()) {
            unregister_session(id);
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        return static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT void JNICALL
Java_dev_localtune_sdk_LocalTune_nativeCloseSession(JNIEnv* env, jclass, jlong handle) {
    jni_guard_void(env, [handle]() {
        if (handle > 0) {
            unregister_session(handle);
        }
    });
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeGetState(
        JNIEnv* env,
        jclass,
        jlong handle,
        jintArray out_state) {
    return jni_guard(env, [env, handle, out_state]() -> jint {
        if (!check_array_min_len(env, out_state, 1)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        lt_session_state state = LT_STATE_FAILED;
        const lt_status status = lt_session_get_state(session->session, &state);
        if (status != LT_STATUS_OK) {
            return static_cast<jint>(status);
        }
        const jint value = static_cast<jint>(state);
        env->SetIntArrayRegion(out_state, 0, 1, &value);
        return env->ExceptionCheck()
                ? static_cast<jint>(LT_STATUS_INTERNAL_ERROR)
                : static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeInspectModel(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring model_dir,
        jbooleanArray out_bools,
        jlongArray out_longs,
        jintArray out_family,
        jbyteArray out_model_type) {
    return jni_guard(env, [env, handle, model_dir, out_bools, out_longs, out_family, out_model_type]() -> jint {
        if (!check_array_min_len(env, out_bools, kInspectBoolCount) ||
            !check_array_min_len(env, out_longs, kInspectLongCount) ||
            !check_array_min_len(env, out_family, 1) ||
            !check_array_min_len(env, out_model_type, kModelTypeBytes)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        std::string dir;
        if (!read_safe_jstring(env, model_dir, kMaxPathBytes, dir)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }

        lt_inspect_result result{};
        result.struct_size = sizeof(result);
        result.abi_version = LOCALTUNE_ABI_VERSION;
        const lt_status status = lt_session_inspect_model(session->session, dir.c_str(), &result);
        if (status != LT_STATUS_OK) {
            return static_cast<jint>(status);
        }

        const std::array<jboolean, kInspectBoolCount> bools = {
            to_jbool(result.tie_word_embeddings),
            to_jbool(result.has_tokenizer_json),
            to_jbool(result.has_vocab_merges),
            to_jbool(result.has_sharded_index),
            to_jbool(result.has_single_safetensors),
            to_jbool(result.causal_lm_lora),
            to_jbool(result.streamed_attention),
            to_jbool(result.activation_checkpointing),
            to_jbool(result.frozen_parameter_offload)
        };
        const std::array<jlong, kInspectLongCount> longs = {
            static_cast<jlong>(result.hidden_size),
            static_cast<jlong>(result.num_hidden_layers),
            static_cast<jlong>(result.num_attention_heads),
            static_cast<jlong>(result.num_key_value_heads),
            static_cast<jlong>(result.vocab_size),
            static_cast<jlong>(result.max_position_embeddings),
            static_cast<jlong>(result.shard_count),
            static_cast<jlong>(result.tensor_count),
            static_cast<jlong>(result.total_tensor_bytes),
            static_cast<jlong>(result.estimated_fp32_bytes)
        };
        const jint family = static_cast<jint>(result.family);
        std::array<jbyte, kModelTypeBytes> model_type{};
        std::memcpy(model_type.data(), result.model_type, sizeof(result.model_type));
        model_type.back() = 0;

        env->SetBooleanArrayRegion(out_bools, 0, kInspectBoolCount, bools.data());
        if (env->ExceptionCheck()) {
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        env->SetLongArrayRegion(out_longs, 0, kInspectLongCount, longs.data());
        if (env->ExceptionCheck()) {
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        env->SetIntArrayRegion(out_family, 0, 1, &family);
        if (env->ExceptionCheck()) {
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        env->SetByteArrayRegion(out_model_type, 0, kModelTypeBytes, model_type.data());
        return env->ExceptionCheck()
                ? static_cast<jint>(LT_STATUS_INTERNAL_ERROR)
                : static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jbyteArray JNICALL
Java_dev_localtune_sdk_LocalTune_nativeInspectJson(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring model_dir,
        jintArray out_status) {
    return jni_guard(env, [env, handle, model_dir, out_status]() -> jbyteArray {
        std::string dir;
        if (!read_safe_jstring(env, model_dir, kMaxPathBytes, dir)) {
            set_out_status(env, out_status, LT_STATUS_INVALID_ARGUMENT);
            return nullptr;
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            set_out_status(env, out_status, LT_STATUS_INVALID_STATE);
            return nullptr;
        }
        return call_json_api(env, out_status, [&](char* buf, size_t cap, size_t* required) {
            return lt_session_inspect_json(session->session, dir.c_str(), buf, cap, required);
        });
    }, static_cast<jbyteArray>(nullptr));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativePlan(
        JNIEnv* env,
        jclass,
        jlong handle,
        jint objective,
        jlong max_memory_bytes,
        jint lora_rank,
        jfloat lora_alpha,
        jint sequence_length,
        jint batch_size,
        jint grad_accumulation_steps,
        jlong seed) {
    return jni_guard(env, [=]() -> jint {
        if (!valid_objective(objective) ||
            max_memory_bytes < 0 ||
            lora_rank <= 0 ||
            !std::isfinite(lora_alpha) || lora_alpha <= 0.0f ||
            sequence_length <= 0 ||
            batch_size <= 0 ||
            grad_accumulation_steps <= 0) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        lt_plan_config cfg = lt_plan_default_config();
        cfg.objective = static_cast<lt_objective>(objective);
        cfg.max_memory_bytes = static_cast<uint64_t>(max_memory_bytes);
        cfg.lora_rank = static_cast<int32_t>(lora_rank);
        cfg.lora_alpha = static_cast<float>(lora_alpha);
        cfg.sequence_length = static_cast<int32_t>(sequence_length);
        cfg.batch_size = static_cast<int32_t>(batch_size);
        cfg.grad_accumulation_steps = static_cast<int32_t>(grad_accumulation_steps);
        cfg.seed = static_cast<uint64_t>(seed);
        return static_cast<jint>(lt_session_plan(session->session, &cfg));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jbyteArray JNICALL
Java_dev_localtune_sdk_LocalTune_nativePlanJson(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring config_json,
        jintArray out_status) {
    return jni_guard(env, [env, handle, config_json, out_status]() -> jbyteArray {
        std::string json;
        if (!read_safe_jstring(env, config_json, static_cast<jsize>(kMaxJsonBytes), json)) {
            set_out_status(env, out_status, LT_STATUS_INVALID_ARGUMENT);
            return nullptr;
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            set_out_status(env, out_status, LT_STATUS_INVALID_STATE);
            return nullptr;
        }
        return call_json_api(env, out_status, [&](char* buf, size_t cap, size_t* required) {
            return lt_session_plan_json(session->session, json.c_str(), buf, cap, required);
        });
    }, static_cast<jbyteArray>(nullptr));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeStart(JNIEnv* env, jclass, jlong handle) {
    return jni_guard(env, [handle]() -> jint {
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_session_start(session->session));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeRequestPause(JNIEnv* env, jclass, jlong handle) {
    return jni_guard(env, [handle]() -> jint {
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_session_request_pause(session->session));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeCancel(JNIEnv* env, jclass, jlong handle) {
    return jni_guard(env, [handle]() -> jint {
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_session_cancel(session->session));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jboolean JNICALL
Java_dev_localtune_sdk_LocalTune_nativeIsCancelled(JNIEnv* env, jclass, jlong handle) {
    return jni_guard(env, [handle]() -> jboolean {
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return JNI_FALSE;
        }
        return lt_session_is_cancelled(session->session) ? JNI_TRUE : JNI_FALSE;
    }, JNI_FALSE);
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeResume(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring job_dir) {
    return jni_guard(env, [env, handle, job_dir]() -> jint {
        std::string dir;
        if (!read_safe_jstring(env, job_dir, kMaxPathBytes, dir)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_session_resume(session->session, dir.c_str()));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeEvaluate(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring job_dir,
        jstring split) {
    return jni_guard(env, [env, handle, job_dir, split]() -> jint {
        std::string dir;
        std::string split_name;
        if (!read_safe_jstring(env, job_dir, kMaxPathBytes, dir) ||
            !read_safe_jstring(env, split, kMaxSplitBytes, split_name)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_session_evaluate(session->session, dir.c_str(), split_name.c_str()));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeActivate(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring job_dir) {
    return jni_guard(env, [env, handle, job_dir]() -> jint {
        std::string dir;
        if (!read_safe_jstring(env, job_dir, kMaxPathBytes, dir)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_session_activate(session->session, dir.c_str()));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeRollback(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring job_dir) {
    return jni_guard(env, [env, handle, job_dir]() -> jint {
        std::string dir;
        if (!read_safe_jstring(env, job_dir, kMaxPathBytes, dir)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_session_rollback(session->session, dir.c_str()));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeDelete(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring job_dir,
        jboolean confirm_synthetic) {
    return jni_guard(env, [env, handle, job_dir, confirm_synthetic]() -> jint {
        std::string dir;
        if (!read_safe_jstring(env, job_dir, kMaxPathBytes, dir)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_session_delete(
                session->session,
                dir.c_str(),
                confirm_synthetic == JNI_TRUE));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativePollEvent(
        JNIEnv* env,
        jclass,
        jlong handle,
        jintArray out_ints,
        jlongArray out_longs,
        jbyteArray out_message) {
    return jni_guard(env, [env, handle, out_ints, out_longs, out_message]() -> jint {
        if (!check_array_min_len(env, out_ints, kEventIntCount) ||
            !check_array_min_len(env, out_longs, kEventLongCount) ||
            !check_array_min_len(env, out_message, kEventMessageBytes)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }

        lt_event event{};
        event.struct_size = sizeof(event);
        event.abi_version = LOCALTUNE_ABI_VERSION;
        bool has_event = false;
        const lt_status status = lt_session_poll_event(session->session, &event, &has_event);
        if (status != LT_STATUS_OK) {
            return static_cast<jint>(status);
        }

        const std::array<jint, kEventIntCount> ints = {
            has_event ? 1 : 0,
            static_cast<jint>(has_event ? event.kind : LT_EVENT_NONE),
            static_cast<jint>(has_event ? event.state : LT_STATE_NEW),
            static_cast<jint>(has_event ? event.status : LT_STATUS_OK)
        };
        const std::array<jlong, kEventLongCount> longs = {
            static_cast<jlong>(has_event ? event.sequence : 0u),
            static_cast<jlong>(has_event ? event.step : 0u)
        };
        std::array<jbyte, kEventMessageBytes> msg{};
        if (has_event) {
            const std::string sanitized = sanitize_error_text(event.message, sizeof(event.message));
            const size_t copy_len = std::min(sanitized.size(), static_cast<size_t>(kEventMessageBytes - 1));
            if (copy_len > 0) {
                std::memcpy(msg.data(), sanitized.data(), copy_len);
            }
        }

        env->SetIntArrayRegion(out_ints, 0, kEventIntCount, ints.data());
        if (env->ExceptionCheck()) {
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        env->SetLongArrayRegion(out_longs, 0, kEventLongCount, longs.data());
        if (env->ExceptionCheck()) {
            return static_cast<jint>(LT_STATUS_INTERNAL_ERROR);
        }
        env->SetByteArrayRegion(out_message, 0, kEventMessageBytes, msg.data());
        return env->ExceptionCheck()
                ? static_cast<jint>(LT_STATUS_INTERNAL_ERROR)
                : static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeOverflowCount(
        JNIEnv* env,
        jclass,
        jlong handle,
        jlongArray out_count) {
    return jni_guard(env, [env, handle, out_count]() -> jint {
        if (!check_array_min_len(env, out_count, 1)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session || session->session == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        uint64_t count = 0;
        const lt_status status = lt_session_overflow_count(session->session, &count);
        if (status != LT_STATUS_OK) {
            return static_cast<jint>(status);
        }
        const jlong out = static_cast<jlong>(count);
        env->SetLongArrayRegion(out_count, 0, 1, &out);
        return env->ExceptionCheck()
                ? static_cast<jint>(LT_STATUS_INTERNAL_ERROR)
                : static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeLoadModel(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring model_dir,
        jboolean load_weights,
        jboolean auto_promote_fp16,
        jboolean strict_shape_check) {
    return jni_guard(env, [=]() -> jint {
        std::string dir;
        if (!read_safe_jstring(env, model_dir, kMaxPathBytes, dir)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        lt_model_params params = lt_model_default_params();
        params.load_weights = (load_weights == JNI_TRUE);
        params.auto_promote_fp16 = (auto_promote_fp16 == JNI_TRUE);
        params.strict_shape_check = (strict_shape_check == JNI_TRUE);

        lt_model* loaded = nullptr;
        const lt_status status = lt_model_load_from_dir(dir.c_str(), &params, &loaded);
        if (status != LT_STATUS_OK || loaded == nullptr) {
            if (loaded != nullptr) {
                lt_model_free(loaded);
            }
            return static_cast<jint>(status == LT_STATUS_OK ? LT_STATUS_INTERNAL_ERROR : status);
        }

        lt_model* previous = nullptr;
        {
            std::lock_guard<std::mutex> lock(session->asset_mutex);
            previous = session->model;
            session->model = loaded;
        }
        if (previous != nullptr) {
            lt_model_free(previous);
        }
        return static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT void JNICALL
Java_dev_localtune_sdk_LocalTune_nativeUnloadModel(JNIEnv* env, jclass, jlong handle) {
    jni_guard_void(env, [handle]() {
        auto session = lookup_session(handle);
        if (!session) {
            return;
        }
        lt_model* previous = nullptr;
        {
            std::lock_guard<std::mutex> lock(session->asset_mutex);
            previous = session->model;
            session->model = nullptr;
        }
        if (previous != nullptr) {
            lt_model_free(previous);
        }
    });
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeModelGetFamily(
        JNIEnv* env,
        jclass,
        jlong handle,
        jintArray out_family) {
    return jni_guard(env, [env, handle, out_family]() -> jint {
        if (!check_array_min_len(env, out_family, 1)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        lt_model_family family = LT_MODEL_FAMILY_UNKNOWN;
        lt_status status = LT_STATUS_INVALID_STATE;
        {
            std::lock_guard<std::mutex> lock(session->asset_mutex);
            if (session->model != nullptr) {
                status = lt_model_get_family(session->model, &family);
            }
        }
        if (status != LT_STATUS_OK) {
            return static_cast<jint>(status);
        }
        const jint value = static_cast<jint>(family);
        env->SetIntArrayRegion(out_family, 0, 1, &value);
        return env->ExceptionCheck()
                ? static_cast<jint>(LT_STATUS_INTERNAL_ERROR)
                : static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeModelInitLora(
        JNIEnv* env,
        jclass,
        jlong handle,
        jint rank,
        jfloat alpha,
        jfloat dropout,
        jlong seed,
        jobjectArray target_modules) {
    return jni_guard(env, [=]() -> jint {
        if (rank <= 0 ||
            !std::isfinite(alpha) || alpha <= 0.0f ||
            !std::isfinite(dropout) || dropout < 0.0f || dropout >= 1.0f) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        std::vector<std::string> module_strings;
        if (!read_target_modules(env, target_modules, module_strings)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        std::vector<lt_string_view> module_views;
        module_views.reserve(module_strings.size());
        for (const std::string& name : module_strings) {
            module_views.push_back(lt_string_view{name.data(), name.size()});
        }
        auto session = lookup_session(handle);
        if (!session) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        lt_lora_params params = lt_lora_default_params();
        params.rank = static_cast<int32_t>(rank);
        params.alpha = static_cast<float>(alpha);
        params.dropout = static_cast<float>(dropout);
        params.seed = static_cast<uint64_t>(seed);
        params.target_modules = module_views.empty() ? nullptr : module_views.data();
        params.target_module_count = module_views.size();

        std::lock_guard<std::mutex> lock(session->asset_mutex);
        if (session->model == nullptr) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        return static_cast<jint>(lt_model_init_lora(session->model, &params));
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeModelGetTrainableTensorCount(
        JNIEnv* env,
        jclass,
        jlong handle,
        jlongArray out_count) {
    return jni_guard(env, [env, handle, out_count]() -> jint {
        if (!check_array_min_len(env, out_count, 1)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        size_t count = 0;
        lt_status status = LT_STATUS_INVALID_STATE;
        {
            std::lock_guard<std::mutex> lock(session->asset_mutex);
            if (session->model != nullptr) {
                status = lt_model_get_trainable_tensor_count(session->model, &count);
            }
        }
        if (status != LT_STATUS_OK) {
            return static_cast<jint>(status);
        }
        const jlong out = static_cast<jlong>(count);
        env->SetLongArrayRegion(out_count, 0, 1, &out);
        return env->ExceptionCheck()
                ? static_cast<jint>(LT_STATUS_INTERNAL_ERROR)
                : static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT jint JNICALL
Java_dev_localtune_sdk_LocalTune_nativeLoadTokenizer(
        JNIEnv* env,
        jclass,
        jlong handle,
        jstring model_dir) {
    return jni_guard(env, [env, handle, model_dir]() -> jint {
        std::string dir;
        if (!read_safe_jstring(env, model_dir, kMaxPathBytes, dir)) {
            return static_cast<jint>(LT_STATUS_INVALID_ARGUMENT);
        }
        auto session = lookup_session(handle);
        if (!session) {
            return static_cast<jint>(LT_STATUS_INVALID_STATE);
        }
        lt_tokenizer* loaded = nullptr;
        const lt_status status = lt_tokenizer_load_from_dir(dir.c_str(), &loaded);
        if (status != LT_STATUS_OK || loaded == nullptr) {
            if (loaded != nullptr) {
                lt_tokenizer_free(loaded);
            }
            return static_cast<jint>(status == LT_STATUS_OK ? LT_STATUS_INTERNAL_ERROR : status);
        }

        lt_tokenizer* previous = nullptr;
        {
            std::lock_guard<std::mutex> lock(session->asset_mutex);
            previous = session->tokenizer;
            session->tokenizer = loaded;
        }
        if (previous != nullptr) {
            lt_tokenizer_free(previous);
        }
        return static_cast<jint>(LT_STATUS_OK);
    }, static_cast<jint>(LT_STATUS_INTERNAL_ERROR));
}

JNIEXPORT void JNICALL
Java_dev_localtune_sdk_LocalTune_nativeUnloadTokenizer(JNIEnv* env, jclass, jlong handle) {
    jni_guard_void(env, [handle]() {
        auto session = lookup_session(handle);
        if (!session) {
            return;
        }
        lt_tokenizer* previous = nullptr;
        {
            std::lock_guard<std::mutex> lock(session->asset_mutex);
            previous = session->tokenizer;
            session->tokenizer = nullptr;
        }
        if (previous != nullptr) {
            lt_tokenizer_free(previous);
        }
    });
}

JNIEXPORT jintArray JNICALL
Java_dev_localtune_sdk_LocalTune_nativeTokenizerEncode(
        JNIEnv* env,
        jclass,
        jlong handle,
        jbyteArray text_utf8,
        jboolean add_special_tokens,
        jint max_length,
        jboolean truncation,
        jintArray out_status) {
    return jni_guard(env, [=]() -> jintArray {
        if (text_utf8 == nullptr || max_length < 0) {
            set_out_status(env, out_status, LT_STATUS_INVALID_ARGUMENT);
            return nullptr;
        }
        const jsize text_len = env->GetArrayLength(text_utf8);
        if (env->ExceptionCheck() || text_len < 0 || static_cast<size_t>(text_len) > kMaxTextBytes) {
            set_out_status(env, out_status, LT_STATUS_INVALID_ARGUMENT);
            return nullptr;
        }
        std::vector<char> bytes(static_cast<size_t>(text_len));
        if (text_len > 0) {
            env->GetByteArrayRegion(
                    text_utf8,
                    0,
                    text_len,
                    reinterpret_cast<jbyte*>(bytes.data()));
            if (env->ExceptionCheck()) {
                set_out_status(env, out_status, LT_STATUS_INTERNAL_ERROR);
                return nullptr;
            }
        }
        auto session = lookup_session(handle);
        if (!session) {
            set_out_status(env, out_status, LT_STATUS_INVALID_STATE);
            return nullptr;
        }

        lt_tokenizer_encode_params params = lt_tokenizer_encode_default_params();
        params.add_special_tokens = (add_special_tokens == JNI_TRUE);
        params.max_length = static_cast<int32_t>(max_length);
        params.truncation = (truncation == JNI_TRUE);
        const lt_string_view view{bytes.empty() ? nullptr : bytes.data(), bytes.size()};

        std::vector<int32_t> tokens;
        lt_status status = LT_STATUS_INTERNAL_ERROR;
        {
            std::lock_guard<std::mutex> lock(session->asset_mutex);
            if (session->tokenizer == nullptr) {
                set_out_status(env, out_status, LT_STATUS_INVALID_STATE);
                return nullptr;
            }
            size_t required = 0;
            status = lt_tokenizer_encode(session->tokenizer, view, &params, nullptr, 0, &required);
            if (status == LT_STATUS_OK && required == 0) {
                jintArray empty = make_int_array(env, nullptr, 0);
                set_out_status(env, out_status, empty != nullptr ? LT_STATUS_OK : LT_STATUS_INTERNAL_ERROR);
                return empty;
            }
            if (status != LT_STATUS_BUFFER_TOO_SMALL) {
                set_out_status(env, out_status, status);
                return nullptr;
            }
            if (required > kMaxTokens) {
                set_out_status(env, out_status, LT_STATUS_BUDGET_REFUSED);
                return nullptr;
            }
            tokens.resize(required);
            size_t actual = 0;
            status = lt_tokenizer_encode(
                    session->tokenizer,
                    view,
                    &params,
                    tokens.data(),
                    tokens.size(),
                    &actual);
            if (status != LT_STATUS_OK) {
                set_out_status(env, out_status, status);
                return nullptr;
            }
            tokens.resize(std::min(actual, required));
        }
        jintArray result = make_int_array(env, tokens.data(), tokens.size());
        set_out_status(env, out_status, result != nullptr ? LT_STATUS_OK : LT_STATUS_INTERNAL_ERROR);
        return result;
    }, static_cast<jintArray>(nullptr));
}

JNIEXPORT jbyteArray JNICALL
Java_dev_localtune_sdk_LocalTune_nativeTokenizerDecode(
        JNIEnv* env,
        jclass,
        jlong handle,
        jintArray tokens_array,
        jboolean skip_special_tokens,
        jintArray out_status) {
    return jni_guard(env, [=]() -> jbyteArray {
        if (tokens_array == nullptr) {
            set_out_status(env, out_status, LT_STATUS_INVALID_ARGUMENT);
            return nullptr;
        }
        const jsize token_len = env->GetArrayLength(tokens_array);
        if (env->ExceptionCheck() || token_len < 0 || static_cast<size_t>(token_len) > kMaxTokens) {
            set_out_status(env, out_status, LT_STATUS_INVALID_ARGUMENT);
            return nullptr;
        }
        static_assert(sizeof(jint) == sizeof(int32_t), "jint must be 32-bit");
        std::vector<int32_t> tokens(static_cast<size_t>(token_len));
        if (token_len > 0) {
            env->GetIntArrayRegion(
                    tokens_array,
                    0,
                    token_len,
                    reinterpret_cast<jint*>(tokens.data()));
            if (env->ExceptionCheck()) {
                set_out_status(env, out_status, LT_STATUS_INTERNAL_ERROR);
                return nullptr;
            }
        }
        auto session = lookup_session(handle);
        if (!session) {
            set_out_status(env, out_status, LT_STATUS_INVALID_STATE);
            return nullptr;
        }

        lt_tokenizer_decode_params params = lt_tokenizer_decode_default_params();
        params.skip_special_tokens = (skip_special_tokens == JNI_TRUE);

        std::string text;
        size_t out_len = 0;
        {
            std::lock_guard<std::mutex> lock(session->asset_mutex);
            if (session->tokenizer == nullptr) {
                set_out_status(env, out_status, LT_STATUS_INVALID_STATE);
                return nullptr;
            }
            size_t required = 0;
            lt_status status = lt_tokenizer_decode(
                    session->tokenizer,
                    tokens.empty() ? nullptr : tokens.data(),
                    tokens.size(),
                    &params,
                    nullptr,
                    0,
                    &required);
            if (status != LT_STATUS_BUFFER_TOO_SMALL && status != LT_STATUS_OK) {
                set_out_status(env, out_status, status);
                return nullptr;
            }
            if (required > kMaxTextBytes) {
                set_out_status(env, out_status, LT_STATUS_BUDGET_REFUSED);
                return nullptr;
            }
            text.assign(required + 1u, '\0');
            size_t actual = 0;
            status = lt_tokenizer_decode(
                    session->tokenizer,
                    tokens.empty() ? nullptr : tokens.data(),
                    tokens.size(),
                    &params,
                    text.data(),
                    text.size(),
                    &actual);
            if (status != LT_STATUS_OK) {
                set_out_status(env, out_status, status);
                return nullptr;
            }
            out_len = std::min(actual, required);
        }
        jbyteArray result = make_byte_array(env, text.data(), out_len);
        set_out_status(env, out_status, result != nullptr ? LT_STATUS_OK : LT_STATUS_INTERNAL_ERROR);
        return result;
    }, static_cast<jbyteArray>(nullptr));
}

}  // extern "C"
