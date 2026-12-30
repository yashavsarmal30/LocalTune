/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified for LocalTune (2026): rebranded to dev.localtune.sdk, redesigned
 * around the pure C11 localtune.h ABI (lt_*), hardened JNI boundaries, and
 * enforced single-session opaque handle lifecycle with pre-JNI validation.
 */
package dev.localtune.sdk;

import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Objects;

/**
 * Java-facing Android SDK for LocalTune.
 *
 * <p>Each instance owns a single closeable native session managed through a
 * process-wide opaque handle registry inside {@code localtune_jni}. Optional
 * model and tokenizer handles attached to this session are released
 * automatically when {@link #close()} is called.</p>
 *
 * <p>Model weights and datasets are supplied by the host application as local
 * files; they are never bundled in the AAR and no network operations exist in
 * this library. Native calls can block on I/O or compute; invoke them off the
 * main thread. {@link #cancel()} and {@link #isCancelled()} are safe to call
 * concurrently with other session operations.</p>
 */
public final class LocalTune implements AutoCloseable {
    static {
        System.loadLibrary("localtune_jni");
    }

    private static final int MAX_EVENT_QUEUE = 4096;
    private static final int MAX_THREADS = 16;
    private static final int MAX_PATH_CHARS = 4096;
    private static final int MAX_JSON_BYTES = 1024 * 1024;
    private static final int MAX_TEXT_BYTES = 4 * 1024 * 1024;
    private static final int MAX_TOKENS = 1024 * 1024;
    private static final int MAX_TARGET_MODULES = 256;
    private static final int INSPECT_BOOL_COUNT = 9;
    private static final int INSPECT_LONG_COUNT = 10;
    private static final int MODEL_TYPE_BYTES = 64;
    private static final int EVENT_MESSAGE_BYTES = 160;

    private final Object handleLock = new Object();
    private long nativeHandle;

    private LocalTune(long nativeHandle) {
        if (nativeHandle <= 0L) {
            throw new IllegalStateException("Native LocalTune session handle was not created");
        }
        this.nativeHandle = nativeHandle;
    }

    /** Returns the native C ABI version reported by {@code lt_abi_version()}. */
    public static int abiVersion() {
        return nativeAbiVersion();
    }

    /** Returns the native runtime version string reported by {@code lt_version_string()}. */
    public static String versionString() {
        String version = nativeVersionString();
        return version == null ? "" : version;
    }

    /** Returns the canonical name for a {@link Status} value. */
    public static String statusString(Status status) {
        Objects.requireNonNull(status, "status must not be null");
        String value = nativeStatusString(status.code);
        return value == null ? status.name().toLowerCase() : value;
    }

    /** Returns the canonical name for a {@link SessionState} value. */
    public static String sessionStateString(SessionState state) {
        Objects.requireNonNull(state, "state must not be null");
        String value = nativeSessionStateString(state.code);
        return value == null ? state.name().toLowerCase() : value;
    }

    /** Returns the CLI exit code corresponding to a {@link Status}. */
    public static int exitCodeForStatus(Status status) {
        Objects.requireNonNull(status, "status must not be null");
        return nativeExitCodeForStatus(status.code);
    }

    /**
     * Returns the sanitized thread-local native error message from the last
     * failing call on the current thread. Private filesystem paths are redacted.
     */
    public static String lastError() {
        String value = nativeLastError();
        return value == null ? "" : value;
    }

    /** Queries native build capabilities via {@code lt_get_capabilities()}. */
    public static Capabilities getCapabilities() {
        boolean[] flags = new boolean[8];
        int[] meta = new int[2];
        Status status = Status.fromCode(nativeGetCapabilities(flags, meta));
        requireOk(status, "getCapabilities");
        return new Capabilities(
                meta[0],
                meta[1],
                flags[0],
                flags[1],
                flags[2],
                flags[3],
                flags[4],
                flags[5],
                flags[6],
                flags[7]
        );
    }

    /** Opens a new session using {@link SessionConfig#defaults()}. */
    public static LocalTune open() {
        return open(SessionConfig.defaults());
    }

    /** Opens a new session configured with {@code config}. */
    public static LocalTune open(SessionConfig config) {
        Objects.requireNonNull(config, "config must not be null");
        long[] outHandle = new long[1];
        Status status = Status.fromCode(
                nativeCreateSession(config.maxEventQueue, config.maxThreads, outHandle)
        );
        requireOk(status, "open");
        return new LocalTune(outHandle[0]);
    }

    /** Returns the current session state. */
    public SessionState state() {
        int[] outState = new int[1];
        Status status = Status.fromCode(nativeGetState(requireOpenHandle(), outState));
        requireOk(status, "state");
        return SessionState.fromCode(outState[0]);
    }

    /** Inspects a local model directory via {@code lt_session_inspect_model()}. */
    public InspectResult inspectModel(String modelDir) {
        String validatedDir = requireSafeCString(modelDir, "modelDir", MAX_PATH_CHARS);
        boolean[] outBools = new boolean[INSPECT_BOOL_COUNT];
        long[] outLongs = new long[INSPECT_LONG_COUNT];
        int[] outFamily = new int[1];
        byte[] outModelType = new byte[MODEL_TYPE_BYTES];
        Status status = Status.fromCode(nativeInspectModel(
                requireOpenHandle(),
                validatedDir,
                outBools,
                outLongs,
                outFamily,
                outModelType
        ));
        requireOk(status, "inspectModel");
        return new InspectResult(
                ModelFamily.fromCode(outFamily[0]),
                outBools[0],
                outBools[1],
                outBools[2],
                outBools[3],
                outBools[4],
                outBools[5],
                outBools[6],
                outBools[7],
                outBools[8],
                outLongs[0],
                outLongs[1],
                outLongs[2],
                outLongs[3],
                outLongs[4],
                outLongs[5],
                outLongs[6],
                outLongs[7],
                outLongs[8],
                outLongs[9],
                decodeNullTerminatedUtf8(outModelType)
        );
    }

    /** Inspects a local model directory and returns the serialized JSON payload. */
    public String inspectModelJson(String modelDir) {
        String validatedDir = requireSafeCString(modelDir, "modelDir", MAX_PATH_CHARS);
        int[] outStatus = new int[1];
        byte[] utf8 = nativeInspectJson(requireOpenHandle(), validatedDir, outStatus);
        requireOk(Status.fromCode(outStatus[0]), "inspectModelJson");
        return utf8 == null ? "" : new String(utf8, StandardCharsets.UTF_8);
    }

    /**
     * Submits a structured plan configuration. Returns the native {@link Status}
     * directly so callers can handle expected refusals (such as
     * {@link Status#UNSUPPORTED} or {@link Status#BUDGET_REFUSED}) without
     * exceptions.
     */
    public Status plan(PlanConfig config) {
        Objects.requireNonNull(config, "config must not be null");
        return Status.fromCode(nativePlan(
                requireOpenHandle(),
                config.objective.code,
                config.maxMemoryBytes,
                config.loraRank,
                config.loraAlpha,
                config.sequenceLength,
                config.batchSize,
                config.gradAccumulationSteps,
                config.seed
        ));
    }

    /** Validates and applies a JSON plan configuration via {@code lt_session_plan_json()}. */
    public String planJson(String configJson) {
        String validated = requireSafeCString(configJson, "configJson", MAX_JSON_BYTES);
        if (validated.getBytes(StandardCharsets.UTF_8).length > MAX_JSON_BYTES) {
            throw new IllegalArgumentException("configJson exceeds UTF-8 byte limit");
        }
        int[] outStatus = new int[1];
        byte[] utf8 = nativePlanJson(requireOpenHandle(), validated, outStatus);
        requireOk(Status.fromCode(outStatus[0]), "planJson");
        return utf8 == null ? "" : new String(utf8, StandardCharsets.UTF_8);
    }

    /** Starts execution if enabled by native capabilities. */
    public Status start() {
        return Status.fromCode(nativeStart(requireOpenHandle()));
    }

    /** Requests a cooperative pause at the next safe checkpoint boundary. */
    public Status requestPause() {
        return Status.fromCode(nativeRequestPause(requireOpenHandle()));
    }

    /** Requests cancellation. Safe to call concurrently with blocking operations. */
    public Status cancel() {
        return Status.fromCode(nativeCancel(requireOpenHandle()));
    }

    /** Returns {@code true} if cancellation has been requested for this session. */
    public boolean isCancelled() {
        return nativeIsCancelled(requireOpenHandle());
    }

    /** Resumes a job from a local directory if supported by native capabilities. */
    public Status resume(String jobDir) {
        return Status.fromCode(nativeResume(
                requireOpenHandle(),
                requireSafeCString(jobDir, "jobDir", MAX_PATH_CHARS)
        ));
    }

    /** Evaluates a local job split if supported by native capabilities. */
    public Status evaluate(String jobDir, String split) {
        return Status.fromCode(nativeEvaluate(
                requireOpenHandle(),
                requireSafeCString(jobDir, "jobDir", MAX_PATH_CHARS),
                requireSafeCString(split, "split", 128)
        ));
    }

    /** Activates a candidate adapter from a local job directory if supported. */
    public Status activate(String jobDir) {
        return Status.fromCode(nativeActivate(
                requireOpenHandle(),
                requireSafeCString(jobDir, "jobDir", MAX_PATH_CHARS)
        ));
    }

    /** Rolls back an activated adapter from a local job directory if supported. */
    public Status rollback(String jobDir) {
        return Status.fromCode(nativeRollback(
                requireOpenHandle(),
                requireSafeCString(jobDir, "jobDir", MAX_PATH_CHARS)
        ));
    }

    /** Deletes a local job directory if supported by native capabilities. */
    public Status deleteJob(String jobDir, boolean confirmSynthetic) {
        return Status.fromCode(nativeDelete(
                requireOpenHandle(),
                requireSafeCString(jobDir, "jobDir", MAX_PATH_CHARS),
                confirmSynthetic
        ));
    }

    /**
     * Polls the next bounded session event, or returns {@code null} when the
     * event queue is empty.
     */
    public Event pollEvent() {
        int[] outInts = new int[4];
        long[] outLongs = new long[2];
        byte[] outMessage = new byte[EVENT_MESSAGE_BYTES];
        Status status = Status.fromCode(nativePollEvent(
                requireOpenHandle(),
                outInts,
                outLongs,
                outMessage
        ));
        requireOk(status, "pollEvent");
        if (outInts[0] == 0) {
            return null;
        }
        return new Event(
                EventKind.fromCode(outInts[1]),
                SessionState.fromCode(outInts[2]),
                Status.fromCode(outInts[3]),
                outLongs[0],
                outLongs[1],
                decodeNullTerminatedUtf8(outMessage)
        );
    }

    /** Returns the count of dropped non-terminal events due to queue saturation. */
    public long overflowCount() {
        long[] outCount = new long[1];
        Status status = Status.fromCode(nativeOverflowCount(requireOpenHandle(), outCount));
        requireOk(status, "overflowCount");
        return outCount[0];
    }

    /**
     * Loads a local model handle owned by this session. Any previously loaded
     * model on this session is replaced after the new model loads successfully.
     */
    public Status loadModel(String modelDir, ModelParams params) {
        String validatedDir = requireSafeCString(modelDir, "modelDir", MAX_PATH_CHARS);
        Objects.requireNonNull(params, "params must not be null");
        return Status.fromCode(nativeLoadModel(
                requireOpenHandle(),
                validatedDir,
                params.loadWeights,
                params.autoPromoteFp16,
                params.strictShapeCheck
        ));
    }

    /** Releases the attached model handle, if any. Idempotent. */
    public void unloadModel() {
        nativeUnloadModel(requireOpenHandle());
    }

    /** Returns the loaded model family. */
    public ModelFamily modelFamily() {
        int[] outFamily = new int[1];
        Status status = Status.fromCode(nativeModelGetFamily(requireOpenHandle(), outFamily));
        requireOk(status, "modelFamily");
        return ModelFamily.fromCode(outFamily[0]);
    }

    /** Initializes LoRA adapters on the currently loaded model. */
    public Status initLora(LoraParams params) {
        Objects.requireNonNull(params, "params must not be null");
        return Status.fromCode(nativeModelInitLora(
                requireOpenHandle(),
                params.rank,
                params.alpha,
                params.dropout,
                params.seed,
                params.targetModulesCopy()
        ));
    }

    /** Returns the number of trainable tensors on the currently loaded model. */
    public long trainableTensorCount() {
        long[] outCount = new long[1];
        Status status = Status.fromCode(
                nativeModelGetTrainableTensorCount(requireOpenHandle(), outCount)
        );
        requireOk(status, "trainableTensorCount");
        return outCount[0];
    }

    /** Loads a local tokenizer handle owned by this session. */
    public Status loadTokenizer(String modelDir) {
        String validatedDir = requireSafeCString(modelDir, "modelDir", MAX_PATH_CHARS);
        return Status.fromCode(nativeLoadTokenizer(requireOpenHandle(), validatedDir));
    }

    /** Releases the attached tokenizer handle, if any. Idempotent. */
    public void unloadTokenizer() {
        nativeUnloadTokenizer(requireOpenHandle());
    }

    /**
     * Encodes exact UTF-8 bytes of {@code text} using the attached tokenizer.
     * Supports supplementary Unicode code points and embedded NUL characters.
     */
    public int[] encode(String text, TokenizerEncodeParams params) {
        Objects.requireNonNull(text, "text must not be null");
        Objects.requireNonNull(params, "params must not be null");
        byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
        if (utf8.length > MAX_TEXT_BYTES) {
            throw new IllegalArgumentException("text exceeds UTF-8 byte limit");
        }
        int[] outStatus = new int[1];
        int[] tokens = nativeTokenizerEncode(
                requireOpenHandle(),
                utf8,
                params.addSpecialTokens,
                params.maxLength,
                params.truncation,
                outStatus
        );
        requireOk(Status.fromCode(outStatus[0]), "encode");
        return tokens == null ? new int[0] : tokens;
    }

    /** Decodes token IDs into exact UTF-8 text using the attached tokenizer. */
    public String decode(int[] tokens, TokenizerDecodeParams params) {
        Objects.requireNonNull(tokens, "tokens must not be null");
        Objects.requireNonNull(params, "params must not be null");
        if (tokens.length > MAX_TOKENS) {
            throw new IllegalArgumentException("tokens length exceeds limit");
        }
        int[] outStatus = new int[1];
        byte[] utf8 = nativeTokenizerDecode(
                requireOpenHandle(),
                Arrays.copyOf(tokens, tokens.length),
                params.skipSpecialTokens,
                outStatus
        );
        requireOk(Status.fromCode(outStatus[0]), "decode");
        return utf8 == null ? "" : new String(utf8, StandardCharsets.UTF_8);
    }

    /**
     * Closes this session and releases its native session, model, and tokenizer
     * handles. Safe to invoke multiple times; concurrent in-flight calls complete
     * cleanly before native destruction via registry reference counting.
     */
    @Override
    public void close() {
        final long handle;
        synchronized (handleLock) {
            handle = nativeHandle;
            nativeHandle = 0L;
        }
        if (handle > 0L) {
            nativeCloseSession(handle);
        }
    }

    private long requireOpenHandle() {
        synchronized (handleLock) {
            if (nativeHandle <= 0L) {
                throw new IllegalStateException("LocalTune session is closed");
            }
            return nativeHandle;
        }
    }

    private static void requireOk(Status status, String operation) {
        if (status != Status.OK) {
            String detail = lastError();
            String message = detail.isEmpty()
                    ? operation + " failed with status " + status
                    : operation + " failed (" + status + "): " + detail;
            throw new LocalTuneException(status, exitCodeForStatus(status), message);
        }
    }

    private static String requireSafeCString(String value, String name, int maxChars) {
        if (value == null || value.isEmpty()) {
            throw new IllegalArgumentException(name + " must not be null or empty");
        }
        if (value.length() > maxChars) {
            throw new IllegalArgumentException(name + " exceeds maximum length");
        }
        if (value.indexOf('\0') >= 0) {
            throw new IllegalArgumentException(name + " must not contain NUL characters");
        }
        return value;
    }

    private static String decodeNullTerminatedUtf8(byte[] buffer) {
        int end = 0;
        while (end < buffer.length && buffer[end] != 0) {
            end++;
        }
        return new String(buffer, 0, end, StandardCharsets.UTF_8);
    }

    private static native int nativeAbiVersion();
    private static native String nativeVersionString();
    private static native String nativeStatusString(int statusCode);
    private static native String nativeSessionStateString(int stateCode);
    private static native int nativeExitCodeForStatus(int statusCode);
    private static native String nativeLastError();
    private static native int nativeGetCapabilities(boolean[] outFlags, int[] outMeta);

    private static native int nativeCreateSession(
            int maxEventQueue,
            int maxThreads,
            long[] outHandle
    );
    private static native void nativeCloseSession(long handle);
    private static native int nativeGetState(long handle, int[] outState);
    private static native int nativeInspectModel(
            long handle,
            String modelDir,
            boolean[] outBools,
            long[] outLongs,
            int[] outFamily,
            byte[] outModelType
    );
    private static native byte[] nativeInspectJson(long handle, String modelDir, int[] outStatus);
    private static native int nativePlan(
            long handle,
            int objective,
            long maxMemoryBytes,
            int loraRank,
            float loraAlpha,
            int sequenceLength,
            int batchSize,
            int gradAccumulationSteps,
            long seed
    );
    private static native byte[] nativePlanJson(long handle, String configJson, int[] outStatus);
    private static native int nativeStart(long handle);
    private static native int nativeRequestPause(long handle);
    private static native int nativeCancel(long handle);
    private static native boolean nativeIsCancelled(long handle);
    private static native int nativeResume(long handle, String jobDir);
    private static native int nativeEvaluate(long handle, String jobDir, String split);
    private static native int nativeActivate(long handle, String jobDir);
    private static native int nativeRollback(long handle, String jobDir);
    private static native int nativeDelete(long handle, String jobDir, boolean confirmSynthetic);
    private static native int nativePollEvent(
            long handle,
            int[] outInts,
            long[] outLongs,
            byte[] outMessage
    );
    private static native int nativeOverflowCount(long handle, long[] outCount);

    private static native int nativeLoadModel(
            long handle,
            String modelDir,
            boolean loadWeights,
            boolean autoPromoteFp16,
            boolean strictShapeCheck
    );
    private static native void nativeUnloadModel(long handle);
    private static native int nativeModelGetFamily(long handle, int[] outFamily);
    private static native int nativeModelInitLora(
            long handle,
            int rank,
            float alpha,
            float dropout,
            long seed,
            String[] targetModules
    );
    private static native int nativeModelGetTrainableTensorCount(long handle, long[] outCount);

    private static native int nativeLoadTokenizer(long handle, String modelDir);
    private static native void nativeUnloadTokenizer(long handle);
    private static native int[] nativeTokenizerEncode(
            long handle,
            byte[] textUtf8,
            boolean addSpecialTokens,
            int maxLength,
            boolean truncation,
            int[] outStatus
    );
    private static native byte[] nativeTokenizerDecode(
            long handle,
            int[] tokens,
            boolean skipSpecialTokens,
            int[] outStatus
    );

    /** Mirrors {@code lt_status} from {@code localtune.h}. */
    public enum Status {
        OK(0),
        INVALID_ARGUMENT(1),
        INVALID_STATE(2),
        UNSUPPORTED(3),
        BUDGET_REFUSED(4),
        DATA_ERROR(5),
        IO_ERROR(6),
        NUMERIC_ERROR(7),
        BUFFER_TOO_SMALL(8),
        CANCELLED(9),
        VERSION_MISMATCH(10),
        INTERNAL_ERROR(11);

        public final int code;

        Status(int code) {
            this.code = code;
        }

        public static Status fromCode(int code) {
            for (Status value : values()) {
                if (value.code == code) {
                    return value;
                }
            }
            return INTERNAL_ERROR;
        }
    }

    /** Mirrors {@code lt_session_state} from {@code localtune.h}. */
    public enum SessionState {
        NEW(0),
        INSPECTED(1),
        PLANNED(2),
        RUNNING(3),
        PAUSING(4),
        PAUSED(5),
        EVALUATING(6),
        CANDIDATE(7),
        ACTIVE(8),
        CANCELLED(9),
        FAILED(10);

        public final int code;

        SessionState(int code) {
            this.code = code;
        }

        public static SessionState fromCode(int code) {
            for (SessionState value : values()) {
                if (value.code == code) {
                    return value;
                }
            }
            return FAILED;
        }
    }

    /** Mirrors {@code lt_model_family} from {@code localtune.h}. */
    public enum ModelFamily {
        UNKNOWN(0),
        GPT2(1),
        GEMMA(2),
        QWEN(3),
        LLAMA(4);

        public final int code;

        ModelFamily(int code) {
            this.code = code;
        }

        public static ModelFamily fromCode(int code) {
            for (ModelFamily value : values()) {
                if (value.code == code) {
                    return value;
                }
            }
            return UNKNOWN;
        }
    }

    /** Mirrors {@code lt_objective} from {@code localtune.h}. */
    public enum Objective {
        UNKNOWN(0),
        SFT_LORA(1),
        DPO_LORA(2),
        KTO_LORA(3);

        public final int code;

        Objective(int code) {
            this.code = code;
        }

        public static Objective fromCode(int code) {
            for (Objective value : values()) {
                if (value.code == code) {
                    return value;
                }
            }
            return UNKNOWN;
        }
    }

    /** Mirrors {@code lt_event_kind} from {@code localtune.h}. */
    public enum EventKind {
        NONE(0),
        STATE_CHANGE(1),
        PROGRESS(2),
        WARNING(3),
        TERMINAL(4);

        public final int code;

        EventKind(int code) {
            this.code = code;
        }

        public static EventKind fromCode(int code) {
            for (EventKind value : values()) {
                if (value.code == code) {
                    return value;
                }
            }
            return NONE;
        }
    }

    /** Typed runtime exception thrown when a value-returning call receives non-OK status. */
    public static final class LocalTuneException extends RuntimeException {
        private static final long serialVersionUID = 1L;

        public final Status status;
        public final int exitCode;

        public LocalTuneException(Status status, int exitCode, String message) {
            super(message);
            this.status = status;
            this.exitCode = exitCode;
        }
    }

    /** Mirrors {@code lt_capabilities} from {@code localtune.h}. */
    public static final class Capabilities {
        public final int structSize;
        public final int abiVersion;
        public final boolean hasInspect;
        public final boolean hasPlan;
        public final boolean hasSftLora;
        public final boolean hasDpoLora;
        public final boolean hasKtoLora;
        public final boolean hasDurableResume;
        public final boolean hasBlas;
        public final boolean hasAutogradEngine;

        Capabilities(
                int structSize,
                int abiVersion,
                boolean hasInspect,
                boolean hasPlan,
                boolean hasSftLora,
                boolean hasDpoLora,
                boolean hasKtoLora,
                boolean hasDurableResume,
                boolean hasBlas,
                boolean hasAutogradEngine
        ) {
            this.structSize = structSize;
            this.abiVersion = abiVersion;
            this.hasInspect = hasInspect;
            this.hasPlan = hasPlan;
            this.hasSftLora = hasSftLora;
            this.hasDpoLora = hasDpoLora;
            this.hasKtoLora = hasKtoLora;
            this.hasDurableResume = hasDurableResume;
            this.hasBlas = hasBlas;
            this.hasAutogradEngine = hasAutogradEngine;
        }
    }

    /** Mirrors {@code lt_session_config} from {@code localtune.h}. */
    public static final class SessionConfig {
        public final int maxEventQueue;
        public final int maxThreads;

        public SessionConfig(int maxEventQueue, int maxThreads) {
            if (maxEventQueue <= 0 || maxEventQueue > MAX_EVENT_QUEUE) {
                throw new IllegalArgumentException(
                        "maxEventQueue must be in [1, " + MAX_EVENT_QUEUE + "]"
                );
            }
            if (maxThreads <= 0 || maxThreads > MAX_THREADS) {
                throw new IllegalArgumentException(
                        "maxThreads must be in [1, " + MAX_THREADS + "]"
                );
            }
            this.maxEventQueue = maxEventQueue;
            this.maxThreads = maxThreads;
        }

        public static SessionConfig defaults() {
            return new SessionConfig(64, 1);
        }
    }

    /** Mirrors {@code lt_inspect_result} from {@code localtune.h}. */
    public static final class InspectResult {
        public final ModelFamily family;
        public final boolean tieWordEmbeddings;
        public final boolean hasTokenizerJson;
        public final boolean hasVocabMerges;
        public final boolean hasShardedIndex;
        public final boolean hasSingleSafetensors;
        public final boolean causalLmLora;
        public final boolean streamedAttention;
        public final boolean activationCheckpointing;
        public final boolean frozenParameterOffload;
        public final long hiddenSize;
        public final long numHiddenLayers;
        public final long numAttentionHeads;
        public final long numKeyValueHeads;
        public final long vocabSize;
        public final long maxPositionEmbeddings;
        public final long shardCount;
        public final long tensorCount;
        public final long totalTensorBytes;
        public final long estimatedFp32Bytes;
        public final String modelType;

        InspectResult(
                ModelFamily family,
                boolean tieWordEmbeddings,
                boolean hasTokenizerJson,
                boolean hasVocabMerges,
                boolean hasShardedIndex,
                boolean hasSingleSafetensors,
                boolean causalLmLora,
                boolean streamedAttention,
                boolean activationCheckpointing,
                boolean frozenParameterOffload,
                long hiddenSize,
                long numHiddenLayers,
                long numAttentionHeads,
                long numKeyValueHeads,
                long vocabSize,
                long maxPositionEmbeddings,
                long shardCount,
                long tensorCount,
                long totalTensorBytes,
                long estimatedFp32Bytes,
                String modelType
        ) {
            this.family = family;
            this.tieWordEmbeddings = tieWordEmbeddings;
            this.hasTokenizerJson = hasTokenizerJson;
            this.hasVocabMerges = hasVocabMerges;
            this.hasShardedIndex = hasShardedIndex;
            this.hasSingleSafetensors = hasSingleSafetensors;
            this.causalLmLora = causalLmLora;
            this.streamedAttention = streamedAttention;
            this.activationCheckpointing = activationCheckpointing;
            this.frozenParameterOffload = frozenParameterOffload;
            this.hiddenSize = hiddenSize;
            this.numHiddenLayers = numHiddenLayers;
            this.numAttentionHeads = numAttentionHeads;
            this.numKeyValueHeads = numKeyValueHeads;
            this.vocabSize = vocabSize;
            this.maxPositionEmbeddings = maxPositionEmbeddings;
            this.shardCount = shardCount;
            this.tensorCount = tensorCount;
            this.totalTensorBytes = totalTensorBytes;
            this.estimatedFp32Bytes = estimatedFp32Bytes;
            this.modelType = modelType == null ? "" : modelType;
        }
    }

    /** Mirrors {@code lt_plan_config} from {@code localtune.h}. */
    public static final class PlanConfig {
        public final Objective objective;
        public final long maxMemoryBytes;
        public final int loraRank;
        public final float loraAlpha;
        public final int sequenceLength;
        public final int batchSize;
        public final int gradAccumulationSteps;
        public final long seed;

        public PlanConfig(
                Objective objective,
                long maxMemoryBytes,
                int loraRank,
                float loraAlpha,
                int sequenceLength,
                int batchSize,
                int gradAccumulationSteps,
                long seed
        ) {
            Objects.requireNonNull(objective, "objective must not be null");
            if (maxMemoryBytes < 0L) {
                throw new IllegalArgumentException("maxMemoryBytes must be non-negative");
            }
            if (loraRank <= 0) {
                throw new IllegalArgumentException("loraRank must be positive");
            }
            if (!Float.isFinite(loraAlpha) || loraAlpha <= 0.0f) {
                throw new IllegalArgumentException("loraAlpha must be finite and positive");
            }
            if (sequenceLength <= 0) {
                throw new IllegalArgumentException("sequenceLength must be positive");
            }
            if (batchSize <= 0) {
                throw new IllegalArgumentException("batchSize must be positive");
            }
            if (gradAccumulationSteps <= 0) {
                throw new IllegalArgumentException("gradAccumulationSteps must be positive");
            }
            this.objective = objective;
            this.maxMemoryBytes = maxMemoryBytes;
            this.loraRank = loraRank;
            this.loraAlpha = loraAlpha;
            this.sequenceLength = sequenceLength;
            this.batchSize = batchSize;
            this.gradAccumulationSteps = gradAccumulationSteps;
            this.seed = seed;
        }

        public static PlanConfig defaults() {
            return new PlanConfig(Objective.SFT_LORA, 0L, 4, 8.0f, 32, 1, 1, 42L);
        }
    }

    /** Mirrors {@code lt_event} from {@code localtune.h}. */
    public static final class Event {
        public final EventKind kind;
        public final SessionState state;
        public final Status status;
        public final long sequence;
        public final long step;
        public final String message;

        Event(
                EventKind kind,
                SessionState state,
                Status status,
                long sequence,
                long step,
                String message
        ) {
            this.kind = kind;
            this.state = state;
            this.status = status;
            this.sequence = sequence;
            this.step = step;
            this.message = message == null ? "" : message;
        }
    }

    /** Mirrors {@code lt_model_params} from {@code localtune.h}. */
    public static final class ModelParams {
        public final boolean loadWeights;
        public final boolean autoPromoteFp16;
        public final boolean strictShapeCheck;

        public ModelParams(
                boolean loadWeights,
                boolean autoPromoteFp16,
                boolean strictShapeCheck
        ) {
            this.loadWeights = loadWeights;
            this.autoPromoteFp16 = autoPromoteFp16;
            this.strictShapeCheck = strictShapeCheck;
        }

        public static ModelParams defaults() {
            return new ModelParams(true, true, true);
        }
    }

    /** Mirrors {@code lt_lora_params} from {@code localtune.h}. */
    public static final class LoraParams {
        public final int rank;
        public final float alpha;
        public final float dropout;
        public final long seed;
        private final String[] targetModules;

        public LoraParams(int rank, float alpha, float dropout, long seed, String[] targetModules) {
            if (rank <= 0) {
                throw new IllegalArgumentException("rank must be positive");
            }
            if (!Float.isFinite(alpha) || alpha <= 0.0f) {
                throw new IllegalArgumentException("alpha must be finite and positive");
            }
            if (!Float.isFinite(dropout) || dropout < 0.0f || dropout >= 1.0f) {
                throw new IllegalArgumentException("dropout must be finite and in [0, 1)");
            }
            if (targetModules != null) {
                if (targetModules.length > MAX_TARGET_MODULES) {
                    throw new IllegalArgumentException(
                            "targetModules exceeds limit of " + MAX_TARGET_MODULES
                    );
                }
                this.targetModules = Arrays.copyOf(targetModules, targetModules.length);
                for (String entry : this.targetModules) {
                    requireSafeCString(entry, "targetModules entry", 128);
                }
            } else {
                this.targetModules = new String[0];
            }
            this.rank = rank;
            this.alpha = alpha;
            this.dropout = dropout;
            this.seed = seed;
        }

        public String[] targetModulesCopy() {
            return Arrays.copyOf(targetModules, targetModules.length);
        }

        public static LoraParams defaults() {
            return new LoraParams(4, 8.0f, 0.0f, 42L, new String[0]);
        }
    }

    /** Mirrors {@code lt_tokenizer_encode_params} from {@code localtune.h}. */
    public static final class TokenizerEncodeParams {
        public final boolean addSpecialTokens;
        public final int maxLength;
        public final boolean truncation;

        public TokenizerEncodeParams(boolean addSpecialTokens, int maxLength, boolean truncation) {
            if (maxLength < 0) {
                throw new IllegalArgumentException("maxLength must be non-negative");
            }
            this.addSpecialTokens = addSpecialTokens;
            this.maxLength = maxLength;
            this.truncation = truncation;
        }

        public static TokenizerEncodeParams defaults() {
            return new TokenizerEncodeParams(false, 0, true);
        }
    }

    /** Mirrors {@code lt_tokenizer_decode_params} from {@code localtune.h}. */
    public static final class TokenizerDecodeParams {
        public final boolean skipSpecialTokens;

        public TokenizerDecodeParams(boolean skipSpecialTokens) {
            this.skipSpecialTokens = skipSpecialTokens;
        }

        public static TokenizerDecodeParams defaults() {
            return new TokenizerDecodeParams(true);
        }
    }
}
