/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified for LocalTune (2026): rebranded to dev.localtune.sample and updated
 * to consume dev.localtune.sdk.LocalTune with try-with-resources lifecycle.
 */
package dev.localtune.sample;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import android.widget.TextView;

import dev.localtune.sdk.LocalTune;

import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final String TAG = "LocalTuneSample";

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private TextView statusView;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        statusView = new TextView(this);
        statusView.setTextSize(16.0f);
        statusView.setPadding(32, 32, 32, 32);
        statusView.setText("LocalTune SDK\nChecking native runtime...");
        setContentView(statusView);

        executor.execute(() -> {
            String message = runRuntimeCheck();
            runOnUiThread(() -> {
                if (!isDestroyed() && !isFinishing() && statusView != null) {
                    statusView.setText(message);
                }
            });
        });
    }

    private String runRuntimeCheck() {
        try (LocalTune session = LocalTune.open(LocalTune.SessionConfig.defaults())) {
            int abi = LocalTune.abiVersion();
            String version = LocalTune.versionString();
            LocalTune.Capabilities caps = LocalTune.getCapabilities();
            LocalTune.SessionState initialState = session.state();
            LocalTune.Status cancelStatus = session.cancel();
            LocalTune.Event event = session.pollEvent();
            long overflow = session.overflowCount();

            String eventSummary = event == null
                    ? "none"
                    : event.kind + "/" + event.state + "/" + event.status;

            Log.i(TAG, "Runtime check passed: abi=" + abi
                    + ", version=" + version
                    + ", initialState=" + initialState
                    + ", cancelStatus=" + cancelStatus
                    + ", overflow=" + overflow);

            return String.format(
                    Locale.US,
                    "LocalTune SDK v%s (ABI %d)\n\n"
                            + "Capabilities:\n"
                            + "  inspect=%s, plan=%s\n"
                            + "  sft=%s, dpo=%s, kto=%s\n"
                            + "  resume=%s, blas=%s, autograd=%s\n\n"
                            + "Session check:\n"
                            + "  initial=%s\n"
                            + "  cancel=%s (cancelled=%s)\n"
                            + "  event=%s\n"
                            + "  overflow=%d",
                    version,
                    abi,
                    caps.hasInspect,
                    caps.hasPlan,
                    caps.hasSftLora,
                    caps.hasDpoLora,
                    caps.hasKtoLora,
                    caps.hasDurableResume,
                    caps.hasBlas,
                    caps.hasAutogradEngine,
                    initialState,
                    cancelStatus,
                    session.isCancelled(),
                    eventSummary,
                    overflow
            );
        } catch (Throwable t) {
            Log.e(TAG, "Runtime check failed", t);
            return "LocalTune SDK\nRuntime check failed: " + t.getClass().getSimpleName();
        }
    }

    @Override
    protected void onDestroy() {
        executor.shutdownNow();
        super.onDestroy();
    }
}
