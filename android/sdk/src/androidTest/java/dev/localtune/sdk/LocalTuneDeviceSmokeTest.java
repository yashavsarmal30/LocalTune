/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified for LocalTune (2026): offline arm64 device smoke test covering
 * dev.localtune.sdk.LocalTune ABI, session lifecycle, events, concurrency,
 * and pre-JNI input validation.
 */
package dev.localtune.sdk;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import android.content.Context;

import androidx.test.core.app.ApplicationProvider;
import androidx.test.ext.junit.runners.AndroidJUnit4;

import java.io.File;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import org.junit.Test;
import org.junit.runner.RunWith;

@RunWith(AndroidJUnit4.class)
public final class LocalTuneDeviceSmokeTest {
    @Test
    public void nativeLibraryLoadsAndReportsAbi() {
        assertEquals(1, LocalTune.abiVersion());
        String version = LocalTune.versionString();
        assertNotNull(version);
        assertFalse(version.isEmpty());

        LocalTune.Capabilities caps = LocalTune.getCapabilities();
        assertEquals(1, caps.abiVersion);
        assertTrue(caps.hasInspect);
    }

    @Test
    public void sessionLifecycleEventsAndDoubleCloseAreSafe() {
        LocalTune session = LocalTune.open(LocalTune.SessionConfig.defaults());
        try {
            assertEquals(LocalTune.SessionState.NEW, session.state());
            assertFalse(session.isCancelled());
            assertNull(session.pollEvent());
            assertEquals(0L, session.overflowCount());

            assertEquals(LocalTune.Status.OK, session.cancel());
            assertTrue(session.isCancelled());
            assertEquals(LocalTune.SessionState.CANCELLED, session.state());

            LocalTune.Event event = session.pollEvent();
            assertNotNull(event);
            assertEquals(LocalTune.EventKind.TERMINAL, event.kind);
            assertEquals(LocalTune.SessionState.CANCELLED, event.state);
            assertEquals(LocalTune.Status.CANCELLED, event.status);
            assertNull(session.pollEvent());
        } finally {
            session.close();
            session.close();
        }

        try {
            session.state();
            fail("Expected IllegalStateException after session close");
        } catch (IllegalStateException expected) {
            // Expected.
        }
    }

    @Test
    public void concurrentSessionsAreIsolated() throws Exception {
        ExecutorService workers = Executors.newFixedThreadPool(2);
        try {
            Future<LocalTune.SessionState> first = workers.submit(() -> {
                try (LocalTune session = LocalTune.open()) {
                    assertEquals(LocalTune.Status.OK, session.cancel());
                    assertNotNull(session.pollEvent());
                    return session.state();
                }
            });
            Future<LocalTune.SessionState> second = workers.submit(() -> {
                try (LocalTune session = LocalTune.open()) {
                    return session.state();
                }
            });
            assertEquals(LocalTune.SessionState.CANCELLED, first.get(30, TimeUnit.SECONDS));
            assertEquals(LocalTune.SessionState.NEW, second.get(30, TimeUnit.SECONDS));
        } finally {
            workers.shutdownNow();
        }
    }

    @Test
    public void invalidArgumentsRejectedBeforeNativeBoundary() {
        try (LocalTune session = LocalTune.open()) {
            try {
                session.inspectModel("");
                fail("Expected IllegalArgumentException for empty modelDir");
            } catch (IllegalArgumentException expected) {
                // Expected.
            }
            try {
                session.inspectModel("bad\0path");
                fail("Expected IllegalArgumentException for embedded NUL in modelDir");
            } catch (IllegalArgumentException expected) {
                // Expected.
            }
            try {
                new LocalTune.SessionConfig(0, 1);
                fail("Expected IllegalArgumentException for zero maxEventQueue");
            } catch (IllegalArgumentException expected) {
                // Expected.
            }
        }
    }

    @Test
    public void missingModelDirectoryFailsWithoutLeakingPath() {
        Context context = ApplicationProvider.getApplicationContext();
        File missing = new File(context.getCacheDir(), "nonexistent_localtune_fixture_dir");
        try (LocalTune session = LocalTune.open()) {
            session.inspectModel(missing.getAbsolutePath());
            fail("Expected LocalTuneException for missing model directory");
        } catch (LocalTune.LocalTuneException expected) {
            assertTrue(expected.status != LocalTune.Status.OK);
            String message = expected.getMessage() == null ? "" : expected.getMessage();
            assertFalse(message.contains(context.getCacheDir().getAbsolutePath()));
        }
    }
}
