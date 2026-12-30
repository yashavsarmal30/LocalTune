
<!-- SPDX-License-Identifier: Apache-2.0 -->

# LocalTune Android App (`:app`)

`dev.localtune.app` is an offline-first Jetpack Compose companion app for
inspecting local runs, comparing versions, reviewing observed RSS/memory
telemetry, and hosting future on-device LocalTune training sessions.

## Navigation & UI design

- **TopAppBar:** geometric `LocalTuneMark` (36 dp, `drawWithCache`), `OFFLINE` status pill (`OfflineBadge`), SAF folder picker, and manual refresh.
- **5-destination Material 3 bottom `NavigationBar`:**
  1. **Home** — `SegmentedPillBar`: `Library`, `Data`, `Recipe`, `Fit`
  2. **Session** — `SegmentedPillBar`: `Overview`, `Charts`, `Timeline`, `Logs`
  3. **Compare** — side-by-side primary vs. compare loss/PPL/RSS overlays with non-color-only delta markers
  4. **Versions** — run/version selection cards
  5. **Privacy** — offline guarantees, build metadata, Apache-2.0 notices
- **Theme:** original slate / deep-teal Material 3 light & dark palettes using `LocalSemanticColors` (WCAG AA contrast), system `SansSerif`/`Monospace` with tabular numerals (`tnum`), zero bundled `.ttf` binaries.
- **Performance:** `drawWithCache` progress rings and sparklines (zero decorative `Canvas(` nodes), `collectAsStateWithLifecycle()`, primitive `key` + `contentType` on lazy lists, off-main `Dispatchers.IO` SAF scanning.

## Ported offline Kotlin helpers

- `data/FeedbackJsonl.kt` + `FeedbackJsonlTest.kt`
- `data/NativeKtoMetrics.kt` + `NativeKtoMetricsTest.kt`
- `viewmodel/PreferenceEvalSummary.kt` + `PreferenceEvalSummaryTest.kt`
- `data/TrainingLogParser.kt` + `TrainingLogParserTest.kt`

Legacy demo/bridge screens and bundled demo datasets are excluded.

## Security posture

- Zero `<uses-permission>` entries (no `INTERNET`, `ACCESS_NETWORK_STATE`, or broad storage permissions).
- `android:allowBackup="false"`, full XML backup & device-transfer exclusions (`backup_rules.xml`, `data_extraction_rules.xml`), no cleartext traffic, no `largeHeap`, only `.MainActivity` exported.

## Current status

All source and XML checks pass statically; Gradle APK build, JVM unit execution,
R8 shrinker validation, TalkBack, and physical-device QA are **BLOCKED** pending
Android SDK/NDK/device.
