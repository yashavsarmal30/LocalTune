
# Preserve LocalTune Android SDK public API and private static JNI entrypoints.
-keep class dev.localtune.sdk.** { *; }
-keepclassmembers class dev.localtune.sdk.LocalTune {
    native <methods>;
}
