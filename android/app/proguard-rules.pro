
# 
# LocalTune modification (2026-12-30): Added keep rules for dev.localtune.sdk JNI bindings.

# Preserve LocalTune SDK public API and JNI entry points.
-keep class dev.localtune.sdk.** { *; }
-keepclassmembers class dev.localtune.sdk.** {
    native <methods>;
}
-keepclasseswithmembernames,includedescriptorclasses class * {
    native <methods>;
}
