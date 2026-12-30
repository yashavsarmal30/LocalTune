// SPDX-License-Identifier: Apache-2.0
// Optional build script linking the pure C11 LocalTune ABI when `--features native-ffi` is enabled.

fn main() {
    println!("cargo:rerun-if-env-changed=LOCALTUNE_LIB_DIR");
    if std::env::var_os("CARGO_FEATURE_NATIVE_FFI").is_some() {
        let lib_dir = std::env::var("LOCALTUNE_LIB_DIR").unwrap_or_else(|_| {
            panic!(
                "feature `native-ffi` requires LOCALTUNE_LIB_DIR pointing to the directory containing liblocaltune_core.a / localtune_core.lib built with a matching compiler ABI"
            )
        });
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib=static=localtune_core");
        #[cfg(target_os = "linux")]
        {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        #[cfg(target_os = "macos")]
        {
            println!("cargo:rustc-link-lib=dylib=c++");
        }
        #[cfg(target_os = "windows")]
        {
            println!("cargo:rustc-link-lib=dylib=psapi");
        }
    }
}
