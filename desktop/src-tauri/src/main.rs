// SPDX-License-Identifier: Apache-2.0
//! LocalTune desktop host entrypoint.
//!
//! With `--features tauri-host`, launches the Tauri v2 desktop window. Without
//! it, prints deterministic offline capabilities and host telemetry JSON and exits `0`.

#![forbid(unsafe_code)]

fn main() {
    #[cfg(feature = "tauri-host")]
    {
        localtune_desktop_lib::tauri_host::run();
    }
    #[cfg(not(feature = "tauri-host"))]
    {
        let service = localtune_desktop_lib::service::DesktopService::new();
        let caps = service.capabilities();
        let host = service.probe_host_summary();
        println!(
            "{{\"capabilities\":{},\"host\":{}}}",
            caps.to_json(),
            host.to_json()
        );
    }
}
