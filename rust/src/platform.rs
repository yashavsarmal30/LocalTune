// SPDX-License-Identifier: Apache-2.0
//! Cross-platform edge host telemetry (Windows, macOS, Linux, Android).
//!
//! Uses only OS system calls and `/proc/meminfo` with zero external crates.

use std::path::Path;

/// Snapshot of local host/edge device capabilities.
#[derive(Debug, Clone)]
pub struct HostProfile {
    /// Operating system identifier (`windows`, `macos`, `linux`, `android`, etc.).
    pub os: &'static str,
    /// CPU architecture (`x86_64`, `aarch64`, etc.).
    pub arch: &'static str,
    /// Logical CPU count reported by the OS.
    pub logical_cpus: usize,
    /// Total physical RAM in bytes (0 if unavailable).
    pub total_memory_bytes: u64,
    /// Currently available physical RAM in bytes (0 if unavailable).
    pub available_memory_bytes: u64,
    /// Free disk space in bytes on the probed volume (0 if unavailable).
    pub available_disk_bytes: u64,
    /// Coarse edge device class for documentation/planning guidance.
    pub device_class: &'static str,
    /// Conservative recommended sequence length cap based on available memory.
    pub recommended_max_seq_len: i32,
}

/// Probe the current host/edge device without performing any network calls.
pub fn probe_host(disk_probe: &Path) -> HostProfile {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (total_memory_bytes, available_memory_bytes) = query_memory_bytes();
    let available_disk_bytes = query_disk_free_bytes(disk_probe);

    let gib = 1024u64 * 1024u64 * 1024u64;
    let (device_class, recommended_max_seq_len) = if os == "android" || os == "ios" {
        if available_memory_bytes >= 6 * gib {
            ("mobile_edge_high", 512)
        } else {
            ("mobile_edge_constrained", 256)
        }
    } else if total_memory_bytes >= 24 * gib {
        ("desktop_workstation", 2048)
    } else if total_memory_bytes >= 12 * gib {
        ("laptop_or_mini_pc", 1024)
    } else {
        ("edge_pc_constrained", 512)
    };

    HostProfile {
        os,
        arch,
        logical_cpus,
        total_memory_bytes,
        available_memory_bytes,
        available_disk_bytes,
        device_class,
        recommended_max_seq_len,
    }
}

#[cfg(target_os = "windows")]
fn query_memory_bytes() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `ms` is properly initialized with `dw_length == size_of::<MemoryStatusEx>()`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut ms) };
    if ok != 0 {
        (ms.ull_total_phys, ms.ull_avail_phys)
    } else {
        (0, 0)
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn query_memory_bytes() -> (u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total = 0u64;
    let mut avail = 0u64;
    let mut free = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(kib) = val_str.parse::<u64>() else {
            continue;
        };
        let bytes = kib.saturating_mul(1024);
        match key {
            "MemTotal:" => total = bytes,
            "MemAvailable:" => avail = bytes,
            "MemFree:" => free = bytes,
            _ => {}
        }
    }
    if avail == 0 {
        avail = free;
    }
    (total, avail)
}

#[cfg(target_os = "macos")]
fn query_memory_bytes() -> (u64, u64) {
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, page_size: *mut usize) -> std::ffi::c_int;
        fn host_statistics64(
            host: u32,
            flavor: std::ffi::c_int,
            host_info_out: *mut u32,
            host_info_count: *mut u32,
        ) -> std::ffi::c_int;
    }

    const HOST_VM_INFO64: std::ffi::c_int = 4;
    const HOST_VM_INFO64_COUNT: u32 = 38;

    let mut total = 0u64;
    let mut len = std::mem::size_of::<u64>();
    let name = b"hw.memsize\0";
    // SAFETY: `name` is NUL-terminated and `total` / `len` point to valid writable stack memory.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr().cast(),
            (&mut total as *mut u64).cast(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if rc != 0 {
        total = 0;
    }

    let mut page_size: usize = 0;
    let mut vm_info = [0u32; HOST_VM_INFO64_COUNT as usize];
    let mut count = HOST_VM_INFO64_COUNT;
    // SAFETY: mach host port query and stack-allocated `vm_info` buffer of exact requested word count.
    let avail = unsafe {
        let host = mach_host_self();
        if host_page_size(host, &mut page_size) == 0
            && host_statistics64(host, HOST_VM_INFO64, vm_info.as_mut_ptr(), &mut count) == 0
        {
            // `vm_statistics64`: free_count = word 0, active_count = 1, inactive_count = 2.
            let free_pages = vm_info[0] as u64;
            let inactive_pages = vm_info[2] as u64;
            free_pages
                .saturating_add(inactive_pages)
                .saturating_mul(page_size as u64)
        } else {
            0
        }
    };
    (total, avail)
}

#[cfg(not(any(
    target_os = "windows",
    target_os = "linux",
    target_os = "android",
    target_os = "macos"
)))]
fn query_memory_bytes() -> (u64, u64) {
    (0, 0)
}

#[cfg(target_os = "windows")]
fn query_disk_free_bytes(path: &Path) -> u64 {
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }
    let probe = if path.exists() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let wide: Vec<u16> = probe
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut avail = 0u64;
    let mut total = 0u64;
    let mut free = 0u64;
    // SAFETY: `wide` is NUL-terminated UTF-16 and output pointers are valid stack locals.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
    if ok != 0 {
        avail
    } else {
        0
    }
}

#[cfg(unix)]
fn query_disk_free_bytes(path: &Path) -> u64 {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct StatVfs {
        f_bsize: std::ffi::c_ulong,
        f_frsize: std::ffi::c_ulong,
        f_blocks: u32,
        f_bfree: u32,
        f_bavail: u32,
        f_files: u32,
        f_ffree: u32,
        f_favail: u32,
        f_fsid: std::ffi::c_ulong,
        f_flag: std::ffi::c_ulong,
        f_namemax: std::ffi::c_ulong,
    }

    #[cfg(not(target_os = "macos"))]
    #[repr(C)]
    struct StatVfs {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_fsid: u64,
        #[cfg(target_pointer_width = "64")]
        _pad: [u64; 8],
        #[cfg(not(target_pointer_width = "64"))]
        _pad: [u32; 8],
    }

    extern "C" {
        fn statvfs(path: *const std::ffi::c_char, buf: *mut StatVfs) -> std::ffi::c_int;
    }

    let probe = if path.exists() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let Ok(cpath) = CString::new(probe.as_os_str().as_bytes()) else {
        return 0;
    };
    let mut buf = std::mem::MaybeUninit::<StatVfs>::zeroed();
    // SAFETY: `cpath` is valid NUL-terminated bytes and `buf` is zero-initialized writable storage.
    let rc = unsafe { statvfs(cpath.as_ptr(), buf.as_mut_ptr()) };
    if rc == 0 {
        let st = unsafe { buf.assume_init() };
        #[cfg(target_os = "macos")]
        #[allow(clippy::unnecessary_cast)]
        let (f_bsize, f_frsize, f_bavail) = (
            st.f_bsize as u64,
            st.f_frsize as u64,
            u64::from(st.f_bavail),
        );
        #[cfg(not(target_os = "macos"))]
        let (f_bsize, f_frsize, f_bavail) = (st.f_bsize, st.f_frsize, st.f_bavail);
        let unit = if f_frsize > 0 { f_frsize } else { f_bsize };
        f_bavail.saturating_mul(unit)
    } else {
        0
    }
}

#[cfg(not(any(target_os = "windows", unix)))]
fn query_disk_free_bytes(_path: &Path) -> u64 {
    0
}

/// Return the current process peak resident set size (high-water mark) in bytes, or `0` if unavailable.
pub fn peak_rss_bytes() -> u64 {
    query_peak_rss_bytes()
}

#[cfg(target_os = "windows")]
fn query_peak_rss_bytes() -> u64 {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut pmc = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    let cb = pmc.cb;
    // SAFETY: `GetCurrentProcess()` returns a valid pseudo-handle; `pmc` is initialized with `cb == size_of`.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, cb) };
    if ok != 0 {
        pmc.peak_working_set_size as u64
    } else {
        0
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn query_peak_rss_bytes() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    text.lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .map_or(0, |kib| kib.saturating_mul(1024))
}

#[cfg(target_os = "macos")]
fn query_peak_rss_bytes() -> u64 {
    #[repr(C)]
    struct TimeVal {
        tv_sec: i64,
        tv_usec: i32,
    }
    #[repr(C)]
    struct RUsage {
        ru_utime: TimeVal,
        ru_stime: TimeVal,
        ru_maxrss: i64,
        _rest: [i64; 13],
    }
    extern "C" {
        fn getrusage(who: std::ffi::c_int, usage: *mut RUsage) -> std::ffi::c_int;
    }
    const RUSAGE_SELF: std::ffi::c_int = 0;
    let mut ru = std::mem::MaybeUninit::<RUsage>::zeroed();
    // SAFETY: `ru` is zero-initialized writable stack memory matching Darwin `struct rusage`.
    let rc = unsafe { getrusage(RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc == 0 {
        // On macOS, `ru_maxrss` is reported in bytes.
        let val = unsafe { ru.assume_init() }.ru_maxrss;
        if val > 0 {
            val as u64
        } else {
            0
        }
    } else {
        0
    }
}

#[cfg(not(any(
    target_os = "windows",
    target_os = "linux",
    target_os = "android",
    target_os = "macos"
)))]
fn query_peak_rss_bytes() -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::{peak_rss_bytes, probe_host};
    use std::path::Path;

    #[test]
    fn host_probe_reports_positive_cpu() {
        let profile = probe_host(Path::new("."));
        assert!(profile.logical_cpus >= 1);
        assert!(profile.recommended_max_seq_len >= 256);
    }

    #[test]
    fn peak_rss_reports_positive_bytes_on_supported_os() {
        if cfg!(any(
            target_os = "windows",
            target_os = "linux",
            target_os = "android",
            target_os = "macos"
        )) {
            assert!(peak_rss_bytes() > 0);
        }
    }
}
