
<!-- LocalTune modification (2026-12-30): Rebranded and generalized energy/thermal scheduler documentation across laptops, mini-PCs, workstations, and mobile edge devices. -->

# Energy & Thermal Hysteresis Scheduler

Sustained local fine-tuning generates heat and consumes battery on laptops,
tablets, ARM64 boards, and smartphones alike. LocalTune models thermal and
battery throttling with two layers:

- **`native/finetune_ops/energy/power_monitor.{h,cpp}`** (tested by `PowerMonitor`): optional power/schedule pacing without altering gradient math or optimizer updates.
- **`native/runtime/budget_planner.{h,cpp}` — `ThermalController`** (tested by `Phase08_09Runtime`):
  - Conservative fallback when temperature sensors are unavailable (common on desktops/VMs/locked-down OS sandboxes).
  - `min_dwell_ms` hysteresis preventing rapid throttle/resume oscillation.
  - Low-battery floor pause even when temperature telemetry is absent.
  - Critical thermal abort triggering clean checkpoint pause without corrupting `CURRENT`.

Desktop/workstation runs on AC power with absent thermal telemetry remain
unthrottled unless an explicit cap or schedule is configured; mobile/battery
edge hosts pause cleanly and resume bit-identically via `CheckpointJournal`.
