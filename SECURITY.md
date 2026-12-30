# Security Policy

LocalTune is an offline-first, single-device training runtime. No network requests,
telemetry, cloud judging, or automatic model downloads are enabled in the library,
CLI, Android SDK (`dev.localtune.sdk`), or Android app (`dev.localtune.app`).

## Reporting a vulnerability

Report suspected vulnerabilities privately to the repository maintainers with:

- Component (`native`, `cli`, `android/sdk`, `android/app`, or tooling)
- Minimal synthetic reproducer (never include private user data or prompts)
- Expected vs. actual security boundary behavior

## Security boundaries and known limitations

- Local model assets and JSONL inputs are validated with bounded reads, symlink
  rejection, strict schema allowlists, and overflow-checked dimensions prior to
  weight allocation.
- The Android production manifest omits `INTERNET`, disables cleartext traffic,
  disables cloud backup and device-to-device transfer, and exports only the
  launcher activity.
- The SDK cannot protect data from a compromised OS or privileged host app.
- Formal differential privacy and physical flash erasure are not claimed.
