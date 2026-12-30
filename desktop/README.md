<!-- SPDX-License-Identifier: Apache-2.0 -->
# LocalTune Desktop

Offline-first React + TypeScript + Vite workbench frontend for the
Tauri v2 desktop host. This directory is also the working directory for the
shadcn MCP server.

Keep the Tauri crate (`src-tauri/`) separate from the offline engine in
`../rust/`. Only install existing shadcn components and blocks through the
official registry. Send component names and public layout requirements to
registry tools. Keep local data in the app.

## Current implemented state

The React + TypeScript + Vite frontend shell, official shadcn/ui primitives,
typed IPC bridge, and optional Tauri v2 desktop host are implemented under
`desktop/`:

- `package.json`, `package-lock.json`, `tsconfig.json`, `vite.config.ts`
  (`127.0.0.1:1420`, `strictPort: true`, `@/` alias, `@tailwindcss/vite`),
  `components.json`, `index.html` (strict local CSP, zero external origins).
- `src/components/ui/` — **official shadcn/ui registry primitives** installed
  via `shadcn@4.24.1` (`style: new-york`, `baseColor: neutral`,
  `iconLibrary: lucide`, `cn@0.5.2`): `alert-dialog`, `alert`, `badge`,
  `breadcrumb`, `button`, `card`, `checkbox`, `empty`, `field`, `input`,
  `label`, `progress`, `select`, `separator`, `sheet`, `sidebar`, `skeleton`,
  `sonner`, `table`, `tabs`, `tooltip` (plus `src/hooks/use-mobile.ts`). Zero
  handcrafted lookalike primitives.
- `src/styles/globals.css` — Tailwind v4 + neutral white/dark workbench tokens
  supporting `prefers-color-scheme: dark`, `prefers-contrast: more`, and
  `prefers-reduced-motion: reduce` with system fonts and tabular numerals.
- `src/lib/types.ts` and `src/lib/ipc.ts` — typed IPC bridge detecting
  `window.__TAURI_INTERNALS__`. Outside Tauri, every native command returns an
  explicit `tauri_unavailable` error rather than fabricated mock metrics.
- `src/App.tsx` and `src/views/` — `NewRunView`, `RunsView`, `AdaptersView`,
  `BenchmarksView`, and `PrivacyView` composed from the installed official
  shadcn/ui components (`SidebarProvider`/`Sidebar` collapsible icon shell with
  `Ctrl/Cmd+B`, `Breadcrumb`, `Empty`, `Card`, `FieldSet`/`Field`, `Input`,
  `Select`, `Button`, `Badge`, `Alert`, `AlertDialog`, `Tabs`, `Table`,
  `Progress`, `Skeleton`, `Checkbox`, `Tooltip`, `Toaster`/`toast`).
- `src-tauri/` — `localtune-desktop` Rust host crate with `DesktopService`
  (`6/6` offline unit tests) and optional `--features tauri-host` Tauri v2
  integration (`tauri v2.11.5`, `tauri-plugin-dialog v2.7.1`, `icons/icon.ico`
  + `32x32.png` + `128x128.png`).

## Build and development commands

Run from `LocalTune/desktop/`:

```powershell
# 1. Install dependencies (use the existing lockfile)
npm ci

# 2. Verify strict TypeScript typecheck and production Vite bundle (dist/)
npm run typecheck
npm run build

# 3. Run default Tauri-free host tests (offline)
cargo test --manifest-path src-tauri/Cargo.toml --offline

# 4. Build the native Tauri v2 desktop binary
cargo build --manifest-path src-tauri/Cargo.toml --features tauri-host
```

Development runtime checks (loopback-only dev server):

```powershell
npm run dev
```

When opened in a regular browser instead of the Tauri window, the UI displays
an honest unavailable notice and keeps native actions safely blocked with zero
fake runs, telemetry, CDN requests, or cloud calls. Visual screenshot QA across
Windows/macOS/Linux and interactive mid-loop pause/cancel hooks remain open.
