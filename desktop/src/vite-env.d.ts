// SPDX-License-Identifier: Apache-2.0
/// <reference types="vite/client" />

interface Window {
  __TAURI_INTERNALS__?: {
    invoke?: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
  };
}
