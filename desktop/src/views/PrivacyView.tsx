// SPDX-License-Identifier: Apache-2.0
import { ShieldCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { DesktopCapabilities } from "@/lib/types";

interface PrivacyViewProps {
  tauriAvailable: boolean;
  capabilities: DesktopCapabilities | null;
}

const GUARANTEES = [
  {
    property: "Telemetry & analytics",
    status: "None",
    details: "No usage tracking, crash uploads, or remote logging.",
  },
  {
    property: "CDNs & remote fonts",
    status: "None",
    details:
      "Uses local system font stack only; all production assets are bundled locally.",
  },
  {
    property: "Cloud judges & APIs",
    status: "None",
    details:
      "No HTTP client, remote model download, or cloud evaluation calls exist in this app.",
  },
  {
    property: "Filesystem path privacy",
    status: "Scoped handles",
    details:
      "Native picker dialogs run inside Rust and return only opaque numeric handles and basenames — never raw paths.",
  },
  {
    property: "Dataset content exposure",
    status: "Private",
    details:
      "Validation returns row counts, IDs/groups counts, and error codes only — never prompt/completion text.",
  },
];

export function PrivacyView({
  tauriAvailable,
  capabilities,
}: PrivacyViewProps) {
  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">
          Privacy &amp; offline guarantees
        </h1>
        <p className="text-sm text-muted-foreground">
          LocalTune Desktop runs strictly on your machine. No dataset rows,
          model weights, gradients, adapter tensors, or telemetry leave the
          host.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <ShieldCheck className="size-4 text-emerald-700 dark:text-emerald-400" />
            Runtime boundaries
          </CardTitle>
        </CardHeader>
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Property</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>Details</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {GUARANTEES.map((row) => (
                <TableRow key={row.property}>
                  <TableCell className="font-medium">{row.property}</TableCell>
                  <TableCell>
                    <Badge
                      variant="outline"
                      className="border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
                    >
                      {row.status}
                    </Badge>
                  </TableCell>
                  <TableCell className="text-muted-foreground">
                    {row.details}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Content Security Policy (local + Tauri IPC only)</CardTitle>
          <CardDescription>
            Configured in{" "}
            <code className="font-mono text-xs">src-tauri/tauri.conf.json</code>{" "}
            (mirrored without{" "}
            <code className="font-mono text-xs">frame-ancestors</code> in{" "}
            <code className="font-mono text-xs">index.html</code>)
          </CardDescription>
        </CardHeader>
        <CardContent>
          <pre className="overflow-x-auto rounded-md border bg-muted/40 p-3 font-mono text-xs">
            default-src &apos;self&apos;; script-src &apos;self&apos;; style-src
            &apos;self&apos; &apos;unsafe-inline&apos;; img-src &apos;self&apos;
            data:; font-src &apos;self&apos;; connect-src ipc:
            http://ipc.localhost; object-src &apos;none&apos;; base-uri
            &apos;none&apos;; frame-ancestors &apos;none&apos;
          </pre>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Host capabilities</CardTitle>
          <CardAction>
            <Badge
              variant="outline"
              className={
                tauriAvailable
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
                  : "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-200"
              }
            >
              {tauriAvailable ? "Tauri host connected" : "Outside Tauri"}
            </Badge>
          </CardAction>
        </CardHeader>
        <CardContent>
          {!capabilities ? (
            <p className="text-sm text-muted-foreground">
              Live engine capabilities are unavailable in this window (browser
              preview or host not yet queried).
            </p>
          ) : (
            <Table>
              <TableBody className="tabular-nums">
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Backend / schema
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {capabilities.backend} / {capabilities.schema}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Version / ABI
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {capabilities.version} / v{capabilities.abi_version}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    tauri-host enabled
                  </TableCell>
                  <TableCell className="text-right text-xs">
                    {capabilities.tauri_host_enabled ? "Yes" : "No"}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Offline only
                  </TableCell>
                  <TableCell className="text-right text-xs">
                    {capabilities.offline_only ? "Yes" : "No"}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    native-ffi enabled
                  </TableCell>
                  <TableCell className="text-right text-xs">
                    {capabilities.native_ffi_enabled ? "Yes" : "No"}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Inspectable model families
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {capabilities.inspectable_model_families.join(", ") || "None"}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Runnable model families
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {capabilities.runnable_model_families.join(", ") || "None"}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Inspectable objectives
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {capabilities.inspectable_objectives.join(", ") || "None"}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Runnable objectives
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {capabilities.runnable_objectives.join(", ") || "None"}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Synthetic delete guard
                  </TableCell>
                  <TableCell className="text-right text-xs">
                    {capabilities.synthetic_delete_only ? "Enforced" : "No"}
                  </TableCell>
                </TableRow>
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Licensing &amp; third-party notices</CardTitle>
        </CardHeader>
        <CardContent>
          <p className="text-sm text-muted-foreground">
            LocalTune is licensed under the{" "}
            <strong className="text-foreground">
              Apache License, Version 2.0
            </strong>{" "}
            (<code className="font-mono text-xs">LICENSE</code> /{" "}
            <code className="font-mono text-xs">LICENSES/Apache-2.0.txt</code>).
            Bundled third-party dependencies retain their own notices in{" "}
            <code className="font-mono text-xs">THIRD_PARTY_NOTICES.md</code>.
            No license to separately supplied model weights or personal datasets
            is granted here.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
