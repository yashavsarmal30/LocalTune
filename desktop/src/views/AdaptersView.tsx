// SPDX-License-Identifier: Apache-2.0
import { useEffect, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  FolderCog,
  Layers,
  RefreshCw,
  RotateCcw,
  Trash2,
} from "lucide-react";
import { toast } from "sonner";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { Field, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Separator } from "@/components/ui/separator";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatBytesStr, shortDigest } from "@/lib/format";
import {
  activateGeneration,
  deleteSyntheticJob,
  pickSelection,
  rollbackGeneration,
  verifyJob,
} from "@/lib/ipc";
import type {
  DesktopError,
  RunActionResult,
  SelectionKind,
  SelectionSummary,
} from "@/lib/types";
import type { SharedWorkbenchSelections } from "@/views/NewRunView";

interface AdaptersViewProps {
  tauriAvailable: boolean;
  selections: SharedWorkbenchSelections;
  lastAction: RunActionResult | null;
  onUpdateSelection: (
    kind: SelectionKind,
    summary: SelectionSummary | null
  ) => void;
  onActionRecorded: (result: RunActionResult) => void;
}

type ConfirmAction =
  | { kind: "activate"; generation: number }
  | { kind: "rollback" }
  | { kind: "delete_synthetic" };

export function AdaptersView({
  tauriAvailable,
  selections,
  lastAction,
  onUpdateSelection,
  onActionRecorded,
}: AdaptersViewProps) {
  const [busy, setBusy] = useState<
    "idle" | "picking" | "verifying" | "activating" | "rolling_back" | "deleting"
  >("idle");
  const [error, setError] = useState<DesktopError | null>(null);
  const [targetGenInput, setTargetGenInput] = useState<string>("");
  const [confirmAction, setConfirmAction] = useState<ConfirmAction | null>(
    null
  );
  const [syntheticChecked, setSyntheticChecked] = useState<boolean>(false);
  const [liveStatus, setLiveStatus] = useState<string>("");

  useEffect(() => {
    if (lastAction && lastAction.generation > 0 && targetGenInput === "") {
      setTargetGenInput(String(lastAction.generation));
    }
  }, [lastAction, targetGenInput]);

  async function handlePickJob() {
    setError(null);
    setBusy("picking");
    const res = await pickSelection("job_dir");
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    if (res.data !== null) {
      onUpdateSelection("job_dir", res.data);
    }
  }

  async function handleReloadJournal() {
    if (!selections.job) {
      return;
    }
    setError(null);
    setBusy("verifying");
    const res = await verifyJob(selections.job.handle);
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    onActionRecorded(res.data);
    setTargetGenInput(String(res.data.generation));
    const msg = `Reloaded journal: active gen-${res.data.generation}, previous active gen-${res.data.previous_active_generation}.`;
    setLiveStatus(msg);
    toast.success(msg);
  }

  function requestActivate() {
    const parsed = Number(targetGenInput.trim());
    if (!Number.isSafeInteger(parsed) || parsed < 1) {
      setError({
        code: "invalid_argument",
        exit_code: 2,
        message: "Generation must be a positive integer.",
        remedy: "Enter an existing verified generation ID such as 1 or 2.",
      });
      return;
    }
    setError(null);
    setConfirmAction({ kind: "activate", generation: parsed });
  }

  async function executeConfirmed() {
    if (!selections.job || !confirmAction) {
      return;
    }
    const action = confirmAction;
    if (action.kind === "delete_synthetic" && !syntheticChecked) {
      return;
    }

    setConfirmAction(null);
    setError(null);

    if (action.kind === "activate") {
      setBusy("activating");
      const res = await activateGeneration(
        selections.job.handle,
        action.generation
      );
      if (!res.ok) {
        setBusy("idle");
        setError(res.error);
        return;
      }
      onActionRecorded(res.data);
      const reloaded = await verifyJob(selections.job.handle);
      setBusy("idle");
      if (reloaded.ok) {
        onActionRecorded(reloaded.data);
      }
      const msg = `Activated generation gen-${action.generation}.`;
      setLiveStatus(msg);
      toast.success(msg);
      return;
    }

    if (action.kind === "rollback") {
      setBusy("rolling_back");
      const res = await rollbackGeneration(selections.job.handle);
      if (!res.ok) {
        setBusy("idle");
        setError(res.error);
        return;
      }
      onActionRecorded(res.data);
      const reloaded = await verifyJob(selections.job.handle);
      setBusy("idle");
      if (reloaded.ok) {
        onActionRecorded(reloaded.data);
      }
      const msg = `Rolled back adapter to gen-${reloaded.ok ? reloaded.data.generation : res.data.generation}.`;
      setLiveStatus(msg);
      toast.success(msg);
      return;
    }

    if (action.kind === "delete_synthetic") {
      setBusy("deleting");
      // Never auto-pass confirm_synthetic: user explicitly checked the checkbox in the modal.
      const res = await deleteSyntheticJob(selections.job.handle, true);
      setSyntheticChecked(false);
      setBusy("idle");
      if (!res.ok) {
        setError(res.error);
        return;
      }
      onActionRecorded(res.data);
      onUpdateSelection("job_dir", null);
      setTargetGenInput("");
      const msg = "Synthetic job directory erased.";
      setLiveStatus(msg);
      toast.success(msg);
    }
  }

  const prevActive = lastAction?.previous_active_generation ?? 0;

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">Adapters</h1>
        <p className="text-sm text-muted-foreground">
          Inspect verified checkpoint generations, explicitly activate or roll
          back an adapter pointer in{" "}
          <code className="font-mono text-xs">CURRENT</code>, and guard deletion
          strictly for confirmed synthetic fixtures.
        </p>
      </div>

      <div className="sr-only" role="status" aria-live="polite">
        {liveStatus}
      </div>

      {error && (
        <Alert variant="destructive">
          <AlertCircle className="size-4" aria-hidden="true" />
          <AlertTitle>
            Error ({error.code}, exit {error.exit_code})
          </AlertTitle>
          <AlertDescription>
            {error.message} {error.remedy}
          </AlertDescription>
        </Alert>
      )}

      {!selections.job ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <Layers aria-hidden="true" />
            </EmptyMedia>
            <EmptyTitle>No job journal selected</EmptyTitle>
            <EmptyDescription>
              Select a LocalTune job directory to inspect its committed adapter
              generation and SHA-256 verification status.
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent>
            <Button
              disabled={!tauriAvailable || busy !== "idle"}
              onClick={() => void handlePickJob()}
            >
              <FolderCog className="size-4" aria-hidden="true" />
              Select job folder
            </Button>
          </EmptyContent>
        </Empty>
      ) : (
        <>
          <Card>
            <CardHeader>
              <CardTitle>Current generation details</CardTitle>
              <CardDescription>
                Job handle:{" "}
                <code className="font-mono text-xs">
                  {selections.job.display_name}
                </code>
              </CardDescription>
              <CardAction className="flex items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  disabled={!tauriAvailable || busy !== "idle"}
                  onClick={() => void handlePickJob()}
                >
                  Choose another
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={!tauriAvailable || busy !== "idle"}
                  onClick={() => void handleReloadJournal()}
                >
                  <RefreshCw className="size-3.5" aria-hidden="true" />
                  {busy === "verifying" ? "Verifying..." : "Verify & reload"}
                </Button>
              </CardAction>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              {lastAction && lastAction.generation > 0 ? (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Generation</TableHead>
                      <TableHead>Lifecycle</TableHead>
                      <TableHead>Objective</TableHead>
                      <TableHead className="text-right">Global step</TableHead>
                      <TableHead className="text-right">state.bin</TableHead>
                      <TableHead>SHA-256</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody className="tabular-nums">
                    <TableRow>
                      <TableCell className="font-mono">
                        gen-{lastAction.generation}
                      </TableCell>
                      <TableCell>
                        <Badge
                          variant="outline"
                          className={
                            lastAction.lifecycle === "active" ||
                            lastAction.lifecycle === "candidate"
                              ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
                              : "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-200"
                          }
                        >
                          {lastAction.lifecycle}
                        </Badge>
                      </TableCell>
                      <TableCell className="font-mono text-xs">
                        {lastAction.objective || "unknown"}
                      </TableCell>
                      <TableCell className="text-right">
                        {lastAction.global_step}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {formatBytesStr(lastAction.state_bytes_str)}
                      </TableCell>
                      <TableCell
                        className="font-mono text-xs"
                        title={lastAction.state_sha256 || ""}
                      >
                        {shortDigest(lastAction.state_sha256)}
                      </TableCell>
                    </TableRow>
                  </TableBody>
                </Table>
              ) : (
                <p className="text-sm text-muted-foreground">
                  No verified generation metadata loaded yet. Click{" "}
                  <strong>Verify &amp; reload</strong> to read{" "}
                  <code className="font-mono text-xs">CURRENT</code> and verify{" "}
                  <code className="font-mono text-xs">state.bin</code> SHA-256.
                </p>
              )}

              {lastAction && lastAction.orphan_staging_dirs > 0 && (
                <Alert
                  role="status"
                  className="border-amber-200 bg-amber-50/70 text-amber-950 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-100"
                >
                  <AlertTriangle className="size-4" aria-hidden="true" />
                  <AlertTitle>Orphan staging directories found</AlertTitle>
                  <AlertDescription className="tabular-nums">
                    Detected {lastAction.orphan_staging_dirs} leftover{" "}
                    <code className="font-mono text-xs">*.staging</code>{" "}
                    director
                    {lastAction.orphan_staging_dirs === 1 ? "y" : "ies"}.
                    Inspect before recovery.
                  </AlertDescription>
                </Alert>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Lifecycle actions</CardTitle>
              <CardDescription>
                Rolling back changes only the adapter pointer in{" "}
                <code className="font-mono text-xs">CURRENT</code>; it does not
                downgrade the installed LocalTune engine binary.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-5">
              <div className="flex flex-wrap items-end gap-3">
                <Field className="w-44">
                  <FieldLabel htmlFor="lt-activate-gen">
                    Generation to activate
                  </FieldLabel>
                  <Input
                    id="lt-activate-gen"
                    className="tabular-nums"
                    inputMode="numeric"
                    placeholder="e.g. 2"
                    value={targetGenInput}
                    onChange={(e) => setTargetGenInput(e.target.value)}
                  />
                </Field>
                <Button
                  disabled={!tauriAvailable || busy !== "idle"}
                  onClick={requestActivate}
                >
                  Activate generation
                </Button>
                <Button
                  variant="outline"
                  disabled={
                    !tauriAvailable || prevActive === 0 || busy !== "idle"
                  }
                  onClick={() => {
                    setError(null);
                    setConfirmAction({ kind: "rollback" });
                  }}
                >
                  <RotateCcw className="size-4" aria-hidden="true" />
                  {prevActive > 0
                    ? `Rollback to gen-${prevActive}`
                    : "Rollback unavailable"}
                </Button>
              </div>

              <Separator />

              <Alert className="border-amber-200 bg-amber-50/70 text-amber-950 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-100">
                <AlertTriangle className="size-4" aria-hidden="true" />
                <AlertTitle>Synthetic-only delete guard</AlertTitle>
                <AlertDescription className="flex flex-col items-start gap-3">
                  <span>
                    Backend deletion accepts only explicit{" "}
                    <code className="font-mono text-xs">confirm_synthetic</code>{" "}
                    confirmation. Never use this control on real user jobs.
                  </span>
                  <Button
                    variant="destructive"
                    size="sm"
                    disabled={!tauriAvailable || busy !== "idle"}
                    onClick={() => {
                      setSyntheticChecked(false);
                      setConfirmAction({ kind: "delete_synthetic" });
                    }}
                  >
                    <Trash2 className="size-3.5" aria-hidden="true" />
                    Delete synthetic job directory...
                  </Button>
                </AlertDescription>
              </Alert>
            </CardContent>
          </Card>
        </>
      )}

      <AlertDialog
        open={confirmAction !== null}
        onOpenChange={(open) => {
          if (!open) {
            setConfirmAction(null);
            setSyntheticChecked(false);
          }
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {confirmAction?.kind === "activate"
                ? `Activate gen-${confirmAction.generation}?`
                : confirmAction?.kind === "rollback"
                  ? `Rollback adapter to gen-${prevActive}?`
                  : "Confirm synthetic-only deletion"}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {confirmAction?.kind === "activate"
                ? "Rust will verify the target generation manifest and state.bin checksum before atomically flipping CURRENT."
                : confirmAction?.kind === "rollback"
                  ? "Rust will verify the previous active generation and update CURRENT. The installed engine binary is unaffected."
                  : `This permanently deletes the entire selected directory (${
                      selections.job?.display_name ?? "unknown"
                    }) and all generations inside it.`}
            </AlertDialogDescription>
          </AlertDialogHeader>

          {confirmAction?.kind === "delete_synthetic" && (
            <div className="flex items-start gap-2.5 rounded-md border p-3">
              <Checkbox
                id="lt-confirm-synthetic"
                checked={syntheticChecked}
                onCheckedChange={(checked) =>
                  setSyntheticChecked(checked === true)
                }
              />
              <Label
                htmlFor="lt-confirm-synthetic"
                className="text-sm font-normal leading-snug"
              >
                I confirm this directory is a disposable synthetic test fixture
                and understand deletion is irreversible.
              </Label>
            </div>
          )}

          <AlertDialogFooter>
            <AlertDialogCancel
              onClick={() => {
                setConfirmAction(null);
                setSyntheticChecked(false);
              }}
            >
              Cancel
            </AlertDialogCancel>
            <AlertDialogAction
              variant={
                confirmAction?.kind === "delete_synthetic"
                  ? "destructive"
                  : "default"
              }
              disabled={
                confirmAction?.kind === "delete_synthetic" && !syntheticChecked
              }
              onClick={(event) => {
                if (
                  confirmAction?.kind === "delete_synthetic" &&
                  !syntheticChecked
                ) {
                  event.preventDefault();
                  return;
                }
                void executeConfirmed();
              }}
            >
              {confirmAction?.kind === "activate"
                ? "Confirm activate"
                : confirmAction?.kind === "rollback"
                  ? "Confirm rollback"
                  : "Erase synthetic fixture"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
