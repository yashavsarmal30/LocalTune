// SPDX-License-Identifier: Apache-2.0
import { useState } from "react";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  FolderCog,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  Square,
} from "lucide-react";
import { toast } from "sonner";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  AlertDialog,
  AlertDialogAction,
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
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { formatBytesStr, formatFinite, shortDigest } from "@/lib/format";
import {
  evaluateJob,
  getLatestSnapshot,
  pickSelection,
  requestCancel,
  requestPause,
  resumeSftJob,
  verifyJob,
} from "@/lib/ipc";
import type {
  DesktopError,
  JobSnapshot,
  PlanView,
  RunActionResult,
  SelectionKind,
  SelectionSummary,
} from "@/lib/types";
import type { SharedWorkbenchSelections } from "@/views/NewRunView";

interface RunsViewProps {
  tauriAvailable: boolean;
  selections: SharedWorkbenchSelections;
  activePlan: PlanView | null;
  snapshot: JobSnapshot | null;
  lastAction: RunActionResult | null;
  onUpdateSelection: (
    kind: SelectionKind,
    summary: SelectionSummary | null
  ) => void;
  onSnapshotUpdated: (snapshot: JobSnapshot) => void;
  onActionRecorded: (result: RunActionResult) => void;
  onNavigateToNewRun: () => void;
}

export function RunsView({
  tauriAvailable,
  selections,
  activePlan,
  snapshot,
  lastAction,
  onUpdateSelection,
  onSnapshotUpdated,
  onActionRecorded,
  onNavigateToNewRun,
}: RunsViewProps) {
  const [busy, setBusy] = useState<
    "idle" | "picking" | "verifying" | "resuming" | "evaluating" | "refreshing"
  >("idle");
  const [error, setError] = useState<DesktopError | null>(null);
  const [liveStatus, setLiveStatus] = useState<string>("");
  const [resumeMaxUpdates, setResumeMaxUpdates] = useState<string>("1");
  const [resumePauseAfter, setResumePauseAfter] = useState<string>("0");
  const [confirmKind, setConfirmKind] = useState<"pause" | "cancel" | null>(
    null
  );

  async function handlePick(kind: SelectionKind) {
    setError(null);
    setBusy("picking");
    const res = await pickSelection(kind);
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    if (res.data !== null) {
      onUpdateSelection(kind, res.data);
    }
  }

  async function handleRefreshSnapshot() {
    setError(null);
    setBusy("refreshing");
    const res = await getLatestSnapshot();
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    onSnapshotUpdated(res.data);
    const msg = `Snapshot loaded: state ${res.data.state}, generation ${res.data.generation}.`;
    setLiveStatus(msg);
    toast.success(msg);
  }

  async function handleVerify() {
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
    const msg = `Journal verified: generation ${res.data.generation}, lifecycle ${res.data.lifecycle}, step ${res.data.global_step}.`;
    setLiveStatus(msg);
    toast.success(msg);
  }

  async function handleResume() {
    if (
      !activePlan ||
      !activePlan.admitted ||
      !activePlan.runnable ||
      !selections.model ||
      !selections.data ||
      !selections.config ||
      !selections.job
    ) {
      return;
    }
    const maxUpdates = Number(resumeMaxUpdates.trim());
    const pauseAfter = Number(resumePauseAfter.trim());
    if (
      !Number.isSafeInteger(maxUpdates) ||
      maxUpdates < 1 ||
      !Number.isSafeInteger(pauseAfter) ||
      pauseAfter < 0
    ) {
      setError({
        code: "invalid_argument",
        exit_code: 2,
        message: "Resume update counts must be valid integers.",
        remedy:
          "Use max updates >= 1 and pause-after-update >= 0 before resuming.",
      });
      return;
    }
    setError(null);
    setBusy("resuming");
    const res = await resumeSftJob({
      modelHandle: selections.model.handle,
      dataHandle: selections.data.handle,
      configHandle: selections.config.handle,
      jobHandle: selections.job.handle,
      expectedPlanId: activePlan.plan_id,
      maxUpdates,
      pauseAfterUpdate: pauseAfter,
      availableMemoryBytesStr: activePlan.available_memory_bytes_str,
      availableDiskBytesStr: activePlan.available_disk_bytes_str,
    });
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    onActionRecorded(res.data);
    const msg = `Run resumed: generation ${res.data.generation}, lifecycle ${res.data.lifecycle}, global step ${res.data.global_step}.`;
    setLiveStatus(msg);
    toast.success(msg);
  }

  async function handleEvaluate() {
    if (!selections.model || !selections.data || !selections.job) {
      return;
    }
    setError(null);
    setBusy("evaluating");
    const res = await evaluateJob(
      selections.model.handle,
      selections.data.handle,
      selections.job.handle
    );
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    onActionRecorded(res.data);
    const msg = `Evaluation completed for generation ${res.data.generation}. Eval loss ${formatFinite(res.data.eval_loss)}.`;
    setLiveStatus(msg);
    toast.success(msg);
  }

  async function handleRequestPause() {
    setError(null);
    const res = await requestPause();
    if (!res.ok) {
      setError(res.error);
      return;
    }
    onSnapshotUpdated(res.data);
    const msg = "Pause requested — waiting for optimizer step boundary.";
    setLiveStatus(msg);
    toast.info(msg);
  }

  async function handleRequestCancel() {
    setConfirmKind(null);
    setError(null);
    const res = await requestCancel();
    if (!res.ok) {
      setError(res.error);
      return;
    }
    onSnapshotUpdated(res.data);
    const msg = "Cancellation requested — CURRENT checkpoint will remain intact.";
    setLiveStatus(msg);
    toast.info(msg);
  }

  const effectiveSnap = lastAction?.snapshot ?? snapshot;
  const lifecycle = effectiveSnap?.lifecycle || effectiveSnap?.state || null;
  const stateLabel = effectiveSnap?.state ?? null;
  const currentGen = effectiveSnap?.generation ?? 0;
  const globalStep = effectiveSnap?.global_step ?? 0;
  const totalSteps = effectiveSnap?.total_steps ?? null;
  const progressPct =
    totalSteps !== null && totalSteps > 0
      ? Math.min(100, Math.round((globalStep / totalSteps) * 100))
      : null;

  const badgeClassName =
    lifecycle === "active" || lifecycle === "candidate"
      ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
      : lifecycle === "paused" || lifecycle === "pausing"
        ? "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-200"
        : lifecycle === "failed" || lifecycle === "cancelled"
          ? "border-red-200 bg-red-50 text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200"
          : "";

  const canResume = Boolean(
    tauriAvailable &&
      activePlan &&
      activePlan.admitted &&
      activePlan.runnable &&
      selections.model &&
      selections.data &&
      selections.config &&
      selections.job &&
      lifecycle === "paused" &&
      busy === "idle"
  );
  const canEvaluate = Boolean(
    tauriAvailable &&
      selections.model &&
      selections.data &&
      selections.job &&
      busy === "idle"
  );
  const recentLosses = effectiveSnap?.recent_losses ?? [];

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">Runs</h1>
        <p className="text-sm text-muted-foreground">
          Verify journal integrity, inspect measured training metrics, resume a
          paused run from its durable checkpoint, or evaluate a holdout JSONL v1
          file without mutating training state.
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

      {!selections.job &&
      (!effectiveSnap ||
        (effectiveSnap.job_id === 0 && effectiveSnap.generation === 0)) ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <Activity aria-hidden="true" />
            </EmptyMedia>
            <EmptyTitle>No job selected</EmptyTitle>
            <EmptyDescription>
              LocalTune does not scan arbitrary user folders on startup. Pick an
              existing job directory to verify its journal, or configure a new
              training run.
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent className="flex-row flex-wrap justify-center gap-2">
            <Button onClick={onNavigateToNewRun}>Go to New run</Button>
            <Button
              variant="outline"
              disabled={!tauriAvailable || busy !== "idle"}
              onClick={() => void handlePick("job_dir")}
            >
              <FolderCog className="size-4" aria-hidden="true" />
              Select job folder
            </Button>
          </EmptyContent>
        </Empty>
      ) : null}

      <Card>
        <CardHeader>
          <CardTitle>Job status and actions</CardTitle>
          <CardDescription>
            {selections.job ? (
              <>
                Job handle:{" "}
                <code className="font-mono text-xs">
                  {selections.job.display_name}
                </code>
              </>
            ) : (
              "No job folder selected."
            )}
          </CardDescription>
          <CardAction className="flex flex-wrap items-center gap-1.5">
            {lifecycle && (
              <Badge variant="outline" className={badgeClassName}>
                {lifecycle}
              </Badge>
            )}
            {currentGen > 0 && (
              <Badge variant="secondary" className="font-mono tabular-nums">
                gen-{currentGen}
              </Badge>
            )}
          </CardAction>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              disabled={!tauriAvailable || busy !== "idle"}
              onClick={() => void handlePick("job_dir")}
            >
              <FolderCog className="size-3.5" aria-hidden="true" />
              {selections.job ? "Choose another job" : "Select job folder"}
            </Button>
            <Button
              variant="outline"
              size="sm"
              disabled={!tauriAvailable || !selections.job || busy !== "idle"}
              onClick={() => void handleVerify()}
            >
              <ShieldCheck className="size-3.5" aria-hidden="true" />
              {busy === "verifying" ? "Verifying..." : "Verify journal"}
            </Button>
            <Button
              variant="outline"
              size="sm"
              disabled={!tauriAvailable || busy !== "idle"}
              onClick={() => void handleRefreshSnapshot()}
            >
              <RefreshCw className="size-3.5" aria-hidden="true" />
              {busy === "refreshing" ? "Refreshing..." : "Refresh snapshot"}
            </Button>
            <Button
              variant="outline"
              size="sm"
              disabled={!canEvaluate}
              onClick={() => void handleEvaluate()}
            >
              {busy === "evaluating" ? "Evaluating..." : "Evaluate holdout"}
            </Button>
            <Button
              variant="outline"
              size="sm"
              disabled={!tauriAvailable || stateLabel !== "running"}
              onClick={() => void handleRequestPause()}
            >
              <Pause className="size-3.5" aria-hidden="true" />
              {stateLabel === "pausing" ? "Pausing..." : "Pause"}
            </Button>
            <Button
              variant="destructive"
              size="sm"
              disabled={
                !tauriAvailable ||
                (stateLabel !== "running" && stateLabel !== "pausing")
              }
              onClick={() => setConfirmKind("cancel")}
            >
              <Square className="size-3.5" aria-hidden="true" />
              {stateLabel === "cancelling" ? "Cancelling..." : "Cancel"}
            </Button>
          </div>

          {progressPct !== null && (
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between text-xs tabular-nums">
                <span className="text-muted-foreground">Committed steps</span>
                <span className="font-medium">
                  {globalStep} / {totalSteps} ({progressPct}%)
                </span>
              </div>
              <Progress
                value={progressPct}
                aria-label="Committed training progress"
              />
            </div>
          )}

          <Tabs defaultValue="overview" className="w-full">
            <TabsList>
              <TabsTrigger value="overview">Overview</TabsTrigger>
              <TabsTrigger value="metrics">
                Measured losses ({recentLosses.length})
              </TabsTrigger>
              <TabsTrigger value="resume">Resume paused run</TabsTrigger>
            </TabsList>

            <TabsContent value="overview" className="pt-3">
              <Table>
                <TableBody className="tabular-nums">
                  <TableRow>
                    <TableCell className="text-muted-foreground">
                      Host state / seq
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {stateLabel ?? "—"} / #{effectiveSnap?.sequence ?? 0}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">
                      Global step
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {globalStep}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">
                      Final / last loss
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatFinite(
                        lastAction?.final_loss ??
                          effectiveSnap?.last_loss ??
                          null
                      )}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">
                      Eval loss
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatFinite(
                        lastAction?.eval_loss ??
                          effectiveSnap?.eval_loss ??
                          null
                      )}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">
                      State size
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatBytesStr(lastAction?.state_bytes_str)}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">
                      State SHA-256
                    </TableCell>
                    <TableCell
                      className="text-right font-mono text-xs"
                      title={
                        lastAction?.state_sha256 ||
                        effectiveSnap?.state_sha256 ||
                        ""
                      }
                    >
                      {shortDigest(
                        lastAction?.state_sha256 ||
                          effectiveSnap?.state_sha256 ||
                          null
                      )}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">
                      Frozen base digest
                    </TableCell>
                    <TableCell
                      className="text-right font-mono text-xs"
                      title={
                        lastAction?.frozen_base_digest ||
                        effectiveSnap?.frozen_base_digest ||
                        ""
                      }
                    >
                      {shortDigest(
                        lastAction?.frozen_base_digest ||
                          effectiveSnap?.frozen_base_digest ||
                          null
                      )}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell className="text-muted-foreground">
                      Backend
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {lastAction?.backend || effectiveSnap?.backend || "—"}
                    </TableCell>
                  </TableRow>
                </TableBody>
              </Table>
            </TabsContent>

            <TabsContent value="metrics" className="pt-3">
              {recentLosses.length === 0 ? (
                <p className="text-sm text-muted-foreground">
                  No step metrics recorded yet. Finite measured loss samples
                  (bounded to 64) appear here only after real training steps
                  report from the desktop host.
                </p>
              ) : (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Sample #</TableHead>
                      <TableHead className="text-right">
                        Measured loss
                      </TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody className="tabular-nums">
                    {recentLosses.map((loss, idx) => (
                      <TableRow key={idx}>
                        <TableCell>{idx + 1}</TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatFinite(loss, 6)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}
            </TabsContent>

            <TabsContent value="resume" className="flex flex-col gap-4 pt-3">
              <div className="flex flex-wrap items-end gap-4">
                <Field className="w-44">
                  <FieldLabel htmlFor="lt-resume-max">
                    Resume max updates
                  </FieldLabel>
                  <Input
                    id="lt-resume-max"
                    className="tabular-nums"
                    inputMode="numeric"
                    value={resumeMaxUpdates}
                    onChange={(e) => setResumeMaxUpdates(e.target.value)}
                  />
                </Field>
                <Field className="w-44">
                  <FieldLabel htmlFor="lt-resume-pause">
                    Pause after update
                  </FieldLabel>
                  <Input
                    id="lt-resume-pause"
                    className="tabular-nums"
                    inputMode="numeric"
                    value={resumePauseAfter}
                    onChange={(e) => setResumePauseAfter(e.target.value)}
                  />
                </Field>
                <Button
                  disabled={!canResume}
                  onClick={() => void handleResume()}
                >
                  <Play className="size-4" aria-hidden="true" />
                  {busy === "resuming" ? "Resuming..." : "Resume paused run"}
                </Button>
              </div>
              <Separator />
              <FieldDescription>
                Resume requires a verified paused checkpoint, selected
                model/data/config/job handles, and a current admitted runnable
                plan from New run. LocalTune does not run jobs in the background
                after app exit.
              </FieldDescription>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>

      {effectiveSnap?.warning && (
        <Alert
          role="status"
          className="border-amber-200 bg-amber-50/70 text-amber-950 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-100"
        >
          <AlertTriangle className="size-4" aria-hidden="true" />
          <AlertTitle>Host warning</AlertTitle>
          <AlertDescription>{effectiveSnap.warning}</AlertDescription>
        </Alert>
      )}

      <AlertDialog
        open={confirmKind !== null}
        onOpenChange={(open) => {
          if (!open) {
            setConfirmKind(null);
          }
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Cancel active training run?</AlertDialogTitle>
            <AlertDialogDescription>
              LocalTune will stop cooperatively at the next optimizer step
              boundary and preserve the last committed generation in{" "}
              <code className="font-mono text-xs">CURRENT</code> without
              corrupting checkpoint state.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogAction onClick={() => setConfirmKind(null)}>
              Keep running
            </AlertDialogAction>
            <AlertDialogAction
              variant="destructive"
              onClick={() => void handleRequestCancel()}
            >
              Request cancel
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
