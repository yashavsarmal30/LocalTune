// SPDX-License-Identifier: Apache-2.0
import { useState } from "react";
import { AlertCircle, FolderOpen, Gauge, Info, Play } from "lucide-react";
import { toast } from "sonner";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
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
import { Field, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { formatBytesStr, formatFinite } from "@/lib/format";
import { getMemoryMatrix, pickSelection, runBench } from "@/lib/ipc";
import type {
  BenchView,
  DesktopError,
  MemoryMatrixView,
  SelectionKind,
  SelectionSummary,
} from "@/lib/types";
import type { SharedWorkbenchSelections } from "@/views/NewRunView";

interface BenchmarksViewProps {
  tauriAvailable: boolean;
  selections: SharedWorkbenchSelections;
  onUpdateSelection: (
    kind: SelectionKind,
    summary: SelectionSummary | null
  ) => void;
}

export function BenchmarksView({
  tauriAvailable,
  selections,
  onUpdateSelection,
}: BenchmarksViewProps) {
  const [seqLen, setSeqLen] = useState("4");
  const [loraRank, setLoraRank] = useState("2");
  const [loraAlpha, setLoraAlpha] = useState("4.0");
  const [warmupIters, setWarmupIters] = useState("1");
  const [measureIters, setMeasureIters] = useState("3");
  const [checkJournal, setCheckJournal] = useState(true);
  const [streamedMatrix, setStreamedMatrix] = useState(true);

  const [bench, setBench] = useState<BenchView | null>(null);
  const [matrix, setMatrix] = useState<MemoryMatrixView | null>(null);
  const [error, setError] = useState<DesktopError | null>(null);
  const [busy, setBusy] = useState<"idle" | "picking" | "bench" | "matrix">(
    "idle"
  );

  async function handlePickModel() {
    setError(null);
    setBusy("picking");
    const res = await pickSelection("model_dir");
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    if (res.data !== null) {
      onUpdateSelection("model_dir", res.data);
    }
  }

  async function handleRunBench() {
    if (!selections.model) {
      return;
    }
    const seq = Number(seqLen.trim());
    const rank = Number(loraRank.trim());
    const alpha = Number(loraAlpha.trim());
    const warmup = Number(warmupIters.trim());
    const measure = Number(measureIters.trim());
    if (
      !Number.isSafeInteger(seq) ||
      seq < 2 ||
      !Number.isSafeInteger(rank) ||
      rank < 1 ||
      !Number.isFinite(alpha) ||
      alpha <= 0 ||
      !Number.isSafeInteger(warmup) ||
      warmup < 0 ||
      !Number.isSafeInteger(measure) ||
      measure < 1
    ) {
      setError({
        code: "invalid_argument",
        exit_code: 2,
        message: "Benchmark parameters are out of range.",
        remedy:
          "Use seq_len >= 2, lora_rank >= 1, positive alpha, warmup >= 0, and measure >= 1.",
      });
      return;
    }
    setError(null);
    setBusy("bench");
    const res = await runBench({
      modelHandle: selections.model.handle,
      seqLen: seq,
      loraRank: rank,
      loraAlpha: alpha,
      warmupIters: warmup,
      measureIters: measure,
      checkJournal,
    });
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    setBench(res.data);
    toast.success(
      `Benchmark complete: mean ${formatFinite(res.data.step_ms.mean, 2)} ms/step.`
    );
  }

  async function handleRunMatrix() {
    setError(null);
    setBusy("matrix");
    const res = await getMemoryMatrix(streamedMatrix);
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    setMatrix(res.data);
    toast.success(
      `Computed ${res.data.streamed ? "streamed" : "dense"} memory matrix (${res.data.rows.length} rows).`
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">Benchmarks</h1>
        <p className="text-sm text-muted-foreground">
          Run local pure-Rust CPU step timings (
          <code className="font-mono text-xs">localtune.bench.v1</code>) and
          planner sweeps (
          <code className="font-mono text-xs">localtune.memory_matrix.v1</code>
          ).
        </p>
      </div>

      <Alert role="note">
        <Info className="size-4" aria-hidden="true" />
        <AlertTitle>Synthetic host disclaimer</AlertTitle>
        <AlertDescription>
          Numbers produced here measure synthetic desktop/host CPU runs or
          analytical planner formulas. They do <strong>not</strong> represent
          physical mobile device throughput, battery draw, or real pretrained
          model RSS.
        </AlertDescription>
      </Alert>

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

      <Card>
        <CardHeader>
          <CardTitle>Pure-Rust GPT-2 step benchmark</CardTitle>
          <CardDescription>
            {selections.model ? (
              <>
                Model handle:{" "}
                <code className="font-mono text-xs">
                  {selections.model.display_name}
                </code>
              </>
            ) : (
              "No model folder selected."
            )}
          </CardDescription>
          <CardAction>
            <Button
              variant="outline"
              size="sm"
              disabled={!tauriAvailable || busy !== "idle"}
              onClick={() => void handlePickModel()}
            >
              <FolderOpen className="size-3.5" aria-hidden="true" />
              {selections.model ? "Choose another" : "Select model folder"}
            </Button>
          </CardAction>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <Field>
              <FieldLabel htmlFor="lt-bench-seq">Sequence length</FieldLabel>
              <Input
                id="lt-bench-seq"
                className="tabular-nums"
                inputMode="numeric"
                value={seqLen}
                onChange={(e) => setSeqLen(e.target.value)}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="lt-bench-rank">LoRA rank</FieldLabel>
              <Input
                id="lt-bench-rank"
                className="tabular-nums"
                inputMode="numeric"
                value={loraRank}
                onChange={(e) => setLoraRank(e.target.value)}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="lt-bench-alpha">LoRA alpha</FieldLabel>
              <Input
                id="lt-bench-alpha"
                className="tabular-nums"
                inputMode="decimal"
                value={loraAlpha}
                onChange={(e) => setLoraAlpha(e.target.value)}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="lt-bench-warmup">Warmup iters</FieldLabel>
              <Input
                id="lt-bench-warmup"
                className="tabular-nums"
                inputMode="numeric"
                value={warmupIters}
                onChange={(e) => setWarmupIters(e.target.value)}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="lt-bench-measure">Measure iters</FieldLabel>
              <Input
                id="lt-bench-measure"
                className="tabular-nums"
                inputMode="numeric"
                value={measureIters}
                onChange={(e) => setMeasureIters(e.target.value)}
              />
            </Field>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Checkbox
                id="lt-check-journal"
                checked={checkJournal}
                onCheckedChange={(checked) => setCheckJournal(checked === true)}
              />
              <Label
                htmlFor="lt-check-journal"
                className="text-sm font-normal"
              >
                Check atomic journal write / verify / erase roundtrip
              </Label>
            </div>
            <Button
              disabled={!tauriAvailable || !selections.model || busy !== "idle"}
              onClick={() => void handleRunBench()}
            >
              <Play className="size-4" aria-hidden="true" />
              {busy === "bench" ? "Running..." : "Run benchmark"}
            </Button>
          </div>

          {busy === "bench" ? (
            <Skeleton className="h-36 w-full" />
          ) : !bench ? (
            <p className="text-sm text-muted-foreground">
              No benchmark measured yet. Select a GPT-2 model directory and run
              a benchmark to populate latency percentiles.
            </p>
          ) : (
            <div className="flex flex-col gap-2">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Metric</TableHead>
                    <TableHead className="text-right">Value</TableHead>
                    <TableHead>Unit / context</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody className="tabular-nums">
                  <TableRow>
                    <TableCell>Cold inspect / load</TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatFinite(bench.cold_inspect_ms, 2)} /{" "}
                      {formatFinite(bench.cold_load_ms, 2)}
                    </TableCell>
                    <TableCell className="text-muted-foreground">ms</TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>Step latency min / p50 / p95 / max</TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatFinite(bench.step_ms.min, 2)} /{" "}
                      {formatFinite(bench.step_ms.p50, 2)} /{" "}
                      {formatFinite(bench.step_ms.p95, 2)} /{" "}
                      {formatFinite(bench.step_ms.max, 2)}
                    </TableCell>
                    <TableCell className="text-muted-foreground">
                      ms ({bench.measure_iters} iters)
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>Mean step / throughput</TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatFinite(bench.step_ms.mean, 2)} ms /{" "}
                      {formatFinite(bench.tokens_per_sec, 1)}
                    </TableCell>
                    <TableCell className="text-muted-foreground">
                      tokens/sec ({bench.backend})
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>Trainable tensors / params</TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {bench.trainable_tensors} / {bench.trainable_params}
                    </TableCell>
                    <TableCell className="text-muted-foreground">
                      LoRA r={bench.lora_rank}
                    </TableCell>
                  </TableRow>
                  <TableRow>
                    <TableCell>Final SFT loss</TableCell>
                    <TableCell className="text-right font-mono text-xs">
                      {formatFinite(bench.final_loss, 6)}
                    </TableCell>
                    <TableCell className="text-muted-foreground">
                      finite check passed
                    </TableCell>
                  </TableRow>
                  {bench.journal_checked && (
                    <TableRow>
                      <TableCell>Journal roundtrip check</TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {bench.journal_ok ? "ok" : "failed"}
                      </TableCell>
                      <TableCell className="text-muted-foreground">
                        {formatBytesStr(bench.journal_state_bytes_str)}
                      </TableCell>
                    </TableRow>
                  )}
                </TableBody>
              </Table>
              <p className="text-xs text-muted-foreground">
                {bench.synthetic_disclaimer}
              </p>
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Memory admission matrix</CardTitle>
          <CardDescription>
            Compares analytical planning estimates for streamed versus dense
            attention/LM-head modes across reference model tiers.
          </CardDescription>
          <CardAction className="flex flex-wrap items-center gap-2">
            <Tabs
              value={streamedMatrix ? "streamed" : "dense"}
              onValueChange={(value) => setStreamedMatrix(value === "streamed")}
            >
              <TabsList>
                <TabsTrigger value="streamed">Streamed</TabsTrigger>
                <TabsTrigger value="dense">Dense</TabsTrigger>
              </TabsList>
            </Tabs>
            <Button
              variant="outline"
              size="sm"
              disabled={!tauriAvailable || busy !== "idle"}
              onClick={() => void handleRunMatrix()}
            >
              <Gauge className="size-3.5" aria-hidden="true" />
              {busy === "matrix" ? "Computing..." : "Compute matrix"}
            </Button>
          </CardAction>
        </CardHeader>
        <CardContent>
          {busy === "matrix" ? (
            <Skeleton className="h-36 w-full" />
          ) : !matrix ? (
            <p className="text-sm text-muted-foreground">
              No matrix computed yet. Toggle <strong>Streamed</strong> or{" "}
              <strong>Dense</strong> and click <strong>Compute matrix</strong>.
            </p>
          ) : (
            <div className="flex flex-col gap-2">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Tier</TableHead>
                    <TableHead>Family</TableHead>
                    <TableHead>Objective</TableHead>
                    <TableHead>Admission</TableHead>
                    <TableHead>Limiting resource</TableHead>
                    <TableHead className="text-right">Predicted peak</TableHead>
                    <TableHead className="text-right">
                      Checkpoint disk
                    </TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody className="tabular-nums">
                  {matrix.rows.map((row) => (
                    <TableRow key={`${row.tier}-${row.objective}`}>
                      <TableCell className="font-mono text-xs">
                        {row.tier}
                      </TableCell>
                      <TableCell>{row.family}</TableCell>
                      <TableCell className="font-mono text-xs">
                        {row.objective}
                      </TableCell>
                      <TableCell>
                        <Badge
                          variant="outline"
                          className={
                            row.admitted
                              ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
                              : "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-200"
                          }
                        >
                          {row.admitted ? "Admitted" : "Refused"}
                        </Badge>
                      </TableCell>
                      <TableCell className="font-mono text-xs">
                        {row.limiting_resource}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {formatBytesStr(row.predicted_peak_bytes)}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {formatBytesStr(row.checkpoint_disk_bytes)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
              <p className="text-xs text-muted-foreground">
                {matrix.synthetic_model_disclaimer}
              </p>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
