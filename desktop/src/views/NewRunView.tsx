// SPDX-License-Identifier: Apache-2.0
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileCode2,
  FileText,
  FolderCog,
  FolderOpen,
  HardDrive,
  HelpCircle,
  Info,
  Play,
  RefreshCw,
} from "lucide-react";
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
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import {
  Field,
  FieldDescription,
  FieldGroup,
  FieldLabel,
  FieldSet,
} from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  formatBytesStr,
  formatExactBytesStr,
  nextRequestId,
  parseNonNegativeIntString,
  shortDigest,
} from "@/lib/format";
import {
  inspectData,
  inspectModel,
  pickSelection,
  planRun,
  startSftJob,
} from "@/lib/ipc";
import type {
  DataInspectView,
  DesktopCapabilities,
  DesktopError,
  HostSummary,
  ModelInspectView,
  ObjectiveId,
  PlanView,
  RunActionResult,
  SelectionKind,
  SelectionSummary,
} from "@/lib/types";

export interface SharedWorkbenchSelections {
  model: SelectionSummary | null;
  data: SelectionSummary | null;
  config: SelectionSummary | null;
  job: SelectionSummary | null;
}

interface NewRunViewProps {
  tauriAvailable: boolean;
  capabilities: DesktopCapabilities | null;
  hostProbe: HostSummary | null;
  selections: SharedWorkbenchSelections;
  onUpdateSelection: (
    kind: SelectionKind,
    summary: SelectionSummary | null
  ) => void;
  onPlanChanged: (plan: PlanView | null) => void;
  onJobStarted: (result: RunActionResult) => void;
  onNavigateToRuns: () => void;
}

interface HyperparamsState {
  objective: ObjectiveId;
  loraRank: string;
  loraAlpha: string;
  sequenceLength: string;
  maxUpdates: string;
  pauseAfterUpdate: string;
  memCapBytes: string;
}

const DEFAULT_PARAMS: HyperparamsState = {
  objective: "sft_lora",
  loraRank: "2",
  loraAlpha: "4.0",
  sequenceLength: "32",
  maxUpdates: "2",
  pauseAfterUpdate: "0",
  memCapBytes: "536870912",
};

function parsePositiveInt(raw: string): number | null {
  if (!/^\d+$/.test(raw.trim())) {
    return null;
  }
  const n = Number(raw.trim());
  if (!Number.isSafeInteger(n) || n < 1) {
    return null;
  }
  return n;
}

function parseNonNegativeInt(raw: string): number | null {
  if (!/^\d+$/.test(raw.trim())) {
    return null;
  }
  const n = Number(raw.trim());
  if (!Number.isSafeInteger(n) || n < 0) {
    return null;
  }
  return n;
}

function parsePositiveFloat(raw: string): number | null {
  const n = Number(raw.trim());
  if (!Number.isFinite(n) || n <= 0) {
    return null;
  }
  return n;
}

export function NewRunView({
  tauriAvailable,
  capabilities,
  hostProbe,
  selections,
  onUpdateSelection,
  onPlanChanged,
  onJobStarted,
  onNavigateToRuns,
}: NewRunViewProps) {
  const [params, setParams] = useState<HyperparamsState>(DEFAULT_PARAMS);
  const [modelInfo, setModelInfo] = useState<ModelInspectView | null>(null);
  const [dataInfo, setDataInfo] = useState<DataInspectView | null>(null);
  const [plan, setPlan] = useState<PlanView | null>(null);
  const [error, setError] = useState<DesktopError | null>(null);
  const [formNotice, setFormNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<
    "idle" | "picking" | "inspecting" | "planning" | "starting"
  >("idle");

  const modelReqRef = useRef<number>(0);
  const dataReqRef = useRef<number>(0);
  const planReqRef = useRef<number>(0);
  const alertRef = useRef<HTMLDivElement | null>(null);

  const hasAnySelection = Boolean(
    selections.model || selections.data || selections.config || selections.job
  );

  useEffect(() => {
    if (error && alertRef.current) {
      alertRef.current.focus();
    }
  }, [error]);

  function invalidatePlan(reason?: string) {
    planReqRef.current = 0;
    setPlan(null);
    onPlanChanged(null);
    if (reason) {
      setFormNotice(reason);
    }
  }

  function updateParam<K extends keyof HyperparamsState>(
    key: K,
    value: HyperparamsState[K]
  ) {
    setParams((prev) => ({ ...prev, [key]: value }));
    if (plan !== null) {
      invalidatePlan("Parameters changed. Re-run admission planning.");
    }
  }

  const objectiveAvailability = useMemo(() => {
    const runnable = new Set(capabilities?.runnable_objectives ?? []);
    const inspectable = new Set(capabilities?.inspectable_objectives ?? []);
    const describe = (id: ObjectiveId) => {
      if (runnable.has(id)) {
        return { runnable: true, note: "Runnable (pure-Rust CPU)" };
      }
      if (inspectable.has(id)) {
        return {
          runnable: false,
          note: "Inspect/plan only (not runnable on current backend)",
        };
      }
      return { runnable: false, note: "Unavailable in current host" };
    };
    return {
      sft_lora: describe("sft_lora"),
      dpo_lora: describe("dpo_lora"),
      kto_lora: describe("kto_lora"),
    };
  }, [capabilities]);

  async function runModelInspect(handle: number) {
    const reqId = nextRequestId();
    modelReqRef.current = reqId;
    setBusy("inspecting");
    setError(null);
    const res = await inspectModel(handle, reqId);
    if (modelReqRef.current !== reqId) {
      return;
    }
    setBusy("idle");
    if (!res.ok) {
      setModelInfo(null);
      setError(res.error);
      return;
    }
    if (res.data.request_id !== reqId) {
      return;
    }
    setModelInfo(res.data);
    toast.success(`Inspected ${res.data.family} model (${res.data.tensor_count} tensors).`);
  }

  async function runDataInspect(handle: number, objective: ObjectiveId) {
    const reqId = nextRequestId();
    dataReqRef.current = reqId;
    setBusy("inspecting");
    setError(null);
    const res = await inspectData(handle, objective, reqId);
    if (dataReqRef.current !== reqId) {
      return;
    }
    setBusy("idle");
    if (!res.ok) {
      setDataInfo(null);
      setError(res.error);
      return;
    }
    if (res.data.request_id !== reqId) {
      return;
    }
    setDataInfo(res.data);
    toast.success(`Validated ${res.data.rows} dataset rows (${res.data.objective}).`);
  }

  async function handlePick(kind: SelectionKind) {
    setError(null);
    setFormNotice(null);
    setBusy("picking");
    const res = await pickSelection(kind);
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    if (res.data === null) {
      return;
    }

    onUpdateSelection(kind, res.data);
    invalidatePlan("Local selection updated. Re-run admission planning.");

    if (kind === "model_dir") {
      setModelInfo(null);
      await runModelInspect(res.data.handle);
    } else if (kind === "dataset_file") {
      setDataInfo(null);
      await runDataInspect(res.data.handle, params.objective);
    } else {
      toast.success(`Selected ${res.data.display_name}.`);
    }
  }

  async function handlePlanSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    setFormNotice(null);

    if (!selections.model) {
      setError({
        code: "missing_selection",
        exit_code: 2,
        message: "Select a local model folder before running admission planning.",
        remedy: "Choose a model directory using the picker above.",
      });
      return;
    }

    const loraRank = parsePositiveInt(params.loraRank);
    const loraAlpha = parsePositiveFloat(params.loraAlpha);
    const sequenceLength = parsePositiveInt(params.sequenceLength);
    const memCapBytesStr = parseNonNegativeIntString(params.memCapBytes);

    if (
      loraRank === null ||
      loraAlpha === null ||
      sequenceLength === null ||
      sequenceLength < 2 ||
      memCapBytesStr === null
    ) {
      setError({
        code: "invalid_argument",
        exit_code: 2,
        message: "One or more plan parameters are invalid.",
        remedy:
          "Enter positive integers for LoRA rank, sequence length >= 2, finite positive alpha, and a non-negative integer memory cap in bytes.",
      });
      return;
    }

    const availMemStr = hostProbe?.available_memory_bytes_str ?? "0";
    const availDiskStr = hostProbe?.available_disk_bytes_str ?? "0";

    const reqId = nextRequestId();
    planReqRef.current = reqId;
    setBusy("planning");
    const res = await planRun({
      model_handle: selections.model.handle,
      config_handle: selections.config ? selections.config.handle : null,
      objective: params.objective,
      sequence_length: sequenceLength,
      lora_rank: loraRank,
      lora_alpha: loraAlpha,
      mem_cap_bytes_str: memCapBytesStr,
      available_memory_bytes_str: availMemStr,
      available_disk_bytes_str: availDiskStr,
      request_id: reqId,
    });
    if (planReqRef.current !== reqId) {
      return;
    }
    setBusy("idle");
    if (!res.ok) {
      invalidatePlan();
      setError(res.error);
      return;
    }
    if (res.data.request_id !== reqId) {
      return;
    }
    setPlan(res.data);
    onPlanChanged(res.data.admitted && res.data.runnable ? res.data : null);
    if (!res.data.admitted) {
      setError({
        code: "budget_refused",
        exit_code: res.data.exit_code || 4,
        message: `${res.data.reason} (limiting resource: ${res.data.limiting_resource})`,
        remedy:
          res.data.alternative ||
          "Reduce sequence length or LoRA rank and plan again.",
      });
    } else {
      toast.success(`Admission plan ${shortDigest(res.data.plan_id, 8)} accepted.`);
    }
  }

  async function handleStart() {
    if (
      !plan ||
      !plan.admitted ||
      !plan.runnable ||
      !selections.model ||
      !selections.data ||
      !selections.config ||
      !selections.job ||
      busy !== "idle"
    ) {
      return;
    }
    const maxUpdates = parsePositiveInt(params.maxUpdates);
    const pauseAfter = parseNonNegativeInt(params.pauseAfterUpdate);
    if (maxUpdates === null || pauseAfter === null) {
      setError({
        code: "invalid_argument",
        exit_code: 2,
        message: "Update counts are invalid.",
        remedy:
          "Use max updates >= 1 and pause-after-update >= 0 before starting.",
      });
      return;
    }
    setError(null);
    setBusy("starting");
    const res = await startSftJob({
      modelHandle: selections.model.handle,
      dataHandle: selections.data.handle,
      configHandle: selections.config.handle,
      jobHandle: selections.job.handle,
      expectedPlanId: plan.plan_id,
      maxUpdates,
      pauseAfterUpdate: pauseAfter,
      availableMemoryBytesStr: plan.available_memory_bytes_str,
      availableDiskBytesStr: plan.available_disk_bytes_str,
    });
    setBusy("idle");
    if (!res.ok) {
      setError(res.error);
      return;
    }
    invalidatePlan();
    onJobStarted(res.data);
    toast.success(`Started training job (gen-${res.data.generation}).`);
    onNavigateToRuns();
  }

  const startBlockedReason = !tauriAvailable
    ? "Unavailable outside Tauri v2 desktop host."
    : !plan
      ? "Run admission planning first."
      : !plan.admitted
        ? "Admission plan refused (exit 4). Adjust parameters and re-plan."
        : !plan.runnable
          ? `Planned model/objective (${plan.model_family} / ${plan.objective}) is not runnable on the current pure-Rust backend.`
          : !selections.model
            ? "Select a model folder."
            : !selections.data
              ? "Select a validated JSONL v1 dataset."
              : !selections.config
                ? "Select a localtune.plan.v1 config JSON file (required by start_sft_job)."
                : !selections.job
                  ? "Select a job checkpoint directory."
                  : null;

  const pickerDefs = [
    {
      kind: "model_dir" as const,
      label: "Model folder (required)",
      selected: selections.model,
      chooseLabel: "Choose model folder",
      icon: FolderOpen,
    },
    {
      kind: "dataset_file" as const,
      label: "JSONL v1 dataset (required)",
      selected: selections.data,
      chooseLabel: "Choose dataset",
      icon: FileText,
    },
    {
      kind: "config_file" as const,
      label: "Plan config JSON (required to start)",
      selected: selections.config,
      chooseLabel: "Choose config JSON",
      icon: FileCode2,
    },
    {
      kind: "job_dir" as const,
      label: "Job directory (required to start)",
      selected: selections.job,
      chooseLabel: "Choose job folder",
      icon: FolderCog,
    },
  ];

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">New run</h1>
        <p className="text-sm text-muted-foreground">
          Inspect local model metadata without allocating weights, validate a
          strict JSONL v1 dataset, and pass memory/disk admission before
          creating any checkpoint directory.
        </p>
      </div>

      {error && (
        <Alert
          ref={alertRef}
          tabIndex={-1}
          variant={error.exit_code === 4 ? "default" : "destructive"}
          className={
            error.exit_code === 4
              ? "border-amber-200 bg-amber-50/70 text-amber-950 focus:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-100"
              : "focus:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          }
        >
          {error.exit_code === 4 ? (
            <AlertTriangle className="size-4" aria-hidden="true" />
          ) : (
            <AlertCircle className="size-4" aria-hidden="true" />
          )}
          <AlertTitle>
            {error.exit_code === 4
              ? "Admission refused (exit 4)"
              : `Error (${error.code}, exit ${error.exit_code})`}
          </AlertTitle>
          <AlertDescription>
            {error.message} {error.remedy}
          </AlertDescription>
        </Alert>
      )}

      {formNotice && (
        <Alert role="status">
          <Info className="size-4" aria-hidden="true" />
          <AlertDescription>{formNotice}</AlertDescription>
        </Alert>
      )}

      {!hasAnySelection && (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <HardDrive aria-hidden="true" />
            </EmptyMedia>
            <EmptyTitle>No local files selected yet</EmptyTitle>
            <EmptyDescription>
              LocalTune keeps all files offline on this machine. Select a model
              folder with <code className="font-mono text-xs">config.json</code>,
              tokenizer files, and{" "}
              <code className="font-mono text-xs">safetensors</code> weights,
              plus a strict JSONL v1 dataset, a{" "}
              <code className="font-mono text-xs">localtune.plan.v1</code>{" "}
              config JSON, and a job checkpoint folder.
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent className="flex-row flex-wrap justify-center gap-2">
            <Button
              disabled={!tauriAvailable || busy !== "idle"}
              onClick={() => void handlePick("model_dir")}
            >
              <FolderOpen className="size-4" aria-hidden="true" />
              Select model folder
            </Button>
            <Button
              variant="outline"
              disabled={!tauriAvailable || busy !== "idle"}
              onClick={() => void handlePick("dataset_file")}
            >
              <FileText className="size-4" aria-hidden="true" />
              Select dataset file
            </Button>
          </EmptyContent>
        </Empty>
      )}

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_380px]">
        <form
          className="flex min-w-0 flex-col gap-5"
          onSubmit={(event) => void handlePlanSubmit(event)}
          noValidate
        >
          <Card>
            <CardHeader>
              <CardTitle>1. Local inputs</CardTitle>
              <CardDescription>
                Native pickers register paths strictly inside Rust handles.
                Canceling a dialog preserves your previous selection.
              </CardDescription>
              {busy !== "idle" && (
                <CardAction>
                  <Badge variant="secondary" role="status">
                    Working: {busy}
                  </Badge>
                </CardAction>
              )}
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              <div className="grid gap-3 md:grid-cols-2">
                {pickerDefs.map((item) => {
                  const Icon = item.icon;
                  const selected = item.selected;
                  return (
                    <div
                      key={item.kind}
                      className="flex flex-col justify-between gap-3 rounded-lg border bg-muted/20 p-3.5"
                    >
                      <div className="flex flex-col gap-1">
                        <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                          <Icon className="size-3.5" aria-hidden="true" />
                          <span>{item.label}</span>
                        </div>
                        <div className="truncate text-sm font-medium">
                          {selected ? (
                            <span
                              className="font-mono text-xs"
                              title={selected.display_name}
                            >
                              {selected.display_name}
                            </span>
                          ) : (
                            <span className="font-normal text-muted-foreground">
                              Not selected
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          disabled={!tauriAvailable || busy !== "idle"}
                          onClick={() => void handlePick(item.kind)}
                        >
                          {selected ? "Choose another" : item.chooseLabel}
                        </Button>
                        {item.kind === "model_dir" && selected && (
                          <Button
                            type="button"
                            variant="ghost"
                            size="sm"
                            disabled={!tauriAvailable || busy !== "idle"}
                            onClick={() => void runModelInspect(selected.handle)}
                          >
                            <RefreshCw className="size-3.5" aria-hidden="true" />
                            Retry
                          </Button>
                        )}
                        {item.kind === "dataset_file" && selected && (
                          <Button
                            type="button"
                            variant="ghost"
                            size="sm"
                            disabled={!tauriAvailable || busy !== "idle"}
                            onClick={() =>
                              void runDataInspect(
                                selected.handle,
                                params.objective
                              )
                            }
                          >
                            <RefreshCw className="size-3.5" aria-hidden="true" />
                            Retry
                          </Button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              {busy === "inspecting" && (
                <div className="flex flex-col gap-2 pt-2">
                  <Skeleton className="h-4 w-48" />
                  <Skeleton className="h-24 w-full" />
                </div>
              )}

              {modelInfo && (
                <>
                  <Separator />
                  <div className="flex flex-col gap-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold">
                        Model inspection summary
                      </h3>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Badge
                          variant="secondary"
                          className="border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
                        >
                          {modelInfo.family} / {modelInfo.model_type}
                        </Badge>
                        <Badge
                          variant={modelInfo.runnable_sft ? "default" : "outline"}
                        >
                          {modelInfo.runnable_sft
                            ? "SFT runnable"
                            : "Inspect/plan only"}
                        </Badge>
                      </div>
                    </div>
                    <Table>
                      <TableBody className="tabular-nums">
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Hidden / layers / heads
                          </TableCell>
                          <TableCell className="text-right font-mono text-xs">
                            {modelInfo.hidden_size} /{" "}
                            {modelInfo.num_hidden_layers} /{" "}
                            {modelInfo.num_attention_heads} (KV{" "}
                            {modelInfo.num_key_value_heads})
                          </TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Vocab / max context
                          </TableCell>
                          <TableCell className="text-right font-mono text-xs">
                            {modelInfo.vocab_size} /{" "}
                            {modelInfo.max_position_embeddings}
                          </TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Shards / tensors
                          </TableCell>
                          <TableCell className="text-right font-mono text-xs">
                            {modelInfo.shard_count} / {modelInfo.tensor_count}
                          </TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Raw / FP32 est. bytes
                          </TableCell>
                          <TableCell className="text-right font-mono text-xs">
                            {formatBytesStr(modelInfo.total_tensor_bytes_str)} /{" "}
                            {formatBytesStr(modelInfo.estimated_fp32_bytes_str)}
                          </TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Dtypes
                          </TableCell>
                          <TableCell className="text-right font-mono text-xs">
                            {modelInfo.dtypes.length > 0
                              ? modelInfo.dtypes.join(", ")
                              : "None"}
                          </TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Tokenizer files
                          </TableCell>
                          <TableCell className="text-right text-xs">
                            {modelInfo.has_tokenizer_json
                              ? "tokenizer.json"
                              : modelInfo.has_vocab_merges
                                ? "vocab.json + merges.txt"
                                : "Missing"}
                          </TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Fingerprint
                          </TableCell>
                          <TableCell
                            className="text-right font-mono text-xs"
                            title={modelInfo.fingerprint}
                          >
                            {shortDigest(modelInfo.fingerprint)}
                          </TableCell>
                        </TableRow>
                      </TableBody>
                    </Table>
                  </div>
                </>
              )}

              {dataInfo && (
                <>
                  <Separator />
                  <div className="flex flex-col gap-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold">
                        Dataset validation summary
                      </h3>
                      <Badge
                        variant="secondary"
                        className="border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
                      >
                        <CheckCircle2 className="size-3" aria-hidden="true" />
                        Validated ({dataInfo.objective})
                      </Badge>
                    </div>
                    <Table>
                      <TableBody className="tabular-nums">
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Rows / physical lines
                          </TableCell>
                          <TableCell className="text-right font-mono text-xs">
                            {dataInfo.rows} / {dataInfo.total_lines} (blank{" "}
                            {dataInfo.empty_lines})
                          </TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            Unique IDs / groups
                          </TableCell>
                          <TableCell className="text-right font-mono text-xs">
                            {dataInfo.unique_ids} / {dataInfo.unique_groups}
                          </TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell className="text-muted-foreground">
                            File size / max line
                          </TableCell>
                          <TableCell className="text-right font-mono text-xs">
                            {formatBytesStr(dataInfo.file_bytes_str)} /{" "}
                            {formatBytesStr(dataInfo.max_line_bytes)}
                          </TableCell>
                        </TableRow>
                      </TableBody>
                    </Table>
                  </div>
                </>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>2. Objective and plan parameters</CardTitle>
              <CardDescription>
                Editing any value invalidates the current admission plan. Values
                are never silently clamped.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-5">
              <FieldSet>
                <FieldGroup>
                  <Field>
                    <FieldLabel htmlFor="lt-objective">Objective</FieldLabel>
                    <Select
                      value={params.objective}
                      onValueChange={(value) => {
                        const nextObj = value as ObjectiveId;
                        updateParam("objective", nextObj);
                        if (selections.data && tauriAvailable) {
                          setDataInfo(null);
                          void runDataInspect(selections.data.handle, nextObj);
                        }
                      }}
                    >
                      <SelectTrigger id="lt-objective" className="w-full">
                        <SelectValue placeholder="Select training objective" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem
                          value="sft_lora"
                          disabled={
                            capabilities !== null &&
                            !objectiveAvailability.sft_lora.runnable
                          }
                        >
                          sft_lora — {objectiveAvailability.sft_lora.note}
                        </SelectItem>
                        <SelectItem
                          value="dpo_lora"
                          disabled={
                            capabilities !== null &&
                            !objectiveAvailability.dpo_lora.runnable
                          }
                        >
                          dpo_lora — {objectiveAvailability.dpo_lora.note}
                        </SelectItem>
                        <SelectItem
                          value="kto_lora"
                          disabled={
                            capabilities !== null &&
                            !objectiveAvailability.kto_lora.runnable
                          }
                        >
                          kto_lora — {objectiveAvailability.kto_lora.note}
                        </SelectItem>
                      </SelectContent>
                    </Select>
                    <FieldDescription>
                      Preference objectives are inspect/plan-only unless the
                      backend reports them as runnable.
                    </FieldDescription>
                  </Field>

                  <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                    <Field>
                      <FieldLabel htmlFor="lt-rank">LoRA rank</FieldLabel>
                      <Input
                        id="lt-rank"
                        className="tabular-nums"
                        inputMode="numeric"
                        value={params.loraRank}
                        onChange={(e) =>
                          updateParam("loraRank", e.target.value)
                        }
                      />
                    </Field>

                    <Field>
                      <FieldLabel htmlFor="lt-alpha">LoRA alpha</FieldLabel>
                      <Input
                        id="lt-alpha"
                        className="tabular-nums"
                        inputMode="decimal"
                        value={params.loraAlpha}
                        onChange={(e) =>
                          updateParam("loraAlpha", e.target.value)
                        }
                      />
                    </Field>

                    <Field>
                      <FieldLabel htmlFor="lt-seq">Sequence length</FieldLabel>
                      <Input
                        id="lt-seq"
                        className="tabular-nums"
                        inputMode="numeric"
                        value={params.sequenceLength}
                        onChange={(e) =>
                          updateParam("sequenceLength", e.target.value)
                        }
                      />
                    </Field>

                    <Field>
                      <FieldLabel htmlFor="lt-updates">Max updates</FieldLabel>
                      <Input
                        id="lt-updates"
                        className="tabular-nums"
                        inputMode="numeric"
                        value={params.maxUpdates}
                        onChange={(e) =>
                          updateParam("maxUpdates", e.target.value)
                        }
                      />
                    </Field>

                    <Field>
                      <div className="flex items-center gap-1.5">
                        <FieldLabel htmlFor="lt-pause-after">
                          Pause after update
                        </FieldLabel>
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <Button
                              type="button"
                              variant="ghost"
                              size="icon-xs"
                              aria-label="Pause after update help"
                              className="text-muted-foreground hover:text-foreground"
                            >
                              <HelpCircle className="size-3.5" />
                            </Button>
                          </TooltipTrigger>
                          <TooltipContent>
                            Set 0 to run through max updates, or N to stop cleanly
                            at a durable checkpoint after update N.
                          </TooltipContent>
                        </Tooltip>
                      </div>
                      <Input
                        id="lt-pause-after"
                        className="tabular-nums"
                        inputMode="numeric"
                        value={params.pauseAfterUpdate}
                        onChange={(e) =>
                          updateParam("pauseAfterUpdate", e.target.value)
                        }
                      />
                    </Field>

                    <Field>
                      <div className="flex items-center gap-1.5">
                        <FieldLabel htmlFor="lt-mem-cap">
                          Memory cap (bytes)
                        </FieldLabel>
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <Button
                              type="button"
                              variant="ghost"
                              size="icon-xs"
                              aria-label="Memory cap help"
                              className="text-muted-foreground hover:text-foreground"
                            >
                              <HelpCircle className="size-3.5" />
                            </Button>
                          </TooltipTrigger>
                          <TooltipContent>
                            Set 0 to enforce host OS headroom only (max of 20% or
                            512 MiB reserved).
                          </TooltipContent>
                        </Tooltip>
                      </div>
                      <Input
                        id="lt-mem-cap"
                        className="font-mono tabular-nums"
                        inputMode="numeric"
                        value={params.memCapBytes}
                        onChange={(e) =>
                          updateParam("memCapBytes", e.target.value)
                        }
                      />
                    </Field>
                  </div>
                </FieldGroup>
              </FieldSet>

              <Separator />

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="submit"
                  variant="outline"
                  disabled={
                    !tauriAvailable || !selections.model || busy !== "idle"
                  }
                >
                  {busy === "planning" ? "Planning..." : "Run admission plan"}
                </Button>
                <Button
                  type="button"
                  disabled={startBlockedReason !== null || busy !== "idle"}
                  onClick={() => void handleStart()}
                >
                  <Play className="size-4" aria-hidden="true" />
                  {busy === "starting" ? "Starting..." : "Start training"}
                </Button>
              </div>

              {startBlockedReason && (
                <p className="text-xs text-muted-foreground">
                  Start disabled: {startBlockedReason}
                </p>
              )}
            </CardContent>
          </Card>
        </form>

        <aside className="flex flex-col gap-5 xl:sticky xl:top-4 xl:self-start">
          <Card>
            <CardHeader>
              <CardTitle>Admission plan</CardTitle>
              <CardAction>
                {plan ? (
                  <Badge
                    variant={plan.admitted ? "secondary" : "outline"}
                    className={
                      plan.admitted
                        ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
                        : "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-200"
                    }
                  >
                    {plan.admitted ? "Admitted" : "Refused"}
                  </Badge>
                ) : (
                  <Badge variant="outline">Pending</Badge>
                )}
              </CardAction>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              {busy === "planning" ? (
                <div className="flex flex-col gap-2">
                  <Skeleton className="h-4 w-3/4" />
                  <Skeleton className="h-4 w-full" />
                  <Skeleton className="h-32 w-full" />
                </div>
              ) : !plan ? (
                <p className="text-sm text-muted-foreground">
                  No active admission plan. Complete inspection and click{" "}
                  <strong>Run admission plan</strong> to compute peak memory, OS
                  headroom, and checkpoint disk estimates before loading weights.
                </p>
              ) : (
                <>
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Metric</TableHead>
                        <TableHead className="text-right">Value</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody className="tabular-nums">
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Plan ID
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {shortDigest(plan.plan_id, 10)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Runnable
                        </TableCell>
                        <TableCell className="text-right text-xs">
                          {plan.runnable ? "Yes" : "No (inspect/plan only)"}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Limiting resource
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {plan.limiting_resource}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Predicted peak
                        </TableCell>
                        <TableCell
                          className="text-right font-mono text-xs"
                          title={formatExactBytesStr(
                            plan.stages.predicted_peak_bytes_str
                          )}
                        >
                          {formatBytesStr(plan.stages.predicted_peak_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Effective limit
                        </TableCell>
                        <TableCell
                          className="text-right font-mono text-xs"
                          title={formatExactBytesStr(
                            plan.stages.effective_limit_bytes_str
                          )}
                        >
                          {formatBytesStr(plan.stages.effective_limit_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          OS reserve
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.stages.os_reserve_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Available RAM
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.available_memory_bytes_str, true)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Checkpoint disk
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.stages.checkpoint_disk_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Available disk
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.available_disk_bytes_str, true)}
                        </TableCell>
                      </TableRow>
                    </TableBody>
                  </Table>

                  <Separator />

                  <p className="text-xs font-medium text-muted-foreground">
                    Stage-wise memory breakdown
                  </p>
                  <Table>
                    <TableBody className="tabular-nums">
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Base weights
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.stages.base_weights_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          LoRA + Adam
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.stages.lora_state_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Activations
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.stages.activation_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Logits scratch
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.stages.logits_scratch_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Reference
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.stages.reference_bytes_str)}
                        </TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell className="text-muted-foreground">
                          Workspace
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {formatBytesStr(plan.stages.workspace_bytes_str)}
                        </TableCell>
                      </TableRow>
                    </TableBody>
                  </Table>
                </>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Host telemetry</CardTitle>
              <CardDescription>
                Live OS memory and free disk snapshot
              </CardDescription>
            </CardHeader>
            <CardContent>
              {hostProbe ? (
                <Table>
                  <TableBody className="tabular-nums">
                    <TableRow>
                      <TableCell className="text-muted-foreground">
                        Target
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {hostProbe.os}/{hostProbe.arch}
                      </TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell className="text-muted-foreground">
                        Logical CPUs
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {hostProbe.logical_cpus}
                      </TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell className="text-muted-foreground">
                        Total RAM
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {formatBytesStr(hostProbe.total_memory_bytes_str, true)}
                      </TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell className="text-muted-foreground">
                        Available RAM
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {formatBytesStr(
                          hostProbe.available_memory_bytes_str,
                          true
                        )}
                      </TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell className="text-muted-foreground">
                        Free disk
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {formatBytesStr(
                          hostProbe.available_disk_bytes_str,
                          true
                        )}
                      </TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell className="text-muted-foreground">
                        Device class
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {hostProbe.device_class}
                      </TableCell>
                    </TableRow>
                    <TableRow>
                      <TableCell className="text-muted-foreground">
                        Rec. max seq
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">
                        {hostProbe.recommended_max_seq_len}
                      </TableCell>
                    </TableRow>
                  </TableBody>
                </Table>
              ) : (
                <p className="text-sm text-muted-foreground">
                  Host telemetry is unknown until probed by the Tauri desktop
                  host.
                </p>
              )}
            </CardContent>
          </Card>
        </aside>
      </div>
    </div>
  );
}
