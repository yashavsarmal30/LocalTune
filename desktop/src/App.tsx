// SPDX-License-Identifier: Apache-2.0
import { Fragment, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Gauge,
  Layers,
  Plus,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
} from "@/components/ui/breadcrumb";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarRail,
  SidebarTrigger,
} from "@/components/ui/sidebar";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import {
  getCapabilities,
  getLatestSnapshot,
  isTauriAvailable,
  probeHost,
} from "@/lib/ipc";
import type {
  DesktopCapabilities,
  DestinationId,
  HostSummary,
  JobSnapshot,
  PlanView,
  RunActionResult,
  SelectionKind,
  SelectionSummary,
} from "@/lib/types";
import { AdaptersView } from "@/views/AdaptersView";
import { BenchmarksView } from "@/views/BenchmarksView";
import {
  NewRunView,
  type SharedWorkbenchSelections,
} from "@/views/NewRunView";
import { PrivacyView } from "@/views/PrivacyView";
import { RunsView } from "@/views/RunsView";

interface NavItem {
  id: DestinationId;
  label: string;
  description: string;
  icon: typeof SlidersHorizontal;
}

const NAV_ITEMS: ReadonlyArray<NavItem> = [
  {
    id: "new-run",
    label: "New run",
    description: "Inspect & plan",
    icon: SlidersHorizontal,
  },
  {
    id: "runs",
    label: "Runs",
    description: "Journal & metrics",
    icon: Activity,
  },
  {
    id: "adapters",
    label: "Adapters",
    description: "Activate & rollback",
    icon: Layers,
  },
  {
    id: "benchmarks",
    label: "Benchmarks",
    description: "Step timing & matrix",
    icon: Gauge,
  },
  {
    id: "privacy",
    label: "Privacy",
    description: "Offline guarantees",
    icon: ShieldCheck,
  },
];

export function App() {
  const [active, setActive] = useState<DestinationId>("new-run");
  const [tauriAvailable] = useState<boolean>(() => isTauriAvailable());
  const [capabilities, setCapabilities] = useState<DesktopCapabilities | null>(
    null
  );
  const [hostProbe, setHostProbe] = useState<HostSummary | null>(null);
  const [selections, setSelections] = useState<SharedWorkbenchSelections>({
    model: null,
    data: null,
    config: null,
    job: null,
  });
  const [activePlan, setActivePlan] = useState<PlanView | null>(null);
  const [snapshot, setSnapshot] = useState<JobSnapshot | null>(null);
  const [lastAction, setLastAction] = useState<RunActionResult | null>(null);

  useEffect(() => {
    if (!tauriAvailable) {
      return;
    }
    let cancelled = false;
    void (async () => {
      const [capRes, probeRes, snapRes] = await Promise.all([
        getCapabilities(),
        probeHost(),
        getLatestSnapshot(),
      ]);
      if (cancelled) {
        return;
      }
      if (capRes.ok) {
        setCapabilities(capRes.data);
      }
      if (probeRes.ok) {
        setHostProbe(probeRes.data);
      }
      if (snapRes.ok) {
        setSnapshot(snapRes.data);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [tauriAvailable]);

  function updateSelection(
    kind: SelectionKind,
    summary: SelectionSummary | null
  ) {
    setSelections((prev) => {
      switch (kind) {
        case "model_dir":
          return { ...prev, model: summary };
        case "dataset_file":
          return { ...prev, data: summary };
        case "config_file":
          return { ...prev, config: summary };
        case "job_dir":
          return { ...prev, job: summary };
      }
    });
    if (kind === "job_dir") {
      setActivePlan(null);
      if (summary === null) {
        setLastAction(null);
        setSnapshot(null);
      } else if (tauriAvailable) {
        void (async () => {
          const probeRes = await probeHost();
          if (probeRes.ok) {
            setHostProbe(probeRes.data);
          }
        })();
      }
    }
  }

  function handleActionRecorded(result: RunActionResult) {
    setLastAction(result);
    setSnapshot(result.snapshot);
  }

  const currentNav =
    NAV_ITEMS.find((item) => item.id === active) ?? NAV_ITEMS[0]!;

  return (
    <TooltipProvider delayDuration={200}>
      <SidebarProvider defaultOpen>
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-primary focus:px-3 focus:py-2 focus:text-sm focus:font-medium focus:text-primary-foreground"
        >
          Skip to main content
        </a>

        <Sidebar collapsible="icon" aria-label="Primary destinations">
          <SidebarHeader>
            <SidebarMenu>
              <SidebarMenuItem>
                <SidebarMenuButton
                  size="lg"
                  onClick={() => setActive("new-run")}
                  tooltip="LocalTune Workbench"
                >
                  <div
                    className="flex aspect-square size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground"
                    aria-hidden="true"
                  >
                    <span className="text-xs font-bold tracking-tight">LT</span>
                  </div>
                  <div className="grid flex-1 text-left text-sm leading-tight">
                    <span className="truncate font-semibold">LocalTune</span>
                    <span className="truncate text-xs text-muted-foreground">
                      Local fine-tuning
                    </span>
                  </div>
                </SidebarMenuButton>
              </SidebarMenuItem>
            </SidebarMenu>
          </SidebarHeader>

          <SidebarContent>
            <SidebarGroup>
              <SidebarGroupLabel>Workbench</SidebarGroupLabel>
              <SidebarGroupContent>
                <SidebarMenu>
                  {NAV_ITEMS.map((item) => {
                    const Icon = item.icon;
                    return (
                      <SidebarMenuItem key={item.id}>
                        <SidebarMenuButton
                          isActive={active === item.id}
                          tooltip={item.label}
                          aria-current={active === item.id ? "page" : undefined}
                          onClick={() => setActive(item.id)}
                        >
                          <Icon aria-hidden="true" />
                          <span>{item.label}</span>
                        </SidebarMenuButton>
                      </SidebarMenuItem>
                    );
                  })}
                </SidebarMenu>
              </SidebarGroupContent>
            </SidebarGroup>
          </SidebarContent>

          <SidebarFooter>
            <div className="flex flex-col gap-1.5 px-2 py-1 group-data-[collapsible=icon]:hidden">
              <div className="flex items-center justify-between gap-2">
                <Badge
                  variant={tauriAvailable ? "secondary" : "outline"}
                  className={
                    tauriAvailable
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950 dark:text-emerald-200"
                      : "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-200"
                  }
                >
                  {tauriAvailable ? "Offline host" : "Preview only"}
                </Badge>
                {capabilities && (
                  <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
                    v{capabilities.version}
                  </span>
                )}
              </div>
              <p className="text-[11px] text-muted-foreground">
                Toggle sidebar: Ctrl/Cmd+B
              </p>
            </div>
          </SidebarFooter>

          <SidebarRail />
        </Sidebar>

        <SidebarInset>
          <header className="flex h-14 shrink-0 items-center justify-between gap-2 border-b bg-background/95 px-4">
            <div className="flex items-center gap-2">
              <SidebarTrigger className="-ml-1" />
              <Separator orientation="vertical" className="mr-1 h-4" />
              <Breadcrumb>
                <BreadcrumbList>
                  <BreadcrumbItem className="hidden sm:inline-flex">
                    <BreadcrumbLink asChild>
                      <Button
                        variant="link"
                        size="sm"
                        className="h-auto p-0 font-normal text-muted-foreground hover:text-foreground"
                        onClick={() => setActive("new-run")}
                      >
                        LocalTune
                      </Button>
                    </BreadcrumbLink>
                  </BreadcrumbItem>
                  <BreadcrumbSeparator className="hidden sm:inline-flex" />
                  <Fragment>
                    <BreadcrumbItem>
                      <BreadcrumbPage>{currentNav.label}</BreadcrumbPage>
                    </BreadcrumbItem>
                  </Fragment>
                </BreadcrumbList>
              </Breadcrumb>
            </div>

            <div className="flex items-center gap-2">
              {active !== "new-run" ? (
                <Button size="sm" onClick={() => setActive("new-run")}>
                  <Plus className="size-4" aria-hidden="true" />
                  New run
                </Button>
              ) : (
                <Badge variant="outline">Offline-first</Badge>
              )}
            </div>
          </header>

          <main
            id="main-content"
            tabIndex={-1}
            className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-5 p-4 md:p-6"
          >
            {!tauriAvailable && (
              <Alert
                role="status"
                className="border-amber-200 bg-amber-50/70 text-amber-950 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-100"
              >
                <AlertTriangle className="size-4" aria-hidden="true" />
                <AlertTitle>
                  Desktop host unavailable (browser preview)
                </AlertTitle>
                <AlertDescription className="text-amber-900 dark:text-amber-200">
                  No Tauri v2 IPC bridge detected. All native pickers,
                  inspection, planning, training, and benchmarks honestly return{" "}
                  <code className="rounded bg-amber-100 px-1 py-0.5 font-mono text-xs dark:bg-amber-900/60">
                    tauri_unavailable
                  </code>{" "}
                  with zero mock metrics or simulated runs.
                </AlertDescription>
              </Alert>
            )}

            {active === "new-run" && (
              <NewRunView
                tauriAvailable={tauriAvailable}
                capabilities={capabilities}
                hostProbe={hostProbe}
                selections={selections}
                onUpdateSelection={updateSelection}
                onPlanChanged={setActivePlan}
                onJobStarted={handleActionRecorded}
                onNavigateToRuns={() => setActive("runs")}
              />
            )}

            {active === "runs" && (
              <RunsView
                tauriAvailable={tauriAvailable}
                selections={selections}
                activePlan={activePlan}
                snapshot={snapshot}
                lastAction={lastAction}
                onUpdateSelection={updateSelection}
                onSnapshotUpdated={setSnapshot}
                onActionRecorded={handleActionRecorded}
                onNavigateToNewRun={() => setActive("new-run")}
              />
            )}

            {active === "adapters" && (
              <AdaptersView
                tauriAvailable={tauriAvailable}
                selections={selections}
                lastAction={lastAction}
                onUpdateSelection={updateSelection}
                onActionRecorded={handleActionRecorded}
              />
            )}

            {active === "benchmarks" && (
              <BenchmarksView
                tauriAvailable={tauriAvailable}
                selections={selections}
                onUpdateSelection={updateSelection}
              />
            )}

            {active === "privacy" && (
              <PrivacyView
                tauriAvailable={tauriAvailable}
                capabilities={capabilities}
              />
            )}
          </main>
        </SidebarInset>

        <Toaster position="bottom-right" closeButton />
      </SidebarProvider>
    </TooltipProvider>
  );
}
