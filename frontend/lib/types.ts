export type Role = "planner" | "reliability" | "ml_engineer" | "admin";

export interface Persona {
  username: string;
  display_name: string;
  title: string;
  roles: Role[];
}

export type Band = "critical" | "plan" | "watch" | "healthy" | "unknown" | "removed" | "failed";

export interface FleetEngine {
  id: string;
  aircraft: string;
  position: number;
  status: "in_service" | "maintenance_scheduled" | "removed" | "failed";
  last_cycle: number;
  source: string;
  removed_cycle: number | null;
  failure_cycle: number | null;
  rul: number | null;
  challenger_rul: number | null;
  rul_20_cycles_ago: number | null;
  band: Band;
  open_alerts: number;
  model_version: string | null;
}

export interface Fleet {
  threshold: number;
  engines: FleetEngine[];
  counts: Record<"critical" | "plan" | "watch" | "healthy", number>;
  in_service: number;
  retired: number;
}

export interface Prediction {
  cycle: number;
  alias: "champion" | "challenger";
  rul: number;
  model_version: string;
}

export interface Contribution {
  feature: string;
  contribution: number;
  value: number;
}

export interface Alert {
  id: number;
  created_at: string;
  kind: "low_rul" | "drift" | "envelope" | "retrain" | "promotion";
  severity: "info" | "warning" | "critical";
  engine_id: string | null;
  title: string;
  details: Record<string, unknown>;
  acknowledged_by: string | null;
  acknowledged_at: string | null;
}

export interface EngineDetail {
  engine: FleetEngine & { installed_at: string; source_unit: number };
  sensors: string[];
  band: Band;
  history: { cycle: number[] } & Record<string, number[]>;
  predictions: Prediction[];
  truth: { cycle: number; rul: number }[] | null;
  explanation: Contribution[];
  explained_by: string | null;
  actions: {
    action: string;
    planned_cycle: number | null;
    note: string;
    rul_at_decision: number | null;
    model_version: string | null;
    actor: string;
    created_at: string;
  }[];
  alerts: Alert[];
  threshold: number;
  cap: number;
}

export interface GateCheck {
  name: string;
  passed: boolean;
  candidate: number;
  reference: number | null;
  detail: string;
}

export interface Gate {
  passed: boolean;
  against: string;
  checks: GateCheck[];
}

export interface RegistryVersion {
  version: string;
  run_id: string;
  created_at: number;
  kind: "linear" | "lgbm" | "cnn";
  stage: "champion" | "challenger" | null;
  metrics: Record<string, number>;
  gate: Gate | null;
  promoted_at: string | null;
  trained_on: string | null;
}

export interface ServingModel {
  version: string;
  kind: string;
  sensors: string[];
  regimes: number;
}

export interface Registry {
  name?: string;
  description?: string;
  aliases?: { champion: string | null; challenger: string | null };
  versions?: RegistryVersion[];
  mode: "mlflow" | "snapshot";
  mlflow_ui: string | null;
  serving: { champion: ServingModel | null; challenger: ServingModel | null };
  latency_budget_ms: number;
}

export interface ShadowSide {
  rmse: number;
  rmse_near_failure: number | null;
  late_share: number;
  nasa_score_at_removal: number;
}

export interface ShadowPair {
  champion: string;
  challenger: string;
  cycles: number;
  engines: number;
  mean_abs_diff: number;
  band_disagreement: number;
  outcomes?: { engines: number; cycles: number; champion: ShadowSide; challenger: ShadowSide };
}

export interface SensorDrift {
  sensor: string;
  psi: number;
  ks: number;
  ks_p: number;
  mean_shift: number;
  status: "ok" | "warn" | "alert";
  psi_warn?: number;
  psi_alert?: number;
}

export interface DriftReport {
  id: number;
  status: "ok" | "warn" | "alert";
  rows: number;
  engines: number;
  outside_envelope: number;
  max_psi: number;
  alerting_sensors: number;
  cause: "envelope" | "sensors" | null;
  sensors: SensorDrift[];
}

export interface DriftSummary {
  history: {
    id: number;
    created_at: string;
    model_version: string;
    status: "ok" | "warn" | "alert";
    rows: number;
    max_psi: number;
    outside_envelope: number;
  }[];
  latest: DriftReport | null;
}

export interface RetrainRequest {
  id: number;
  created_at: string;
  requested_by: string;
  reason: string;
  status: "pending" | "running" | "done" | "failed";
  started_at: string | null;
  finished_at: string | null;
  result: Record<string, unknown> | null;
}

export interface ModelScore {
  rmse: number;
  nasa_score: number;
  late_share: number;
  engines?: number;
}

export interface EvalReport {
  generated_at: string;
  command: string;
  hardware: string;
  data: string;
  seconds: number;
  accuracy: Record<
    string,
    {
      test_engines: number;
      fit_engines: number;
      regimes: number;
      train_seconds: Record<string, number>;
      models: Record<string, ModelScore>;
    }
  >;
  drift: {
    dataset: string;
    windows: number;
    engines_per_window: number;
    clean: { alert_rate: number; warn_or_alert_rate: number };
    bias: Record<string, number>;
    new_conditions: Record<string, number>;
  } | null;
  literature?: { source: string; rows: { method: string; dataset: string; rmse: number; nasa_score: number }[] };
  gates: { name: string; passed: boolean; detail: string }[];
}

interface Pct {
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  n: number;
}

export interface BenchReport {
  generated_at: string;
  command: string;
  hardware: string;
  models: Record<
    string,
    {
      version: string;
      kind: string;
      history_cycles: number;
      single_engine: Pct;
      batch_100: { seconds: number; engines_per_s: number };
    }
  >;
  http?: { sequential: Pct; concurrent: { clients: number; requests_per_s: number }; mean_history_cycles: number };
  ingest?: { fleet: number; ticks: number; per_tick: Pct; cycles_per_s: number };
}
