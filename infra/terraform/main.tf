# Hosted demo: the API on Cloud Run serving a registry snapshot baked into the image (REGISTRY_MODE=snapshot:
# read-only, no MLflow server, no retraining), Postgres on any managed provider (Neon in the docs), a seed job
# and a scheduled drift check. Training, promotion and the simulator run in the compose stack.
locals {
  image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}/api:${var.api_image_tag}"
  # Which identity reads which secret. Only the seed job can change the schema.
  secret_readers = {
    "database-url"       = ["api", "seed", "monitor"]
    "database-owner-url" = ["seed"]
    "jwt-secret"         = ["api"]
    "telemetry-token"    = ["api"]
  }
  secret_grants = merge([
    for secret, readers in local.secret_readers : { for r in readers : "${secret}/${r}" => { secret = secret, reader = r } }
  ]...)
  common_env = {
    ENVIRONMENT   = "production"
    REGISTRY_MODE = "snapshot"
    DATASET       = var.dataset
    AUTO_RETRAIN  = "false"
  }
}

resource "google_project_service" "apis" {
  for_each           = toset(["run.googleapis.com", "artifactregistry.googleapis.com", "secretmanager.googleapis.com", "cloudscheduler.googleapis.com"])
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "images" {
  repository_id = var.name
  format        = "DOCKER"
  location      = var.region
  description   = "Predictive maintenance container images"
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions { keep_count = 10 }
  }
  depends_on = [google_project_service.apis]
}

# --- identities and secrets ----------------------------------------------------------------------
resource "google_service_account" "this" {
  for_each     = toset(["api", "seed", "monitor", "scheduler"])
  account_id   = "${var.name}-${each.value}"
  display_name = "PdM ${each.value}"
}

resource "google_secret_manager_secret" "this" {
  for_each  = local.secret_readers
  secret_id = "${var.name}-${each.key}"
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_iam_member" "reads" {
  for_each  = local.secret_grants
  secret_id = google_secret_manager_secret.this[each.value.secret].id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.this[each.value.reader].email}"
}

resource "random_password" "generated" {
  for_each = toset(["jwt-secret", "telemetry-token"])
  length   = 48
  special  = false
}

resource "google_secret_manager_secret_version" "generated" {
  for_each    = random_password.generated
  secret      = google_secret_manager_secret.this[each.key].id
  secret_data = each.value.result
}

resource "google_secret_manager_secret_version" "database_url" {
  secret      = google_secret_manager_secret.this["database-url"].id
  secret_data = var.database_url
}

resource "google_secret_manager_secret_version" "database_owner_url" {
  secret      = google_secret_manager_secret.this["database-owner-url"].id
  secret_data = var.database_owner_url
}

# --- API service ---------------------------------------------------------------------------------
resource "google_cloud_run_v2_service" "api" {
  name                = "${var.name}-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false
  template {
    service_account = google_service_account.this["api"].email
    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }
    containers {
      image = local.image
      ports { container_port = 8000 }
      resources {
        limits            = { cpu = "1", memory = "1Gi" }
        cpu_idle          = true
        startup_cpu_boost = true
      }
      dynamic "env" {
        for_each = merge(local.common_env, { CORS_ORIGINS = jsonencode([var.web_origin]) })
        content {
          name  = env.key
          value = env.value
        }
      }
      dynamic "env" {
        for_each = { DATABASE_URL = "database-url", JWT_SECRET = "jwt-secret", TELEMETRY_TOKEN = "telemetry-token" }
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.this[env.value].secret_id
              version = "latest"
            }
          }
        }
      }
      startup_probe {
        http_get { path = "/health" }
        period_seconds    = 3
        failure_threshold = 40
      }
      liveness_probe {
        tcp_socket { port = 8000 }
      }
    }
  }
  depends_on = [google_secret_manager_secret_iam_member.reads, google_secret_manager_secret_version.generated, google_secret_manager_secret_version.database_url]
}

# Public demo: anyone can reach the API; every data route still needs a persona token, and promotion is
# refused in snapshot mode.
resource "google_cloud_run_v2_service_iam_member" "public" {
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# --- jobs: seed (migrations + demo fleet) and the drift check, on a schedule ----------------------------
resource "google_cloud_run_v2_job" "this" {
  for_each = {
    seed    = { command = ["sh", "-c", "cd /app/backend && alembic upgrade head && pdm-seed"], secrets = { DATABASE_OWNER_URL = "database-owner-url", DATABASE_URL = "database-url" } }
    monitor = { command = ["pdm-monitor", "--once"], secrets = { DATABASE_URL = "database-url" } }
  }
  name                = "${var.name}-${each.key}"
  location            = var.region
  deletion_protection = false
  template {
    template {
      service_account = google_service_account.this[each.key].email
      max_retries     = 1
      timeout         = "900s"
      containers {
        image   = local.image
        command = each.value.command
        resources {
          limits = { cpu = "1", memory = "1Gi" }
        }
        dynamic "env" {
          for_each = local.common_env
          content {
            name  = env.key
            value = env.value
          }
        }
        dynamic "env" {
          for_each = each.value.secrets
          content {
            name = env.key
            value_source {
              secret_key_ref {
                secret  = google_secret_manager_secret.this[env.value].secret_id
                version = "latest"
              }
            }
          }
        }
      }
    }
  }
  depends_on = [google_secret_manager_secret_iam_member.reads, google_secret_manager_secret_version.database_owner_url, google_secret_manager_secret_version.database_url]
}

resource "google_cloud_run_v2_job_iam_member" "scheduler_runs_monitor" {
  name     = google_cloud_run_v2_job.this["monitor"].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.this["scheduler"].email}"
}

resource "google_cloud_scheduler_job" "monitor" {
  name      = "${var.name}-monitor"
  region    = var.region
  schedule  = var.monitor_schedule
  time_zone = "Etc/UTC"
  http_target {
    http_method = "POST"
    uri         = "https://run.googleapis.com/v2/projects/${var.project_id}/locations/${var.region}/jobs/${google_cloud_run_v2_job.this["monitor"].name}:run"
    oauth_token {
      service_account_email = google_service_account.this["scheduler"].email
    }
  }
  depends_on = [google_project_service.apis, google_cloud_run_v2_job_iam_member.scheduler_runs_monitor]
}
