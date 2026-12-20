variable "project_id" {
  description = "GCP project to deploy into."
  type        = string
}

variable "region" {
  description = "Region for Cloud Run and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "name" {
  description = "Prefix for every resource."
  type        = string
  default     = "pdm"
}

variable "api_image_tag" {
  description = "Tag of the serve image (built with MODELS=models and DATA=data/public/cmapss) in the repository this module creates."
  type        = string
  default     = "latest"
}

variable "dataset" {
  description = "C-MAPSS subset the baked-in registry snapshot was trained on."
  type        = string
  default     = "FD001"
}

variable "web_origin" {
  description = "Public origin of the web app (for example the Vercel URL), allowed by the API's CORS policy."
  type        = string
}

variable "database_url" {
  description = "URL for the pdm_app role: postgresql+asyncpg://pdm_app:pass@host/pdm?ssl=require. The API and monitor connect with this."
  type        = string
  sensitive   = true
}

variable "database_owner_url" {
  description = "URL for the pdm_owner role, used by the seed job only (migrations): postgresql+asyncpg://pdm_owner:pass@host/pdm?ssl=require"
  type        = string
  sensitive   = true
}

variable "monitor_schedule" {
  description = "Cron schedule for the drift check job."
  type        = string
  default     = "*/15 * * * *"
}

variable "max_instances" {
  description = "Upper bound on API instances (cost guardrail)."
  type        = number
  default     = 2
}
