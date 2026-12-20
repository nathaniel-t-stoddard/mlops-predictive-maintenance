# Security

Threat model, STRIDE-lite, for the compose stack and the hosted demo.

| Threat | Where | Mitigation |
|---|---|---|
| **Spoofed telemetry** (fake cycles push an engine's estimate) | `POST /api/telemetry/cycles` | Separate shared secret (`X-Telemetry-Token`, constant-time compare), not accepted from people's tokens; strict schema (engine ID pattern, exactly 21 sensors, bounded batch). |
| **Spoofed people** | Every data route | JWT per persona (issuer checked, short expiry); roles enforced server-side: only planners schedule shop visits, only ML engineers promote, alert acknowledgement by alert kind. The persona switcher is a demo convenience and is the first thing to replace with SSO. |
| **Tampering with history** | Audit log | Hash chain (each row covers the previous hash), append-only triggers, `pdm_app` cannot update or delete it; writes serialised with an advisory lock. Tests assert the chain and that `UPDATE` fails. |
| **Tampering with the model** | Registry, serving | Promotion needs a passed gate against the current champion; the hosted image is read-only (snapshot mode refuses promotion). Bundles are loaded from the registry's own artifacts, never from user input. |
| **Poisoning through retraining** | Retraining worker | Only failed engines with recorded outcomes are added; sensor drift does not trigger retraining; the result is always a challenger, never promoted automatically. |
| **Information disclosure** | API | Challenger estimates hidden from planners; CORS allowlist; security headers; errors return messages, not stack traces. Data are public simulations. |
| **Denial of service** | API | Per-client rate limit (telemetry exempt but token-gated), bounded request bodies, Cloud Run instance cap. |
| **Elevation of privilege** | Database | Two roles: migrations run as `pdm_owner`; the API, monitor and workers run as `pdm_app` with DML only. Containers run as a non-root user. |
| **Secrets** | Everywhere | Environment variables only; production refuses development defaults; Terraform generates the JWT secret and telemetry token into Secret Manager, per-identity access. CI scans history with gitleaks. |

Dependencies are audited in CI (pip-audit, pnpm audit) and images scanned with Trivy (fixable HIGH/CRITICAL fail the build).
