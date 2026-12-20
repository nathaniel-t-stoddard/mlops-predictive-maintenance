"use client";

import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import type { Alert } from "@/lib/types";
import { PersonaSwitcher } from "./PersonaSwitcher";

const NAV = [
  { href: "/fleet", label: "Fleet", match: ["/fleet", "/engines"] },
  { href: "/models", label: "Models", match: ["/models"] },
  { href: "/monitoring", label: "Monitoring", match: ["/monitoring"] },
  { href: "/evaluation", label: "Evaluation", match: ["/evaluation"] },
];

export function AppShell({ children }: { children: ReactNode }) {
  const { error, ready, username } = useAuth();
  const pathname = usePathname();
  const alerts = useQuery({
    queryKey: ["alerts", username],
    queryFn: () => api<Alert[]>("/api/alerts"),
    enabled: ready,
    refetchInterval: 15_000,
  });
  const modelAlerts = (alerts.data ?? []).filter((a) => a.kind === "drift" || a.kind === "envelope").length;
  return (
    <div className="flex min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:bg-panel">
        Skip to content
      </a>
      <aside className="sticky top-0 flex h-screen w-56 shrink-0 flex-col border-rule border-r bg-panel px-4 py-5">
        <Link href="/fleet" className="mb-8 block">
          <span className="block font-bold font-display text-[17px] leading-tight">Powerplant RUL</span>
          <span className="text-muted text-xs">Turbofan fleet, C-MAPSS</span>
        </Link>
        <nav aria-label="Main" className="flex flex-col gap-1">
          {NAV.map((n) => {
            const active = n.match.some((m) => pathname.startsWith(m));
            return (
              <Link
                key={n.href}
                href={n.href}
                aria-current={active ? "page" : undefined}
                className={clsx(
                  "flex items-center justify-between rounded-md px-3 py-2 text-sm",
                  active ? "bg-panel-2 font-semibold text-text" : "text-muted hover:text-text",
                )}
              >
                {n.label}
                {n.href === "/monitoring" && modelAlerts > 0 ? (
                  <span className="num rounded-full bg-red px-1.5 font-bold text-[11px] text-plate">
                    {modelAlerts}
                    <span className="sr-only"> open model alerts</span>
                  </span>
                ) : null}
              </Link>
            );
          })}
        </nav>
        <div className="mt-auto">
          <PersonaSwitcher />
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <main id="main" className="mx-auto w-full max-w-[1400px] flex-1 px-8 py-7">
          {error ? (
            <p className="rounded-md border border-red/50 p-4 text-red text-sm" role="alert">
              Can't reach the API: {error}. Start the stack with <code>make up</code>.
            </p>
          ) : (
            children
          )}
        </main>
        <footer className="mx-auto w-full max-w-[1400px] px-8 pb-5 text-muted text-xs">
          Engines are NASA C-MAPSS simulations (Saxena et al., 2008), not real aircraft. Tail numbers are made up.
        </footer>
      </div>
    </div>
  );
}
