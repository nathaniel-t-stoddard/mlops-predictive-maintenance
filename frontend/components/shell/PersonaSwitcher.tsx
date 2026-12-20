"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import type { Persona } from "@/lib/types";

export function PersonaSwitcher() {
  const { username, setUsername, user } = useAuth();
  const personas = useQuery({
    queryKey: ["personas"],
    queryFn: () => api<Persona[]>("/api/auth/personas", { token: null }),
    staleTime: Number.POSITIVE_INFINITY,
  });
  return (
    <label className="flex flex-col gap-1.5 text-xs">
      <span className="text-muted">Signed in as</span>
      <select
        value={username}
        onChange={(e) => setUsername(e.target.value)}
        className="field w-full font-semibold"
        aria-label="Persona"
        aria-describedby="persona-roles"
      >
        {(personas.data ?? (user ? [user] : [])).map((p) => (
          <option key={p.username} value={p.username}>
            {p.display_name}, {p.title}
          </option>
        ))}
      </select>
      <span id="persona-roles" className="text-muted">
        Demo personas with different permissions, enforced by the API.
      </span>
    </label>
  );
}
