import type { ReactNode } from "react";

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <p className="px-1 py-6 text-muted text-sm" aria-live="polite">
      {label}…
    </p>
  );
}

export function ErrorState({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : "Something went wrong";
  return (
    <p className="rounded-md border border-red/50 p-3 text-red text-sm" role="alert">
      {message}
    </p>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-md border border-rule border-dashed p-6 text-muted text-sm">{children}</div>;
}

export function Panel({
  title,
  aside,
  children,
  className = "",
}: {
  title?: string;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel p-4 ${className}`} aria-label={title}>
      {title || aside ? (
        <div className="mb-3 flex items-baseline justify-between gap-4">
          {title ? <h2 className="text-base">{title}</h2> : <span />}
          {aside ? <div className="text-muted text-xs">{aside}</div> : null}
        </div>
      ) : null}
      {children}
    </section>
  );
}

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="mb-6">
      <h1 className="text-xl">{title}</h1>
      {children ? <div className="mt-1 max-w-3xl text-muted text-sm">{children}</div> : null}
    </header>
  );
}

export function Swatch({ color, label }: { color: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden className="inline-block size-2.5 rounded-[2px]" style={{ background: color }} />
      {label}
    </span>
  );
}

export function PassFail({ passed }: { passed: boolean }) {
  return (
    <span className={`whitespace-nowrap ${passed ? "text-green" : "text-amber"}`}>
      <span aria-hidden>{passed ? "● " : "▲ "}</span>
      {passed ? "Pass" : "Fail"}
    </span>
  );
}
