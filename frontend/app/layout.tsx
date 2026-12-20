import type { Metadata } from "next";
import { Atkinson_Hyperlegible_Next, B612 } from "next/font/google";
import type { ReactNode } from "react";
import { AppShell } from "@/components/shell/AppShell";
import { Providers } from "./providers";
import "./globals.css";

const b612 = B612({ subsets: ["latin"], weight: ["400", "700"], variable: "--font-b612" });
const atkinson = Atkinson_Hyperlegible_Next({ subsets: ["latin"], variable: "--font-atkinson" });

export const metadata: Metadata = {
  title: { default: "Powerplant RUL console", template: "%s | Powerplant RUL console" },
  description:
    "Remaining-useful-life estimates for a turbofan fleet, with the model registry, promotion gate, shadow scoring and drift monitoring behind them. NASA C-MAPSS simulated engines.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${b612.variable} ${atkinson.variable}`}>
      <body>
        <Providers>
          <AppShell>{children}</AppShell>
        </Providers>
      </body>
    </html>
  );
}
