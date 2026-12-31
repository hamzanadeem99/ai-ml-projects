import type { Metadata } from "next";
import type { ReactNode } from "react";

import "./globals.css";

export const metadata: Metadata = { title: "Support Assistant", description: "Policy answers, request status and approved actions." };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <head>
        {/* accent colour and name come from the backend, so each client's deployment is white-labelled by configuration */}
        <link rel="stylesheet" href="/api/ui/theme.css" />
      </head>
      <body>{children}</body>
    </html>
  );
}
