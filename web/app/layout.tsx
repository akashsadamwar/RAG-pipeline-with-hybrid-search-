import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "Ask the handbook",
  description: "Answers from company documents, with the passage behind each claim.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
