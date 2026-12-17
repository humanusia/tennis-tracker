import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CourtVision Studio — AI Tennis Analysis & Multi-POV Video Editor",
  description:
    "Clean-room SwingVision-inspired tennis ball & shot tracking with synchronized Top-View, Side-View, km/h speed telemetry, and MP4 export.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#070b14] text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}
