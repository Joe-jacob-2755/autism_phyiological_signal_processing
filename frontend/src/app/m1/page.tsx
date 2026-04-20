"use client";

import Link from "next/link";
import { useState } from "react";
import CreateTab from "@/components/m1/CreateTab";
import HealthBadge from "@/components/m1/HealthBadge";
import ImportTab from "@/components/m1/ImportTab";
import LiveTab from "@/components/m1/LiveTab";
import RunsTab from "@/components/m1/RunsTab";

type Tab = "create" | "import" | "live" | "runs";

const TABS: { key: Tab; label: string }[] = [
  { key: "create", label: "Create" },
  { key: "import", label: "Import" },
  { key: "live", label: "Live" },
  { key: "runs", label: "Runs" },
];

export default function M1Page() {
  const [tab, setTab] = useState<Tab>("create");

  return (
    <main className="mx-auto max-w-4xl px-6 py-10">
      <div className="mb-6 flex items-start justify-between">
        <div>
          <Link
            href="/"
            className="text-sm text-slate-500 hover:text-slate-800"
          >
            ← Home
          </Link>
          <h1 className="mt-1 text-2xl font-semibold">
            Module 1 — Data Acquisition
          </h1>
          <p className="text-sm text-slate-600">
            Ingress for every data source. Simulated data is delegated to M2.
          </p>
        </div>
        <HealthBadge />
      </div>

      <div className="mb-4 flex gap-2 border-b border-slate-200">
        {TABS.map((t) => (
          <button
            key={t.key}
            onClick={() => setTab(t.key)}
            className={`px-4 py-2 text-sm font-medium transition ${
              tab === t.key
                ? "border-b-2 border-slate-900 text-slate-900"
                : "text-slate-500 hover:text-slate-800"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-6">
        {tab === "create" && <CreateTab />}
        {tab === "import" && <ImportTab />}
        {tab === "live" && <LiveTab />}
        {tab === "runs" && <RunsTab />}
      </div>
    </main>
  );
}
