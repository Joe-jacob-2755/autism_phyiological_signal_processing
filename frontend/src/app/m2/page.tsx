"use client";

import Link from "next/link";
import GenerateTab from "@/components/m2/GenerateTab";

export default function M2Page() {
  return (
    <main className="mx-auto max-w-4xl px-6 py-10">
      <div className="mb-6">
        <Link
          href="/"
          className="text-sm text-slate-500 hover:text-slate-800"
        >
          ← Home
        </Link>
        <h1 className="mt-1 text-2xl font-semibold">
          Module 2 — Signal Generation
        </h1>
        <p className="text-sm text-slate-600">
          Synthesize wrist-worn physiology for annotated or unannotated sessions.
        </p>
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <GenerateTab />
      </div>
    </main>
  );
}
