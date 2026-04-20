import Link from "next/link";

export default function Home() {
  return (
    <main className="mx-auto max-w-3xl px-6 py-16">
      <h1 className="text-3xl font-semibold">Autism Physio Pipeline</h1>
      <p className="mt-2 text-slate-600">
        End-to-end AI pipeline for behavioural analysis and prediction from
        wrist-worn wearables.
      </p>
      <div className="mt-8 grid gap-3">
        <Link
          href="/m1"
          className="block rounded-lg border border-slate-200 bg-white p-4 transition hover:border-slate-400"
        >
          <div className="font-medium">Module 1 — Data Acquisition</div>
          <div className="text-sm text-slate-500">
            Create, import, or stream datasets.
          </div>
        </Link>
        <Link
          href="/m2"
          className="block rounded-lg border border-slate-200 bg-white p-4 transition hover:border-slate-400"
        >
          <div className="font-medium">Module 2 — Signal Generation</div>
          <div className="text-sm text-slate-500">
            Synthesize EDA, BVP, IBI, ST, and ACC with flexible demographics.
          </div>
        </Link>
      </div>
    </main>
  );
}
