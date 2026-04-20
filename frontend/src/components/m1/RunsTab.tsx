"use client";

import { useCallback, useEffect, useState } from "react";
import { apiGet } from "@/lib/api";

export default function RunsTab() {
  const [runs, setRuns] = useState<string[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    setRuns(null);
    try {
      const r = await apiGet<string[]>("/m1/runs");
      setRuns(r);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return (
    <div>
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold">Previous runs</h2>
          <p className="mt-1 text-sm text-slate-600">
            Every run lives in{" "}
            <code className="rounded bg-slate-100 px-1">
              data/runs/RUN-*
            </code>
            .
          </p>
        </div>
        <button onClick={load} disabled={loading} className="btn-secondary">
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>

      <div className="mt-6">
        {error && (
          <div className="rounded-md border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
            <div className="font-medium">Error</div>
            <div className="mt-1 font-mono text-xs">{error}</div>
          </div>
        )}
        {runs && runs.length === 0 && (
          <div className="rounded-md border border-slate-200 bg-slate-50 p-4 text-sm text-slate-600">
            No runs yet.
          </div>
        )}
        {runs && runs.length > 0 && (
          <ul className="divide-y divide-slate-200 rounded-md border border-slate-200 bg-white">
            {runs.map((r) => (
              <li key={r} className="px-4 py-2 font-mono text-sm">
                {r}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
