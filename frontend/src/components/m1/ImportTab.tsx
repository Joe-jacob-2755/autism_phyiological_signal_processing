"use client";

import { useState } from "react";
import { apiPost } from "@/lib/api";
import type { AcquisitionResponse } from "@/lib/types";
import Field from "./Field";
import ResultPanel from "./ResultPanel";

type Mode = "run" | "path";

export default function ImportTab() {
  const [mode, setMode] = useState<Mode>("run");
  const [runId, setRunId] = useState("");
  const [path, setPath] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AcquisitionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      const endpoint =
        mode === "run" ? "/m1/import/run" : "/m1/import/filesystem";
      const payload = mode === "run" ? { run_id: runId } : { path };
      const r = await apiPost<AcquisitionResponse>(endpoint, payload);
      setResult(r);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h2 className="text-lg font-semibold">Import an existing dataset</h2>
      <p className="mt-1 text-sm text-slate-600">
        Load packets from a previous run id or a filesystem path.
      </p>

      <div className="mt-6 flex gap-2">
        {(["run", "path"] as const).map((m) => (
          <button
            key={m}
            type="button"
            onClick={() => setMode(m)}
            className={`rounded-md border px-3 py-1.5 text-sm transition ${
              mode === m
                ? "border-slate-900 bg-slate-900 text-white"
                : "border-slate-300 text-slate-700 hover:border-slate-500"
            }`}
          >
            {m === "run" ? "From previous run" : "From filesystem"}
          </button>
        ))}
      </div>

      <form onSubmit={submit} className="mt-6 space-y-4">
        {mode === "run" ? (
          <Field label="Run ID">
            <input
              value={runId}
              onChange={(e) => setRunId(e.target.value)}
              placeholder="RUN-20260420-101500-0001"
              required
              className="input"
            />
          </Field>
        ) : (
          <Field label="Filesystem path">
            <input
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder="/absolute/path/to/dataset"
              required
              className="input"
            />
          </Field>
        )}
        <button type="submit" disabled={loading} className="btn-primary">
          {loading ? "Working…" : "Import"}
        </button>
      </form>
      <ResultPanel result={result} error={error} />
    </div>
  );
}
