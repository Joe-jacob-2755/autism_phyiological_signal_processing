"use client";

import { useState } from "react";
import { apiPost } from "@/lib/api";
import type { AcquisitionResponse, LiveStartRequest } from "@/lib/types";
import Field from "./Field";
import ResultPanel from "./ResultPanel";

export default function LiveTab() {
  const [form, setForm] = useState<LiveStartRequest>({
    source: "device",
    duration_s: 300,
    annotated: false,
    run_id: null,
  });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AcquisitionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      const r = await apiPost<AcquisitionResponse>("/m1/live/start", form);
      setResult(r);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const stop = async () => {
    setLoading(true);
    setError(null);
    try {
      await apiPost("/m1/live/stop", {});
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h2 className="text-lg font-semibold">Live data feed</h2>
      <p className="mt-1 text-sm text-slate-600">
        Stream from a device, or replay a stored run at wall-clock pace.
      </p>

      <form onSubmit={submit} className="mt-6 grid grid-cols-2 gap-4">
        <Field label="Source">
          <select
            value={form.source}
            onChange={(e) =>
              setForm({
                ...form,
                source: e.target.value as LiveStartRequest["source"],
              })
            }
            className="input"
          >
            <option value="device">device</option>
            <option value="replay">replay</option>
          </select>
        </Field>
        <Field label="Duration (s)">
          <input
            type="number"
            min={1}
            value={form.duration_s}
            onChange={(e) =>
              setForm({ ...form, duration_s: Number(e.target.value) })
            }
            className="input"
          />
        </Field>
        <Field label="Annotated">
          <label className="flex h-10 items-center gap-2">
            <input
              type="checkbox"
              checked={form.annotated}
              onChange={(e) =>
                setForm({ ...form, annotated: e.target.checked })
              }
              className="h-4 w-4 rounded border-slate-300"
            />
            <span className="text-sm text-slate-700">Include live labelling</span>
          </label>
        </Field>
        {form.source === "replay" && (
          <Field label="Run ID to replay">
            <input
              value={form.run_id ?? ""}
              onChange={(e) => setForm({ ...form, run_id: e.target.value })}
              placeholder="RUN-..."
              required
              className="input"
            />
          </Field>
        )}
        <div className="col-span-2 flex gap-2">
          <button type="submit" disabled={loading} className="btn-primary">
            {loading ? "Working…" : "Start live feed"}
          </button>
          <button
            type="button"
            onClick={stop}
            disabled={loading}
            className="btn-secondary"
          >
            Stop
          </button>
        </div>
      </form>
      <ResultPanel result={result} error={error} />
    </div>
  );
}
