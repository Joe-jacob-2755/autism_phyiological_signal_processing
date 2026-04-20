"use client";

import { useState } from "react";
import { apiPost } from "@/lib/api";
import type { AcquisitionResponse, CreateRequest } from "@/lib/types";
import Field from "./Field";
import ResultPanel from "./ResultPanel";

export default function CreateTab() {
  const [form, setForm] = useState<CreateRequest>({
    source: "simulated",
    annotated: false,
    n_users: 2,
    duration_s: 240,
    seed: 42,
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
      const r = await apiPost<AcquisitionResponse>("/m1/create", form);
      setResult(r);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h2 className="text-lg font-semibold">Create a new dataset</h2>
      <p className="mt-1 text-sm text-slate-600">
        When <code className="rounded bg-slate-100 px-1">source=simulated</code>
        , M1 delegates to the M2 signal generator and wraps the output with
        provenance.
      </p>
      <form onSubmit={submit} className="mt-6 grid grid-cols-2 gap-4">
        <Field label="Source">
          <select
            value={form.source}
            onChange={(e) =>
              setForm({
                ...form,
                source: e.target.value as CreateRequest["source"],
              })
            }
            className="input"
          >
            <option value="simulated">simulated</option>
            <option value="device">device</option>
          </select>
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
            <span className="text-sm text-slate-700">
              Include ground-truth labels
            </span>
          </label>
        </Field>
        <Field label="Number of users">
          <input
            type="number"
            min={1}
            value={form.n_users}
            onChange={(e) =>
              setForm({ ...form, n_users: Number(e.target.value) })
            }
            className="input"
          />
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
        <Field label="Seed">
          <input
            type="number"
            value={form.seed}
            onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })}
            className="input"
          />
        </Field>
        <div className="col-span-2 mt-2">
          <button type="submit" disabled={loading} className="btn-primary">
            {loading ? "Working…" : "Create dataset"}
          </button>
        </div>
      </form>
      <ResultPanel result={result} error={error} />
    </div>
  );
}
