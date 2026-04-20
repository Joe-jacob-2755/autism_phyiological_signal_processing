"use client";

import { useEffect, useState } from "react";
import { apiGet, apiPost } from "@/lib/api";
import type {
  DemographicsConfig,
  GenerateRequest,
  GenerationResponse,
  NoiseProfile,
  ProfilesResponse,
} from "@/lib/types";
import DemographicsSection, {
  validateDemographics,
} from "./DemographicsSection";
import Field from "./Field";

const DEFAULT_DEMOGRAPHICS: DemographicsConfig = {
  age: "random",
  gender: "random",
  ethnicity: "random",
  autism_severity: "random",
  verbal_status: "random",
  comorbidity: "random",
};

export default function GenerateTab() {
  const [profiles, setProfiles] = useState<ProfilesResponse | null>(null);
  const [profilesError, setProfilesError] = useState<string | null>(null);
  const [form, setForm] = useState<GenerateRequest>({
    annotated: true,
    n_users: 2,
    duration_s: 240,
    seed: 42,
    noise_profile: "typical",
    events_per_user: 6,
    demographics: DEFAULT_DEMOGRAPHICS,
  });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<GenerationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiGet<ProfilesResponse>("/m2/profiles")
      .then(setProfiles)
      .catch((err) => setProfilesError((err as Error).message));
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);

    const issue = validateDemographics(form.demographics, form.n_users);
    if (issue) {
      setError(issue);
      return;
    }

    setLoading(true);
    try {
      const r = await apiPost<GenerationResponse>("/m2/generate", form);
      setResult(r);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h2 className="text-lg font-semibold">Generate synthetic dataset</h2>
      <p className="mt-1 text-sm text-slate-600">
        Produces one PipelinePacket per user and writes per-signal CSVs,
        combined 64 Hz CSV, and metadata.json into a new{" "}
        <code className="rounded bg-slate-100 px-1">data/runs/RUN-*</code>{" "}
        folder.
      </p>

      {profilesError && (
        <div className="mt-4 rounded-md border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
          Could not load demographic options: {profilesError}
        </div>
      )}

      <form onSubmit={submit} className="mt-6 grid grid-cols-2 gap-4">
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
        <Field label="Noise profile">
          <select
            value={form.noise_profile}
            onChange={(e) =>
              setForm({
                ...form,
                noise_profile: e.target.value as NoiseProfile,
              })
            }
            className="input"
          >
            <option value="clean">clean</option>
            <option value="typical">typical</option>
            <option value="noisy">noisy</option>
          </select>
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
        <Field label="Events per user">
          <div className="flex gap-2">
            <label className="flex h-10 items-center gap-2 text-sm text-slate-700">
              <input
                type="checkbox"
                checked={form.events_per_user === "random"}
                onChange={(e) =>
                  setForm({
                    ...form,
                    events_per_user: e.target.checked ? "random" : 6,
                  })
                }
                className="h-4 w-4 rounded border-slate-300"
              />
              random
            </label>
            <input
              type="number"
              min={0}
              disabled={form.events_per_user === "random"}
              value={
                form.events_per_user === "random" ? 6 : form.events_per_user
              }
              onChange={(e) =>
                setForm({
                  ...form,
                  events_per_user: Number(e.target.value),
                })
              }
              className="input flex-1 disabled:bg-slate-100"
            />
          </div>
        </Field>
        <Field label="Seed">
          <input
            type="number"
            value={form.seed}
            onChange={(e) =>
              setForm({ ...form, seed: Number(e.target.value) })
            }
            className="input"
          />
        </Field>

        {profiles && (
          <DemographicsSection
            profiles={profiles}
            value={form.demographics}
            nUsers={form.n_users}
            onChange={(next) => setForm({ ...form, demographics: next })}
          />
        )}

        <div className="col-span-2 mt-2">
          <button
            type="submit"
            disabled={loading || !profiles}
            className="btn-primary"
          >
            {loading ? "Generating…" : "Generate"}
          </button>
        </div>
      </form>

      {error && (
        <div className="mt-6 rounded-md border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
          <div className="font-medium">Error</div>
          <div className="mt-1 font-mono text-xs">{error}</div>
        </div>
      )}

      {result && <ResultPanel result={result} />}
    </div>
  );
}

function ResultPanel({ result }: { result: GenerationResponse }) {
  return (
    <div className="mt-6 rounded-md border border-emerald-200 bg-emerald-50 p-4">
      <div className="text-sm font-semibold text-emerald-900">
        {result.message}
      </div>
      <div className="mt-1 text-xs text-emerald-800">
        run_id: <span className="font-mono">{result.run_id}</span>
      </div>
      <div className="text-xs text-emerald-800">
        output_dir: <span className="font-mono">{result.output_dir}</span>
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="min-w-full text-left text-xs">
          <thead className="bg-emerald-100 text-emerald-900">
            <tr>
              <th className="px-2 py-1">user_id</th>
              <th className="px-2 py-1">age</th>
              <th className="px-2 py-1">gender</th>
              <th className="px-2 py-1">severity</th>
              <th className="px-2 py-1">verbal</th>
              <th className="px-2 py-1">comorbid</th>
              <th className="px-2 py-1">events</th>
            </tr>
          </thead>
          <tbody>
            {result.users.map((u) => (
              <tr key={u.user_id} className="border-t border-emerald-200">
                <td className="px-2 py-1 font-mono">{u.user_id}</td>
                <td className="px-2 py-1">{u.age}</td>
                <td className="px-2 py-1">{u.gender}</td>
                <td className="px-2 py-1">{u.autism_severity}</td>
                <td className="px-2 py-1">{u.verbal_status}</td>
                <td className="px-2 py-1">{u.comorbidity ? "yes" : "no"}</td>
                <td className="px-2 py-1">{u.n_events}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
