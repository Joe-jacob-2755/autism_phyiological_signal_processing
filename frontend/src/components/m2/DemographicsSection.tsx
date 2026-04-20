"use client";

import type { DemographicsConfig, FieldSpec, ProfilesResponse } from "@/lib/types";
import Field from "./Field";

type Mode = "random" | "fixed" | "mix";

function specMode(spec: FieldSpec): Mode {
  if (spec === "random") return "random";
  if (typeof spec === "object") return "mix";
  return "fixed";
}

function sumMix(spec: Record<string, number>): number {
  return Object.values(spec).reduce((a, b) => a + (Number(b) || 0), 0);
}

function CategoricalField({
  label,
  field,
  options,
  value,
  nUsers,
  onChange,
}: {
  label: string;
  field: keyof DemographicsConfig;
  options: string[];
  value: FieldSpec;
  nUsers: number;
  onChange: (next: FieldSpec) => void;
}) {
  const mode = specMode(value);

  const setMode = (next: Mode) => {
    if (next === "random") onChange("random");
    else if (next === "fixed") onChange(options[0] ?? "random");
    else onChange(Object.fromEntries(options.map((o) => [o, 0])));
  };

  return (
    <div className="rounded-md border border-slate-200 bg-white p-3">
      <div className="flex items-center justify-between gap-3">
        <div className="text-sm font-medium text-slate-800">{label}</div>
        <div className="flex gap-1 text-xs">
          {(["random", "fixed", "mix"] as Mode[]).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMode(m)}
              className={`rounded px-2 py-1 transition ${
                mode === m
                  ? "bg-slate-900 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {mode === "fixed" && (
        <select
          value={typeof value === "string" ? value : options[0]}
          onChange={(e) => onChange(e.target.value)}
          className="input mt-3"
        >
          {options.map((opt) => (
            <option key={opt} value={opt}>
              {opt}
            </option>
          ))}
        </select>
      )}

      {mode === "mix" && (
        <MixEditor
          options={options}
          value={value as Record<string, number>}
          nUsers={nUsers}
          onChange={(next) => onChange(next)}
        />
      )}

      {mode === "random" && (
        <p className="mt-3 text-xs text-slate-500">
          Sampled from the population distribution.
        </p>
      )}
    </div>
  );
}

function MixEditor({
  options,
  value,
  nUsers,
  onChange,
}: {
  options: string[];
  value: Record<string, number>;
  nUsers: number;
  onChange: (next: Record<string, number>) => void;
}) {
  const total = sumMix(value);
  const ok = total === nUsers;

  return (
    <div className="mt-3 space-y-2">
      <div className="grid grid-cols-[1fr_80px] items-center gap-2">
        {options.map((opt) => (
          <div key={opt} className="contents">
            <span className="text-sm text-slate-700">{opt}</span>
            <input
              type="number"
              min={0}
              value={value[opt] ?? 0}
              onChange={(e) =>
                onChange({ ...value, [opt]: Math.max(0, Number(e.target.value) || 0) })
              }
              className="input h-8 py-1"
            />
          </div>
        ))}
      </div>
      <div
        className={`text-xs ${
          ok ? "text-emerald-700" : "text-amber-700"
        }`}
      >
        Total: {total} / {nUsers}
        {!ok && " — counts must sum to n_users before generating"}
      </div>
    </div>
  );
}

function AgeField({
  value,
  bounds,
  onChange,
}: {
  value: FieldSpec;
  bounds: { min: number; max: number };
  onChange: (next: FieldSpec) => void;
}) {
  const mode: "random" | "fixed" = value === "random" ? "random" : "fixed";

  return (
    <div className="rounded-md border border-slate-200 bg-white p-3">
      <div className="flex items-center justify-between gap-3">
        <div className="text-sm font-medium text-slate-800">
          Age ({bounds.min}–{bounds.max})
        </div>
        <div className="flex gap-1 text-xs">
          {(["random", "fixed"] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() =>
                onChange(m === "random" ? "random" : bounds.min)
              }
              className={`rounded px-2 py-1 transition ${
                mode === m
                  ? "bg-slate-900 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {mode === "fixed" && (
        <input
          type="number"
          min={bounds.min}
          max={bounds.max}
          value={typeof value === "number" ? value : bounds.min}
          onChange={(e) => onChange(Number(e.target.value))}
          className="input mt-3"
        />
      )}
      {mode === "random" && (
        <p className="mt-3 text-xs text-slate-500">
          Uniformly sampled from [{bounds.min}, {bounds.max}].
        </p>
      )}
    </div>
  );
}

export default function DemographicsSection({
  profiles,
  value,
  nUsers,
  onChange,
}: {
  profiles: ProfilesResponse;
  value: DemographicsConfig;
  nUsers: number;
  onChange: (next: DemographicsConfig) => void;
}) {
  const randomizeAll = () =>
    onChange({
      age: "random",
      gender: "random",
      ethnicity: "random",
      autism_severity: "random",
      verbal_status: "random",
      comorbidity: "random",
    });

  const update = <K extends keyof DemographicsConfig>(
    key: K,
    next: FieldSpec,
  ) => onChange({ ...value, [key]: next });

  return (
    <div className="col-span-2">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-base font-semibold">Demographics</h3>
          <p className="text-xs text-slate-500">
            Each field accepts <em>random</em>, a fixed value, or a mix (counts
            summing to n_users).
          </p>
        </div>
        <button type="button" onClick={randomizeAll} className="btn-secondary">
          Randomize all
        </button>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-3">
        <AgeField
          value={value.age}
          bounds={profiles.age}
          onChange={(next) => update("age", next)}
        />
        <CategoricalField
          label="Gender"
          field="gender"
          options={profiles.gender}
          value={value.gender}
          nUsers={nUsers}
          onChange={(next) => update("gender", next)}
        />
        <CategoricalField
          label="Ethnicity"
          field="ethnicity"
          options={profiles.ethnicity}
          value={value.ethnicity}
          nUsers={nUsers}
          onChange={(next) => update("ethnicity", next)}
        />
        <CategoricalField
          label="Autism severity"
          field="autism_severity"
          options={profiles.autism_severity}
          value={value.autism_severity}
          nUsers={nUsers}
          onChange={(next) => update("autism_severity", next)}
        />
        <CategoricalField
          label="Verbal status"
          field="verbal_status"
          options={profiles.verbal_status}
          value={value.verbal_status}
          nUsers={nUsers}
          onChange={(next) => update("verbal_status", next)}
        />
        <CategoricalField
          label="Comorbidity"
          field="comorbidity"
          options={profiles.comorbidity}
          value={value.comorbidity}
          nUsers={nUsers}
          onChange={(next) => update("comorbidity", next)}
        />
      </div>
    </div>
  );
}

export function validateDemographics(
  cfg: DemographicsConfig,
  nUsers: number,
): string | null {
  for (const [k, v] of Object.entries(cfg)) {
    if (typeof v === "object" && v !== null) {
      const total = sumMix(v as Record<string, number>);
      if (total !== nUsers) {
        return `${k}: mix counts sum to ${total} but n_users=${nUsers}`;
      }
    }
  }
  return null;
}
