"use client";

import { useEffect, useState } from "react";
import { apiGet } from "@/lib/api";

type State = "loading" | "ok" | "down";

export default function HealthBadge() {
  const [state, setState] = useState<State>("loading");

  useEffect(() => {
    const check = async () => {
      try {
        await apiGet<{ status: string }>("/m1/health");
        setState("ok");
      } catch {
        setState("down");
      }
    };
    check();
    const id = setInterval(check, 10_000);
    return () => clearInterval(id);
  }, []);

  const color =
    state === "ok"
      ? "bg-emerald-100 text-emerald-700 ring-emerald-600/20"
      : state === "down"
        ? "bg-rose-100 text-rose-700 ring-rose-600/20"
        : "bg-slate-100 text-slate-600 ring-slate-500/20";
  const label =
    state === "ok"
      ? "M1 online"
      : state === "down"
        ? "M1 offline"
        : "Checking…";

  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset ${color}`}
    >
      {label}
    </span>
  );
}
