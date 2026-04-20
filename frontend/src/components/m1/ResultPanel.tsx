import type { AcquisitionResponse } from "@/lib/types";

export default function ResultPanel({
  result,
  error,
}: {
  result: AcquisitionResponse | null;
  error: string | null;
}) {
  if (!result && !error) return null;
  return (
    <div className="mt-6">
      {error && (
        <div className="rounded-md border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
          <div className="font-medium">Error</div>
          <div className="mt-1 whitespace-pre-wrap font-mono text-xs">
            {error}
          </div>
        </div>
      )}
      {result && (
        <div className="rounded-md border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">
          <div className="font-medium">Success</div>
          <pre className="mt-1 font-mono text-xs">
            {JSON.stringify(result, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}
