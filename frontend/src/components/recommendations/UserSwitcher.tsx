import { useState } from "react";
import { Info, UserCheck } from "lucide-react";
import { useSampleUsers } from "../../hooks/useShopwiseQueries";
import { useUserProfile } from "../../hooks/useUserProfile";
import { parsePositiveUserId } from "../../utils/format";

export function UserSwitcher() {
  const { userId, setUserId } = useUserProfile();
  const { data: sampleData, isLoading } = useSampleUsers(6);
  const [inputValue, setInputValue] = useState("");
  const [inputError, setInputError] = useState<string | null>(null);

  const handleApply = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parsePositiveUserId(inputValue);
    if (parsed === null) {
      setInputError("Enter a valid positive integer user ID.");
      return;
    }
    setInputError(null);
    setUserId(parsed);
    setInputValue("");
  };

  return (
    <section className="rounded-2xl border border-stone-200 bg-white p-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold text-stone-900">
            <UserCheck className="h-4 w-4 text-teal-700" />
            Anonymous User Profile Selector
          </h2>
          <p className="mt-1 flex items-center gap-1.5 text-xs text-stone-500">
            <Info className="h-3.5 w-3.5 shrink-0" />
            Real account authentication is not implemented. Switch between anonymous Amazon
            Reviews 2023 numeric user IDs or test a cold-start ID.
          </p>
        </div>
        {userId !== null && (
          <span className="rounded-full bg-teal-50 px-3 py-1 font-mono text-xs font-medium text-teal-800">
            Active: {userId}
          </span>
        )}
      </div>

      <div className="mt-4 flex flex-wrap gap-2">
        {isLoading && <span className="text-xs text-stone-400">Loading sample IDs...</span>}
        {sampleData?.users.map((sample) => (
          <button
            key={sample.user_id}
            type="button"
            onClick={() => {
              setInputError(null);
              setUserId(sample.user_id);
            }}
            className={`rounded-lg border px-3 py-1.5 text-left text-xs transition ${
              userId === sample.user_id
                ? "border-teal-600 bg-teal-50 text-teal-900"
                : "border-stone-200 bg-stone-50 text-stone-700 hover:border-stone-300"
            }`}
          >
            <div className="font-mono font-medium">…{String(sample.user_id).slice(-6)}</div>
            <div className="text-[11px] capitalize text-stone-500">
              {sample.segment} · {sample.interaction_count} reviews
            </div>
          </button>
        ))}

        {sampleData && (
          <button
            type="button"
            onClick={() => {
              setInputError(null);
              setUserId(sampleData.cold_start_example_user_id);
            }}
            className={`rounded-lg border px-3 py-1.5 text-left text-xs transition ${
              userId === sampleData.cold_start_example_user_id
                ? "border-amber-500 bg-amber-50 text-amber-900"
                : "border-stone-200 bg-stone-50 text-stone-700 hover:border-stone-300"
            }`}
          >
            <div className="font-mono font-medium">Cold-Start</div>
            <div className="text-[11px] text-stone-500">0 reviews (fallback)</div>
          </button>
        )}
      </div>

      <form onSubmit={handleApply} className="mt-4 flex flex-col gap-2 sm:flex-row sm:items-start">
        <div className="flex-1">
          <input
            type="text"
            inputMode="numeric"
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            placeholder="Or enter a specific positive numeric user_id"
            aria-label="Custom numeric user ID"
            className="w-full rounded-lg border border-stone-200 bg-stone-50 px-3 py-2 font-mono text-xs text-stone-900 placeholder:font-sans placeholder:text-stone-400 focus:border-teal-600 focus:bg-white focus:outline-none"
          />
          {inputError && <p className="mt-1 text-xs text-rose-600">{inputError}</p>}
        </div>
        <button
          type="submit"
          className="rounded-lg bg-stone-900 px-4 py-2 text-xs font-medium text-white transition hover:bg-stone-800"
        >
          Apply User ID
        </button>
      </form>
    </section>
  );
}
