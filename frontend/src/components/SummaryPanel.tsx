// Summary tabs: the clinician summary and the patient summary in English and
// Arabic (right-to-left). Generated sentences show the numbers of the validated
// facts they cite; hovering a number shows the fact. In template mode (or when
// the LLM summary fell back) only the clinician tab has text.

import { useState } from "react";
import type { PatientSummary, SummaryDetail, SummarySentence } from "../types";

type Tab = "clinician" | "en" | "ar";

function Cited({
  sentences,
  detail,
}: {
  sentences: SummarySentence[];
  detail: SummaryDetail;
}) {
  const byId = new Map(detail.facts.map((f) => [f.id, f]));
  return (
    <>
      {sentences.map((s, i) => (
        <span key={i}>
          {s.sentence}
          {s.facts.map((id) => {
            const f = byId.get(id);
            return (
              <sup
                key={id}
                className="ml-0.5 cursor-help text-[10px] font-semibold text-sky-600"
                title={f ? `${f.text} (${f.status.replace("_", " ")})` : undefined}
              >
                [{id}]
              </sup>
            );
          })}{" "}
        </span>
      ))}
    </>
  );
}

export default function SummaryPanel({
  summary,
  patient,
  detail,
}: {
  summary: string | null;
  patient: PatientSummary | null;
  detail: SummaryDetail | null;
}) {
  const [tab, setTab] = useState<Tab>("clinician");
  if (!summary && !patient) return null;

  const generated = detail?.mode === "llm";
  const tabs: { id: Tab; label: string; available: boolean }[] = [
    { id: "clinician", label: "Clinician", available: !!summary },
    { id: "en", label: "Patient (EN)", available: !!patient?.en },
    { id: "ar", label: "Patient (AR)", available: !!patient?.ar },
  ];

  let body: JSX.Element | null = null;
  if (tab === "clinician" && summary) {
    body =
      generated && detail && detail.clinician.length > 0 ? (
        <Cited sentences={detail.clinician} detail={detail} />
      ) : (
        <>{summary}</>
      );
  } else if (tab === "en" && patient?.en) {
    body = detail ? <Cited sentences={detail.patient_en} detail={detail} /> : <>{patient.en}</>;
  } else if (tab === "ar" && patient?.ar) {
    body = detail ? <Cited sentences={detail.patient_ar} detail={detail} /> : <>{patient.ar}</>;
  }

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
          Summary
          <span className="ml-1.5 font-normal normal-case text-slate-400">
            {generated ? "generated from validated facts" : "template"}
          </span>
        </h3>
        <div className="flex gap-1" role="tablist">
          {tabs.map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={tab === t.id}
              disabled={!t.available}
              onClick={() => setTab(t.id)}
              className={`rounded-md px-2 py-0.5 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                tab === t.id
                  ? "bg-sky-100 text-sky-800"
                  : "text-slate-500 hover:bg-slate-100"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>
      {body ? (
        <p
          className={`text-sm text-slate-700 ${tab === "ar" ? "text-right leading-loose" : ""}`}
          dir={tab === "ar" ? "rtl" : "ltr"}
          lang={tab === "ar" ? "ar" : "en"}
        >
          {body}
        </p>
      ) : (
        <p className="text-xs italic text-slate-400">No sentence passed the checks for this tab.</p>
      )}
      {generated && detail && detail.dropped.length > 0 && (
        <p className="mt-2 text-[11px] text-slate-400">
          {detail.dropped.length} generated sentence
          {detail.dropped.length === 1 ? " was" : "s were"} dropped by the checks.
        </p>
      )}
    </section>
  );
}
