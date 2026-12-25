import type {
  GenerationResponse,
  PolicySummary,
  QueryResponse,
} from "./types";

export const replayPolicies: PolicySummary[] = [
  {
    id: "healthcare-ayurveda",
    version: "1.0.0",
    display_name: "Healthcare / Ayurveda",
    domain: "healthcare",
    description: "Evidence-grounded healthcare content with cautious medical language.",
  },
  {
    id: "financial-demo",
    version: "1.0.0",
    display_name: "Financial Information Demo",
    domain: "finance",
    description: "Neutral financial information with risk and advice boundaries.",
  },
  {
    id: "legal-demo",
    version: "1.0.0",
    display_name: "Legal Information Demo",
    domain: "legal",
    description: "General legal information with jurisdiction and source qualifiers.",
  },
];

export function replayResult(policyId: string): QueryResponse {
  const policy = replayPolicies.find((item) => item.id === policyId) ?? replayPolicies[0];
  const isHealthcare = policy.id === "healthcare-ayurveda";
  const domainText = isHealthcare
    ? "The supplied product information describes the intended topical use. It should be presented with evidence-qualified language, and personal medical questions should be referred to a qualified practitioner."
    : `The ${policy.domain} policy demonstrates how domain-specific source boundaries and compliance checks are applied. This replay contains no personalized advice.`;

  return {
    request_id: "demo-01HZX8Q9Y2J4",
    mode: "question_answering",
    elapsed_ms: 1684,
    execution_trace: [
      {
        timestamp: "2026-01-01T10:00:00.000Z",
        step_type: "POLICY",
        message: `${policy.display_name} loaded and validated`,
        state: "planning",
        elapsed_ms: 8,
      },
      {
        timestamp: "2026-01-01T10:00:00.008Z",
        step_type: "RETRIEVING",
        message: "Hybrid retrieval: semantic + BM25",
        state: "planning",
        elapsed_ms: 142,
      },
      {
        timestamp: "2026-01-01T10:00:00.150Z",
        step_type: "SOURCES",
        message: "3 evidence chunks passed the relevance threshold",
        state: "writing",
        elapsed_ms: 12,
      },
      {
        timestamp: "2026-01-01T10:00:00.162Z",
        step_type: "GENERATING",
        message: "Grounded answer generated with inline citations",
        state: "writing",
        elapsed_ms: 1280,
      },
      {
        timestamp: "2026-01-01T10:00:01.442Z",
        step_type: "COMPLIANCE",
        message: "0 blocking flags · 1 editorial note",
        state: "fact_checking",
        elapsed_ms: 194,
      },
      {
        timestamp: "2026-01-01T10:00:01.636Z",
        step_type: "COMPLETED",
        message: "Trace complete · no retry required",
        state: "completed",
        elapsed_ms: 48,
      },
    ],
    result: {
      query: "What can the engine establish from the approved sources?",
      answer: `${domainText} [P1] [T1]`,
      citations: [
        {
          label: "P1",
          type: "product",
          chunk_id: "demo-primary-1",
          doc_id: isHealthcare ? "approved_product_dossier" : "approved_primary_document",
          page: 3,
          section: "usage",
        },
        {
          label: "T1",
          type: "reference",
          chunk_id: "demo-reference-1",
          doc_id: "approved_reference",
          page: 18,
          section: "scope",
        },
      ],
      product_chunks: [
        {
          chunk_id: "demo-primary-1",
          doc_id: isHealthcare ? "approved_product_dossier" : "approved_primary_document",
          page: 3,
          text: "Synthetic replay excerpt describing the approved scope and intended use.",
          corpus_type: "primary",
          section: "usage",
          similarity: 0.91,
          hybrid_score: 0.89,
        },
        {
          chunk_id: "demo-primary-2",
          doc_id: "approved_source_catalog",
          page: 7,
          text: "Synthetic replay excerpt containing evidence-qualified source language.",
          corpus_type: "primary",
          section: "evidence",
          similarity: 0.78,
          hybrid_score: 0.76,
        },
      ],
      pdf_chunks: [
        {
          chunk_id: "demo-reference-1",
          doc_id: "approved_reference",
          page: 18,
          text: "Synthetic reference excerpt used for context and validation.",
          corpus_type: "reference",
          section: "scope",
          similarity: 0.74,
          hybrid_score: 0.71,
        },
      ],
      retrieval_mode: "policy_aware_hybrid",
      intent: "product",
      policy_pack: {
        id: policy.id,
        version: policy.version,
      },
    },
  };
}

export function replayGeneration(policyId: string): GenerationResponse {
  const query = replayResult(policyId);
  return {
    request_id: "demo-generation-01HZX9B2K5",
    mode: "content_generation",
    policy_pack: query.result.policy_pack,
    final_output: {
      text:
        "# Evidence-grounded policy output\n\nThe generated draft uses only approved source material, presents claims with explicit caveats, and retains inline source markers [P1]. A human reviewer should approve the result before publication.",
      citations: query.result.citations,
      status: "ready_for_review",
      notes_for_editor: [
        "One editorial note remains: verify publication context and effective policy version.",
      ],
      fact_check_summary: {
        total_issues: 1,
        high_severity: 0,
      },
    },
    outline: {
      title: "Evidence-grounded policy output",
      sections: [
        { heading: "Scope", estimated_words: 180 },
        { heading: "Evidence", estimated_words: 320 },
        { heading: "Review guidance", estimated_words: 140 },
      ],
    },
    fact_check: {
      issues: [{ severity: "low", type: "editorial_review" }],
      total_issues: 1,
      high_severity: 0,
    },
    execution_trace: query.execution_trace.map((event) => ({
      ...event,
      message:
        event.step_type === "RETRIEVING"
          ? "Sources retrieved for outline, draft, and verification"
          : event.message,
    })),
    total_retries: 0,
    elapsed_ms: 3260,
  };
}
