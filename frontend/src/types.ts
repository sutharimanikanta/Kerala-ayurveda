export type PolicySummary = {
  id: string;
  version: string;
  display_name: string;
  domain: string;
  description: string;
};

export type TraceEvent = {
  timestamp: string;
  step_type: string;
  message: string;
  state: string;
  elapsed_ms?: number | null;
};

export type Source = {
  label: string;
  type: string;
  chunk_id?: string | null;
  doc_id: string;
  page: number;
  section?: string;
};

export type RetrievedChunk = {
  chunk_id: string;
  doc_id: string;
  page: number;
  text: string;
  corpus_type: string;
  language?: string;
  section?: string;
  similarity: number;
  semantic_score?: number;
  bm25_score?: number;
  hybrid_score?: number;
};

export type QueryResponse = {
  request_id: string;
  mode: "question_answering";
  result: {
    query: string;
    answer: string;
    citations: Source[];
    product_chunks: RetrievedChunk[];
    pdf_chunks: RetrievedChunk[];
    retrieval_mode: string;
    intent: string;
    policy_pack: {
      id: string;
      version: string;
    };
  };
  execution_trace: TraceEvent[];
  elapsed_ms: number;
};

export type GenerationResponse = {
  request_id: string;
  mode: "content_generation";
  policy_pack: {
    id: string;
    version: string;
  };
  final_output: {
    text: string;
    citations: Source[];
    status: string;
    notes_for_editor: string[];
    fact_check_summary: {
      total_issues: number;
      high_severity: number;
    };
  };
  outline: Record<string, unknown>;
  fact_check: {
    issues: Array<Record<string, unknown>>;
    total_issues: number;
    high_severity: number;
  };
  execution_trace: TraceEvent[];
  total_retries: number;
  elapsed_ms: number;
};

export type PlaygroundResult =
  | { kind: "query"; data: QueryResponse }
  | { kind: "generation"; data: GenerationResponse };

export type CorpusStatus = {
  upload_enabled: boolean;
  total_chunks: number;
  primary_chunks: number;
  reference_chunks: number;
  processed_documents: string[];
  persistent: boolean;
};

export type UploadResponse = {
  request_id: string;
  filename: string;
  corpus: CorpusStatus;
};
