import type {
  GenerationResponse,
  CorpusStatus,
  PolicySummary,
  QueryResponse,
  UploadResponse,
} from "./types";

const configuredBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? "").trim();
const baseUrl = (configuredBaseUrl || window.location.origin).replace(/\/$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${baseUrl}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...init?.headers,
      },
    });
  } catch {
    throw new Error("The API is unreachable. Use Replay Mode or check the backend URL.");
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail =
      typeof body?.detail === "string"
        ? body.detail
        : `Request failed with status ${response.status}.`;
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function getPolicies(): Promise<PolicySummary[]> {
  const response = await request<{ items: PolicySummary[] }>("/v1/policy-packs");
  return response.items;
}

export async function checkHealth(): Promise<boolean> {
  try {
    const response = await request<{ ready: boolean }>("/health/ready");
    return response.ready;
  } catch {
    return false;
  }
}

export function runQuery(
  query: string,
  policyPack: string,
  additionalInstructions: string,
): Promise<QueryResponse> {
  return request<QueryResponse>("/v1/query", {
    method: "POST",
    body: JSON.stringify({
      query,
      policy_pack: policyPack,
      use_primary_direct: null,
      additional_instructions: additionalInstructions.trim() || null,
    }),
  });
}

export function runGeneration(
  brief: string,
  policyPack: string,
  additionalInstructions: string,
): Promise<GenerationResponse> {
  return request<GenerationResponse>("/v1/generate", {
    method: "POST",
    body: JSON.stringify({
      brief,
      policy_pack: policyPack,
      audience: "General readers",
      tone: "Professional and evidence-qualified",
      word_count: 800,
      additional_instructions: additionalInstructions.trim() || null,
    }),
  });
}

export function getCorpusStatus(adminToken: string): Promise<CorpusStatus> {
  return request<CorpusStatus>("/v1/corpus", {
    headers: { "X-Admin-Token": adminToken },
  });
}

export async function uploadDocument(
  file: File,
  adminToken: string,
): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  let response: Response;
  try {
    response = await fetch(`${baseUrl}/v1/documents`, {
      method: "POST",
      headers: { "X-Admin-Token": adminToken },
      body: form,
    });
  } catch {
    throw new Error("The API is unreachable. Use Replay Mode or check the backend URL.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(
      typeof body?.detail === "string"
        ? body.detail
        : `Upload failed with status ${response.status}.`,
    );
  }
  return response.json() as Promise<UploadResponse>;
}

export async function resetCorpus(
  adminToken: string,
  removeFiles: boolean,
): Promise<{ corpus: CorpusStatus }> {
  return request<{ corpus: CorpusStatus }>(
    `/v1/corpus/reset?remove_files=${removeFiles}`,
    {
      method: "POST",
      headers: { "X-Admin-Token": adminToken },
    },
  );
}
