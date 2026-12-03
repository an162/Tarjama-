export type SegmentStatus = "pending" | "accept" | "reject" | "preprocess_failed" | "error";

export type SegmentType = "paragraph" | "section" | "chapter";

export type LanguagePair = "en-ar" | "fr-ar";

export interface Segment {
  id: string;
  doc_id: string;
  index: number;
  segment_type: SegmentType;
  source: string;
  llm_outputs: Record<string, string>;
  human_edit: string;
  status?: SegmentStatus;
  reason?: string;
  last_saved_at?: string;
}

export interface Document {
  doc_id: string;
  filename: string;
  language_pair: LanguagePair;
  created_at: string;
  segment_count?: number;
}

export interface TMMatch {
  source: string;
  target: string;
  score: number;
}

export interface PipelineItem {
  source: string;
  llm_outputs: Record<string, string>;
  human_edit: string;
}

export interface PipelineResult {
  index: number;
  correction: {
    decision: "accept" | "reject";
    reason: string;
    dedup?: {
      is_duplicate: boolean;
      similarity?: number;
    };
  };
}

export interface PipelineResponse {
  results: PipelineResult[];
  dataset_path: string | null;
}
