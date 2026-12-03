import { Document, Segment, TMMatch, PipelineItem, PipelineResponse, LanguagePair } from "@/types";
import { mockDocuments, mockSegments, mockTMMatches } from "@/data/mockData";

export const API_BASE_URL = "http://127.0.0.1:5000/api";

let useMock = true;

export const setMockMode = (enabled: boolean) => {
  useMock = enabled;
};

export const isMockMode = () => useMock;

// Simulate network delay
const delay = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

// Mock pipeline logic
const mockPipelineProcess = (items: PipelineItem[]): PipelineResponse => {
  let acceptCount = 0;
  const results = items.map((item, index) => {
    let decision: "accept" | "reject" = "accept";
    let reason = "";
    let isDuplicate = false;

    if (!item.human_edit || item.human_edit.trim() === "") {
      decision = "reject";
      reason = "empty human_edit";
    } else if (item.human_edit.length < 8) {
      decision = "reject";
      reason = "too short";
    } else {
      decision = "accept";
      acceptCount++;
      // ~15% chance of being a duplicate
      isDuplicate = Math.random() < 0.15;
    }

    return {
      index: index + 1,
      correction: {
        decision,
        reason,
        dedup: {
          is_duplicate: isDuplicate,
          similarity: isDuplicate ? 0.85 + Math.random() * 0.1 : undefined,
        },
      },
    };
  });

  const dataset_path = acceptCount >= 4 
    ? `archive/final_dataset_${new Date().toISOString().split('T')[0]}.jsonl`
    : null;

  return { results, dataset_path };
};

// API Functions
export const api = {
  // Health check
  async health(): Promise<{ status: string; version: string }> {
    if (useMock) {
      await delay(100);
      return { status: "ok", version: "0.1.0" };
    }
    const res = await fetch(`${API_BASE_URL}/health`);
    return res.json();
  },

  // Upload document
  async uploadDocument(file: File, languagePair: LanguagePair): Promise<{ doc_id: string; filename: string; language_pair: LanguagePair; segments: Segment[] }> {
    if (useMock) {
      await delay(500);
      const newDocId = `doc_${Date.now()}`;
      const mockSegs: Segment[] = [
        {
          id: `seg_${Date.now()}_1`,
          doc_id: newDocId,
          index: 0,
          segment_type: "paragraph",
          source: "This is a sample paragraph from the uploaded document.",
          llm_outputs: {
            model1: "هذه فقرة نموذجية من المستند المرفوع.",
            model2: "هذه فقرة عينة من الوثيقة المحملة.",
            model3: "هذا مقطع نموذجي من الملف المُحمَّل.",
          },
          human_edit: "",
          status: "pending",
        },
      ];
      mockSegments[newDocId] = mockSegs;
      mockDocuments.push({
        doc_id: newDocId,
        filename: file.name,
        language_pair: languagePair,
        created_at: new Date().toISOString(),
        segment_count: mockSegs.length,
      });
      return {
        doc_id: newDocId,
        filename: file.name,
        language_pair: languagePair,
        segments: mockSegs,
      };
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("language_pair", languagePair);
    const res = await fetch(`${API_BASE_URL}/documents/upload`, {
      method: "POST",
      body: formData,
    });
    return res.json();
  },

  // List documents
  async listDocuments(): Promise<{ documents: Document[] }> {
    if (useMock) {
      await delay(200);
      return { documents: mockDocuments };
    }
    const res = await fetch(`${API_BASE_URL}/documents`);
    return res.json();
  },

  // Get segments for a document
  async getSegments(docId: string): Promise<{ doc_id: string; segments: Segment[] }> {
    if (useMock) {
      await delay(200);
      return {
        doc_id: docId,
        segments: mockSegments[docId] || [],
      };
    }
    const res = await fetch(`${API_BASE_URL}/documents/${docId}/segments`);
    return res.json();
  },

  // Save draft
  async saveDraft(segmentId: string, humanEdit: string): Promise<{ segment_id: string; saved: boolean; last_saved_at: string }> {
    if (useMock) {
      await delay(150);
      // Update mock data
      Object.values(mockSegments).forEach(segs => {
        const seg = segs.find(s => s.id === segmentId);
        if (seg) {
          seg.human_edit = humanEdit;
          seg.last_saved_at = new Date().toISOString();
        }
      });
      return {
        segment_id: segmentId,
        saved: true,
        last_saved_at: new Date().toISOString(),
      };
    }

    const res = await fetch(`${API_BASE_URL}/segments/${segmentId}/draft`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ human_edit: humanEdit }),
    });
    return res.json();
  },

  // Process batch through pipeline
  async processBatch(languagePair: [string, string], items: PipelineItem[], checkMonitor = true): Promise<PipelineResponse> {
    if (useMock) {
      await delay(800);
      return mockPipelineProcess(items);
    }

    const res = await fetch(`${API_BASE_URL}/pipeline/process-batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        language_pair: languagePair,
        check_monitor: checkMonitor,
        frontend_payload: items,
      }),
    });
    return res.json();
  },

  // TM search
  async searchTM(query: string, languagePair: LanguagePair): Promise<{ matches: TMMatch[] }> {
    if (useMock) {
      await delay(150);
      const filtered = mockTMMatches.filter(
        m => m.source.toLowerCase().includes(query.toLowerCase())
      );
      return { matches: filtered };
    }
    const res = await fetch(`${API_BASE_URL}/tm/search?query=${encodeURIComponent(query)}&language_pair=${languagePair}`);
    return res.json();
  },

  // Add to TM
  async addToTM(source: string, target: string, languagePair: LanguagePair): Promise<{ added: boolean; entry_id: string }> {
    if (useMock) {
      await delay(200);
      mockTMMatches.push({ source, target, score: 1.0 });
      return { added: true, entry_id: `tm_${Date.now()}` };
    }

    const res = await fetch(`${API_BASE_URL}/tm/add`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source, target, language_pair: languagePair }),
    });
    return res.json();
  },

  // Export document
  async exportDocument(
    docId: string,
    segments: Segment[],
    format: "docx" | "pdf" = "docx"
  ): Promise<{ download_url: string }> {
    const payload = {
      format,
      segments: segments.map((s) => ({
        segment_id: s.id,
        index: s.index,
        source: s.source,
        human_edit: s.human_edit,
      })),
    };

    if (useMock) {
      await delay(300);
      // Log the segments being exported for debugging
      console.log("Exporting segments:", payload.segments);
      return { download_url: `/downloads/${docId}_translated.${format}` };
    }

    const res = await fetch(`${API_BASE_URL}/documents/${docId}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return res.json();
  }}
