import { useEffect, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { ArrowLeft, Send, CheckSquare, Square, Loader2, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { TopBar } from "@/components/TopBar";
import { DocumentSidebar } from "@/components/DocumentSidebar";
import { SegmentCard } from "@/components/SegmentCard";
import { BatchResultsModal } from "@/components/BatchResultsModal";
import { useApp } from "@/contexts/AppContext";
import { api } from "@/lib/api";
import { toast } from "@/hooks/use-toast";
import { PipelineResult } from "@/types";

const DocumentEditor = () => {
  const { docId } = useParams<{ docId: string }>();
  const navigate = useNavigate();
  const {
    documents,
    segments,
    loadSegments,
    selectedSegments,
    toggleSegmentSelection,
    clearSegmentSelection,
    selectAllSegments,
    selectedLanguagePair,
    updateSegment,
    isLoading,
  } = useApp();

  const [isSubmittingBatch, setIsSubmittingBatch] = useState(false);
  const [batchResults, setBatchResults] = useState<PipelineResult[]>([]);
  const [datasetPath, setDatasetPath] = useState<string | null>(null);
  const [showResults, setShowResults] = useState(false);

  const currentDoc = documents.find(d => d.doc_id === docId);

  useEffect(() => {
    if (docId) {
      loadSegments(docId);
      clearSegmentSelection();
    }
  }, [docId]);

  const handleBatchSubmit = async () => {
    if (selectedSegments.size === 0) {
      toast({ title: "No segments selected", variant: "destructive" });
      return;
    }

    setIsSubmittingBatch(true);
    try {
      const selectedSegs = segments.filter(s => selectedSegments.has(s.id));
      const langPair = selectedLanguagePair.split("-") as [string, string];
      
      const result = await api.processBatch(
        langPair,
        selectedSegs.map(seg => ({
          source: seg.source,
          llm_outputs: seg.llm_outputs,
          human_edit: seg.human_edit,
        }))
      );

      // Update segment statuses
      result.results.forEach((r, idx) => {
        const seg = selectedSegs[idx];
        if (seg) {
          updateSegment(seg.id, {
            status: r.correction.decision,
            reason: r.correction.reason || undefined,
          });
        }
      });

      setBatchResults(result.results);
      setDatasetPath(result.dataset_path);
      setShowResults(true);
      clearSegmentSelection();
      
      const acceptCount = result.results.filter(r => r.correction.decision === "accept").length;
      toast({
        title: "Batch processed",
        description: `${acceptCount}/${result.results.length} accepted`,
      });
    } catch (error) {
      toast({ title: "Batch submit failed", variant: "destructive" });
    } finally {
      setIsSubmittingBatch(false);
    }
  };

  const handleAddToTM = async (segmentId: string) => {
    const segment = segments.find(s => s.id === segmentId);
    if (!segment || !segment.human_edit) return;

    try {
      await api.addToTM(segment.source, segment.human_edit, selectedLanguagePair);
      toast({ title: "Added to Translation Memory" });
    } catch (error) {
      toast({ title: "Failed to add to TM", variant: "destructive" });
    }
  };

  if (!docId) {
    return <div>No document selected</div>;
  }

  return (
    <div className="min-h-screen flex flex-col">
      <TopBar 
        title={currentDoc?.filename || "Document Editor"} 
        showExport 
        docId={docId} 
      />
      <div className="flex flex-1 overflow-hidden">
        <DocumentSidebar />
        <main className="flex-1 flex flex-col overflow-hidden">
          {/* Toolbar */}
          <div className="border-b bg-card px-4 py-3 flex items-center justify-between shrink-0">
            <div className="flex items-center gap-4">
              <Button variant="ghost" size="sm" onClick={() => navigate("/")}>
                <ArrowLeft className="h-4 w-4 mr-1" />
                Back
              </Button>
              {currentDoc && (
                <div className="text-sm">
                  <span className="font-medium">{currentDoc.filename}</span>
                  <span className="text-muted-foreground ml-2">
                    {segments.length} segments • {currentDoc.language_pair.toUpperCase()}
                  </span>
                </div>
              )}
            </div>
            <div className="flex items-center gap-2">
              <span className="text-sm text-muted-foreground">
                {selectedSegments.size} selected
              </span>
              <Button
                variant="outline"
                size="sm"
                onClick={selectedSegments.size === segments.length ? clearSegmentSelection : selectAllSegments}
              >
                {selectedSegments.size === segments.length ? (
                  <>
                    <Square className="h-4 w-4 mr-1" />
                    Deselect All
                  </>
                ) : (
                  <>
                    <CheckSquare className="h-4 w-4 mr-1" />
                    Select All
                  </>
                )}
              </Button>
              <Button
                size="sm"
                onClick={handleBatchSubmit}
                disabled={selectedSegments.size === 0 || isSubmittingBatch}
              >
                {isSubmittingBatch ? (
                  <Loader2 className="h-4 w-4 mr-1 animate-spin" />
                ) : (
                  <Send className="h-4 w-4 mr-1" />
                )}
                Submit Batch ({selectedSegments.size})
              </Button>
            </div>
          </div>

          {/* Segment List */}
          <ScrollArea className="flex-1">
            <div className="p-4 space-y-4 max-w-4xl mx-auto">
              {isLoading ? (
                <div className="flex items-center justify-center py-12">
                  <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
                </div>
              ) : segments.length === 0 ? (
                <div className="text-center py-12 text-muted-foreground">
                  No segments found for this document
                </div>
              ) : (
                segments.map(segment => (
                  <SegmentCard
                    key={segment.id}
                    segment={segment}
                    isSelected={selectedSegments.has(segment.id)}
                    onToggleSelect={() => toggleSegmentSelection(segment.id)}
                  />
                ))
              )}
            </div>
          </ScrollArea>
        </main>
      </div>

      <BatchResultsModal
        open={showResults}
        onClose={() => setShowResults(false)}
        results={batchResults}
        datasetPath={datasetPath}
      />
    </div>
  );
};

export default DocumentEditor;
