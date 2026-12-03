import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription, DialogFooter } from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Check, X, AlertTriangle, Copy } from "lucide-react";
import { PipelineResult } from "@/types";
import { cn } from "@/lib/utils";

interface BatchResultsModalProps {
  open: boolean;
  onClose: () => void;
  results: PipelineResult[];
  datasetPath: string | null;
}

export const BatchResultsModal = ({ open, onClose, results, datasetPath }: BatchResultsModalProps) => {
  const acceptCount = results.filter(r => r.correction.decision === "accept").length;
  const rejectCount = results.filter(r => r.correction.decision === "reject").length;
  const duplicateCount = results.filter(r => r.correction.dedup?.is_duplicate).length;

  return (
    <Dialog open={open} onOpenChange={onClose}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>Batch Processing Results</DialogTitle>
          <DialogDescription>
            Processed {results.length} segments • {acceptCount} accepted • {rejectCount} rejected
            {duplicateCount > 0 && ` • ${duplicateCount} duplicates`}
          </DialogDescription>
        </DialogHeader>

        {datasetPath && (
          <div className="flex items-center gap-2 p-3 bg-success/10 border border-success/20 rounded-md">
            <Check className="h-4 w-4 text-success" />
            <span className="text-sm">Dataset saved: <code className="bg-muted px-1 rounded">{datasetPath}</code></span>
          </div>
        )}

        <ScrollArea className="max-h-[400px]">
          <div className="space-y-2">
            {results.map((result, idx) => (
              <div
                key={idx}
                className={cn(
                  "flex items-center justify-between p-3 rounded-md border",
                  result.correction.decision === "accept"
                    ? "bg-success/5 border-success/20"
                    : "bg-destructive/5 border-destructive/20"
                )}
              >
                <div className="flex items-center gap-3">
                  {result.correction.decision === "accept" ? (
                    <Check className="h-4 w-4 text-success" />
                  ) : (
                    <X className="h-4 w-4 text-destructive" />
                  )}
                  <span className="text-sm font-medium">Segment #{result.index}</span>
                  {result.correction.reason && (
                    <span className="text-sm text-muted-foreground">• {result.correction.reason}</span>
                  )}
                </div>
                {result.correction.dedup?.is_duplicate && (
                  <div className="flex items-center gap-1 text-xs text-warning">
                    <Copy className="h-3 w-3" />
                    Duplicate ({Math.round((result.correction.dedup.similarity || 0) * 100)}%)
                  </div>
                )}
              </div>
            ))}
          </div>
        </ScrollArea>

        <DialogFooter>
          <Button onClick={onClose}>Close</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
};
