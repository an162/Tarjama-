import { useState, useEffect, useCallback } from "react";
import { Copy, Save, Send, Check, CheckCircle, Diff } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Checkbox } from "@/components/ui/checkbox";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import { Segment } from "@/types";
import { StatusBadge } from "./StatusBadge";
import { api } from "@/lib/api";
import { toast } from "@/hooks/use-toast";
import { useApp } from "@/contexts/AppContext";

interface SegmentCardProps {
  segment: Segment;
  isSelected: boolean;
  onToggleSelect: () => void;
}

export const SegmentCard = ({ segment, isSelected, onToggleSelect }: SegmentCardProps) => {
  const { updateSegment, selectedLanguagePair } = useApp();
  const [humanEdit, setHumanEdit] = useState(segment.human_edit);
  const [isSaving, setIsSaving] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isReviewed, setIsReviewed] = useState(false);
  const [selectedModel, setSelectedModel] = useState<string>("model1");
  const [showDiff, setShowDiff] = useState(false);

  useEffect(() => {
    setHumanEdit(segment.human_edit);
  }, [segment.human_edit]);

  const handleSaveDraft = async () => {
    setIsSaving(true);
    try {
      await api.saveDraft(segment.id, humanEdit);
      updateSegment(segment.id, { human_edit: humanEdit, last_saved_at: new Date().toISOString() });
      toast({ title: "Draft saved" });
    } catch (error) {
      toast({ title: "Save failed", variant: "destructive" });
    } finally {
      setIsSaving(false);
    }
  };

  const handleSubmit = async () => {
    setIsSubmitting(true);
    try {
      const langPair = selectedLanguagePair.split("-") as [string, string];
      const result = await api.processBatch(langPair, [
        {
          source: segment.source,
          llm_outputs: segment.llm_outputs,
          human_edit: humanEdit,
        },
      ]);
      
      const correction = result.results[0]?.correction;
      if (correction) {
        updateSegment(segment.id, {
          human_edit: humanEdit,
          status: correction.decision,
          reason: correction.reason || undefined,
        });
        
        if (correction.decision === "accept") {
          toast({ title: "Segment accepted", description: correction.dedup?.is_duplicate ? "Marked as duplicate" : undefined });
        } else {
          toast({ title: "Segment rejected", description: correction.reason, variant: "destructive" });
        }
      }
    } catch (error) {
      toast({ title: "Submit failed", variant: "destructive" });
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleCopyFromModel = (modelKey: string) => {
    setHumanEdit(segment.llm_outputs[modelKey] || "");
    toast({ title: `Copied from ${modelKey}` });
  };

  const handleUseAsBase = (modelKey: string) => {
    setSelectedModel(modelKey);
    setHumanEdit(segment.llm_outputs[modelKey] || "");
    toast({ title: `Using ${modelKey} as base` });
  };

  // Keyboard shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.key === "Enter") {
        e.preventDefault();
        handleSubmit();
      } else if (e.ctrlKey && e.key === "s") {
        e.preventDefault();
        handleSaveDraft();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [humanEdit]);

  const modelColors = {
    model1: "border-model-1/30 bg-model-1/5",
    model2: "border-model-2/30 bg-model-2/5",
    model3: "border-model-3/30 bg-model-3/5",
  };

  return (
    <div className={cn(
      "bg-card border rounded-lg overflow-hidden transition-all animate-fade-in",
      isSelected && "ring-2 ring-primary"
    )}>
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b bg-muted/30">
        <div className="flex items-center gap-3">
          <Checkbox checked={isSelected} onCheckedChange={onToggleSelect} />
          <span className="text-sm font-medium text-muted-foreground">
            #{segment.index + 1}
          </span>
          <span className="px-2 py-0.5 rounded text-xs bg-secondary text-secondary-foreground capitalize">
            {segment.segment_type}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge status={segment.status} reason={segment.reason} />
          {isReviewed && (
            <span className="flex items-center gap-1 text-xs text-success">
              <CheckCircle className="h-3 w-3" />
              Reviewed
            </span>
          )}
        </div>
      </div>

      <div className="p-4 space-y-4">
        {/* Source Text */}
        <div>
          <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2 block">
            Source
          </label>
          <div className="p-3 bg-muted rounded-md text-sm">
            {segment.source}
          </div>
        </div>

        {/* Model Outputs */}
        <div>
          <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2 block">
            Model Outputs
          </label>
          <Tabs defaultValue="model1" className="w-full">
            <TabsList className="grid w-full grid-cols-3 mb-2">
              <TabsTrigger value="model1" className="text-xs">Model 1</TabsTrigger>
              <TabsTrigger value="model2" className="text-xs">Model 2</TabsTrigger>
              <TabsTrigger value="model3" className="text-xs">Model 3</TabsTrigger>
            </TabsList>
            {Object.entries(segment.llm_outputs).map(([key, value]) => (
              <TabsContent key={key} value={key} className="mt-0">
                <div className={cn("p-3 rounded-md border", modelColors[key as keyof typeof modelColors])}>
                  <p className="font-arabic rtl-text text-sm mb-3">{value}</p>
                  <div className="flex gap-2">
                    <Button
                      size="sm"
                      variant="outline"
                      className="text-xs h-7"
                      onClick={() => handleCopyFromModel(key)}
                    >
                      <Copy className="h-3 w-3 mr-1" />
                      Copy
                    </Button>
                    <Button
                      size="sm"
                      variant={selectedModel === key ? "default" : "outline"}
                      className="text-xs h-7"
                      onClick={() => handleUseAsBase(key)}
                    >
                      <Check className="h-3 w-3 mr-1" />
                      Use as base
                    </Button>
                  </div>
                </div>
              </TabsContent>
            ))}
          </Tabs>
        </div>

        {/* Human Edit */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
              Human Edit
            </label>
            <Button
              size="sm"
              variant="ghost"
              className="text-xs h-6 px-2"
              onClick={() => setShowDiff(!showDiff)}
            >
              <Diff className="h-3 w-3 mr-1" />
              {showDiff ? "Hide" : "Show"} Diff
            </Button>
          </div>
          <Textarea
            value={humanEdit}
            onChange={(e) => {
              const value = e.target.value;
              setHumanEdit(value);
              updateSegment(segment.id, { human_edit: value });
            }}
            placeholder="Enter your translation..."
            className="font-arabic rtl-text min-h-[100px] text-base"
            dir="rtl"
          />
          {showDiff && selectedModel && segment.llm_outputs[selectedModel] && (
            <div className="mt-2 p-2 bg-muted/50 rounded text-xs">
              <p className="text-muted-foreground mb-1">Comparing with {selectedModel}:</p>
              <p className="font-arabic rtl-text text-muted-foreground line-through">
                {segment.llm_outputs[selectedModel]}
              </p>
              <p className="font-arabic rtl-text text-foreground mt-1">{humanEdit || "(empty)"}</p>
            </div>
          )}
        </div>

        {/* Actions */}
        <div className="flex items-center justify-between pt-2 border-t">
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="outline"
              onClick={handleSaveDraft}
              disabled={isSaving}
            >
              <Save className="h-4 w-4 mr-1" />
              {isSaving ? "Saving..." : "Save Draft"}
            </Button>
            <Button
              size="sm"
              onClick={handleSubmit}
              disabled={isSubmitting}
            >
              <Send className="h-4 w-4 mr-1" />
              {isSubmitting ? "Submitting..." : "Submit"}
            </Button>
          </div>
          <Button
            size="sm"
            variant={isReviewed ? "secondary" : "ghost"}
            onClick={() => setIsReviewed(!isReviewed)}
          >
            <CheckCircle className={cn("h-4 w-4 mr-1", isReviewed && "text-success")} />
            {isReviewed ? "Reviewed" : "Mark as Reviewed"}
          </Button>
        </div>
      </div>
    </div>
  );
};
