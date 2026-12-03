import { useState, useCallback } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { FileText, Upload, ChevronRight, Languages, Search, Plus, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ScrollArea } from "@/components/ui/scroll-area";
import { cn } from "@/lib/utils";
import { useApp } from "@/contexts/AppContext";
import { api } from "@/lib/api";
import { toast } from "@/hooks/use-toast";
import { LanguagePair, TMMatch } from "@/types";
import { useDropzone } from "react-dropzone";

export const DocumentSidebar = () => {
  const navigate = useNavigate();
  const { docId } = useParams();
  const { 
    documents, 
    loadDocuments, 
    selectedLanguagePair, 
    setSelectedLanguagePair,
    isLoading 
  } = useApp();

  const [tmQuery, setTmQuery] = useState("");
  const [tmMatches, setTmMatches] = useState<TMMatch[]>([]);
  const [isSearchingTM, setIsSearchingTM] = useState(false);
  const [isUploading, setIsUploading] = useState(false);

  const onDrop = useCallback(async (acceptedFiles: File[]) => {
    const file = acceptedFiles[0];
    if (!file) return;

    setIsUploading(true);
    try {
      const result = await api.uploadDocument(file, selectedLanguagePair);
      await loadDocuments();
      toast({
        title: "Document uploaded",
        description: `${result.filename} with ${result.segments.length} segments`,
      });
      navigate(`/documents/${result.doc_id}`);
    } catch (error) {
      toast({
        title: "Upload failed",
        variant: "destructive",
      });
    } finally {
      setIsUploading(false);
    }
  }, [selectedLanguagePair, loadDocuments, navigate]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "application/pdf": [".pdf"],
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
      "application/msword": [".doc"],
    },
    maxFiles: 1,
  });

  const handleTMSearch = async () => {
    if (!tmQuery.trim()) return;
    setIsSearchingTM(true);
    try {
      const { matches } = await api.searchTM(tmQuery, selectedLanguagePair);
      setTmMatches(matches);
    } catch (error) {
      toast({
        title: "TM search failed",
        variant: "destructive",
      });
    } finally {
      setIsSearchingTM(false);
    }
  };

  return (
    <aside className="w-72 bg-sidebar border-r border-sidebar-border flex flex-col h-full">
      {/* Language Pair Selector */}
      <div className="p-4 border-b border-sidebar-border">
        <div className="flex items-center gap-2 mb-3">
          <Languages className="h-4 w-4 text-sidebar-foreground/70" />
          <span className="text-sm font-medium text-sidebar-foreground">Language Pair</span>
        </div>
        <Select value={selectedLanguagePair} onValueChange={(v) => setSelectedLanguagePair(v as LanguagePair)}>
          <SelectTrigger className="bg-sidebar-accent border-sidebar-border text-sidebar-foreground">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="en-ar">EN → AR</SelectItem>
            <SelectItem value="fr-ar">FR → AR</SelectItem>
          </SelectContent>
        </Select>
      </div>

      {/* Upload Area */}
      <div className="p-4 border-b border-sidebar-border">
        <div
          {...getRootProps()}
          className={cn(
            "border-2 border-dashed rounded-lg p-4 text-center cursor-pointer transition-all",
            isDragActive 
              ? "border-sidebar-primary bg-sidebar-primary/10" 
              : "border-sidebar-border hover:border-sidebar-primary/50",
            isUploading && "opacity-50 pointer-events-none"
          )}
        >
          <input {...getInputProps()} />
          {isUploading ? (
            <Loader2 className="h-6 w-6 mx-auto mb-2 text-sidebar-primary animate-spin" />
          ) : (
            <Upload className="h-6 w-6 mx-auto mb-2 text-sidebar-foreground/50" />
          )}
          <p className="text-xs text-sidebar-foreground/70">
            {isDragActive ? "Drop file here" : "Drop Word/PDF or click"}
          </p>
        </div>
      </div>

      {/* Document List */}
      <div className="flex-1 flex flex-col min-h-0">
        <div className="p-4 pb-2">
          <h3 className="text-sm font-medium text-sidebar-foreground flex items-center gap-2">
            <FileText className="h-4 w-4" />
            Documents
          </h3>
        </div>
        <ScrollArea className="flex-1 px-2">
          {isLoading ? (
            <div className="flex justify-center py-8">
              <Loader2 className="h-5 w-5 animate-spin text-sidebar-foreground/50" />
            </div>
          ) : documents.length === 0 ? (
            <p className="text-xs text-sidebar-foreground/50 text-center py-4">
              No documents yet
            </p>
          ) : (
            <div className="space-y-1 pb-4">
              {documents.map((doc) => (
                <button
                  key={doc.doc_id}
                  onClick={() => navigate(`/documents/${doc.doc_id}`)}
                  className={cn(
                    "w-full flex items-center gap-2 px-3 py-2 rounded-md text-left transition-colors",
                    docId === doc.doc_id
                      ? "bg-sidebar-primary text-sidebar-primary-foreground"
                      : "text-sidebar-foreground hover:bg-sidebar-accent"
                  )}
                >
                  <FileText className="h-4 w-4 shrink-0" />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium truncate">{doc.filename}</p>
                    <p className="text-xs opacity-70">{doc.language_pair.toUpperCase()}</p>
                  </div>
                  <ChevronRight className="h-4 w-4 shrink-0 opacity-50" />
                </button>
              ))}
            </div>
          )}
        </ScrollArea>
      </div>

      {/* Translation Memory Panel */}
      <div className="border-t border-sidebar-border p-4">
        <h3 className="text-sm font-medium text-sidebar-foreground mb-3">Translation Memory</h3>
        <div className="flex gap-2 mb-3">
          <Input
            placeholder="Search TM..."
            value={tmQuery}
            onChange={(e) => setTmQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleTMSearch()}
            className="bg-sidebar-accent border-sidebar-border text-sidebar-foreground text-sm"
          />
          <Button 
            size="icon" 
            variant="ghost" 
            onClick={handleTMSearch}
            disabled={isSearchingTM}
            className="shrink-0"
          >
            {isSearchingTM ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Search className="h-4 w-4" />
            )}
          </Button>
        </div>
        <ScrollArea className="h-32">
          {tmMatches.length > 0 ? (
            <div className="space-y-2">
              {tmMatches.map((match, idx) => (
                <div key={idx} className="text-xs p-2 bg-sidebar-accent rounded">
                  <p className="text-sidebar-foreground/70 mb-1">{match.source}</p>
                  <p className="text-sidebar-foreground font-arabic rtl-text">{match.target}</p>
                  <p className="text-sidebar-foreground/50 mt-1">{Math.round(match.score * 100)}% match</p>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-sidebar-foreground/50 text-center py-4">
              Search to see matches
            </p>
          )}
        </ScrollArea>
      </div>
    </aside>
  );
};
