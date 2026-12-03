import { FileDown, User, Zap, ZapOff } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { useApp } from "@/contexts/AppContext";
import { api } from "@/lib/api";
import { toast } from "@/hooks/use-toast";
import { useNavigate } from "react-router-dom";

interface TopBarProps {
  title?: string;
  showExport?: boolean;
  docId?: string;
}

export const TopBar = ({ title = "HITL Arabic MT", showExport, docId }: TopBarProps) => {
  const { mockMode, toggleMockMode, segments } = useApp();
  const navigate = useNavigate();

  const handleExport = async () => {
    if (!docId) return;
    try {
      const { download_url } = await api.exportDocument(docId, segments);
      toast({
        title: "Export ready",
        description: `Download: ${download_url}`,
      });
    } catch (error) {
      toast({
        title: "Export failed",
        variant: "destructive",
      });
    }
  };

  return (
    <header className="h-14 border-b border-border bg-card px-4 flex items-center justify-between shrink-0">
      <div className="flex items-center gap-4">
        <h1 
          className="text-lg font-semibold text-foreground cursor-pointer hover:text-primary transition-colors"
          onClick={() => navigate("/")}
        >
          {title}
        </h1>
      </div>

      <div className="flex items-center gap-4">
        {/* Mock Mode Toggle */}
        <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-secondary">
          <span className="text-sm text-muted-foreground">Mock Mode</span>
          <Switch 
            checked={mockMode} 
            onCheckedChange={toggleMockMode}
            className="data-[state=checked]:bg-primary"
          />
          {mockMode ? (
            <Zap className="h-4 w-4 text-warning" />
          ) : (
            <ZapOff className="h-4 w-4 text-muted-foreground" />
          )}
        </div>

        {/* Export Button */}
        {showExport && docId && (
          <Button variant="outline" size="sm" onClick={handleExport}>
            <FileDown className="h-4 w-4 mr-2" />
            Export
          </Button>
        )}

        {/* User Profile Placeholder */}
        <Button variant="ghost" size="icon" className="rounded-full">
          <User className="h-5 w-5" />
        </Button>
      </div>
    </header>
  );
};
