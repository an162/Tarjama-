import { cn } from "@/lib/utils";
import { SegmentStatus } from "@/types";
import { Check, X, Clock, AlertTriangle, AlertCircle } from "lucide-react";

interface StatusBadgeProps {
  status?: SegmentStatus;
  reason?: string;
  className?: string;
}

const statusConfig: Record<SegmentStatus, { label: string; icon: React.ElementType; className: string }> = {
  pending: {
    label: "Pending",
    icon: Clock,
    className: "bg-warning/10 text-warning border-warning/20",
  },
  accept: {
    label: "Accepted",
    icon: Check,
    className: "bg-success/10 text-success border-success/20",
  },
  reject: {
    label: "Rejected",
    icon: X,
    className: "bg-destructive/10 text-destructive border-destructive/20",
  },
  preprocess_failed: {
    label: "Preprocess Failed",
    icon: AlertTriangle,
    className: "bg-destructive/10 text-destructive border-destructive/20",
  },
  error: {
    label: "Error",
    icon: AlertCircle,
    className: "bg-destructive/10 text-destructive border-destructive/20",
  },
};

export const StatusBadge = ({ status = "pending", reason, className }: StatusBadgeProps) => {
  const config = statusConfig[status];
  const Icon = config.icon;

  return (
    <div className={cn("inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-xs font-medium border", config.className, className)}>
      <Icon className="h-3 w-3" />
      <span>{config.label}</span>
      {reason && <span className="opacity-70">• {reason}</span>}
    </div>
  );
};
