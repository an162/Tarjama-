import React, { createContext, useContext, useState, useEffect, ReactNode } from "react";
import { Document, Segment, LanguagePair } from "@/types";
import { api, isMockMode, setMockMode } from "@/lib/api";

interface AppContextType {
  mockMode: boolean;
  toggleMockMode: () => void;
  documents: Document[];
  loadDocuments: () => Promise<void>;
  currentDocument: Document | null;
  setCurrentDocument: (doc: Document | null) => void;
  segments: Segment[];
  loadSegments: (docId: string) => Promise<void>;
  updateSegment: (segmentId: string, updates: Partial<Segment>) => void;
  selectedLanguagePair: LanguagePair;
  setSelectedLanguagePair: (pair: LanguagePair) => void;
  selectedSegments: Set<string>;
  toggleSegmentSelection: (segmentId: string) => void;
  clearSegmentSelection: () => void;
  selectAllSegments: () => void;
  isLoading: boolean;
}

const AppContext = createContext<AppContextType | undefined>(undefined);

export const AppProvider: React.FC<{ children: ReactNode }> = ({ children }) => {
  const [mockMode, setMockModeState] = useState(true);
  const [documents, setDocuments] = useState<Document[]>([]);
  const [currentDocument, setCurrentDocument] = useState<Document | null>(null);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [selectedLanguagePair, setSelectedLanguagePair] = useState<LanguagePair>("en-ar");
  const [selectedSegments, setSelectedSegments] = useState<Set<string>>(new Set());
  const [isLoading, setIsLoading] = useState(false);

  const toggleMockMode = () => {
    const newMode = !mockMode;
    setMockModeState(newMode);
    setMockMode(newMode);
  };

  const loadDocuments = async () => {
    setIsLoading(true);
    try {
      const { documents: docs } = await api.listDocuments();
      setDocuments(docs);
    } catch (error) {
      console.error("Failed to load documents:", error);
    } finally {
      setIsLoading(false);
    }
  };

  const loadSegments = async (docId: string) => {
    setIsLoading(true);
    try {
      const { segments: segs } = await api.getSegments(docId);
      setSegments(segs);
    } catch (error) {
      console.error("Failed to load segments:", error);
    } finally {
      setIsLoading(false);
    }
  };

  const updateSegment = (segmentId: string, updates: Partial<Segment>) => {
    setSegments(prev =>
      prev.map(seg =>
        seg.id === segmentId ? { ...seg, ...updates } : seg
      )
    );
  };

  const toggleSegmentSelection = (segmentId: string) => {
    setSelectedSegments(prev => {
      const newSet = new Set(prev);
      if (newSet.has(segmentId)) {
        newSet.delete(segmentId);
      } else {
        newSet.add(segmentId);
      }
      return newSet;
    });
  };

  const clearSegmentSelection = () => {
    setSelectedSegments(new Set());
  };

  const selectAllSegments = () => {
    setSelectedSegments(new Set(segments.map(s => s.id)));
  };

  useEffect(() => {
    loadDocuments();
  }, [mockMode]);

  return (
    <AppContext.Provider
      value={{
        mockMode,
        toggleMockMode,
        documents,
        loadDocuments,
        currentDocument,
        setCurrentDocument,
        segments,
        loadSegments,
        updateSegment,
        selectedLanguagePair,
        setSelectedLanguagePair,
        selectedSegments,
        toggleSegmentSelection,
        clearSegmentSelection,
        selectAllSegments,
        isLoading,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export const useApp = () => {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error("useApp must be used within an AppProvider");
  }
  return context;
};
