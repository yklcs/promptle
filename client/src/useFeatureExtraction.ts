import { useCallback, useEffect, useRef, useState } from "react";

export interface ProgressInfo {
  status: string;
  progress?: number;
}

export interface PromptEmbeddings {
  sentenceEmbedding: number[];
  wordEmbeddings: number[][];
  words: string[];
}

export function useFeatureExtraction() {
  const workerRef = useRef<Worker | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [progress, setProgress] = useState<ProgressInfo | null>(null);
  const [embedding, setEmbedding] = useState<number[] | null>(null);
  const [promptEmbeddings, setPromptEmbeddings] = useState<PromptEmbeddings | null>(null);
  const [error, setError] = useState<string | null>(null);
  const resolveRef = useRef<((value: PromptEmbeddings) => void) | null>(null);

  useEffect(() => {
    workerRef.current = new Worker(new URL("./worker.ts", import.meta.url), {
      type: "module",
    });

    workerRef.current.onmessage = (event) => {
      const { type, data } = event.data;

      switch (type) {
        case "progress":
          setProgress(data);
          break;
        case "result":
          setEmbedding(data);
          setIsLoading(false);
          break;
        case "promptResult":
          setPromptEmbeddings(data);
          setIsLoading(false);
          if (resolveRef.current) {
            resolveRef.current(data);
            resolveRef.current = null;
          }
          break;
        case "error":
          setError(data);
          setIsLoading(false);
          break;
      }
    };

    return () => {
      workerRef.current?.terminate();
    };
  }, []);

  const extract = useCallback((text: string) => {
    if (!workerRef.current) return;

    setIsLoading(true);
    setError(null);
    setEmbedding(null);
    workerRef.current.postMessage({ type: "extract", text });
  }, []);

  const extractPrompt = useCallback((text: string): Promise<PromptEmbeddings> => {
    return new Promise((resolve) => {
      if (!workerRef.current) return;

      setIsLoading(true);
      setError(null);
      setPromptEmbeddings(null);
      resolveRef.current = resolve;
      workerRef.current.postMessage({ type: "extractPrompt", text });
    });
  }, []);

  return { extract, extractPrompt, embedding, promptEmbeddings, isLoading, progress, error };
}
