import { useCallback, useEffect, useRef, useState } from "react";

export interface ProgressInfo {
  status: string;
  progress?: number;
}

export function useFeatureExtraction() {
  const workerRef = useRef<Worker | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [progress, setProgress] = useState<ProgressInfo | null>(null);
  const [embedding, setEmbedding] = useState<number[] | null>(null);
  const [error, setError] = useState<string | null>(null);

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

  return { extract, embedding, isLoading, progress, error };
}
