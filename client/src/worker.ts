import { pipeline } from "@huggingface/transformers";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let extractor: any = null;

async function getExtractor() {
  if (!extractor) {
    extractor = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {
      progress_callback: (progress: { status: string; progress?: number }) => {
        self.postMessage({ type: "progress", data: progress });
      },
    });
  }
  return extractor;
}

self.onmessage = async (event: MessageEvent<{ type: string; text: string }>) => {
  const { type, text } = event.data;

  if (type === "extract") {
    try {
      const extractor = await getExtractor();
      const output = await extractor(text, { pooling: "mean", normalize: true });
      self.postMessage({ type: "result", data: Array.from(output.data) });
    } catch (error) {
      self.postMessage({ type: "error", data: (error as Error).message });
    }
  }

  if (type === "extractPrompt") {
    try {
      const extractor = await getExtractor();
      
      // Extract sentence embedding
      const sentenceOutput = await extractor(text, { pooling: "mean", normalize: true });
      const sentenceEmbedding = Array.from(sentenceOutput.data) as number[];
      
      // Extract word embeddings
      const words = text.toLowerCase().trim().split(/\s+/);
      const wordEmbeddings: number[][] = [];
      
      for (const word of words) {
        const wordOutput = await extractor(word, { pooling: "mean", normalize: true });
        wordEmbeddings.push(Array.from(wordOutput.data) as number[]);
      }
      
      self.postMessage({ 
        type: "promptResult", 
        data: { 
          sentenceEmbedding, 
          wordEmbeddings,
          words 
        } 
      });
    } catch (error) {
      self.postMessage({ type: "error", data: (error as Error).message });
    }
  }
};
