import { useState } from "react";
import { useFeatureExtraction } from "./useFeatureExtraction";
import "./App.css";

function App() {
  const [text, setText] = useState("");
  const { extract, embedding, isLoading, progress, error } = useFeatureExtraction();

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (text.trim()) {
      extract(text);
    }
  };

  return (
    <div className="container">
      <h1>Feature Extraction</h1>
      <p>Using Xenova/all-MiniLM-L6-v2</p>

      <form onSubmit={handleSubmit}>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter text to extract features..."
          rows={4}
          style={{ width: "100%", marginBottom: "1rem" }}
        />
        <button type="submit" disabled={isLoading || !text.trim()}>
          {isLoading ? "Extracting..." : "Extract Features"}
        </button>
      </form>

      {progress && (
        <div style={{ marginTop: "1rem" }}>
          <p>Status: {progress.status}</p>
          {progress.progress !== undefined && (
            <progress value={progress.progress} max={100} style={{ width: "100%" }} />
          )}
        </div>
      )}

      {error && (
        <div style={{ marginTop: "1rem", color: "red" }}>
          Error: {error}
        </div>
      )}

      {embedding && (
        <div style={{ marginTop: "1rem" }}>
          <h3>Embedding ({embedding.length} dimensions)</h3>
          <pre style={{ maxHeight: "200px", overflow: "auto", textAlign: "left" }}>
            [{embedding.slice(0, 10).map((v) => v.toFixed(6)).join(", ")}...]
          </pre>
        </div>
      )}
    </div>
  );
}

export default App;
