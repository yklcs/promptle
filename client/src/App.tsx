import { useState, useEffect, useCallback } from "react";
import { useFeatureExtraction } from "./useFeatureExtraction";
import type { PromptEmbeddings } from "./useFeatureExtraction";
import "./App.css";

const API_BASE = "/api";

interface Problem {
  image: string;
  sentence_embedding: number[];
  word_embeddings: number[][];
}

interface Guess {
  text: string;
  words: string[];
  wordSimilarities: number[];
  sentenceSimilarity: number;
  guessImage: string | null;
}

// Cosine similarity between two vectors
function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) return 0;
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dotProduct += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

// Get color class based on similarity
function getSimilarityColor(similarity: number): string {
  if (similarity >= 0.99) return "perfect"; // Blue - exact match
  if (similarity >= 0.7) return "similar"; // Green - similar
  return "incorrect"; // Red/gray - incorrect
}

// Get similarity label
function getSimilarityLabel(similarity: number): string {
  if (similarity >= 0.99) return "Perfect!";
  if (similarity >= 0.9) return "Very Close";
  if (similarity >= 0.7) return "Similar";
  if (similarity >= 0.5) return "Warm";
  return "Cold";
}

function App() {
  const [problem, setProblem] = useState<Problem | null>(null);
  const [guesses, setGuesses] = useState<Guess[]>([]);
  const [currentGuess, setCurrentGuess] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [gameWon, setGameWon] = useState(false);
  const [loadingProblem, setLoadingProblem] = useState(true);
  const { extractPrompt, isLoading, progress, error } = useFeatureExtraction();

  // Fetch problem on mount
  useEffect(() => {
    async function fetchProblem() {
      try {
        const response = await fetch(`${API_BASE}/problem`, { method: "POST" });
        const data = await response.json();
        setProblem(data);
      } catch (err) {
        console.error("Failed to fetch problem:", err);
      } finally {
        setLoadingProblem(false);
      }
    }
    fetchProblem();
  }, []);

  // Generate image for a guess
  const generateGuessImage = useCallback(
    async (prompt: string): Promise<string | null> => {
      try {
        const response = await fetch(`${API_BASE}/image/`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt }),
        });
        const data = await response.json();
        return data.image ? `${API_BASE}${data.image}` : null;
      } catch {
        return null;
      }
    },
    []
  );

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!currentGuess.trim() || !problem || isSubmitting || isLoading) return;

    const words = currentGuess.toLowerCase().trim().split(/\s+/);
    if (words.length !== 5) {
      alert("Please enter exactly 5 words");
      return;
    }

    setIsSubmitting(true);

    try {
      // Extract embeddings for the guess
      const guessEmbeddings: PromptEmbeddings = await extractPrompt(
        currentGuess
      );

      // Calculate similarities
      const sentenceSimilarity = cosineSimilarity(
        guessEmbeddings.sentenceEmbedding,
        problem.sentence_embedding
      );

      const wordSimilarities = guessEmbeddings.wordEmbeddings.map(
        (wordEmb, i) => {
          // Find best matching word from target
          let bestSimilarity = 0;
          for (const targetWordEmb of problem.word_embeddings) {
            const sim = cosineSimilarity(wordEmb, targetWordEmb);
            if (sim > bestSimilarity) bestSimilarity = sim;
          }
          // Also check exact position match
          if (i < problem.word_embeddings.length) {
            const positionSim = cosineSimilarity(
              wordEmb,
              problem.word_embeddings[i]
            );
            if (positionSim > bestSimilarity) bestSimilarity = positionSim;
          }
          return bestSimilarity;
        }
      );

      // Generate image for the guess
      const guessImage = await generateGuessImage(currentGuess);

      const newGuess: Guess = {
        text: currentGuess,
        words: guessEmbeddings.words,
        wordSimilarities,
        sentenceSimilarity,
        guessImage,
      };

      setGuesses((prev) => [...prev, newGuess]);
      setCurrentGuess("");

      // Check if won (very high sentence similarity)
      if (sentenceSimilarity >= 0.99) {
        setGameWon(true);
      }
    } catch (err) {
      console.error("Failed to process guess:", err);
    } finally {
      setIsSubmitting(false);
    }
  };

  const isProcessing = isSubmitting || isLoading;

  return (
    <div className="game-container">
      <header className="game-header">
        <h1>Promptle</h1>
        <p className="subtitle">
          Guess the 5-word prompt that generated the image
        </p>
      </header>

      {/* Loading indicator for model */}
      {progress && progress.status !== "ready" && (
        <div className="model-loading">
          <p>Loading AI model: {progress.status}</p>
          {progress.progress !== undefined && (
            <div className="progress-bar">
              <div
                className="progress-fill"
                style={{ width: `${progress.progress}%` }}
              />
            </div>
          )}
        </div>
      )}

      {error && <div className="error-message">Error: {error}</div>}

      {loadingProblem ? (
        <div className="loading">Loading puzzle...</div>
      ) : problem ? (
        <div className="game-content">
          {/* Target Image */}
          <div className="target-section">
            <h2>Target Image</h2>
            <div className="image-container target-image">
              <img src={`${API_BASE}${problem.image}`} alt="Target" />
            </div>
          </div>

          {/* Game Board */}
          <div className="game-board">
            {/* Previous Guesses */}
            <div className="guesses-container">
              {guesses.map((guess, guessIndex) => (
                <div key={guessIndex} className="guess-row">
                  <div className="guess-words">
                    {guess.words.map((word, wordIndex) => (
                      <div
                        key={wordIndex}
                        className={`word-tile ${getSimilarityColor(
                          guess.wordSimilarities[wordIndex]
                        )}`}
                        title={`Similarity: ${(
                          guess.wordSimilarities[wordIndex] * 100
                        ).toFixed(1)}%`}
                      >
                        {word}
                      </div>
                    ))}
                  </div>
                  <div
                    className={`sentence-similarity ${getSimilarityColor(
                      guess.sentenceSimilarity
                    )}`}
                  >
                    <span className="similarity-value">
                      {(guess.sentenceSimilarity * 100).toFixed(0)}%
                    </span>
                    <span className="similarity-label">
                      {getSimilarityLabel(guess.sentenceSimilarity)}
                    </span>
                  </div>
                  {guess.guessImage && (
                    <div className="guess-image-container">
                      <img
                        src={guess.guessImage}
                        alt={`Guess ${guessIndex + 1}`}
                      />
                    </div>
                  )}
                </div>
              ))}

              {/* Empty rows for remaining guesses */}
              {!gameWon &&
                Array.from({ length: Math.max(0, 6 - guesses.length) }).map(
                  (_, i) => (
                    <div key={`empty-${i}`} className="guess-row empty">
                      <div className="guess-words">
                        {Array.from({ length: 5 }).map((_, j) => (
                          <div key={j} className="word-tile empty" />
                        ))}
                      </div>
                    </div>
                  )
                )}
            </div>

            {/* Input Form */}
            {!gameWon ? (
              <form onSubmit={handleSubmit} className="guess-form">
                <input
                  type="text"
                  value={currentGuess}
                  onChange={(e) => setCurrentGuess(e.target.value)}
                  placeholder="Enter your 5-word guess..."
                  disabled={isProcessing}
                  className="guess-input"
                  autoFocus
                />
                <button
                  type="submit"
                  disabled={isProcessing || !currentGuess.trim()}
                  className="submit-button"
                >
                  {isProcessing ? "Thinking..." : "Guess"}
                </button>
              </form>
            ) : (
              <div className="win-message">
                <h2>🎉 Congratulations!</h2>
                <p>
                  You found the prompt in {guesses.length}{" "}
                  {guesses.length === 1 ? "guess" : "guesses"}!
                </p>
              </div>
            )}
          </div>

          {/* Legend */}
          <div className="legend">
            <h3>How to Play</h3>
            <p>Guess the 5-word prompt used to generate the image above.</p>
            <div className="legend-items">
              <div className="legend-item">
                <span className="legend-color perfect"></span>
                <span>Perfect match (≥99%)</span>
              </div>
              <div className="legend-item">
                <span className="legend-color similar"></span>
                <span>Similar (≥70%)</span>
              </div>
              <div className="legend-item">
                <span className="legend-color incorrect"></span>
                <span>Not similar (&lt;70%)</span>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="error-message">
          Failed to load puzzle. Please refresh.
        </div>
      )}
    </div>
  );
}

export default App;
