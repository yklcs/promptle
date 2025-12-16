import { useState, useEffect, useCallback } from "react";
import { useFeatureExtraction } from "./useFeatureExtraction";
import type { PromptEmbeddings } from "./useFeatureExtraction";
import "./App.css";

const API_BASE = "/api";

interface Problem {
  image: string;
  sentence_embedding: number[];
  word_embeddings: number[][];
  elapsed?: number;
}

interface Guess {
  text: string;
  words: string[];
  wordSimilarities: number[];
  sentenceSimilarity: number;
  guessImage: string | null;
  elapsed?: number;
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

// Get color based on similarity (continuous gradient for <0.99)
function getSimilarityColor(similarity: number): { className: string; style?: React.CSSProperties } {
  if (similarity >= 0.99) {
    return { className: "perfect" }; // Blue - exact match
  }
  
  // Continuous color mapping for values under 0.99
  // Map similarity from [0, 0.99) to a color gradient
  // Red (low) -> Orange -> Yellow -> Green (high)
  const normalizedValue = Math.max(0, Math.min(0.99, similarity)) / 0.99;
  
  let r: number, g: number, b: number;
  
  if (normalizedValue < 0.5) {
    // Red to Yellow (0 to 0.5)
    const t = normalizedValue * 2;
    r = 255;
    g = Math.round(t * 255);
    b = 0;
  } else {
    // Yellow to Green (0.5 to 1.0)
    const t = (normalizedValue - 0.5) * 2;
    r = Math.round(255 * (1 - t));
    g = 255;
    b = 0;
  }
  
  const backgroundColor = `rgb(${r}, ${g}, ${b})`;
  const textColor = normalizedValue > 0.6 ? 'white' : '#121213';
  
  return {
    className: "continuous",
    style: {
      backgroundColor,
      borderColor: backgroundColor,
      color: textColor
    }
  };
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
    async (prompt: string): Promise<{ image: string | null; elapsed?: number }> => {
      try {
        const response = await fetch(`${API_BASE}/image/`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt }),
        });
        const data = await response.json();
        return {
          image: data.image ? `${API_BASE}${data.image}` : null,
          elapsed: data.elapsed,
        };
      } catch {
        return { image: null };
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
        (wordEmb, i) => cosineSimilarity(wordEmb, problem.word_embeddings[i])
      );

      // Generate image for the guess
      const { image: guessImage, elapsed } = await generateGuessImage(currentGuess);

      const newGuess: Guess = {
        text: currentGuess,
        words: guessEmbeddings.words,
        wordSimilarities,
        sentenceSimilarity,
        guessImage,
        elapsed,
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
          {/* Game Board */}
          <div className="game-board">
            {/* Images Section */}
            <div className="images-section">
              <div className="image-column">
                <h2>Target Image</h2>
                <div className="image-container target-image">
                  <img src={`${API_BASE}${problem.image}`} alt="Target" />
                  {problem.elapsed !== undefined && (
                    <div className="elapsed-time">
                      Generated in {(problem.elapsed * 1000).toFixed(0)}ms
                    </div>
                  )}
                </div>
              </div>
              <div className="image-column">
                <h2>Your Guess</h2>
                <div className="image-container guess-preview">
                  {guesses.length > 0 && guesses[guesses.length - 1].guessImage ? (
                    <>
                      <img
                        src={guesses[guesses.length - 1].guessImage!}
                        alt="Latest guess"
                      />
                      {guesses[guesses.length - 1].elapsed !== undefined && (
                        <div className="elapsed-time">
                          Generated in {(guesses[guesses.length - 1].elapsed! * 1000).toFixed(0)}ms
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="empty-preview">Your generated image will appear here</div>
                  )}
                </div>
              </div>
            </div>
            {/* Previous Guesses */}
            <div className="guesses-container">
              {guesses.map((guess, guessIndex) => (
                <div key={guessIndex} className="guess-row">
                  <div className="guess-words">
                    {guess.words.map((word, wordIndex) => {
                      const colorInfo = getSimilarityColor(guess.wordSimilarities[wordIndex]);
                      return (
                        <div
                          key={wordIndex}
                          className={`word-tile ${colorInfo.className}`}
                          style={colorInfo.style}
                          title={`Similarity: ${(
                            guess.wordSimilarities[wordIndex] * 100
                          ).toFixed(1)}%`}
                        >
                          {word}
                        </div>
                      );
                    })}
                  </div>
                  {(() => {
                    const colorInfo = getSimilarityColor(guess.sentenceSimilarity);
                    return (
                      <div
                        className={`sentence-similarity ${colorInfo.className}`}
                        style={colorInfo.style}
                      >
                        <span className="similarity-value">
                          {(guess.sentenceSimilarity * 100).toFixed(0)}%
                        </span>
                        <span className="similarity-label">
                          {getSimilarityLabel(guess.sentenceSimilarity)}
                        </span>
                      </div>
                    );
                  })()}
                </div>
              ))}

              {/* Empty rows for remaining guesses */}
              {!gameWon &&
                Array.from({ length: Math.max(0, 5 - guesses.length) }).map(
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
