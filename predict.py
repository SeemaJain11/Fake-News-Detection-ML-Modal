# src/predict.py
import joblib
from pathlib import Path
from typing import Dict, Optional
from src.preprocess import preprocess_text


class Predictor:
    def __init__(self, model_path: str = 'models/pipeline.joblib'):
        """
        Load the trained model pipeline.
        
        Args:
            model_path: Path to the saved .joblib model file
        """
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            self.pipe = joblib.load(model_path)
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {model_path}: {e}")

    def predict(self, text: str) -> Dict[str, Optional[float]]:
        """
        Predict if a news article is fake (0) or real (1).
        
        Args:
            text: Raw input text (article or headline + body)
            
        Returns:
            Dictionary with predicted label and confidence probability
        """
        if not text or not isinstance(text, str):
            raise ValueError("Input text must be a non-empty string")

        cleaned_text = preprocess_text(text)
        if not cleaned_text.strip():
            return {'label': 0, 'probability': None, 'error': 'Text became empty after preprocessing'}

        # Predict label
        pred = self.pipe.predict([cleaned_text])[0]

        # Safely get probability
        probability = None
        if hasattr(self.pipe, "predict_proba"):
            try:
                proba = self.pipe.predict_proba([cleaned_text])[0]
                probability = float(proba[1])  # Probability of being REAL (class 1)
            except Exception as e:
                print(f"Warning: predict_proba failed: {e}")
        elif hasattr(self.pipe, "decision_function"):
            # Fallback for SVMs
            try:
                score = self.pipe.decision_function([cleaned_text])[0]
                probability = 1 / (1 + float(np.exp(-score)))  # sigmoid
            except Exception:
                pass

        return {
            'label': int(pred),           # 0 = fake, 1 = real
            'probability': round(probability, 4) if probability is not None else None
        }

    def predict_batch(self, texts):
        """Predict multiple texts at once (faster)"""
        cleaned = [preprocess_text(t) for t in texts]
        preds = self.pipe.predict(cleaned)
        results = []
        for txt, pred in zip(texts, preds):
            results.append(self.predict(txt))  # Reuse logic
        return results


# Example usage
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Fake News Predictor")
    parser.add_argument('--model', type=str, default='models/pipeline.joblib',
                        help='Path to trained model')
    parser.add_argument('--text', type=str, default=None,
                        help='Text to classify (or use interactive mode if not provided)')
    args = parser.parse_args()

    try:
        predictor = Predictor(model_path=args.model)

        if args.text:
            result = predictor.predict(args.text)
            label_str = "REAL" if result['label'] == 1 else "FAKE"
            prob = result['probability']
            print(f"\nPrediction: {label_str}")
            if prob is not None:
                print(f"Confidence: {prob:.2%} real")
            print("-" * 50)
        else:
            print("Fake News Detector Ready! (type 'quit' to exit)\n")
            while True:
                try:
                    text = input("Enter news text: ").strip()
                    if text.lower() in ['quit', 'exit', 'q']:
                        break
                    if text:
                        result = predictor.predict(text)
                        label = "REAL" if result['label'] == 1 else "FAKE"
                        prob = result['probability']
                        print(f"→ {label}", end="")
                        if prob is not None:
                            print(f" ({prob:.2%} confidence)")
                        else:
                            print()
                        print()
                except KeyboardInterrupt:
                    print("\nGoodbye!")
                    break
    except Exception as e:
        print(f"Error: {e}")