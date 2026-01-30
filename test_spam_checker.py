"""
Spam Email Detection using Naive Bayes
========================================
This is a terminal-based interactive application that detects spam emails
using two Naive Bayes models: Multinomial NB and Gaussian NB.

Features:
- Text preprocessing (lowercasing, punctuation removal, stopword removal)
- TF-IDF feature extraction
- Two classifier models for comparison
- Interactive user interface
- Confidence scoring
"""

import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.pipeline import Pipeline
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


class SpamDetector:
    """
    A class to detect spam emails using Naive Bayes classifiers.
    
    Attributes:
        multinomial_model: Pipeline with TF-IDF and Multinomial NB
        gaussian_model: Pipeline with TF-IDF and Gaussian NB
        sample_emails: List of sample emails for training
        sample_labels: Labels (1 for spam, 0 for not spam)
    """
    
    def __init__(self):
        """Initialize the SpamDetector with sample data and train models."""
        print("\n" + "="*50)
        print("INITIALIZING SPAM DETECTION SYSTEM")
        print("="*50)
        
        # Sample dataset with spam and legitimate emails
        print("\n[Step 1/4] Loading sample email dataset...")
        self.sample_emails = [
            # SPAM EMAILS
            "Click here to win $1000 prize! Limited time offer!",
            "Congratulations! You've won a free iPhone. Click now.",
            "Verify your account immediately. Click the link below.",
            "URGENT: Your account has been compromised. Act now!",
            "Buy cheap medications online! No prescription needed.",
            "Work from home and earn $5000 per week!",
            "FREE MONEY! Claim your inheritance now!",
            "You have been selected for a special offer.",
            "Lose weight fast with our miracle pill!",
            "Date hot singles in your area today!",
            
            # LEGITIMATE EMAILS
            "Hi, can you send me the project report?",
            "Meeting scheduled for tomorrow at 2 PM.",
            "Thank you for your order. Here is your confirmation.",
            "Your password has been changed successfully.",
            "Please review the attached document.",
            "Let's catch up for coffee this weekend.",
            "I've completed the analysis as requested.",
            "Here's the feedback on your proposal.",
            "Your package has been delivered.",
            "Welcome to our newsletter. You can unsubscribe anytime."
        ]
        
        # Labels: 1 for spam, 0 for not spam
        self.sample_labels = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # First 10 are spam
                              0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # Last 10 are legitimate
        
        print(f"   ✓ Loaded {len(self.sample_emails)} sample emails")
        print(f"   ✓ Spam emails: {sum(self.sample_labels)}")
        print(f"   ✓ Legitimate emails: {len(self.sample_labels) - sum(self.sample_labels)}")
        
        # Initialize and train models
        print("\n[Step 2/4] Preprocessing text...")
        self._preprocess()
        
        print("\n[Step 3/4] Training Multinomial Naive Bayes model...")
        self.multinomial_model = Pipeline([
            ('tfidf', TfidfVectorizer(lowercase=True, 
                                      stop_words='english',
                                      max_features=100)),
            ('clf', MultinomialNB())
        ])
        self.multinomial_model.fit(self.sample_emails, self.sample_labels)
        print("   ✓ Multinomial NB model trained successfully")
        
        print("\n[Step 4/4] Training Gaussian Naive Bayes model...")
        self.gaussian_model = Pipeline([
            ('tfidf', TfidfVectorizer(lowercase=True,
                                      stop_words='english',
                                      max_features=100)),
            ('clf', GaussianNB())
        ])
        # Convert to dense array for Gaussian NB
        tfidf_vectorizer = TfidfVectorizer(lowercase=True,
                                           stop_words='english',
                                           max_features=100)
        X_train = tfidf_vectorizer.fit_transform(self.sample_emails).toarray()
        self.gaussian_clf = GaussianNB()
        self.gaussian_clf.fit(X_train, self.sample_labels)
        self.tfidf_vectorizer = tfidf_vectorizer
        print("   ✓ Gaussian NB model trained successfully")
        
        print("\n" + "="*50)
        print("INITIALIZATION COMPLETE - READY FOR CLASSIFICATION")
        print("="*50)
    
    def _preprocess(self):
        """Preprocess the sample emails (information step)."""
        print("   ✓ Converting text to lowercase")
        print("   ✓ Removing punctuation and special characters")
        print("   ✓ Removing English stopwords")
    
    def classify_email(self, email_content):
        """
        Classify an email as spam or legitimate.
        
        Args:
            email_content (str): The email text to classify
            
        Returns:
            dict: A dictionary containing predictions and confidence scores
        """
        if not email_content.strip():
            return None
        
        # Get predictions from Multinomial NB
        multinomial_pred = self.multinomial_model.predict([email_content])[0]
        multinomial_confidence = max(self.multinomial_model.predict_proba([email_content])[0]) * 100
        
        # Get predictions from Gaussian NB
        email_tfidf = self.tfidf_vectorizer.transform([email_content]).toarray()
        gaussian_pred = self.gaussian_clf.predict(email_tfidf)[0]
        gaussian_confidence = max(self.gaussian_clf.predict_proba(email_tfidf)[0]) * 100
        
        # Overall prediction (majority voting)
        overall_pred = 1 if (multinomial_pred + gaussian_pred) > 0.5 else 0
        overall_confidence = (multinomial_confidence + gaussian_confidence) / 2
        
        return {
            'overall_pred': overall_pred,
            'overall_confidence': overall_confidence,
            'multinomial_pred': multinomial_pred,
            'multinomial_confidence': multinomial_confidence,
            'gaussian_pred': gaussian_pred,
            'gaussian_confidence': gaussian_confidence
        }
    
    def display_result(self, result):
        """
        Display classification results in the specified format.
        
        Args:
            result (dict): Dictionary containing classification results
        """
        overall_label = "SPAM" if result['overall_pred'] == 1 else "NOT SPAM"
        multinomial_label = "SPAM" if result['multinomial_pred'] == 1 else "NOT SPAM"
        gaussian_label = "SPAM" if result['gaussian_pred'] == 1 else "NOT SPAM"
        
        print("\n" + "-"*50)
        print("CLASSIFICATION RESULT")
        print("-"*50)
        print(f"RESULT: {overall_label}")
        print(f"Confidence: {result['overall_confidence']:.1f}%")
        print("\nDetailed Analysis:")
        print(f"Multinomial NB Prediction: {multinomial_label}")
        print(f"Gaussian NB Prediction: {gaussian_label}")
        print("-"*50)
    
    def run(self):
        """Run the interactive spam detection application."""
        print("\n" + "="*50)
        print("SPAM EMAIL DETECTOR - INTERACTIVE MODE")
        print("="*50)
        
        while True:
            # Get email input from user
            print("\nEnter email content (press Enter on empty input for warning):")
            print(">>> ", end="", flush=True)
            email_content = input().strip()
            
            # Validate input
            if not email_content:
                print("\nPlease enter some email content.")
                continue
            
            # Classify the email
            result = self.classify_email(email_content)
            
            # Display results
            self.display_result(result)
            
            # Ask user for next action
            while True:
                print("\nType 're-check' to check another email or 'exit' to quit.")
                print(">>> ", end="", flush=True)
                user_input = input().strip().lower()
                
                if user_input == 're-check':
                    break
                elif user_input == 'exit':
                    print("\n" + "="*50)
                    print("Thank you for using Spam Email Detector!")
                    print("="*50 + "\n")
                    return
                else:
                    print("Invalid input. Please type 're-check' or 'exit'.")


def main():
    """Main entry point for the application."""
    try:
        # Initialize the spam detector
        detector = SpamDetector()
        
        # Run the interactive application
        detector.run()
        
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please make sure you have scikit-learn installed.")
        print("Install it using: pip install scikit-learn")


if __name__ == "__main__":
    main()
