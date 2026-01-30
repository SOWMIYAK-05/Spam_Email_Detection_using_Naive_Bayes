"""
Demo script to test the Spam Email Detector
Demonstrates the classifier with sample emails
"""

import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.pipeline import Pipeline
import warnings

warnings.filterwarnings('ignore')


class SpamDetector:
    """
    A class to detect spam emails using Naive Bayes classifiers.
    """
    
    def __init__(self):
        """Initialize the SpamDetector with sample data and train models."""
        print("\n" + "="*50)
        print("INITIALIZING SPAM DETECTION SYSTEM")
        print("="*50)
        
        # Sample dataset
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
        
        self.sample_labels = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        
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
        """Preprocess the sample emails."""
        print("   ✓ Converting text to lowercase")
        print("   ✓ Removing punctuation and special characters")
        print("   ✓ Removing English stopwords")
    
    def classify_email(self, email_content):
        """Classify an email as spam or legitimate."""
        if not email_content.strip():
            return None
        
        multinomial_pred = self.multinomial_model.predict([email_content])[0]
        multinomial_confidence = max(self.multinomial_model.predict_proba([email_content])[0]) * 100
        
        email_tfidf = self.tfidf_vectorizer.transform([email_content]).toarray()
        gaussian_pred = self.gaussian_clf.predict(email_tfidf)[0]
        gaussian_confidence = max(self.gaussian_clf.predict_proba(email_tfidf)[0]) * 100
        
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
        """Display classification results."""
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


def main():
    """Run the demo."""
    detector = SpamDetector()
    
    # Test with sample emails
    test_emails = [
        "Click here now to claim your free prize!!!",
        "Can you please send me the quarterly report?",
        "CONGRATULATIONS! You won $10,000,000! Claim now!",
        "Hi, let's schedule a meeting for next week."
    ]
    
    print("\n" + "="*50)
    print("DEMO: TESTING WITH SAMPLE EMAILS")
    print("="*50)
    
    for i, email in enumerate(test_emails, 1):
        print(f"\n[Test {i}] Email: \"{email}\"")
        result = detector.classify_email(email)
        detector.display_result(result)
    
    print("\n" + "="*50)
    print("DEMO COMPLETED")
    print("="*50)
    print("\nTo use the interactive mode, run:")
    print("python test_spam_checker.py")


if __name__ == "__main__":
    main()
