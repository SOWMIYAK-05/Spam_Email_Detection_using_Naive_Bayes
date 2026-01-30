# Spam Email Detection using Naive Bayes

A terminal-based interactive application that detects spam emails using two Naive Bayes classifiers (Multinomial NB and Gaussian NB).

## Features

- **Two Classification Models**: Multinomial and Gaussian Naive Bayes for comparison
- **Text Preprocessing**: Automatic lowercase conversion, punctuation removal, and stopword filtering
- **TF-IDF Feature Extraction**: Converts email text to numerical features
- **Interactive Interface**: User-friendly terminal-based interaction
- **Confidence Scoring**: Displays confidence percentages for predictions
- **Majority Voting**: Final prediction based on both classifiers
- **Sample Dataset**: Includes 20 sample emails for training (10 spam, 10 legitimate)

## Installation

1. **Clone or navigate to the project directory:**
   ```
   cd spam
   ```

2. **Install required dependencies:**
   ```
   pip install -r requirements.txt
   ```

## Usage

Run the application with:
```
python test_spam_checker.py
```

### Interactive Flow

1. **Initialization**: The system loads the sample dataset and trains both models
2. **Email Input**: Enter the email content you want to check
3. **Classification Result**: View the spam/not spam classification with confidence score
4. **Continue or Exit**: 
   - Type `re-check` to analyze another email
   - Type `exit` to quit the application

## Example Interaction

```
CLASSIFICATION RESULT
--------------------------------------------------
RESULT: SPAM
Confidence: 85.3%

Detailed Analysis:
Multinomial NB Prediction: SPAM
Gaussian NB Prediction: SPAM
--------------------------------------------------

Type 're-check' to check another email or 'exit' to quit.
```

## Project Structure

- **test_spam_checker.py**: Main application file containing:
  - `SpamDetector` class: Handles model training and email classification
  - `main()` function: Entry point for the application

## How It Works

1. **Data Loading**: 20 sample emails (10 spam, 10 legitimate) are loaded
2. **Text Preprocessing**:
   - Converts to lowercase
   - Removes punctuation and special characters
   - Filters out English stopwords
3. **Feature Extraction**: TF-IDF vectorizer converts text to numerical features
4. **Model Training**: 
   - Multinomial Naive Bayes: Good for text classification
   - Gaussian Naive Bayes: Alternative classifier for comparison
5. **Classification**: Email is classified using both models with majority voting
6. **Display**: Results shown with confidence scores and model predictions

## Technical Stack

- **Python 3.6+**
- **scikit-learn**: Machine learning library for Naive Bayes models and TF-IDF
- **Standard Library**: string module for text processing

## Output Format

The classification results follow this exact format:
```
--------------------------------------------------
CLASSIFICATION RESULT
--------------------------------------------------
RESULT: SPAM / NOT SPAM
Confidence: XX.X%

Detailed Analysis:
Multinomial NB Prediction: SPAM / NOT SPAM
Gaussian NB Prediction: SPAM / NOT SPAM
--------------------------------------------------
```

## Notes

- The model is trained on a small sample dataset for demonstration purposes
- For production use, you would need a larger, more diverse dataset
- Empty email input will trigger a validation message
- The application uses majority voting from both classifiers for the final result

## Troubleshooting

**ImportError: No module named 'sklearn'**
- Install scikit-learn: `pip install scikit-learn`

**No such file or directory: 'test_spam_checker.py'**
- Make sure you're in the correct directory where the script is located

## Future Enhancements

- Load data from external CSV/JSON files
- Add model accuracy metrics
- Implement cross-validation
- Add email attachment analysis
- Save trained models for reuse
