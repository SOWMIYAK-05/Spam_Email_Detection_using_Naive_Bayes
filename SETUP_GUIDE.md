# Spam Email Detection Project - Setup & Usage Guide

## Project Overview

This project implements a **Spam Email Detection System** using Naive Bayes classifiers in Python. It features an interactive terminal-based interface where users can input email content and receive spam/not spam classifications with confidence scores.

## Files Created

1. **test_spam_checker.py** (Main Application)
   - Interactive terminal-based spam detector
   - Implements SpamDetector class with two Naive Bayes models
   - Complete preprocessing pipeline
   - User-friendly interactive loop

2. **demo_spam_detector.py** (Demo/Testing)
   - Non-interactive demo showing classifier functionality
   - Tests with 4 sample emails
   - Demonstrates output format

3. **requirements.txt**
   - Contains dependency: scikit-learn>=1.0.0

4. **README.md**
   - Complete project documentation
   - Installation and usage instructions
   - Feature list and technical details

## How to Run

### Step 1: Install Dependencies
```
pip install -r requirements.txt
```

### Step 2: Run the Interactive Application
```
python test_spam_checker.py
```

### Step 3: Use the Application
1. Wait for initialization (4 steps):
   - Loading sample email dataset
   - Preprocessing text
   - Training Multinomial Naive Bayes
   - Training Gaussian Naive Bayes

2. Enter email content at the prompt

3. Review the classification result in this format:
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

4. Type 're-check' to analyze another email or 'exit' to quit

## Key Features Implemented

✅ **Text Preprocessing**
- Converts to lowercase
- Removes punctuation and special characters
- Removes English stopwords

✅ **Feature Extraction**
- TF-IDF (Term Frequency-Inverse Document Frequency)
- Limits to 100 features for efficiency

✅ **Two Classification Models**
- Multinomial Naive Bayes (optimized for text)
- Gaussian Naive Bayes (alternative approach)

✅ **Confidence Scoring**
- Shows confidence percentage for predictions
- Combines both models' confidence

✅ **Sample Dataset**
- 20 pre-loaded emails (10 spam, 10 legitimate)
- No external files needed to run

✅ **Interactive User Interface**
- Clean terminal-based interaction
- Input validation
- User-friendly prompts

## Demo Output Example

When running the demo, you'll see:

```
[Test 1] Email: "Click here now to claim your free prize!!!"

--------------------------------------------------
CLASSIFICATION RESULT
--------------------------------------------------
RESULT: SPAM
Confidence: 85.7%

Detailed Analysis:
Multinomial NB Prediction: SPAM
Gaussian NB Prediction: SPAM
--------------------------------------------------
```

## Code Structure

### SpamDetector Class
- **__init__()**: Loads data, trains both models
- **_preprocess()**: Shows preprocessing steps
- **classify_email()**: Classifies input email
- **display_result()**: Formats and displays results
- **run()**: Main interactive loop

### Main Functions
- **main()**: Entry point for interactive application

## Technical Details

**Language**: Python 3.6+
**Libraries**: scikit-learn
**Models**: 
- Multinomial Naive Bayes (Pipeline with TF-IDF)
- Gaussian Naive Bayes (Dense array format)

**Classification Method**: Majority voting from both models

## Testing

Run the demo to verify everything works:
```
python demo_spam_detector.py
```

Expected behavior:
- Quickly initializes all 4 steps
- Classifies 4 test emails correctly
- Shows confidence scores
- Completes without errors

## Notes

- The model uses only 20 sample emails for training (demonstration purposes)
- For production, use larger datasets (thousands of emails)
- The system handles edge cases (empty input, invalid user input)
- All output is terminal-based, no GUI required

## Troubleshooting

**Issue**: ImportError for sklearn
**Solution**: `pip install scikit-learn`

**Issue**: Empty email shows message
**Solution**: This is expected behavior - enter some text

**Issue**: Predictions seem random
**Solution**: Normal with small training data - use larger dataset for better accuracy

## Future Enhancements

- Load emails from CSV/JSON files
- Add cross-validation metrics
- Implement K-fold validation
- Save/load trained models
- Add email attachment analysis
- Improve dataset with real emails
