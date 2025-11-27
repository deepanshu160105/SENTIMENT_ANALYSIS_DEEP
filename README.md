# Emotion Finder using NLP and Machine Learning

A machine learning project that analyzes text data to predict emotions using Natural Language Processing techniques. This project implements multiple classification algorithms to identify emotions from textual input.

## 🎯 Project Overview

This project processes text data through comprehensive preprocessing steps and applies machine learning algorithms to classify emotions. It compares different vectorization techniques (Bag of Words and TF-IDF) with various classification models to find the optimal approach for emotion detection.

## 🚀 Features

- **Text Preprocessing Pipeline**: Complete text cleaning and normalization
- **Multiple Vectorization Techniques**: Bag of Words and TF-IDF
- **Multiple ML Models**: Naive Bayes and Logistic Regression
- **Model Comparison**: Performance evaluation across different approaches
- **Real-time Prediction**: Interactive emotion prediction for user input

## 📋 Requirements

```python
numpy
pandas
matplotlib
seaborn
scikit-learn
nltk
```

## 🔧 Installation

1. Clone the repository:
```bash
git clone https://github.com/bruteforce1127/Emotion_finder_using_NLP_and_MachineLearning.git
cd Emotion_finder_using_NLP_and_MachineLearning
```

2. Install required packages:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn nltk
```

3. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## 📊 Data Requirements

The project expects a training file `train.txt` with the following format:
- Semicolon-separated values
- Two columns: text and emotions
- No header row

Example format:
```
I am feeling great today;joy
This makes me so angry;anger
I feel sad about this situation;sadness
```

## 🛠️ Text Preprocessing Pipeline

The project implements a comprehensive 5-step preprocessing pipeline:

1. **Lowercasing**: Converts all text to lowercase
2. **Punctuation Removal**: Removes all punctuation marks
3. **Number Removal**: Strips all numeric characters
4. **Emoji Removal**: Filters out non-ASCII characters (emojis)
5. **Stop Words Removal**: Removes common English stop words

## 🤖 Machine Learning Models

### Vectorization Techniques
- **Bag of Words (CountVectorizer)**: Word frequency-based representation
- **TF-IDF (TfidfVectorizer)**: Term frequency-inverse document frequency representation

### Classification Algorithms
- **Naive Bayes (MultinomialNB)**: Probabilistic classifier
- **Logistic Regression**: Linear classification model

## 📈 Model Performance

The project evaluates four different model combinations:
1. Naive Bayes + Bag of Words
2. Naive Bayes + TF-IDF
3. Logistic Regression + Bag of Words
4. Logistic Regression + TF-IDF

Each model's accuracy is calculated and displayed for comparison.

## 💡 Usage

1. **Load and prepare data**:
```python
data = pd.read_csv('train.txt', sep=';', header=None, names=['text', 'emotions'])
```

2. **Run the preprocessing pipeline**:
The notebook automatically applies all preprocessing steps to clean the text data.

3. **Train models**:
All four model combinations are trained automatically when you run the notebook.

4. **Make predictions**:
```python
user_input = "Your text here"
# The input goes through the same preprocessing pipeline
# Model predicts the emotion category
```

## 🎯 Project Structure

```
Emotion_finder_using_NLP_and_MachineLearning/
├── nlp.ipynb                 # Main Jupyter notebook
├── train.txt                 # Training data (user-provided)
└── README.md                 # Project documentation
```

## 🔍 Key Functions

- `remove_punctuation()`: Removes punctuation from text
- `remove_numbers()`: Strips numeric characters
- `remove_emojis()`: Filters non-ASCII characters
- `remove_stop_words()`: Removes English stop words

## 📝 Model Workflow

1. **Data Loading**: Import emotion-labeled text data
2. **Label Encoding**: Convert emotion labels to numeric format
3. **Text Preprocessing**: Apply 5-step cleaning pipeline
4. **Train-Test Split**: 80-20 split for model evaluation
5. **Vectorization**: Transform text to numerical features
6. **Model Training**: Train multiple classification models
7. **Evaluation**: Compare model accuracies
8. **Prediction**: Classify emotions for new text input

## 🎨 Visualization

The project includes matplotlib and seaborn for potential data visualization and analysis (visualization code can be added as needed).


## 👨‍💻 Author

**bruteforce1127**
- GitHub: [@bruteforce1127](https://github.com/bruteforce1127)
