# SMS Spam Detection using Machine Learning
A beginner-friendly SMS text classifier built with Python,
Pandas, Scikit-learn and Streamlit.
## Features- SMS dataset cleaning- TF-IDF text vectorization- Multinomial Naive Bayes classification- Model evaluation- Interactive Streamlit prediction interface
## Setup
1. Create and activate a Python virtual environment.
2. Install dependencies:
   `python -m pip install -r requirements.txt`
3. Place the UCI dataset at `dataset/spam.csv`.
4. Train the model:
   `python train_model.py`
5. Start the application:
   `streamlit run app.py`
The dataset file is the original tab-separated UCI
SMS Spam Collection file, renamed to `spam.csv`.