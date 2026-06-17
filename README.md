# IMDB Movie Recommendation System Using Storylines

## Project Overview

This project is an IMDB Movie Recommendation System built using movie storylines. The main aim of this project is to recommend similar movies based on the storyline entered by the user or based on a selected movie.

The recommendation system uses Natural Language Processing, TF-IDF Vectorization, and Cosine Similarity to find movies with similar storyline content.

## Technologies Used

* Python
* Pandas
* NLTK
* Scikit-learn
* TF-IDF Vectorizer
* Cosine Similarity
* Streamlit
* Pickle

## Dataset

The dataset contains IMDB 2024 movie details.

Initial columns:

* Movie Name
* Storyline
* Cleaned_Storyline

The dataset had 5099 rows and 3 columns.

## Data Cleaning

The dataset already contained a `Cleaned_Storyline` column. But for this project, I removed that column and created my own text cleaning process using the original `Storyline` column.

### Steps followed in data cleaning

1. Loaded the dataset using Pandas.
2. Checked the dataset shape, columns, data types, and null values.
3. Removed the existing Cleaned_Storyline column.
4. Cleaned the Movie Name column by removing extra spaces and unwanted movie title entries.
5. Cleaned the Storyline column by removing extra spaces.
6. Created a new column called processed_storyline.
7. Converted the storyline text into lowercase.
8. Removed punctuation marks.
9. Removed special characters.
10. Removed extra spaces.
11. Removed stopwords using NLTK.
12. Applied lemmatization using WordNetLemmatizer.
13. Removed duplicate movie names to keep unique movie records.

After cleaning, the final dataset contained:

* Movie Name
* Storyline
* processed_storyline

## Exploratory Data Analysis

EDA was performed to understand the text data before building the recommendation system.

### EDA steps

1. Checked storyline length.
2. Created word count analysis.
3. Found the most frequent words in movie storylines.
4. Visualized the distribution of storyline length.
5. Visualized the top frequent words.

EDA helped to understand the common themes in the movie storylines such as life, family, love, friends, journey, world, and relationships.

## NLP Processing

The cleaned processed_storyline column was used for NLP processing.

The text cleaning steps helped to convert raw storylines into useful text for machine learning.

Example:

Original storyline:

A fading celebrity takes a black-market drug.

Processed storyline:

fading celebrity take black market drug

## TF-IDF Vectorization

TF-IDF Vectorizer was used to convert text data into numerical format.

TF-IDF gives higher importance to meaningful words and reduces the importance of very common words.

The TF-IDF matrix was created using the processed_storyline column.

The final TF-IDF matrix shape was:

(5051, 5000)

This means the dataset had 5051 movies and 5000 important text features.

## Cosine Similarity

Cosine Similarity was used to calculate similarity between movie storylines.

It compares each movie storyline with other movie storylines and returns similarity scores.

Movies with higher similarity scores are recommended to the user.

## Recommendation System

Two types of recommendations were created:

### 1. Recommend by Movie Name

The user can select a movie name from the dropdown list. The system finds similar movies based on the selected movie storyline.

### 2. Recommend by Custom Storyline

The user can enter their own storyline. The system cleans the input storyline, converts it using the saved TF-IDF vectorizer, calculates cosine similarity, and recommends the most similar movies.

## Model Saving

After building the recommendation system, the required files were saved using Pickle.

Saved files:

* imdb_movies_cleaned.csv
* tfidf_vectorizer.pkl
* cosine_similarity.pkl

These files are loaded inside the Streamlit application.

## Streamlit Application

A Streamlit web application was created for user interaction.

The app includes:

* Movie name based recommendation
* Custom storyline based recommendation
* Number of recommendations selection
* Movie name display
* Storyline display
* Similarity score display

## How to Run the Project

### Step 1: Install required libraries


pip install pandas numpy scikit-learn nltk streamlit


### Step 2: Run the Streamlit app


streamlit run scripts/app.py


## Project Workflow

1. Load the dataset
2. Remove the already available cleaned storyline column
3. Clean movie names
4. Clean storylines
5. Create processed storyline column
6. Remove punctuation and special characters
7. Remove stopwords
8. Apply lemmatization
9. Remove duplicate movie names
10. Perform EDA
11. Convert text into vectors using TF-IDF
12. Calculate cosine similarity
13. Save vectorizer and similarity model using Pickle
14. Build Streamlit application
15. Test movie recommendation output

## Final Output

The final application recommends similar movies based on storyline similarity. Users can either select an existing movie or enter a custom storyline to get recommended movies.

## Conclusion

This project helped to understand how Natural Language Processing can be used in recommendation systems. By using TF-IDF and Cosine Similarity, the system successfully recommends movies based on storyline content.
