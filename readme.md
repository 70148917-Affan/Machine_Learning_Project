
# Fake News Detection Using Machine Learning

## Project Overview
This project uses Machine Learning techniques to classify news articles as Fake or Real. It analyzes the text of news articles and predicts their category.

## Dataset
We used the Fake and Real News Dataset from Kaggle.

Dataset Link:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

## Dataset Files
- Fake.csv: Contains fake news articles.
- True.csv: Contains real news articles.
- links.txt: Contains dataset source links.

## Dataset Information
- Total original articles: 44,898
- Fake news articles: 23,481
- Real news articles: 21,417

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

## Machine Learning Models
1. Logistic Regression
2. Multinomial Naive Bayes
3. Decision Tree
4. Random Forest
5. Linear SVC

## Methodology
1. Dataset loading
2. Data cleaning
3. Removing missing values and duplicates
4. Exploratory Data Analysis
5. Feature extraction
6. TF-IDF text vectorization
7. Train-test split (70% training, 30% testing)
8. Model training
9. Model evaluation
10. News prediction

## Best Model
Linear SVC achieved the highest test accuracy of 99.69% among the original five models.

## Project Purpose
The purpose of this project is educational. It demonstrates how Machine Learning can be used for text classification and fake news detection.
