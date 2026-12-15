
# Crop Prediction Using Machine Learning

## Project Overview

This project uses Machine Learning to recommend a suitable crop based on soil nutrient values and environmental conditions.

A Random Forest Classifier is trained using a crop recommendation dataset containing 2,200 records across 22 crop categories.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NumPy
- Joblib
- Matplotlib

## Input Features

The model uses seven input features:

- K_first
- P
- K_second
- Temperature
- Humidity
- pH
- Rainfall

Note: The original dataset contains two columns named K. They are renamed as K_first and K_second to distinguish them. Their exact nutrient meanings have not yet been independently verified.

## Machine Learning Model

**Algorithm:** Random Forest Classifier

**Number of estimators:** 100

**Training and testing split:** 80:20

**Random state:** 42

## Model Performance

The model achieved **99.55% accuracy** on the held-out test dataset.

- Total records: 2,200
- Training records: 1,760
- Testing records: 440
- Crop categories: 22

## Project Structure

```text
Crop_Prediction/
│
├── models/
│   └── crop_prediction_model.pkl
│
├── train.py
├── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Crop_Prediction
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Dataset Setup

The dataset file is not included in this repository because its original source and redistribution licence have not yet been verified.

Obtain a dataset that you are authorized to use, ensure its columns match the expected format, and place it in the project directory as:

```text
Crop_recommendation.csv
```

## Train the Model

Run:

```bash
python train.py
```

The trained model will be saved inside the `models` directory.

## Make a Prediction

Run:

```bash
python predict.py
```

Enter the seven input values when prompted to receive a crop recommendation.

## Disclaimer

This project is developed for educational and learning purposes. Predictions depend on the quality and characteristics of the training dataset and should not be treated as professional agricultural advice.
