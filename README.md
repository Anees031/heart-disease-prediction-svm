# Heart Disease Prediction using Support Vector Machine (SVM)

## 📋 Project Overview

This is a complete machine learning project that uses **Support Vector Machine (SVM)** to predict the presence of heart disease in patients based on various clinical features. The project includes comprehensive data analysis, visualization, model training, hyperparameter tuning, and evaluation.

## 🎯 Objective

To build an accurate classification model that can predict whether a patient has heart disease based on 13 clinical features, helping in early diagnosis and treatment planning.

## 📊 Dataset Information

**Source:** Heart Disease UCI Dataset (Cleveland, Hungary, Switzerland, and Long Beach V databases)

**Features (13):**
1. **age** - Age in years
2. **sex** - Sex (1 = male, 0 = female)
3. **cp** - Chest pain type (0-3)
   - 0: Typical angina
   - 1: Atypical angina
   - 2: Non-anginal pain
   - 3: Asymptomatic
4. **trestbps** - Resting blood pressure (mm Hg)
5. **chol** - Serum cholesterol (mg/dl)
6. **fbs** - Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
7. **restecg** - Resting electrocardiographic results (0-2)
8. **thalach** - Maximum heart rate achieved
9. **exang** - Exercise induced angina (1 = yes, 0 = no)
10. **oldpeak** - ST depression induced by exercise relative to rest
11. **slope** - Slope of the peak exercise ST segment (0-2)
12. **ca** - Number of major vessels colored by fluoroscopy (0-3)
13. **thal** - Thalassemia (0 = normal, 1 = fixed defect, 2 = reversible defect)

**Target Variable:**
- **0** = No heart disease
- **1** = Heart disease present

**Dataset Size:** 1026 samples

## 🚀 Features

### 1. **Comprehensive Data Analysis**
- Data loading and inspection
- Missing value analysis
- Statistical summary
- Target distribution analysis
- Feature correlation analysis

### 2. **Exploratory Data Analysis (EDA)**
- Target distribution visualization
- Age distribution by disease status
- Chest pain type analysis
- Gender-based analysis
- Correlation heatmap
- Feature distribution plots

### 3. **Data Preprocessing**
- Train-test split (80-20)
- Feature scaling using StandardScaler
- Stratified sampling for balanced classes

### 4. **Model Development**
- **Baseline SVM Model** with default parameters
- **Hyperparameter Tuning** using GridSearchCV
  - Kernel types: RBF, Linear, Polynomial
  - C parameter: [0.1, 1, 10, 100]
  - Gamma parameter: ['scale', 'auto', 0.001, 0.01, 0.1, 1]
- **Kernel Comparison** (Linear, RBF, Polynomial, Sigmoid)

### 5. **Model Evaluation**
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- ROC Curve and AUC Score
- Cross-Validation (5-fold)
- Detailed Classification Report

### 6. **Visualizations**
- EDA plots (target distribution, age, chest pain, gender)
- Correlation heatmap
- Feature distributions
- Confusion matrix heatmap
- ROC curve
- Performance metrics comparison
- Kernel comparison charts

### 7. **Prediction System**
- Function to predict heart disease for new patients
- Confidence score calculation

## 📦 Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup

1. **Clone or download the project**
```bash
# If using git
git clone <repository-url>
cd heart-disease-svm-project

# Or simply download the files to a folder
```

2. **Install required packages**
```bash
pip install -r requirements.txt
```

## 🎮 Usage

### Running the Complete Project

Simply run the main Python script:

```bash
python heart_disease_svm_project.py
```

This will execute the complete pipeline:
1. Load and analyze the data
2. Perform exploratory data analysis
3. Preprocess the data
4. Train baseline SVM model
5. Perform hyperparameter tuning
6. Evaluate models
7. Compare different kernels
8. Generate all visualizations

### Using the Project as a Module

```python
from heart_disease_svm_project import HeartDiseaseSVMProject

# Initialize the project
project = HeartDiseaseSVMProject('heart.csv')

# Run complete pipeline
project.run_complete_pipeline()

# Or run individual steps
project.load_data()
project.exploratory_data_analysis()
project.preprocess_data()
project.train_baseline_model()
project.hyperparameter_tuning()
project.evaluate_model()

# Make predictions on new data
sample_patient = [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]
prediction, confidence = project.predict_new_sample(sample_patient)
```

## 📈 Expected Output

### Console Output
The script provides detailed console output for each step:
- Dataset information and statistics
- EDA findings
- Model training progress
- Hyperparameter tuning results
- Performance metrics
- Comparison results

### Generated Files
The project generates the following visualization files:

1. **eda_plots.png** - Exploratory data analysis visualizations
2. **correlation_heatmap.png** - Feature correlation matrix
3. **feature_distributions.png** - Distribution of all features
4. **evaluation_plots_baseline_svm.png** - Baseline model evaluation
5. **evaluation_plots_tuned_svm.png** - Tuned model evaluation
6. **kernel_comparison.png** - Comparison of different SVM kernels

## 🎯 Model Performance

### Typical Results (may vary based on random seed)

**Baseline SVM (RBF Kernel):**
- Accuracy: ~82-85%
- Precision: ~83-86%
- Recall: ~80-84%
- F1-Score: ~81-85%

**Tuned SVM (After GridSearchCV):**
- Accuracy: ~85-88%
- Precision: ~86-89%
- Recall: ~83-87%
- F1-Score: ~84-88%

**Best Kernel:** Typically RBF or Linear

## 🔬 Technical Details

### Support Vector Machine (SVM)

SVM is a powerful supervised learning algorithm used for classification tasks. It works by:

1. **Finding the optimal hyperplane** that best separates the classes
2. **Maximizing the margin** between classes
3. **Using kernel tricks** to handle non-linear relationships

**Why SVM for Heart Disease Prediction?**
- Effective in high-dimensional spaces
- Memory efficient
- Versatile with different kernel functions
- Works well with clear margin of separation
- Robust against overfitting (especially in high-dimensional space)

### Kernels Used

1. **Linear Kernel:** For linearly separable data
2. **RBF (Radial Basis Function):** For non-linear data (most common)
3. **Polynomial Kernel:** For polynomial decision boundaries
4. **Sigmoid Kernel:** Similar to neural networks

### Hyperparameters

- **C (Regularization):** Controls trade-off between smooth decision boundary and classifying training points correctly
- **Gamma:** Defines how far the influence of a single training example reaches
- **Kernel:** Type of kernel function to use

## 📊 Project Structure

```
heart-disease-svm-project/
│
├── heart.csv                          # Dataset
├── heart_disease_svm_project.py       # Main project script
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation
│
└── Generated Files (after running):
    ├── eda_plots.png
    ├── correlation_heatmap.png
    ├── feature_distributions.png
    ├── evaluation_plots_baseline_svm.png
    ├── evaluation_plots_tuned_svm.png
    └── kernel_comparison.png
```

## 🛠️ Customization

### Modify Hyperparameter Grid

Edit the `param_grid` in the `hyperparameter_tuning()` method:

```python
param_grid = {
    'C': [0.1, 1, 10, 100, 1000],  # Add more values
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
    'kernel': ['rbf', 'linear', 'poly', 'sigmoid']
}
```

### Change Train-Test Split

Modify the `test_size` parameter:

```python
project.preprocess_data(test_size=0.3)  # 70-30 split
```

### Adjust Cross-Validation Folds

Change the `cv` parameter in evaluation methods:

```python
cv_scores = cross_val_score(model, X_train, y_train, cv=10)  # 10-fold CV
```

## 📚 Key Concepts

### 1. **Feature Scaling**
SVM is sensitive to feature scales. StandardScaler ensures all features contribute equally.

### 2. **Stratified Sampling**
Maintains the same class distribution in train and test sets.

### 3. **Cross-Validation**
Provides robust performance estimates by training on multiple data splits.

### 4. **GridSearchCV**
Systematically searches through hyperparameter combinations to find the best model.

### 5. **ROC-AUC**
Measures the model's ability to distinguish between classes across all thresholds.

## 🐛 Troubleshooting

### Issue: Import Errors
**Solution:** Ensure all packages are installed:
```bash
pip install -r requirements.txt
```

### Issue: File Not Found Error
**Solution:** Ensure `heart.csv` is in the same directory as the script.

### Issue: Memory Error
**Solution:** Reduce the parameter grid size or use fewer cross-validation folds.

### Issue: Slow Execution
**Solution:** 
- Reduce parameter grid size
- Use `n_jobs=-1` in GridSearchCV (already implemented)
- Use a smaller dataset sample for testing

## 🔮 Future Enhancements

1. **Feature Engineering**
   - Create interaction features
   - Polynomial features
   - Feature selection techniques

2. **Model Ensemble**
   - Combine SVM with other algorithms
   - Voting classifier
   - Stacking

3. **Deep Learning**
   - Neural network comparison
   - Deep learning models

4. **Web Interface**
   - Flask/Django web application
   - Interactive prediction interface

5. **Model Deployment**
   - Save trained model (pickle/joblib)
   - REST API for predictions
   - Docker containerization

## 📖 References

1. UCI Machine Learning Repository - Heart Disease Dataset
2. Scikit-learn Documentation - SVM
3. "Support Vector Machines" - Christopher J.C. Burges
4. "Pattern Recognition and Machine Learning" - Christopher Bishop

## 👨‍💻 Author

Anees Ur Rehman

## 📄 License

This project is for educational purposes. The dataset is from UCI Machine Learning Repository.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements!

## ⭐ Acknowledgments

- UCI Machine Learning Repository for the dataset
- Scikit-learn developers for the excellent ML library
- Medical professionals who contributed to the dataset

---

**Note:** This model is for educational and research purposes only. It should not be used as a substitute for professional medical diagnosis. Always consult healthcare professionals for medical decisions.
