# Naive Bayes Classification for Travel Insurance Prediction

This project successfully implements and evaluates a Gaussian Naive Bayes classifier for predicting travel insurance purchases, achieving significant insights into the impact of feature standardization on model performance.

## Key Achievements & Results

### **Model Performance Comparison**

**Without StandardScaler:**
- **Accuracy**: 75.21%
- **Precision**: 0.55 (Class 1), 0.86 (Class 0)
- **Recall**: 0.69 (Class 1), 0.78 (Class 0)
- **F1-Score**: 0.61 (Class 1), 0.82 (Class 0)
- **Macro Average**: 0.72
- **Weighted Average**: 0.76

**With StandardScaler:**
- **Accuracy**: 77.39% (+2.18% improvement)
- **Precision**: 0.54 (Class 1), 0.90 (Class 0)
- **Recall**: 0.76 (Class 1), 0.78 (Class 0)
- **F1-Score**: 0.63 (Class 1), 0.84 (Class 0)
- **Macro Average**: 0.73
- **Weighted Average**: 0.78

### **Cross-Validation Results**

**Standardized Features:**
- **Best Cross-Validation Score**: 76.01%
- **Optimal Hyperparameter**: var_smoothing = 0.3
- **Test Set Performance**: 78.89%

**Non-Standardized Features:**
- **Best Cross-Validation Score**: 78.68%
- **Optimal Hyperparameter**: var_smoothing = 0.3
- **Test Set Performance**: 79.65%

### **Dataset & Analysis**

- **Total Records**: 1,987 customer profiles
- **Features**: Age, Employment Type, Graduate Status, Annual Income, Family Members, Chronic Diseases, Frequent Flyer Status, Travel History Abroad
- **Target**: Binary classification (Travel Insurance Purchase)
- **Train/Test Split**: 80%/20% with additional validation set

## Technical Implementation

- **Algorithm**: Gaussian Naive Bayes with hyperparameter tuning
- **Optimization**: GridSearchCV with 5-fold cross-validation
- **Feature Engineering**: Comprehensive comparison of standardized vs. non-standardized approaches
- **Evaluation Metrics**: Precision, Recall, F1-Score, Accuracy, and Cross-Validation scores

## Requirements

- Python 3.x
- pandas, numpy, scikit-learn
- Jupyter Notebook

## Usage

Execute `main.ipynb` to reproduce the complete analysis pipeline and results.
