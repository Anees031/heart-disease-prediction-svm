"""
Heart Disease Prediction using Support Vector Machine (SVM)
============================================================

This project implements a complete machine learning pipeline for predicting
heart disease using Support Vector Machine classification.

Dataset: Heart Disease UCI Dataset
Features: 13 clinical features
Target: Binary classification (0 = no disease, 1 = disease)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, roc_curve, auc, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

class HeartDiseaseSVMProject:
    """
    Complete SVM project for heart disease prediction
    """
    
    def __init__(self, data_path='heart.csv'):
        """Initialize the project with data path"""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.model = None
        self.best_model = None
        
    def load_data(self):
        """Load and display basic information about the dataset"""
        print("="*70)
        print("STEP 1: LOADING DATA")
        print("="*70)
        
        self.df = pd.read_csv(self.data_path)
        
        print(f"\nDataset Shape: {self.df.shape}")
        print(f"Number of Samples: {self.df.shape[0]}")
        print(f"Number of Features: {self.df.shape[1] - 1}")
        
        print("\n" + "-"*70)
        print("First 5 rows of the dataset:")
        print("-"*70)
        print(self.df.head())
        
        print("\n" + "-"*70)
        print("Dataset Information:")
        print("-"*70)
        print(self.df.info())
        
        print("\n" + "-"*70)
        print("Statistical Summary:")
        print("-"*70)
        print(self.df.describe())
        
        return self.df
    
    def exploratory_data_analysis(self):
        """Perform comprehensive EDA"""
        print("\n" + "="*70)
        print("STEP 2: EXPLORATORY DATA ANALYSIS")
        print("="*70)
        
        # Check for missing values
        print("\n" + "-"*70)
        print("Missing Values:")
        print("-"*70)
        missing = self.df.isnull().sum()
        print(missing[missing > 0] if missing.sum() > 0 else "No missing values found!")
        
        # Target distribution
        print("\n" + "-"*70)
        print("Target Variable Distribution:")
        print("-"*70)
        target_counts = self.df['target'].value_counts()
        print(target_counts)
        print(f"\nClass Balance:")
        print(f"No Disease (0): {target_counts[0]} ({target_counts[0]/len(self.df)*100:.2f}%)")
        print(f"Disease (1): {target_counts[1]} ({target_counts[1]/len(self.df)*100:.2f}%)")
        
        # Correlation analysis
        print("\n" + "-"*70)
        print("Feature Correlation with Target:")
        print("-"*70)
        correlations = self.df.corr()['target'].sort_values(ascending=False)
        print(correlations)
        
        # Create visualizations
        self._create_eda_plots()
        
    def _create_eda_plots(self):
        """Create comprehensive EDA visualizations"""
        print("\nGenerating EDA visualizations...")
        
        # 1. Target Distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Target distribution pie chart
        target_counts = self.df['target'].value_counts()
        axes[0, 0].pie(target_counts, labels=['No Disease', 'Disease'], 
                       autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff6666'])
        axes[0, 0].set_title('Target Distribution', fontsize=14, fontweight='bold')
        
        # Age distribution by target
        self.df.boxplot(column='age', by='target', ax=axes[0, 1])
        axes[0, 1].set_title('Age Distribution by Heart Disease', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Heart Disease (0=No, 1=Yes)')
        axes[0, 1].set_ylabel('Age')
        plt.sca(axes[0, 1])
        plt.xticks([1, 2], ['No Disease', 'Disease'])
        
        # Chest pain type distribution
        cp_target = pd.crosstab(self.df['cp'], self.df['target'])
        cp_target.plot(kind='bar', ax=axes[1, 0], color=['#66b3ff', '#ff6666'])
        axes[1, 0].set_title('Chest Pain Type vs Heart Disease', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Chest Pain Type')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].legend(['No Disease', 'Disease'])
        axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=0)
        
        # Sex distribution
        sex_target = pd.crosstab(self.df['sex'], self.df['target'])
        sex_target.plot(kind='bar', ax=axes[1, 1], color=['#66b3ff', '#ff6666'])
        axes[1, 1].set_title('Sex vs Heart Disease', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Sex (0=Female, 1=Male)')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].legend(['No Disease', 'Disease'])
        axes[1, 1].set_xticklabels(['Female', 'Male'], rotation=0)
        
        plt.tight_layout()
        plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: eda_plots.png")
        plt.close()
        
        # 2. Correlation Heatmap
        plt.figure(figsize=(14, 10))
        correlation_matrix = self.df.corr()
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, square=True, linewidths=1)
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: correlation_heatmap.png")
        plt.close()
        
        # 3. Feature distributions
        fig, axes = plt.subplots(4, 4, figsize=(16, 14))
        axes = axes.ravel()
        
        features = self.df.columns[:-1]  # All except target
        for idx, col in enumerate(features):
            if idx < len(axes):
                self.df[col].hist(bins=20, ax=axes[idx], color='skyblue', edgecolor='black')
                axes[idx].set_title(f'{col}', fontsize=10, fontweight='bold')
                axes[idx].set_xlabel('')
                axes[idx].set_ylabel('Frequency')
        
        # Hide extra subplots
        for idx in range(len(features), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Feature Distributions', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: feature_distributions.png")
        plt.close()
        
    def preprocess_data(self, test_size=0.2, random_state=42):
        """Preprocess data: split and scale"""
        print("\n" + "="*70)
        print("STEP 3: DATA PREPROCESSING")
        print("="*70)
        
        # Separate features and target
        X = self.df.drop('target', axis=1)
        y = self.df['target']
        
        print(f"\nFeatures shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining set size: {len(self.X_train)} samples")
        print(f"Testing set size: {len(self.X_test)} samples")
        print(f"Train/Test split: {(1-test_size)*100:.0f}% / {test_size*100:.0f}%")
        
        # Feature scaling (important for SVM)
        print("\n" + "-"*70)
        print("Applying Feature Scaling (StandardScaler)...")
        print("-"*70)
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        print("✓ Features scaled successfully")
        print(f"Mean of scaled training features: {self.X_train.mean():.6f}")
        print(f"Std of scaled training features: {self.X_train.std():.6f}")
        
    def train_baseline_model(self):
        """Train baseline SVM model"""
        print("\n" + "="*70)
        print("STEP 4: TRAINING BASELINE SVM MODEL")
        print("="*70)
        
        print("\nTraining SVM with default parameters...")
        self.model = SVC(kernel='rbf', random_state=42)
        self.model.fit(self.X_train, self.y_train)
        
        # Predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)
        
        # Evaluate
        train_accuracy = accuracy_score(self.y_train, y_train_pred)
        test_accuracy = accuracy_score(self.y_test, y_test_pred)
        
        print(f"\n✓ Model trained successfully!")
        print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
        print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        
        return self.model
    
    def hyperparameter_tuning(self):
        """Perform hyperparameter tuning using GridSearchCV"""
        print("\n" + "="*70)
        print("STEP 5: HYPERPARAMETER TUNING")
        print("="*70)
        
        print("\nSearching for optimal hyperparameters...")
        print("This may take a few minutes...\n")
        
        # Define parameter grid
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
            'kernel': ['rbf', 'linear', 'poly']
        }
        
        print("Parameter Grid:")
        for param, values in param_grid.items():
            print(f"  {param}: {values}")
        
        # Grid search
        grid_search = GridSearchCV(
            SVC(random_state=42),
            param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        # Best parameters
        print("\n" + "-"*70)
        print("Best Parameters Found:")
        print("-"*70)
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        
        print(f"\nBest Cross-Validation Score: {grid_search.best_score_:.4f}")
        
        # Train best model
        self.best_model = grid_search.best_estimator_
        
        return self.best_model
    
    def evaluate_model(self, model=None, model_name="SVM"):
        """Comprehensive model evaluation"""
        print("\n" + "="*70)
        print(f"STEP 6: MODEL EVALUATION - {model_name}")
        print("="*70)
        
        if model is None:
            model = self.best_model if self.best_model else self.model
        
        # Predictions
        y_pred = model.predict(self.X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        
        print("\n" + "-"*70)
        print("Performance Metrics:")
        print("-"*70)
        print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
        
        # Classification report
        print("\n" + "-"*70)
        print("Detailed Classification Report:")
        print("-"*70)
        print(classification_report(self.y_test, y_pred, 
                                   target_names=['No Disease', 'Disease']))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print("\n" + "-"*70)
        print("Confusion Matrix:")
        print("-"*70)
        print(cm)
        print(f"\nTrue Negatives:  {cm[0,0]}")
        print(f"False Positives: {cm[0,1]}")
        print(f"False Negatives: {cm[1,0]}")
        print(f"True Positives:  {cm[1,1]}")
        
        # Cross-validation
        print("\n" + "-"*70)
        print("Cross-Validation Scores (5-Fold):")
        print("-"*70)
        cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5)
        print(f"CV Scores: {cv_scores}")
        print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Create evaluation plots
        self._create_evaluation_plots(model, y_pred, cm, model_name)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }
    
    def _create_evaluation_plots(self, model, y_pred, cm, model_name):
        """Create evaluation visualizations"""
        print("\nGenerating evaluation visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Confusion Matrix Heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                   xticklabels=['No Disease', 'Disease'],
                   yticklabels=['No Disease', 'Disease'])
        axes[0, 0].set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('True Label')
        axes[0, 0].set_xlabel('Predicted Label')
        
        # 2. ROC Curve
        if hasattr(model, 'decision_function'):
            y_score = model.decision_function(self.X_test)
        else:
            y_score = model.predict_proba(self.X_test)[:, 1]
        
        fpr, tpr, _ = roc_curve(self.y_test, y_score)
        roc_auc = auc(fpr, tpr)
        
        axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                       label=f'ROC curve (AUC = {roc_auc:.2f})')
        axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        axes[0, 1].set_xlim([0.0, 1.0])
        axes[0, 1].set_ylim([0.0, 1.05])
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
        axes[0, 1].legend(loc="lower right")
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Prediction Distribution
        prediction_df = pd.DataFrame({
            'True': self.y_test,
            'Predicted': y_pred
        })
        
        prediction_counts = prediction_df.groupby(['True', 'Predicted']).size().unstack(fill_value=0)
        prediction_counts.plot(kind='bar', ax=axes[1, 0], color=['#66b3ff', '#ff6666'])
        axes[1, 0].set_title('Prediction Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('True Label')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_xticklabels(['No Disease', 'Disease'], rotation=0)
        axes[1, 0].legend(['Predicted: No Disease', 'Predicted: Disease'])
        
        # 4. Performance Metrics Bar Chart
        metrics = {
            'Accuracy': accuracy_score(self.y_test, y_pred),
            'Precision': precision_score(self.y_test, y_pred),
            'Recall': recall_score(self.y_test, y_pred),
            'F1-Score': f1_score(self.y_test, y_pred)
        }
        
        bars = axes[1, 1].bar(metrics.keys(), metrics.values(), 
                             color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[1, 1].set_title('Performance Metrics', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='80% threshold')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                          f'{height:.3f}',
                          ha='center', va='bottom', fontweight='bold')
        
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'evaluation_plots_{model_name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        print(f"✓ Saved: evaluation_plots_{model_name.lower().replace(' ', '_')}.png")
        plt.close()
    
    def compare_kernels(self):
        """Compare different SVM kernels"""
        print("\n" + "="*70)
        print("STEP 7: COMPARING SVM KERNELS")
        print("="*70)
        
        kernels = ['linear', 'rbf', 'poly', 'sigmoid']
        results = {}
        
        for kernel in kernels:
            print(f"\nTraining SVM with {kernel.upper()} kernel...")
            model = SVC(kernel=kernel, random_state=42)
            model.fit(self.X_train, self.y_train)
            
            y_pred = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            results[kernel] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
        
        # Create comparison plot
        self._plot_kernel_comparison(results)
        
        # Print summary
        print("\n" + "-"*70)
        print("Kernel Comparison Summary:")
        print("-"*70)
        results_df = pd.DataFrame(results).T
        print(results_df.round(4))
        
        best_kernel = results_df['accuracy'].idxmax()
        print(f"\n✓ Best Kernel: {best_kernel.upper()} "
              f"(Accuracy: {results_df.loc[best_kernel, 'accuracy']:.4f})")
        
        return results
    
    def _plot_kernel_comparison(self, results):
        """Plot kernel comparison"""
        print("\nGenerating kernel comparison plot...")
        
        results_df = pd.DataFrame(results).T
        
        fig, ax = plt.subplots(figsize=(12, 6))
        results_df.plot(kind='bar', ax=ax, width=0.8)
        
        ax.set_title('SVM Kernel Comparison', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Kernel Type', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.set_ylim([0, 1])
        ax.legend(['Accuracy', 'Precision', 'Recall', 'F1-Score'], loc='lower right')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', padding=3, fontsize=8)
        
        plt.tight_layout()
        plt.savefig('kernel_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: kernel_comparison.png")
        plt.close()
    
    def predict_new_sample(self, sample_data):
        """Make prediction on new sample"""
        print("\n" + "="*70)
        print("MAKING PREDICTION ON NEW SAMPLE")
        print("="*70)
        
        model = self.best_model if self.best_model else self.model
        
        # Scale the sample
        sample_scaled = self.scaler.transform([sample_data])
        
        # Predict
        prediction = model.predict(sample_scaled)[0]
        
        if hasattr(model, 'decision_function'):
            confidence = model.decision_function(sample_scaled)[0]
        else:
            confidence = model.predict_proba(sample_scaled)[0][prediction]
        
        print(f"\nPrediction: {'HEART DISEASE DETECTED' if prediction == 1 else 'NO HEART DISEASE'}")
        print(f"Confidence Score: {abs(confidence):.4f}")
        
        return prediction, confidence
    
    def run_complete_pipeline(self):
        """Run the complete SVM project pipeline"""
        print("\n" + "="*70)
        print("HEART DISEASE PREDICTION - COMPLETE SVM PROJECT")
        print("="*70)
        print("\nStarting complete pipeline execution...\n")
        
        # Step 1: Load data
        self.load_data()
        
        # Step 2: EDA
        self.exploratory_data_analysis()
        
        # Step 3: Preprocess
        self.preprocess_data()
        
        # Step 4: Train baseline
        self.train_baseline_model()
        baseline_results = self.evaluate_model(self.model, "Baseline SVM")
        
        # Step 5: Hyperparameter tuning
        self.hyperparameter_tuning()
        tuned_results = self.evaluate_model(self.best_model, "Tuned SVM")
        
        # Step 6: Compare kernels
        kernel_results = self.compare_kernels()
        
        # Final summary
        print("\n" + "="*70)
        print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nGenerated Files:")
        print("  1. eda_plots.png - Exploratory data analysis visualizations")
        print("  2. correlation_heatmap.png - Feature correlation matrix")
        print("  3. feature_distributions.png - Distribution of all features")
        print("  4. evaluation_plots_baseline_svm.png - Baseline model evaluation")
        print("  5. evaluation_plots_tuned_svm.png - Tuned model evaluation")
        print("  6. kernel_comparison.png - Comparison of different kernels")
        
        print("\n" + "-"*70)
        print("Final Model Performance:")
        print("-"*70)
        print(f"Baseline SVM Accuracy: {baseline_results['accuracy']:.4f}")
        print(f"Tuned SVM Accuracy:    {tuned_results['accuracy']:.4f}")
        print(f"Improvement:           {(tuned_results['accuracy'] - baseline_results['accuracy']):.4f}")
        
        print("\n" + "="*70)
        print("Thank you for using Heart Disease SVM Prediction System!")
        print("="*70 + "\n")


def main():
    """Main execution function"""
    # Initialize project
    project = HeartDiseaseSVMProject('heart.csv')
    
    # Run complete pipeline
    project.run_complete_pipeline()
    
    # Example: Make prediction on a new sample
    print("\n" + "="*70)
    print("EXAMPLE: PREDICTING ON A NEW PATIENT")
    print("="*70)
    
    # Sample patient data (13 features)
    sample_patient = [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]
    
    print("\nPatient Data:")
    feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    for name, value in zip(feature_names, sample_patient):
        print(f"  {name}: {value}")
    
    prediction, confidence = project.predict_new_sample(sample_patient)


if __name__ == "__main__":
    main()
