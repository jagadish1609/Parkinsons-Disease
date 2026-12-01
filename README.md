# Parkinson-s-Disease
Parkinson’s disease affects movement and speech, and voice changes may appear in its early stages. This project uses the UCI Parkinson’s dataset to detect possible signs of the disease by comparing three machine learning algorithms: SVM, Random Forest, and KNN.

Parkinson’s Disease Detection Using Machine Learning

A non-invasive machine learning system designed to detect early signs of Parkinson’s disease through biomedical voice analysis.

Overview

Parkinson’s disease progressively affects movement and speech, with subtle vocal changes often appearing before visible motor symptoms. This project analyzes vocal biomarkers to classify healthy individuals versus those with Parkinson’s disease, offering a simple, accessible approach to preliminary screening.

Dataset

• Source: UCI Machine Learning Repository – Parkinsons Data Set
• Size: 195 sustained vowel phonations from 31 individuals (23 diagnosed with Parkinson's disease, 8 healthy controls).
• Features: 22 biomedical voice measurements, including fundamental frequency variations, jitter, shimmer, and noise-to-harmonics ratios.

Methodology

1. Data Preprocessing: Feature scaling and train-test splitting to ensure fair comparison across distance-based and margin-based classifiers.
2. Model Training & Evaluation: Trained and benchmarked three supervised learning algorithms:
	• Support Vector Machine (Linear SVM)
	• Random Forest Classifier
	• K-Nearest Neighbors (KNN)

Results

Model	Accuracy
Linear SVM	94.87%
Random Forest	92.31%
K-Nearest Neighbors (KNN)	92.31%

Linear SVM outperformed the other classifiers, demonstrating strong generalization on high-dimensional vocal feature data.

Tech Stack

• Language: Python
• Libraries: Scikit-learn, Pandas, NumPy, Matplotlib / Seaborn

Disclaimer & Future Scope

This tool is built for educational and preliminary screening research only—it is not a substitute for clinical diagnosis. Further validation on larger, more diverse patient cohorts and real-world audio recordings is necessary before clinical deployment.
