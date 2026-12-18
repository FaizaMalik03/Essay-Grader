This folder contains the main notebook for the project.

## Bias and Privacy Evaluation

The `Bias_and_Privacy_Notebook.ipynb` notebook evaluates the proposed AI-powered essay-grading system in terms of predictive accuracy, demographic fairness, bias mitigation, privacy and deployment performance.

### Objectives

The notebook covers the following experimental areas:

1. **Model Performance:** Evaluates five models (ElasticNet, SVM, Gradient Boosting, BERT and Longformer) to compare their essay-scoring accuracy and identify suitable models for deployment.

2. **Fairness Analysis:** Examines potential scoring disparities across demographic groups, including gender, race/ethnicity, disability and socioeconomic background.

3. **Bias Mitigation:** Investigates techniques such as sample reweighting and adversarial debiasing to reduce demographic disparities in model predictions.

4. **Privacy Evaluation:** Explores Differential Privacy (DP), Federated Learning (FL), pseudonymisation and potential demographic information leakage through essay text.

5. **Deployment Evaluation:** Examines the consistency between offline model predictions and predictions generated through the deployed application.

### Key Findings

- **Model Performance:** Longformer achieved the highest Quadratic Weighted Kappa (QWK) of 0.813, while BERT achieved 0.791 and was selected for deployment, considering the balance between predictive performance and computational requirements.
- **Demographic Fairness:** The analysis identified potential scoring disparities across demographic groups. However, bias mitigation techniques did not consistently improve fairness across all groups.
- **Demographic Information Leakage:** Experiments indicated that demographic information could be partially inferred from essay text, even when demographic attributes were excluded from the model inputs.
- **Privacy–Accuracy Trade-off:** Differential Privacy experiments highlighted the potential impact of privacy mechanisms on predictive performance.
- **Federated Learning:** Simulated federated training was explored to investigate distributed model training without directly combining the simulated clients' datasets.

### Important Considerations

The results should be interpreted within the scope of the experimental setup. Fairness measurements are relative to human-assigned scores, and the evaluation does not establish the absence of bias. Similarly, privacy protection was not validated through attack-based testing. The federated learning experiments did not incorporate Differential Privacy or Secure Aggregation. Therefore, the findings represent an experimental investigation rather than a complete demonstration of privacy-preserving deployment.
