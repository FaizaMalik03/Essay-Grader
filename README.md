# AI-Powered Essay Assessment System

## Project Overview

The AI-Powered Essay Assessment System is an application that automates essay evaluation and gives consistent scoring and feedback. It uses Natural Language Processing (NLP), machine learning and Retrieval-Augmented Generation (RAG) to analyze written responses, predict scores and generate suggestions for improvement.

The aim is to support educational assessment by reducing manual grading effort while giving students meaningful feedback on their writing.

This repository also holds the code, stored predictions for the paper
"Mitigating Bias and Data Protection in AI-Powered Educational Assessment Grading Systems" (F. Malik and S. Khan, Bahrain Polytechnic). The paper audits the scoring model for demographic fairness and privacy. See "Research code" below.

## Features

- Automated essay scoring using a trained model.
- AI-generated feedback on strengths and areas for improvement.
- Retrieval-Augmented Generation (RAG) that grounds feedback in the marking rubric and reference materials.
- Rubric-based evaluation for consistent assessment.
- Web interface for submitting essays and viewing results.

## Technologies Used

- Python, Flask
- scikit-learn, PyTorch, Hugging Face Transformers (BERT, Longformer)
- PEFT/LoRA and Opacus (differentially private training)
- LangChain, ChromaDB
- HTML/CSS

## Project Structure

```text
Essay-Grader/
├── app.py                         # Flask web application
├── main.py                        # Scoring API (REST /predict)
├── agent_v2.py                    # Multi-agent feedback layer
├── rag_tool.py                    # RAG components
├── 03_rag_setup.py                # RAG setup
├── evaluation_analysis.py         # Model evaluation
├── requirements.txt
├── train_transformers.py          # Model ladder (BERT, Longformer, ...)
├── train_transformers_weighted.py # Reweighting runs (seed 42)
├── train_transformers_weighted_seed.py  # Same, with --seed (noise-floor runs)
├── train_adversarial.py           # Adversarial debiasing
├── train_bert_dp.py               # DP-SGD runs
├── train_bert_fl.py               # Federated learning runs
├── train_bert_factorial.py        # Reweighting x DP factorial runs
├── benchmark_latency.py           # BERT vs Longformer latency and memory
├── notebooks/                     # Analysis notebook (fairness audit, noise floor)
├── scoring_service/artifacts/     # Stored predictions (preds_*.npz) and metadata (meta_*.json)
├── figures/                       # Figures used in the paper
├── models/                        # Model files used by the application
├── notebook/                      # Main notebook of code for the project
├── templates/                     # Web interface
├── rubrics/                       # Scoring rubric and feedback criteria
└── data/                          # Dataset resources (ASAP 2.0)
```

## How to Run the Application

1. Install the required packages:
   `pip install -r requirements.txt`
2. Configure any required API keys (for the language-model provider) before starting.
3. Start the application:
   `python app.py`
4. Open the local URL shown in the terminal (for example, http://127.0.0.1:5000).

## Dataset and Model Information

The ASAP 2.0 essay corpus is included. Save the training file as `data/ASAP_2_Final_github_train.csv`.

The scoring model served by the application is [state which model: BERT regressor or other, and where its files are]. Large model checkpoints are not stored in the repository; to recreate them run `train_transformers.py`.

## Research Code (reproducing the paper)

- Notebook: `notebooks/Bias_and_Privacy_Notebook.ipynb` (fairness audit, noise floor, mitigation, privacy, holdout, deployment check).
- Noise-floor runs (unweighted BERT, eight seeds): `python train_transformers_weighted_seed.py --model bert --scheme none --seed <n>`. The split seed is 42. Seeds 42-44 came from an earlier version of the script. Seeds 45-49 use this script with transformers 4.57.6.
- Stored predictions and run metadata: `scoring_service/artifacts/`.
- Latency benchmark (GPU): `python benchmark_latency.py`.
- Figures: `figures/` (the two diagrams also come as editable).

In short, the paper finds that fairness results vary a lot between identical training runs, that reweighting, adversarial debiasing and calibration did not reduce disparity beyond that variation, that differential privacy increased disparity, and that switching from engineered features to a fine-tuned BERT model reduced it.

### Bias and Privacy Evaluation

The `Bias_and_Privacy_Notebook.ipynb` notebook contains the experimental analysis conducted for the research paper. It covers:

- **Model Performance:** Comparison of traditional machine learning models and transformer-based models.
- **Fairness Analysis:** Evaluation of scoring differences across demographic groups, including gender, race/ethnicity, disability, and socioeconomic background.
- **Bias Mitigation:** Investigation of sample reweighting and adversarial debiasing techniques.
- **Privacy Evaluation:** Experiments involving differential privacy, federated learning, and demographic information leakage through essay text.
- **Deployment Evaluation:** Comparison of offline model predictions with predictions from the deployed application.

The notebook also includes the experimental results, visualisations, and supporting analysis. These experiments highlight the trade-offs between model performance, fairness, and privacy.

## Evaluation

Performance is evaluated with:

- Quadratic Weighted Kappa (QWK), the main accuracy measure
- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)

Fairness is evaluated per demographic group with centered bias, bias range and flagged groups, always compared with the variation between retrained models.

## Limitations

- Scores depend on the quality and variety of the training data.
- Feedback may not always be right and should be reviewed by a teacher.
- The system does not perform equally well for every writing style or essay type.
- In our audit, English-language learners were still scored less accurately than other students, and the fairness gains only partly held up on a second set of essays.
- The fairness analysis covers numeric scores only, not the generated feedback.

## Future Work

- Audit the generated feedback for fairness.
- Repeat the audit on other essay corpora.
- Test federated learning with real institutions, and add differential privacy or secure aggregation to it.
- Evaluate privacy with attack-based tests such as membership inference.

## Acknowledgement

This project was developed as part of the Emerging Technologies in AI course in the MSc in Artificial Intelligence program.
