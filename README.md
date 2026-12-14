# CAPSTONE-PROJECT-DS
# Fake Job Ad Checker

**An NLP-based system that helps job seekers identify potentially fraudulent job advertisements.**

Applied Data Science Capstone Project

| | |
|---|---|
| **Group members** | Ntale Raidah, Nawe Abaasa |
| **Hosted application** | https://capstone-project-ds-hwqwkra4aaj4efsuvgytxu.streamlit.app/ |
| **Model (Hugging Face Hub)** | https://huggingface.co/RaidahAhmed/fake-job-detector-distilbert |
| **Video presentation** | https://drive.google.com/file/d/1qruZy4YhmHTtVQsEzOD83UCPO8R3ikQU/view?usp=drivesdk |



## 1. Problem

Job seekers, particularly graduates and unemployed people, can be targeted by fake job advertisements. Some of these adverts ask applicants to pay registration or application fees, while others attempt to obtain personal information such as identification numbers and bank details.

These scams can cause financial losses and expose people to identity theft. They can also make job seekers lose trust in genuine recruitment opportunities.

To address this problem, we developed the **Fake Job Ad Checker**. A user can paste a job advertisement into the application, and our NLP model analyses its content and estimates how likely it is to be fraudulent.

The result is presented in one of three categories:

- **Legitimate-looking**
- **Suspicious**
- **Likely Fraudulent**

The application also provides warning indicators to help users understand what may have contributed to the result.

## 2. Dataset

- **Source:** Employment Scam Aegean Dataset (EMSCAD), University of the Aegean, distributed through Kaggle as *Real / Fake Job Posting Prediction*.
- **Dataset link:** https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Licence:** The Kaggle listing has been reported as CC0 / Public Domain. This should be checked against the licence displayed on the dataset page before submission.
- **Original size:** 17,880 job advertisements, including 866 fraudulent advertisements (approximately 4.8%).

The original dataset contains two classes: legitimate and fraudulent. We created the three risk categories used in our application by applying thresholds to the model's fraud score.

### Data preparation

We combined the job title, company profile, description, requirements and benefits into one text field for analysis.

During preprocessing, we:
- Removed HTML content.
- Replaced links, email addresses and phone numbers with the tokens `URL`, `EMAIL` and `PHONE`.
- Removed near-empty advertisements and exact duplicates.
- Reduced the dataset from 17,880 to 15,867 records.
- Divided the data using a stratified 70/15/15 split:
  - Training: 11,106 advertisements
  - Validation: 2,380 advertisements
  - Testing: 2,381 advertisements

Location and other structured fields were not supplied to the model.

The dataset itself is not included in this repository. It can be downloaded from the Kaggle link above.

## 3. Methods

We experimented with two approaches to determine which model would be more suitable for detecting fraudulent job advertisements.

### 3.1 TF-IDF and Logistic Regression

Our baseline model used TF-IDF to convert the advertisement text into numerical features. We used one-word and two-word combinations (unigrams and bigrams), followed by class-weighted Logistic Regression.

Class weighting was used to account for the imbalance between legitimate and fraudulent advertisements.

### 3.2 DistilBERT

We also fine-tuned the pre-trained `distilbert-base-uncased` model for the classification task.

The model was trained using:
- A maximum input length of 256 tokens.
- Class-weighted loss to address class imbalance.
- Validation F1-score to select the best training epoch.

### 3.3 Risk categories

Rather than showing users only a binary prediction, we introduced two thresholds based on the validation data.

- **Likely Fraudulent:** A high fraud score that meets the selected precision requirement.
- **Suspicious:** A score indicating potential risk, including advertisements that meet the selected recall requirement.
- **Legitimate-looking:** A score below the suspicious threshold.

The thresholds were selected using the validation set, not the test set.

### 3.4 Additional warning rules

We added a separate red-flag rule to identify advertisements requesting application fees or sensitive personal information.

If an advertisement would otherwise be classified as Legitimate-looking but triggers this rule, its displayed category is raised to Suspicious. The rule does not automatically classify an advertisement as Likely Fraudulent.

## 4. Results

We evaluated both models on the same test set of 2,381 advertisements.

### 4.1 Model comparison

| Model | Precision (fraud) | Recall (fraud) | F1 (fraud) | PR-AUC |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.882 | 0.774 | 0.824 | 0.903 |
| DistilBERT | 0.851 | 0.811 | 0.831 | 0.883 |

DistilBERT achieved a higher fraud recall and fraud F1-score. This means it identified a greater proportion of fraudulent advertisements and had a slightly better balance between precision and recall.

TF-IDF performed better in fraud precision and PR-AUC. In other words, it was more precise when flagging fraud and performed better on the precision-recall area metric.

We selected **DistilBERT** for the application because identifying more fraudulent advertisements was an important objective of our project. However, this choice comes with a trade-off: it also produced more false positives than the baseline model.

### 4.2 Risk categories

The following table shows the fraud rate within each category on the test set.

| Outcome | Fraud rate |
|---|---:|
| Legitimate-looking | 0.2% |
| Suspicious | 7.5% |
| Likely Fraudulent | 84.3% |

The results show a clear increase in fraud rate as the risk category increases. In particular, 84.3% of advertisements classified as Likely Fraudulent were genuinely fraudulent in the test set.

Overall, 95.3% of the fraudulent advertisements fell into either the Suspicious or Likely Fraudulent categories.

### 4.3 Red-flag rule

The additional red-flag rule was triggered by 31 out of 2,381 test advertisements.

Of those 31 advertisements:
- Only 1 was genuinely fraudulent.
- 30 were legitimate.
- This means that 96.77% of the advertisements raised by the rule were legitimate.

This shows that the rule can provide an additional warning, but it also creates false alarms. It should therefore be treated as a supporting feature rather than a replacement for the model.

### 4.4 Error analysis

We examined advertisements that the selected DistilBERT model classified incorrectly.

The analysis showed that:
- The median length of all test advertisements was 364 words.
- Advertisements containing missed scams had a median length of 148 words.
- Legitimate advertisements incorrectly flagged as fraudulent had a median length of 225.5 words.
- A company profile was present in 79% of all test advertisements, but in none of the missed scams and only 6% of the wrongly flagged legitimate advertisements.

These observations suggest that shorter advertisements and missing company profiles may be associated with classification errors. However, they do not prove that these factors directly caused the errors.

### 4.5 Testing with locally written examples

We also tested the application using fictional job advertisements written to resemble both legitimate and fraudulent recruitment messages in an East African context.

The examples included recruitment involving supermarkets, hospitals, NGOs, hotels, overseas jobs, WhatsApp and Mobile Money.

All five fictional scam advertisements received at least a Suspicious classification from the model. The red-flag rule was also triggered for all five.

However, some of the fictional legitimate advertisements were classified as Suspicious or Likely Fraudulent. This demonstrates why the result should be treated as a warning rather than a final judgement.

These examples were manually written for qualitative testing. They are not part of the held-out test set and should not be interpreted as formal model performance metrics.

### Figures

The `figures/` folder contains visualisations from our analysis, including confusion matrices, precision-recall curves and exploratory data analysis.

## 5. Responsible use

A system that detects fraudulent job advertisements can also make mistakes. Both types of error matter.

- **False negatives:** A fraudulent advertisement may be classified as legitimate-looking, giving a job seeker a false sense of security.
- **False positives:** A genuine employer's advertisement may be incorrectly flagged, potentially discouraging applicants.

### Dataset limitations and possible bias

The dataset mainly contains English-language advertisements, largely from the United States and from an older period. It does not adequately represent Ugandan or wider East African recruitment practices.

Scam techniques and recruitment language can differ between countries. For example, local scams may involve Mobile Money payments, WhatsApp communication or overseas recruitment agents. These patterns may not be well represented in the training data.

The analysis also showed an association between missing company profiles and classification errors. This is important because smaller or informal employers may not always provide extensive company information.

For these reasons, the application should not be used to accuse an employer of fraud or to make an employment decision without further verification.

**The intended purpose is to help users recognise possible warning signs and investigate further.** The application does not store the job advertisement text submitted by the user.

## 6. How to run the project

### Retraining the model

The model can be retrained using the Google Colab notebook.

1. Open `notebooks/fake_job_detection.ipynb` in Google Colab.
2. Select a GPU runtime, preferably T4.
3. Upload the `fake_job_postings.csv` dataset.
4. Add a Colab secret named `HF_TOKEN`, containing a Hugging Face write-access token.
5. Run the notebook cells.

### Running the application locally

First, clone the repository:

```bash
git clone https://github.com/RaidahAhmed/CAPSTONE-PROJECT-DS.git
cd YOUR-REPOSITORY
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Set `HF_MODEL_ID` in `app.py` to the group's Hugging Face model repository, then start the application:

```bash
streamlit run app.py
```

## 7. Limitations and future improvements

Although the project demonstrates how NLP can assist in identifying suspicious job advertisements, there are several areas that could be improved.

1. **Limited local representation:** The training data does not adequately represent Ugandan and East African recruitment scams. Future work could involve collecting and labelling local job advertisements.

2. **Class imbalance:** Fraudulent advertisements make up a small proportion of the original dataset. More labelled fraud examples and further validation could improve reliability.

3. **Input length:** The model processes a maximum of 256 tokens, meaning some information in longer advertisements may not be considered. Future versions could process longer text or analyse advertisements in chunks.

4. **Language limitations:** The model was trained on English-language data. A multilingual model could help support advertisements containing Luganda, Swahili or mixed-language text.

5. **Simple red-flag rules:** Keyword-based rules may miss scams that use different wording and may also flag legitimate advertisements. These rules could be improved using locally collected data.

6. **Score interpretation:** The model's fraud score should not automatically be treated as a calibrated probability. Probability calibration could be explored in future work.

## 8. Contributions

The project was completed collaboratively. The contributions below should be updated to reflect the work each member actually carried out.

- **Nawe Abaasa:** Data preparation and cleaning, exploratory data analysis (EDA), development of the TF-IDF and Logistic Regression baseline model, and DistilBERT model training.
- **Ntale Raidah:** Model comparison and evaluation, threshold selection, Streamlit application development, saving and uploading the trained model to Hugging Face Hub, and deployment of the application.
- **Both members:** Problem definition, project planning, discussion of results, error analysis, sanity on local style jobs, responsible-use considerations and video presentation.

## 9. Sources and acknowledgements

- **Dataset:** Employment Scam Aegean Dataset (EMSCAD), University of the Aegean, distributed through Kaggle.
- **Pre-trained model:** `distilbert-base-uncased`, introduced by Sanh et al. (2019).
- **Libraries and tools:** Python, pandas, scikit-learn, PyTorch, Hugging Face Transformers, Hugging Face Datasets, Hugging Face Hub, Streamlit, matplotlib and wordcloud.

**AI assistance:** We used AI tools to assist with understanding errors and improving documentation. All code was reviewed, tested and adapted by the group."
