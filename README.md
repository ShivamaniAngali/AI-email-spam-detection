AI Email Spam Detection

A machine learning project built with Python that classifies emails as Spam or Ham (Not Spam) using Natural Language Processing (NLP) techniques, complete with model evaluation metrics and Gmail integration.

Features

• Automated Model Training: Compares multiple classification algorithms (model_comparison.csv) to select and save the highest-performing model (best_model.txt).
• Real-Time Prediction App: Includes an interactive interface (app.py) to test and classify email text on the fly.
• Gmail Integration: Supports connecting directly to a Gmail inbox to scan incoming messages (see GMAIL_SETUP.md).

Project Structure

• train_model.py – Preprocesses the dataset (spam.csv), trains classification models, evaluates accuracy, and exports the best model.
• app.py – Runs the web application or API for real-time spam detection.
• spam.csv – Labeled dataset of spam and legitimate messages used for training.
• spam_model.pkl & vectorizer.pkl – Serialized machine learning model and text vectorizer ready for inference.
• model_comparison.csv & model_comparison.png – Performance metrics and visual comparison of tested algorithms.
• GMAIL_SETUP.md – Step-by-step guide for configuring Gmail API credentials.

Getting Started


1. Clone the Repository

bash
git clone https://github.com/ShivamaniAngali/AI-email-spam-detection.git
cd AI-email-spam-detection
Use code with caution.

2. Install Dependencies

bash
pip install -r requirements.txt
Use code with caution.

3. Train the Model (Optional)

If you want to retrain the model from scratch using spam.csv:
bash
python train_model.py
Use code with caution.

4. Run the Application

bash
python app.py
Use code with caution.
(Note: If app.py uses Streamlit, run streamlit run app.py instead.)

Gmail Integration

To connect this classifier to your Gmail account, follow the instructions provided in GMAIL_SETUP.md.
