# UPI Fraud Detection System 🔒

A machine learning-powered Streamlit application for detecting fraudulent UPI (Unified Payments Interface) transactions in real-time.

## 📋 Table of Contents
- [Features](#features)
- [Requirements](#requirements)
- [Installation Steps](#installation-steps)
- [Usage Guide](#usage-guide)
- [File Structure](#file-structure)
- [Model Information](#model-information)
- [Screenshots](#screenshots)
- [Troubleshooting](#troubleshooting)

## ✨ Features

- **Single Transaction Prediction**: Analyze individual transactions with detailed probability scores
- **Batch Prediction**: Upload CSV files to analyze multiple transactions at once
- **High Accuracy**: 99.83% accuracy using Random Forest Classifier
- **User-Friendly Interface**: Clean, intuitive Streamlit interface
- **Real-time Results**: Instant fraud detection with probability breakdown
- **Export Results**: Download batch prediction results as CSV

## 🔧 Requirements

- Python 3.7 or higher
- Required Python packages:
  - streamlit
  - pandas
  - numpy
  - scikit-learn
  - pickle (included in Python standard library)

## 📥 Installation Steps

### Step 1: Install Python
Make sure you have Python 3.7+ installed. Check your version:
```bash
python --version
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Required Packages
```bash
pip install streamlit pandas numpy scikit-learn
```

Or install from requirements file:
```bash
pip install -r requirements.txt
```

### Step 4: Prepare Your Data
Place your `upi_transactions_2024.csv` file in the same directory as the scripts.

**Data Format**: Your CSV should have the following columns:
- transaction id
- timestamp
- transaction type
- merchant_category
- amount (INR)
- transaction_status
- sender_age_group
- receiver_age_group
- sender_state
- sender_bank
- receiver_bank
- device_type
- network_type
- fraud_flag
- hour_of_day
- day_of_week
- is_weekend

### Step 5: Train the Model
```bash
python train_model.py
```

This will:
- Load and preprocess your data
- Train the Random Forest model
- Save the trained model as `fraud_detection_model.pkl`
- Display model performance metrics

Expected output:
```
============================================================
UPI FRAUD DETECTION MODEL TRAINING
============================================================

[1/6] Loading dataset...
✓ Dataset loaded: 250000 transactions, 17 features

[2/6] Cleaning data...
✓ Removed 0 rows with missing values

[3/6] Engineering features...
✓ Encoded 11 categorical features

[4/6] Splitting data into train and test sets...
✓ Training set: 200000 samples
✓ Test set: 50000 samples

[5/6] Training Random Forest model...
✓ Model training completed

[6/6] Evaluating model performance...

============================================================
MODEL PERFORMANCE
============================================================
Accuracy: 0.9983 (99.83%)
...
============================================================
TRAINING COMPLETED SUCCESSFULLY!
============================================================
```

### Step 6: Run the Streamlit App
```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## 📖 Usage Guide

### Single Transaction Prediction

1. Navigate to **"🔍 Single Prediction"** from the sidebar
2. Fill in all transaction details:
   - Transaction type (P2P/P2M)
   - Merchant category
   - Amount in INR
   - Transaction status
   - Sender and receiver information
   - Device and network details
   - Time information
3. Click **"🔍 Predict"** button
4. View the results:
   - Fraud/Normal classification
   - Probability percentages
   - Detailed breakdown

### Batch Prediction

1. Navigate to **"📊 Batch Prediction"** from the sidebar
2. Click **"Choose a CSV file"** and upload your transaction data
3. Preview the uploaded data
4. Click **"🔍 Analyze All Transactions"**
5. View summary statistics:
   - Total transactions
   - Number of fraudulent transactions
   - Number of normal transactions
6. Review detailed results for each transaction
7. Download results using **"📥 Download Results as CSV"**

### Sample CSV Format for Batch Prediction

```csv
transaction type,merchant_category,amount (INR),transaction_status,sender_age_group,receiver_age_group,sender_state,sender_bank,receiver_bank,device_type,network_type,hour_of_day,day_of_week,is_weekend
P2P,Shopping,1000,SUCCESS,26-35,18-25,Delhi,HDFC,ICICI,Android,4G,14,Monday,0
P2M,Grocery,500,SUCCESS,36-45,26-35,Maharashtra,SBI,Axis,iOS,WiFi,10,Tuesday,0
```

## 📁 File Structure

```
upi-fraud-detection/
│
├── train_model.py              # Model training script
├── app.py                      # Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── upi_transactions_2024.csv   # Your training data (you provide)
└── fraud_detection_model.pkl   # Trained model (generated after training)
```

## 🤖 Model Information

### Algorithm
**Random Forest Classifier** with the following configuration:
- Number of estimators: 100
- Random state: 42
- Multi-threading enabled

### Features Used (14 total)
1. transaction type
2. merchant_category
3. amount (INR)
4. transaction_status
5. sender_age_group
6. receiver_age_group
7. sender_state
8. sender_bank
9. receiver_bank
10. device_type
11. network_type
12. hour_of_day
13. day_of_week
14. is_weekend

### Performance Metrics
- **Accuracy**: 99.83%
- **Training Data**: 250,000+ transactions
- **Test Split**: 80-20 train-test split
- **Stratification**: Balanced classes in train/test sets

### Preprocessing Steps
1. **Label Encoding**: Categorical variables converted to numerical
2. **Standard Scaling**: Features normalized using StandardScaler
3. **Feature Engineering**: Time-based features extracted from timestamps

## 🎨 Screenshots

### Home Page
The home page provides an overview of the system, model accuracy, and usage instructions.

### Single Prediction
Interactive form to analyze individual transactions with real-time fraud detection.

### Batch Prediction
Upload CSV files and analyze multiple transactions simultaneously with downloadable results.

## 🐛 Troubleshooting

### Issue: "Model file not found"
**Solution**: Make sure you've run `python train_model.py` first to generate the model file.

### Issue: "Module not found" errors
**Solution**: Install all required packages:
```bash
pip install streamlit pandas numpy scikit-learn
```

### Issue: CSV upload fails
**Solution**: Ensure your CSV has all required columns with exact names (case-sensitive).

### Issue: App won't start
**Solution**: 
1. Check if port 8501 is already in use
2. Try running on a different port:
   ```bash
   streamlit run app.py --server.port 8502
   ```

### Issue: Prediction errors with batch upload
**Solution**: 
1. Verify CSV format matches the sample format
2. Check for missing values in required columns
3. Ensure categorical values match the training data categories

## 🔄 Updating the Model

To retrain the model with new data:

1. Replace `upi_transactions_2024.csv` with your updated dataset
2. Run the training script again:
   ```bash
   python train_model.py
   ```
3. Restart the Streamlit app

## 📊 Feature Categories

### Transaction Types
- P2P (Person to Person)
- P2M (Person to Merchant)

### Merchant Categories
Entertainment, Grocery, Fuel, Shopping, Healthcare, Education, Utilities, Food, Travel, Other

### Age Groups
18-25, 26-35, 36-45, 46-60, 60+

### Transaction Status
SUCCESS, FAILED, PENDING

### Supported Banks
SBI, ICICI, HDFC, Axis, PNB, Yes Bank, Kotak, BOB

### Device Types
Android, iOS, Web

### Network Types
4G, 5G, WiFi, 3G

## 🔐 Security Notes

- All predictions are made locally on your machine
- No transaction data is stored or transmitted externally
- The model file contains only the trained weights, not the original data
- For production use, implement additional security measures

## 📝 License

This project is for educational and demonstration purposes.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements.

## 📧 Support

For issues or questions, please create an issue in the repository.

---

**Note**: This is a demonstration application. For production deployment, additional measures such as:
- API rate limiting
- Authentication and authorization
- Logging and monitoring
- Regular model retraining
- Advanced security measures

should be implemented.
