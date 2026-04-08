"""
Minimal UPI Fraud Detection App
Clean, modern interface with comprehensive fraud analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Fraud Detection",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Minimal, modern CSS
st.markdown("""
    <style>
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Clean, minimal design */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    
    /* Header styling */
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
        background: linear-gradient(120deg, #2563eb, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .subtitle {
        text-align: center;
        color: #64748b;
        margin-bottom: 2rem;
        font-size: 1.1rem;
    }

    /* 3-column group headers */
    .col-group-header {
        font-size: 0.95rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #fff;
        text-align: center;
        padding: 0.55rem 0.5rem;
        border-radius: 10px 10px 0 0;
        margin-bottom: 0px;
    }
    .col-group-header.transaction { background: linear-gradient(135deg, #3b82f6, #2563eb); }
    .col-group-header.sender       { background: linear-gradient(135deg, #8b5cf6, #7c3aed); }
    .col-group-header.receiver     { background: linear-gradient(135deg, #06b6d4, #0891b2); }

    .col-group-body {
        border: 1px solid #e2e8f0;
        border-top: none;
        border-radius: 0 0 12px 12px;
        padding: 1rem 0.85rem 0.6rem;
        background: #f8fafc;
        margin-bottom: 1.2rem;
    }

    /* Card styling */
    .info-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: #0f172a;
    }
    
    /* Result boxes */
    .result-box {
        padding: 2rem;
        border-radius: 16px;
        margin: 2rem 0;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .fraud-detected {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border: 2px solid #ef4444;
    }
    
    .suspicious {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border: 2px solid #f59e0b;
    }
    
    .normal {
        background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
        border: 2px solid #22c55e;
    }
    
    .result-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .result-subtitle {
        font-size: 1.1rem;
        opacity: 0.8;
    }
    
    /* Risk badges — fixed spacing */
    .risk-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-top: 0.75rem;
        padding: 0.25rem 0;
    }
    
    .risk-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.45rem 0.85rem;
        border-radius: 8px;
        font-size: 0.88rem;
        font-weight: 600;
        white-space: nowrap;
        line-height: 1.4;
    }
    
    .risk-critical {
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }
    
    .risk-high {
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
    }
    
    .risk-medium {
        background: #dbeafe;
        color: #1e40af;
        border: 1px solid #bfdbfe;
    }
    
    .risk-low {
        background: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
    }
    
    /* Metrics */
    .metric-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
        margin: 1.5rem 0;
    }
    
    .metric-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1e293b;
    }
    
    .metric-label {
        font-size: 0.875rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
    
    /* Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(59, 130, 246, 0.3);
    }
    
    /* Input spacing */
    .stSelectbox, .stNumberInput, .stSlider {
        margin-bottom: 0.55rem;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1e293b;
        margin-top: 2rem;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
    }
    
    /* Progress bar for risk score */
    .risk-progress {
        width: 100%;
        height: 12px;
        background: #e2e8f0;
        border-radius: 6px;
        overflow: hidden;
        margin: 0.75rem 0 1.5rem;
    }
    
    .risk-progress-bar {
        height: 100%;
        transition: width 0.3s ease;
        border-radius: 6px;
    }
    
    /* Hide Streamlit elements */
    div[data-testid="stToolbar"] {
        display: none;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants — single source of truth used by both feature engineering & UI
# ---------------------------------------------------------------------------
NORTH_INDIAN_STATES = ['Delhi', 'Uttar Pradesh', 'Rajasthan', 'Haryana',
                       'Punjab', 'Madhya Pradesh', 'Bihar', 'Uttarakhand',
                       'Himachal Pradesh', 'Jammu & Kashmir', 'Chhattisgarh']

LESS_POPULAR_BANKS = ['PNB', 'Yes Bank', 'BOB']   # receiver-bank risk list

# Category-specific amount ceilings: (suspicious_above, critical_above)
# Based on real-world typical spend per category in India
CATEGORY_AMOUNT_CAPS = {
    'Fuel':          ( 5000,  10000),  # one tank fill ₹500–5k
    'Grocery':       ( 5000,  10000),  # daily grocery ₹200–5k
    'Food':          ( 2000,   5000),  # meals ₹100–2k
    'Utilities':     (10000,  20000),  # monthly bills ₹500–10k
    'Healthcare':    (20000,  50000),  # doctor/hospital ₹500–20k
    'Education':     (30000,  50000),  # fees/books ₹1k–30k
    'Entertainment': (10000,  30000),  # movies/games ₹500–10k
    'Shopping':      (20000,  50000),  # online purchases ₹500–20k
    'Travel':        (30000,  60000),  # flights/hotels ₹2k–30k
    'Other':         (10000,  25000),  # misc ₹500–10k
}

# P2P is person-to-person (splits, repayments) — normally small amounts
P2P_SUSPICIOUS_ABOVE = 30000
P2P_CRITICAL_ABOVE   = 50000

ALL_STATES = [
    'Delhi', 'Maharashtra', 'Karnataka', 'Tamil Nadu', 'Uttar Pradesh',
    'Gujarat', 'West Bengal', 'Rajasthan', 'Telangana', 'Kerala',
    'Haryana', 'Punjab', 'Madhya Pradesh', 'Bihar', 'Uttarakhand',
    'Himachal Pradesh', 'Jammu & Kashmir', 'Chhattisgarh',
    'Andhra Pradesh', 'Odisha'
]

ALL_BANKS = ['SBI', 'ICICI', 'HDFC', 'Axis', 'PNB', 'Yes Bank', 'Kotak', 'BOB']


@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        with open('fraud_detection_model.pkl', 'rb') as f:
            artifacts = pickle.load(f)
        return artifacts
    except FileNotFoundError:
        st.error("⚠️ Model not found! Please run: `python train_model_final.py`")
        st.stop()


def calculate_all_features(row):
    """
    Calculate all engineered features.
    NEW conditions (sender_age 60+, north-indian state, less-popular receiver bank,
    web+3G/WiFi, late/early hours) are added to comprehensive_risk_score so they
    genuinely shift the model's output probability.
    """
    features = {}

    # ── Amount features ──────────────────────────────────────────────────
    amount = row['amount (INR)']
    features['amount_log'] = np.log1p(amount)
    features['is_high_amount']      = 1 if amount > 50000 else 0
    features['is_very_high_amount'] = 1 if amount > 80000 else 0
    features['is_extreme_amount']   = 1 if amount > 90000 else 0

    if amount <= 5000:
        features['amount_risk_level'] = 0
    elif amount <= 20000:
        features['amount_risk_level'] = 1
    elif amount <= 50000:
        features['amount_risk_level'] = 2
    elif amount <= 80000:
        features['amount_risk_level'] = 3
    else:
        features['amount_risk_level'] = 4

    # ── Time features ────────────────────────────────────────────────────
    hour = row['hour_of_day']
    features['is_night']           = 1 if hour >= 22 or hour <= 6 else 0
    features['is_late_night']      = 1 if hour >= 23 or hour <= 4 else 0
    features['is_early_morning']   = 1 if 0 <= hour <= 5 else 0
    features['is_deep_night']      = 1 if 1 <= hour <= 4 else 0
    features['is_business_hours']  = 1 if 9 <= hour <= 17 else 0

    if 1 <= hour <= 4:
        features['time_risk_score'] = 4
    elif hour == 0 or hour == 5 or hour >= 23:
        features['time_risk_score'] = 3
    elif 6 <= hour <= 7 or hour == 22:
        features['time_risk_score'] = 2
    elif hour == 21:
        features['time_risk_score'] = 1
    else:
        features['time_risk_score'] = 0

    # ── Age features ─────────────────────────────────────────────────────
    sender_age   = row['sender_age_group']
    receiver_age = row['receiver_age_group']
    age_map = {'18-25': 0, '26-35': 1, '36-45': 2, '46-60': 3, '60+': 4}

    if (sender_age == '18-25' and receiver_age == '60+') or \
       (sender_age == '60+' and receiver_age == '18-25'):
        features['age_mismatch_risk'] = 4
    elif (sender_age == '18-25' and receiver_age == '46-60') or \
         (sender_age == '60+' and receiver_age == '26-35'):
        features['age_mismatch_risk'] = 3
    elif abs(age_map.get(sender_age, 2) - age_map.get(receiver_age, 2)) >= 2:
        features['age_mismatch_risk'] = 2
    elif sender_age == receiver_age:
        features['age_mismatch_risk'] = 0
    else:
        features['age_mismatch_risk'] = 1

    features['is_elder_involved'] = 1 if '60+' in [sender_age, receiver_age] else 0
    features['is_young_sender']   = 1 if sender_age == '18-25' else 0

    # ── Device & Network features ────────────────────────────────────────
    device  = row['device_type']
    network = row['network_type']

    features['is_web_device'] = 1 if device == 'Web' else 0
    features['is_ios']        = 1 if device == 'iOS' else 0
    features['is_android']    = 1 if device == 'Android' else 0
    features['is_3g']         = 1 if network == '3G' else 0
    features['is_wifi']       = 1 if network == 'WiFi' else 0
    features['is_5g']         = 1 if network == '5G' else 0

    if device == 'Web' and network == '3G':
        features['device_network_risk'] = 3
    elif device == 'Web' and network == 'WiFi':
        features['device_network_risk'] = 2
    elif device == 'Web':
        features['device_network_risk'] = 1
    else:
        features['device_network_risk'] = 0

    # ── Transaction status ───────────────────────────────────────────────
    status = row['transaction_status']
    features['is_failed']  = 1 if status == 'FAILED' else 0
    features['is_pending'] = 1 if status == 'PENDING' else 0
    features['is_success'] = 1 if status == 'SUCCESS' else 0

    # ── Category features ────────────────────────────────────────────────
    category = row['merchant_category']
    high_risk_cats   = ['Entertainment', 'Shopping', 'Travel']
    medium_risk_cats = ['Food', 'Other']

    features['is_high_risk_category']   = 1 if category in high_risk_cats else 0
    features['is_medium_risk_category'] = 1 if category in medium_risk_cats else 0

    if category in high_risk_cats:
        features['category_risk_score'] = 3
    elif category in medium_risk_cats:
        features['category_risk_score'] = 2
    elif category in ['Healthcare', 'Education']:
        features['category_risk_score'] = 1
    else:
        features['category_risk_score'] = 0

    # ── Combined pattern flags (original) ────────────────────────────────
    features['night_high_amount']   = features['is_night'] * features['is_high_amount']
    features['elder_high_amount']   = features['is_elder_involved'] * features['is_high_amount']
    features['web_night']           = features['is_web_device'] * features['is_night']
    features['failed_high_amount']  = features['is_failed'] * features['is_high_amount']

    # ── NEW risk additions (boosted into comprehensive_risk_score) ───────
    # These are computed here so show_risk_factors can read them, AND they
    # are added to comprehensive_risk_score which IS a model feature.

    # 1. Sender is 60+ (elder as sender — higher exploitation risk)
    new_sender_elder_bonus = 2.5 if sender_age == '60+' else 0.0

    # Grab remaining row fields once — used by bonuses 2, 3, 6, 7, 8
    sender_state      = row.get('sender_state', '')
    receiver_bank     = row.get('receiver_bank', '')
    transaction_type  = row.get('transaction type', '')
    sender_bank_val   = row.get('sender_bank', '')

    # 2. Sender state is a North-Indian state
    new_north_state_bonus = 1.5 if sender_state in NORTH_INDIAN_STATES else 0.0

    # 3. Receiver bank is a less-popular bank
    new_less_pop_bank_bonus = 2.0 if receiver_bank in LESS_POPULAR_BANKS else 0.0

    # 4. Web + (3G or WiFi) — strengthen the existing device_network_risk contribution
    new_web_3g_wifi_bonus = 2.5 if (device == 'Web' and network in ['3G', 'WiFi']) else 0.0

    # 5. Late hours (22-23) or Early morning (0-5) — already captured partially
    #    by time_risk_score but we add an extra bump so it clearly shifts output
    new_late_early_bonus = 0.0
    if hour >= 22 or (0 <= hour <= 5):
        new_late_early_bonus = 2.0   # extra on top of time_risk_score

    # 6. Category vs Amount mismatch — amount way above normal for the category
    new_cat_amount_bonus = 0.0
    if category in CATEGORY_AMOUNT_CAPS:
        suspicious_ceil, critical_ceil = CATEGORY_AMOUNT_CAPS[category]
        if amount > critical_ceil:
            new_cat_amount_bonus = 3.5   # clearly abnormal for this category
        elif amount > suspicious_ceil:
            new_cat_amount_bonus = 2.0   # above typical but not extreme

    # 7. P2P with high amount — P2P is splits/repayments, normally small
    new_p2p_bonus = 0.0
    if transaction_type == 'P2P':
        if amount > P2P_CRITICAL_ABOVE:
            new_p2p_bonus = 3.5
        elif amount > P2P_SUSPICIOUS_ABOVE:
            new_p2p_bonus = 2.0

    # 8. Cross-bank to a less-popular receiver bank — routing pattern
    new_cross_bank_bonus = 0.0
    if sender_bank_val != receiver_bank and receiver_bank in LESS_POPULAR_BANKS:
        new_cross_bank_bonus = 1.5   # stacks on top of the standalone less-popular bonus

    # 9. Weekend + high amount — weekends see higher fraud for big txns
    is_weekend_val = row.get('is_weekend', 0)
    new_weekend_bonus = 0.0
    if is_weekend_val == 1:
        if amount > 80000:
            new_weekend_bonus = 3.0
        elif amount > 50000:
            new_weekend_bonus = 2.0

    # 10. P2M + failed or pending — merchant txn that failed/pending with high amount
    #     suggests retry-probing or compromised account
    new_p2m_status_bonus = 0.0
    if transaction_type == 'P2M':
        if status == 'FAILED' and amount > 20000:
            new_p2m_status_bonus = 2.5
        elif status == 'PENDING' and amount > 30000:
            new_p2m_status_bonus = 2.0

    # 11. Young sender (18-25) + P2P + high amount — compromised young account pattern
    new_young_p2p_bonus = 0.0
    if sender_age == '18-25' and transaction_type == 'P2P':
        if amount > 50000:
            new_young_p2p_bonus = 3.0
        elif amount > 30000:
            new_young_p2p_bonus = 2.0

    # 12. Elder sender (60+) + high amount — graduated exploitation bonus
    #     (stacks on top of the flat elder bonus #1)
    new_elder_amt_bonus = 0.0
    if sender_age == '60+':
        if amount > 80000:
            new_elder_amt_bonus = 3.0
        elif amount > 50000:
            new_elder_amt_bonus = 2.0

    # Store individual bonuses so risk-factor display can read them
    features['_bonus_sender_elder']    = new_sender_elder_bonus
    features['_bonus_north_state']     = new_north_state_bonus
    features['_bonus_less_pop_bank']   = new_less_pop_bank_bonus
    features['_bonus_web_3g_wifi']     = new_web_3g_wifi_bonus
    features['_bonus_late_early']      = new_late_early_bonus
    features['_bonus_cat_amount']      = new_cat_amount_bonus
    features['_bonus_p2p']             = new_p2p_bonus
    features['_bonus_cross_bank']      = new_cross_bank_bonus
    features['_bonus_weekend']         = new_weekend_bonus
    features['_bonus_p2m_status']      = new_p2m_status_bonus
    features['_bonus_young_p2p']       = new_young_p2p_bonus
    features['_bonus_elder_amt']       = new_elder_amt_bonus

    # ── Comprehensive risk score (fed to model) ─────────────────────────
    features['comprehensive_risk_score'] = (
        features['amount_risk_level']     * 3    +
        features['time_risk_score']       * 2.5  +
        features['age_mismatch_risk']     * 2    +
        features['device_network_risk']   * 1.5  +
        features['category_risk_score']   * 1    +
        features['is_failed']             * 3    +
        features['is_pending']            * 2    +
        features['night_high_amount']     * 2    +
        features['elder_high_amount']     * 2    +
        features['web_night']             * 1.5  +
        # ── NEW bonuses ──
        new_sender_elder_bonus   +
        new_north_state_bonus    +
        new_less_pop_bank_bonus  +
        new_web_3g_wifi_bonus    +
        new_late_early_bonus     +
        new_cat_amount_bonus     +
        new_p2p_bonus            +
        new_cross_bank_bonus     +
        new_weekend_bonus        +
        new_p2m_status_bonus     +
        new_young_p2p_bonus      +
        new_elder_amt_bonus
    )

    return features


def predict_fraud(input_data, artifacts):
    """Make fraud prediction"""
    model            = artifacts['model']
    scaler           = artifacts['scaler']
    label_encoders   = artifacts['label_encoders']
    base_features    = artifacts['base_features']
    eng_features_list = artifacts['engineered_features']

    data = input_data.copy()

    # Calculate engineered features (including new bonus columns)
    all_eng = {}
    for idx, row in data.iterrows():
        all_eng = calculate_all_features(row)
        for key, value in all_eng.items():
            data.at[idx, key] = value

    # Encode categorical columns
    for col in artifacts['categorical_cols']:
        if col in data.columns:
            le = label_encoders[col]
            try:
                data[col] = le.transform(data[col])
            except ValueError:
                data[col] = 0   # unseen category → 0

    # Build feature matrix using only the columns the model expects
    model_features = base_features + eng_features_list
    for f in model_features:
        if f not in data.columns:
            data[f] = 0

    model_input = data[model_features].copy()

    # Scale and predict
    scaled = scaler.transform(model_input)
    prediction  = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0]
    risk_score  = model_input.iloc[0]['comprehensive_risk_score']

    # Return the full engineered dataframe (with _bonus_ cols) for risk display
    return prediction, probability, risk_score, data


def show_risk_factors(input_data, eng_data):
    """Display risk factors with correct spacing and all new conditions."""
    st.markdown(
        '<div class="section-header">🔍 Risk Factor Analysis</div>',
        unsafe_allow_html=True
    )

    risk_factors = []   # list of (level_str, label_str)

    # ── Amount ───────────────────────────────────────────────────────────
    amount = input_data['amount (INR)'].iloc[0]
    if amount > 90000:
        risk_factors.append(('CRITICAL', f'💰 Extreme Amount: ₹{amount:,}'))
    elif amount > 80000:
        risk_factors.append(('HIGH',     f'💰 Very High Amount: ₹{amount:,}'))
    elif amount > 50000:
        risk_factors.append(('MEDIUM',   f'💰 High Amount: ₹{amount:,}'))

    # ── Time (late hours 22-23 & early morning 0-5) ─────────────────────
    hour = input_data['hour_of_day'].iloc[0]
    if 1 <= hour <= 4:
        risk_factors.append(('CRITICAL', f'🌙 Deep Night Transaction ({hour}:00)'))
    elif hour == 0 or hour == 5 or hour >= 23:
        risk_factors.append(('HIGH',     f'🌙 Late Night Transaction ({hour}:00)'))
    elif hour == 22:
        risk_factors.append(('HIGH',     f'🌙 Late Hour Transaction ({hour}:00)'))
    elif 6 <= hour <= 6:
        risk_factors.append(('MEDIUM',   f'🌙 Early Morning Transaction ({hour}:00)'))

    # ── Age mismatch (original) ──────────────────────────────────────────
    sender_age   = input_data['sender_age_group'].iloc[0]
    receiver_age = input_data['receiver_age_group'].iloc[0]

    if (sender_age == '18-25' and receiver_age == '60+') or \
       (sender_age == '60+' and receiver_age == '18-25'):
        risk_factors.append(('CRITICAL', f'👥 Extreme Age-Gap Transfer ({sender_age} → {receiver_age})'))
    elif eng_data['age_mismatch_risk'].iloc[0] >= 3:
        risk_factors.append(('HIGH',     f'👥 Age Mismatch ({sender_age} → {receiver_age})'))
    elif eng_data['age_mismatch_risk'].iloc[0] >= 2:
        risk_factors.append(('MEDIUM',   f'👥 Age Gap ({sender_age} → {receiver_age})'))

    # ── NEW: Sender is 60+ (elder sender risk) ──────────────────────────
    if sender_age == '60+':
        risk_factors.append(('HIGH', '👤 Elder Sender (60+) — Higher exploitation risk'))

    # ── NEW: Sender state is North Indian ────────────────────────────────
    sender_state = input_data['sender_state'].iloc[0]
    if sender_state in NORTH_INDIAN_STATES:
        risk_factors.append(('MEDIUM', f'📍 North-Indian Sender State: {sender_state}'))

    # ── NEW: Receiver bank is less popular ───────────────────────────────
    receiver_bank = input_data['receiver_bank'].iloc[0]
    if receiver_bank in LESS_POPULAR_BANKS:
        risk_factors.append(('HIGH', f'🏦 Less-Popular Receiver Bank: {receiver_bank}'))

    # ── Device + Network (original + NEW strengthened) ───────────────────
    device  = input_data['device_type'].iloc[0]
    network = input_data['network_type'].iloc[0]

    if device == 'Web' and network == '3G':
        risk_factors.append(('HIGH',   '💻 Web + 3G — High-risk device/network combo'))
    elif device == 'Web' and network == 'WiFi':
        risk_factors.append(('HIGH',   '💻 Web + WiFi — Elevated device/network risk'))
    elif device == 'Web':
        risk_factors.append(('MEDIUM', '💻 Web Device'))

    if network == '3G' and device != 'Web':
        risk_factors.append(('MEDIUM', '📶 3G Network'))

    # ── Transaction status ───────────────────────────────────────────────
    status = input_data['transaction_status'].iloc[0]
    if status == 'FAILED':
        risk_factors.append(('CRITICAL', '❌ Failed Transaction'))
    elif status == 'PENDING':
        risk_factors.append(('HIGH',     '⏳ Pending Transaction'))

    # ── Merchant category ────────────────────────────────────────────────
    category = input_data['merchant_category'].iloc[0]
    if category in ['Entertainment', 'Shopping', 'Travel']:
        risk_factors.append(('MEDIUM', f'🏪 High-Risk Category: {category}'))

    # ── Category vs Amount mismatch ──────────────────────────────────────
    amount_val = input_data['amount (INR)'].iloc[0]
    if category in CATEGORY_AMOUNT_CAPS:
        suspicious_ceil, critical_ceil = CATEGORY_AMOUNT_CAPS[category]
        if amount_val > critical_ceil:
            risk_factors.append(('CRITICAL', f'⚠️ {category} amount ₹{amount_val:,} far exceeds normal (max ~₹{critical_ceil:,})'))
        elif amount_val > suspicious_ceil:
            risk_factors.append(('HIGH',     f'💸 {category} amount ₹{amount_val:,} above typical (normal up to ~₹{suspicious_ceil:,})'))

    # ── P2P high amount ──────────────────────────────────────────────────
    txn_type = input_data['transaction type'].iloc[0]
    if txn_type == 'P2P':
        if amount_val > P2P_CRITICAL_ABOVE:
            risk_factors.append(('CRITICAL', f'💰 P2P ₹{amount_val:,} — very high for person-to-person'))
        elif amount_val > P2P_SUSPICIOUS_ABOVE:
            risk_factors.append(('HIGH',     f'💰 P2P ₹{amount_val:,} — unusually high for person-to-person'))

    # ── Cross-bank to less-popular receiver ──────────────────────────────
    sender_bank_val  = input_data['sender_bank'].iloc[0]
    receiver_bank_val = input_data['receiver_bank'].iloc[0]
    if sender_bank_val != receiver_bank_val and receiver_bank_val in LESS_POPULAR_BANKS:
        risk_factors.append(('HIGH', f'🔄 Cross-bank routing: {sender_bank_val} → {receiver_bank_val}'))

    # ── Weekend + high amount ────────────────────────────────────────────
    is_weekend_val = input_data['is_weekend'].iloc[0]
    if is_weekend_val == 1:
        if amount_val > 80000:
            risk_factors.append(('CRITICAL', f'📅 Weekend + Extreme Amount ₹{amount_val:,}'))
        elif amount_val > 50000:
            risk_factors.append(('HIGH',     f'📅 Weekend + High Amount ₹{amount_val:,}'))

    # ── P2M + failed/pending with high amount ───────────────────────────
    if txn_type == 'P2M':
        if status == 'FAILED' and amount_val > 20000:
            risk_factors.append(('HIGH', f'🏪 P2M Failed at ₹{amount_val:,} — possible retry probing'))
        elif status == 'PENDING' and amount_val > 30000:
            risk_factors.append(('HIGH', f'🏪 P2M Pending at ₹{amount_val:,} — high-value held txn'))

    # ── Young sender (18-25) + P2P + high amount ────────────────────────
    if sender_age == '18-25' and txn_type == 'P2P':
        if amount_val > 50000:
            risk_factors.append(('CRITICAL', f'👶 Young P2P ₹{amount_val:,} — possible compromised account'))
        elif amount_val > 30000:
            risk_factors.append(('HIGH',     f'👶 Young P2P ₹{amount_val:,} — unusually high for 18-25 sender'))

    # ── Elder sender (60+) + high amount (graduated) ────────────────────
    if sender_age == '60+':
        if amount_val > 80000:
            risk_factors.append(('CRITICAL', f'👴 Elder sending ₹{amount_val:,} — high exploitation risk'))
        elif amount_val > 50000:
            risk_factors.append(('HIGH',     f'👴 Elder sending ₹{amount_val:,} — elevated exploitation risk'))

    # ── Render badges ────────────────────────────────────────────────────
    if risk_factors:
        # Sort: CRITICAL first, then HIGH, MEDIUM, LOW
        order = {'CRITICAL': 0, 'HIGH': 1, 'MEDIUM': 2, 'LOW': 3}
        risk_factors.sort(key=lambda x: order.get(x[0], 4))

        badges_html = '<div class="risk-container">'
        for level, label in risk_factors:
            css_class = {
                'CRITICAL': 'risk-critical',
                'HIGH':     'risk-high',
                'MEDIUM':   'risk-medium',
                'LOW':      'risk-low'
            }.get(level, 'risk-low')
            badges_html += f'<div class="risk-badge {css_class}">{label}</div>'
        badges_html += '</div>'
        st.markdown(badges_html, unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="risk-container">'
            '<div class="risk-badge risk-low">✅ No Risk Factors Detected</div>'
            '</div>',
            unsafe_allow_html=True
        )


def main():
    # ── Header ───────────────────────────────────────────────────────────
    st.markdown('<h1 class="main-title">🛡️ Fraud Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Advanced AI-powered transaction security</p>', unsafe_allow_html=True)

    # Load model
    artifacts = load_model()

    # ── 3-Column Input Form ──────────────────────────────────────────────
    st.markdown('<div class="section-header">📝 Transaction Details</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="small")

    # ── Column 1: Transaction ────────────────────────────────────────────
    with col1:
        st.markdown(
            '<div class="col-group-header transaction">💳 Transaction</div>'
            '<div class="col-group-body">',
            unsafe_allow_html=True
        )
        transaction_type = st.selectbox('Type', ['P2P', 'P2M'], key='txn_type')
        merchant_category = st.selectbox('Category', [
            'Entertainment', 'Grocery', 'Fuel', 'Shopping', 'Healthcare',
            'Education', 'Utilities', 'Food', 'Travel', 'Other'
        ], key='txn_cat')
        amount = st.number_input('Amount (₹)', min_value=1, max_value=100000,
                                 value=1000, step=100, key='txn_amt')
        transaction_status = st.selectbox('Status', ['SUCCESS', 'FAILED', 'PENDING'],
                                          key='txn_status')
        hour_of_day = st.slider('Hour', 0, 23, 12, key='txn_hour')
        day_of_week = st.selectbox('Day', [
            'Monday', 'Tuesday', 'Wednesday', 'Thursday',
            'Friday', 'Saturday', 'Sunday'
        ], key='txn_day')
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Column 2: Sender ─────────────────────────────────────────────────
    with col2:
        st.markdown(
            '<div class="col-group-header sender">👤 Sender</div>'
            '<div class="col-group-body">',
            unsafe_allow_html=True
        )
        sender_age_group = st.selectbox('Age Group', ['18-25', '26-35', '36-45', '46-60', '60+'],
                                        key='snd_age')
        sender_state = st.selectbox('State', ALL_STATES, key='snd_state')
        sender_bank  = st.selectbox('Bank', ALL_BANKS, key='snd_bank')
        device_type  = st.selectbox('Device', ['Android', 'iOS', 'Web'], key='snd_device')
        network_type = st.selectbox('Network', ['4G', '5G', 'WiFi', '3G'], key='snd_network')
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Column 3: Receiver ───────────────────────────────────────────────
    with col3:
        st.markdown(
            '<div class="col-group-header receiver">🎯 Receiver</div>'
            '<div class="col-group-body">',
            unsafe_allow_html=True
        )
        receiver_age_group = st.selectbox('Age Group', ['18-25', '26-35', '36-45', '46-60', '60+'],
                                          key='rcv_age')
        receiver_bank = st.selectbox('Bank', ALL_BANKS, key='rcv_bank')
        # spacer so columns feel balanced
        st.markdown('<br>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    is_weekend = 1 if day_of_week in ['Saturday', 'Sunday'] else 0

    # ── Analyze button ───────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button('🔍 Analyze Transaction'):
        # Build input DataFrame
        input_data = pd.DataFrame({
            'transaction type':   [transaction_type],
            'merchant_category':  [merchant_category],
            'amount (INR)':       [amount],
            'transaction_status': [transaction_status],
            'sender_age_group':   [sender_age_group],
            'receiver_age_group': [receiver_age_group],
            'sender_state':       [sender_state],
            'sender_bank':        [sender_bank],
            'receiver_bank':      [receiver_bank],
            'device_type':        [device_type],
            'network_type':       [network_type],
            'hour_of_day':        [hour_of_day],
            'day_of_week':        [day_of_week],
            'is_weekend':         [is_weekend]
        })

        with st.spinner('Analyzing...'):
            prediction, probability, risk_score, eng_data = predict_fraud(input_data, artifacts)

        fraud_prob  = probability[1]
        normal_prob = probability[0]

        # ── Result box ───────────────────────────────────────────────────
        if fraud_prob >= 0.5:
            st.markdown(f'''
            <div class="result-box fraud-detected">
                <div class="result-title">⚠️ FRAUD DETECTED</div>
                <div class="result-subtitle">High fraud probability: {fraud_prob*100:.1f}%</div>
            </div>''', unsafe_allow_html=True)
        elif fraud_prob >= 0.3:
            st.markdown(f'''
            <div class="result-box suspicious">
                <div class="result-title">⚠️ SUSPICIOUS</div>
                <div class="result-subtitle">Moderate fraud risk: {fraud_prob*100:.1f}%</div>
            </div>''', unsafe_allow_html=True)
        else:
            st.markdown(f'''
            <div class="result-box normal">
                <div class="result-title">✅ NORMAL</div>
                <div class="result-subtitle">Transaction appears legitimate: {normal_prob*100:.1f}%</div>
            </div>''', unsafe_allow_html=True)

        # ── Metric cards ──────────────────────────────────────────────────
        risk_level = ("Critical" if risk_score > 20 else
                      "High"     if risk_score > 15 else
                      "Medium"   if risk_score > 10 else "Low")

        st.markdown(f'''
        <div class="metric-row">
            <div class="metric-card">
                <div class="metric-value">{normal_prob*100:.1f}%</div>
                <div class="metric-label">Normal Probability</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{fraud_prob*100:.1f}%</div>
                <div class="metric-label">Fraud Probability</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{risk_score:.1f}</div>
                <div class="metric-label">Risk Score ({risk_level})</div>
            </div>
        </div>''', unsafe_allow_html=True)

        # ── Risk progress bar ─────────────────────────────────────────────
        max_risk     = 55   # accommodates all bonus patterns
        risk_percent = min((risk_score / max_risk) * 100, 100)
        color = '#ef4444' if risk_percent > 66 else '#f59e0b' if risk_percent > 33 else '#22c55e'

        st.markdown(f'''
        <div class="risk-progress">
            <div class="risk-progress-bar" style="width:{risk_percent}%; background:{color};"></div>
        </div>''', unsafe_allow_html=True)

        # ── Risk factor badges ────────────────────────────────────────────
        show_risk_factors(input_data, eng_data)

        # ── Transaction summary cards ─────────────────────────────────────
        st.markdown('<div class="section-header">📊 Transaction Summary</div>', unsafe_allow_html=True)

        s1, s2 = st.columns(2)
        with s1:
            st.markdown(f'''
            <div class="info-card">
                <strong>Amount:</strong> ₹{amount:,}<br>
                <strong>Time:</strong> {hour_of_day}:00 ({day_of_week})<br>
                <strong>Status:</strong> {transaction_status}<br>
                <strong>Category:</strong> {merchant_category}
            </div>''', unsafe_allow_html=True)
        with s2:
            st.markdown(f'''
            <div class="info-card">
                <strong>Sender:</strong> {sender_age_group} · {sender_state} · {sender_bank}<br>
                <strong>Receiver:</strong> {receiver_age_group} · {receiver_bank}<br>
                <strong>Device:</strong> {device_type} ({network_type})<br>
                <strong>Transfer:</strong> {sender_age_group} → {receiver_age_group}
            </div>''', unsafe_allow_html=True)


if __name__ == "__main__":
    main()