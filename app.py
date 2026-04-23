import streamlit as st
import pandas as pd
import joblib
import re
import random

# Page configuration
st.set_page_config(
    page_title="AI Recruitment Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Advanced Modern UI Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at top right, #1a1a2e, #0f0f0f);
        color: #ffffff;
    }
    
    /* Custom Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 15, 15, 0.8);
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Premium Glass Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 32px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    /* Result Cards */
    .result-card-hire {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.1) 0%, rgba(34, 197, 94, 0.02) 100%);
        border: 1px solid rgba(34, 197, 94, 0.2);
        padding: 24px;
        border-radius: 16px;
        text-align: center;
    }
    
    .result-card-reject {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(239, 68, 68, 0.02) 100%);
        border: 1px solid rgba(239, 68, 68, 0.2);
        padding: 24px;
        border-radius: 16px;
        text-align: center;
    }
    
    /* Animated Gradient Text */
    .gradient-text {
        background: linear-gradient(90deg, #60A5FA, #A78BFA, #F472B6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem;
        letter-spacing: -2px;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #3B82F6 0%, #2563EB 100%);
        color: white;
        border-radius: 12px;
        border: none;
        padding: 14px 28px;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 24px rgba(59, 130, 246, 0.4);
        color: white;
    }
    
    /* Input Styling */
    .stTextInput>div>div>input, .stSelectbox>div>div>div, .stTextArea>div>div>textarea, .stNumberInput>div>div>input {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border-radius: 10px !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to clean text
def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s,]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Load resources
@st.cache_resource
def load_resources():
    try:
        model = joblib.load('hiring_model.joblib')
        df = pd.read_csv('hiring_data.csv')
        return model, df
    except:
        return None, None

model, df = load_resources()

# Sidebar Navigation
with st.sidebar:
    st.markdown("<h2 style='margin-bottom: 20px;'>Platform</h2>", unsafe_allow_html=True)
    page = st.radio("", ["🚀 Analysis Dashboard", "🔮 Prediction Engine", "📁 Dataset Explorer"], label_visibility="collapsed")
    
    st.markdown("---")
    st.markdown("### ⚡ System Status")
    st.success("Model: Random Forest")
    st.info("Accuracy: 89.1%")

# Main Content
if page == "🚀 Analysis Dashboard":
    st.markdown("<h1 class='gradient-text'>Hiring Intelligence</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: rgba(255,255,255,0.5); font-size: 1.2rem; margin-bottom: 40px;'>Real-time analytics and recruitment trends</p>", unsafe_allow_html=True)
    
    if df is not None:
        # KPI Row
        kpi1, kpi2, kpi3 = st.columns(3)
        with kpi1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.metric("Overall Hiring Rate", f"{(df['Recruiter Decision'] == 'Hire').mean():.1%}")
            st.markdown("</div>", unsafe_allow_html=True)
        with kpi2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.metric("Avg Industry Experience", f"{df['Experience (Years)'].mean():.1f} Yrs")
            st.markdown("</div>", unsafe_allow_html=True)
        with kpi3:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.metric("Median Salary Expected", f"${df['Salary Expectation ($)'].median():,.0f}")
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Charts Row
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Distribution by Outcome")
            st.bar_chart(df['Recruiter Decision'].value_counts(), color="#60A5FA")
        with c2:
            st.markdown("#### Educational Background")
            st.bar_chart(df['Education'].value_counts(), color="#A78BFA")
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### Compensation vs Experience Matrix")
        st.scatter_chart(df, x='Experience (Years)', y='Salary Expectation ($)', color='Recruiter Decision')
        st.markdown("</div>", unsafe_allow_html=True)

elif page == "🔮 Prediction Engine":
    st.markdown("<h1 class='gradient-text'>AI Screening Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: rgba(255,255,255,0.5); font-size: 1.2rem; margin-bottom: 40px;'>Neural analysis of candidate resumes</p>", unsafe_allow_html=True)
    
    if 'candidate_data' not in st.session_state:
        st.session_state.candidate_data = {
            'name': 'John Doe', 'education': 'Bachelor\'s', 'experience': 3,
            'projects': 5, 'salary': 60000, 'skills': 'Python, SQL', 'certs': 'AWS'
        }

    def randomize_candidate():
        if df is not None:
            sample = df.sample(1).iloc[0]
            st.session_state.candidate_data = {
                'name': sample['Name'],
                'education': sample['Education'] if sample['Education'] in ["High School", "Bachelor's", "Master's", "PhD"] else "Bachelor's",
                'experience': int(sample['Experience (Years)']),
                'projects': int(sample['Projects Count']),
                'salary': int(sample['Salary Expectation ($)']),
                'skills': str(sample['Skills']),
                'certs': str(sample['Certifications'])
            }

    if st.button("🎲 AUTO-GENERATE CANDIDATE"):
        randomize_candidate()
        st.rerun()

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("### 📝 Profile Basics")
        edu = st.selectbox("Education", ["High School", "Bachelor's", "Master's", "PhD"], 
                          index=["High School", "Bachelor's", "Master's", "PhD"].index(st.session_state.candidate_data['education']))
        exp = st.number_input("Total Experience (Years)", 0, 50, value=st.session_state.candidate_data['experience'])
        proj = st.number_input("Portfolio Count", 0, 100, value=st.session_state.candidate_data['projects'])

    with col2:
        st.markdown("### 🛠️ Specialized Data")
        sal = st.number_input("Salary Target ($)", 10000, 500000, value=st.session_state.candidate_data['salary'], step=1000)
        skills = st.text_area("Skillset", value=st.session_state.candidate_data['skills'])
        certs = st.text_area("Certifications", value=st.session_state.candidate_data['certs'])

    if st.button("🚀 INITIATE AI SCREENING"):
        input_data = pd.DataFrame([{
            'combined_text': clean_text(f"{skills} {certs}"),
            'Experience (Years)': exp,
            'Education': edu,
            'Projects Count': proj,
            'Salary Expectation ($)': sal
        }])
        
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        st.markdown("---")
        if prediction == 1:
            st.markdown(f"""
                <div class='result-card-hire'>
                    <h1 style='color: #22C55E; margin-bottom: 0;'>HIRE RECOMMENDED</h1>
                    <p style='color: rgba(255,255,255,0.7);'>AI Confidence Index: {probability:.1%}</p>
                </div>
            """, unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown(f"""
                <div class='result-card-reject'>
                    <h1 style='color: #EF4444; margin-bottom: 0;'>REJECTION SUGGESTED</h1>
                    <p style='color: rgba(255,255,255,0.7);'>AI Confidence Index: {1-probability:.1%}</p>
                </div>
            """, unsafe_allow_html=True)
            
    st.markdown("</div>", unsafe_allow_html=True)

elif page == "📁 Dataset Explorer":
    st.markdown("<h1 class='gradient-text'>Candidate Repository</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: rgba(255,255,255,0.5); font-size: 1.2rem; margin-bottom: 40px;'>Raw screening data records</p>", unsafe_allow_html=True)
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.dataframe(df, width='stretch')
    st.markdown("</div>", unsafe_allow_html=True)
