import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #0B1220; color: #ffffff; }
    .main-header {
        background: linear-gradient(135deg, #1A2333, #0B1220);
        border: 1px solid rgba(6,182,212,0.3);
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    .section-title {
        color: #06B6D4;
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(6,182,212,0.3);
    }
    div[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid rgba(6,182,212,0.2);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    transaction = pd.read_excel('Transaction.xlsx')
    user = pd.read_excel('User.xlsx')
    item = pd.read_excel('Item.xlsx')
    type_ = pd.read_excel('Type.xlsx')
    mode = pd.read_excel('Mode.xlsx')
    country = pd.read_excel('Country.xlsx')
    continent = pd.read_excel('Continent.xlsx')

    # Step 1: Transaction + User (rename user columns to avoid clash)
    user = user.rename(columns={
        'CountryId': 'UserCountryId',
        'RegionId': 'UserRegionId',
        'ContinentId': 'UserContinentId',
        'CityId': 'UserCityId'
    })
    df = transaction.merge(user, on='UserId', how='left')

    # Step 2: + Item
    df = df.merge(item, on='AttractionId', how='left')

    # Step 3: + AttractionType
    df = df.merge(type_, on='AttractionTypeId', how='left')

    # Step 4: + VisitMode
    df = df.merge(mode, left_on='VisitMode', right_on='VisitModeId', how='left')

    # Step 5: + Country (user's country)
    df = df.merge(
        country.rename(columns={'CountryId': 'UserCountryId', 'Country': 'UserCountry', 'RegionId': 'UserRegionId2'}),
        on='UserCountryId', how='left'
    )

    # Step 6: + Continent
    df = df.merge(
        continent.rename(columns={'ContinentId': 'UserContinentId'}),
        on='UserContinentId', how='left'
    )

    # Clean
    df = df.replace(['-', '0'], np.nan)
    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
    df['VisitYear'] = pd.to_numeric(df['VisitYear'], errors='coerce')
    df['VisitMonth'] = pd.to_numeric(df['VisitMonth'], errors='coerce')
    df = df.dropna(subset=['Rating'])

    # Rename for easy use
    if 'UserCountry' in df.columns:
        df['Country'] = df['UserCountry']

    return df

with st.spinner("Loading tourism data..."):
    df = load_data()

with st.sidebar:
    st.markdown("### 🌍 Tourism Analytics")
    st.markdown("---")
    page = st.radio("📊 Select Page", [
        "🏠 Overview",
        "📊 EDA Analysis",
        "🤖 Rating Prediction",
        "🎯 Visit Mode Classifier",
        "🔍 Attraction Recommender",
        "📋 Data Explorer"
    ])
    st.markdown("---")
    st.metric("📊 Total Transactions", f"{len(df):,}")
    st.metric("👥 Unique Users", f"{df['UserId'].nunique():,}")
    st.metric("🏛️ Attractions", f"{df['AttractionId'].nunique():,}")

st.markdown("""
<div class="main-header">
    <h1 style="color:#06B6D4; margin:0; font-size:2rem;">🌍 Tourism Experience Analytics</h1>
    <p style="color:#94A3B8; margin:0.5rem 0 0 0;">Classification • Prediction • Recommendation System | ML-Powered Tourism Intelligence</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("📊 Transactions", f"{len(df):,}")
with col2:
    st.metric("👥 Users", f"{df['UserId'].nunique():,}")
with col3:
    st.metric("🏛️ Attractions", f"{df['AttractionId'].nunique():,}")
with col4:
    st.metric("⭐ Avg Rating", f"{df['Rating'].mean():.2f}")
with col5:
    if 'Country' in df.columns:
        st.metric("🌍 Countries", f"{df['Country'].nunique():,}")

st.markdown("---")

if page == "🏠 Overview":
    st.markdown('<p class="section-title">📊 Tourism Overview</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        rating_dist = df['Rating'].value_counts().sort_index().reset_index()
        fig = px.bar(rating_dist, x='Rating', y='count',
            color='count', color_continuous_scale='Teal',
            title='Rating Distribution')
        fig.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
            font=dict(color='#94A3B8'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if 'VisitMode_y' in df.columns:
            mode_col = 'VisitMode_y'
        elif 'VisitMode_x' in df.columns:
            mode_col = 'VisitMode_x'
        else:
            mode_col = 'VisitMode'
        mode_dist = df[mode_col].value_counts().reset_index()
        fig2 = px.pie(mode_dist, values='count', names=mode_col,
            title='Visit Mode Distribution',
            color_discrete_sequence=px.colors.sequential.Teal)
        fig2.update_layout(paper_bgcolor='#1A2333', font=dict(color='#94A3B8'))
        st.plotly_chart(fig2, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if 'AttractionType' in df.columns:
            type_rating = df.groupby('AttractionType')['Rating'].mean().sort_values(ascending=False).reset_index()
            fig3 = px.bar(type_rating, x='Rating', y='AttractionType',
                orientation='h', color='Rating', color_continuous_scale='Teal',
                title='Avg Rating by Attraction Type')
            fig3.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'), height=400,
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig3, use_container_width=True)

    with col2:
        monthly = df.groupby('VisitMonth')['Rating'].mean().reset_index()
        months = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
                  7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
        monthly['Month'] = monthly['VisitMonth'].map(months)
        fig4 = px.line(monthly.dropna(), x='Month', y='Rating',
            markers=True, title='Avg Rating by Month',
            color_discrete_sequence=['#06B6D4'])
        fig4.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
            font=dict(color='#94A3B8'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig4, use_container_width=True)

elif page == "📊 EDA Analysis":
    st.markdown('<p class="section-title">🔬 Exploratory Data Analysis</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if 'Country' in df.columns:
            top_countries = df['Country'].value_counts().head(10).reset_index()
            fig = px.bar(top_countries, x='count', y='Country',
                orientation='h', color='count', color_continuous_scale='Teal',
                title='Top 10 Countries by Visitors')
            fig.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if 'Continent' in df.columns:
            cont_data = df.groupby('Continent')['Rating'].mean().reset_index()
            fig2 = px.bar(cont_data, x='Continent', y='Rating',
                color='Rating', color_continuous_scale='Teal',
                title='Avg Rating by Continent')
            fig2.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickangle=45),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig2, use_container_width=True)

    yearly = df.groupby('VisitYear').agg({'Rating':'mean','TransactionId':'count'}).reset_index()
    yearly.columns = ['Year','Avg Rating','Visits']
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=yearly['Year'], y=yearly['Visits'],
        name='Total Visits', line=dict(color='#06B6D4', width=2),
        fill='tozeroy', fillcolor='rgba(6,182,212,0.1)'))
    fig3.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
        font=dict(color='#94A3B8'), title='Yearly Tourism Volume',
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
    st.plotly_chart(fig3, use_container_width=True)

elif page == "🤖 Rating Prediction":
    st.markdown('<p class="section-title">🤖 Attraction Rating Prediction</p>', unsafe_allow_html=True)

    ml_df = df[['Rating','VisitYear','VisitMonth','AttractionId','UserId']].dropna()
    X = ml_df[['VisitYear','VisitMonth','AttractionId','UserId']]
    y = ml_df['Rating']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)

    with st.spinner("Training Rating Prediction Model..."):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📉 MAE", f"{mae:.3f}")
    with col2:
        st.metric("📊 R² Score", f"{r2:.3f}")
    with col3:
        st.metric("✅ Accuracy", f"{r2*100:.1f}%")

    sample = min(500, len(y_test))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(sample)), y=y_test.values[:sample],
        name='Actual', line=dict(color='#06B6D4', width=2)))
    fig.add_trace(go.Scatter(x=list(range(sample)), y=y_pred[:sample],
        name='Predicted', line=dict(color='#F97316', width=2, dash='dot')))
    fig.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
        font=dict(color='#94A3B8'), title='Actual vs Predicted Ratings',
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<p class="section-title">🎯 Predict Rating</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        visit_year = st.slider("📅 Visit Year", 2010, 2025, 2023)
    with col2:
        visit_month = st.slider("📅 Visit Month", 1, 12, 6)
    with col3:
        attraction_id = st.number_input("🏛️ Attraction ID", 1, 30, 1)

    pred_rating = model.predict([[visit_year, visit_month, attraction_id, 1]])[0]
    pred_rating = max(1.0, min(5.0, pred_rating))

    st.markdown(f"""
    <div style="background:#1A2333; border:2px solid #06B6D4; border-radius:16px;
    padding:2rem; text-align:center; margin-top:1rem;">
        <h2 style="color:#06B6D4; margin:0;">⭐ Predicted Rating: {pred_rating:.1f} / 5.0</h2>
        <p style="color:#94A3B8; margin:0.5rem 0 0 0;">Based on Random Forest Regression Model</p>
    </div>
    """, unsafe_allow_html=True)

elif page == "🎯 Visit Mode Classifier":
    st.markdown('<p class="section-title">🎯 Visit Mode Classification</p>', unsafe_allow_html=True)

    if 'VisitMode_y' in df.columns:
        mode_col = 'VisitMode_y'
    elif 'VisitMode_x' in df.columns:
        mode_col = 'VisitMode_x'
    else:
        mode_col = 'VisitMode'

    ml_df = df[['Rating','VisitYear','VisitMonth','AttractionId', mode_col]].dropna()
    le = LabelEncoder()
    ml_df = ml_df.copy()
    ml_df['mode_encoded'] = le.fit_transform(ml_df[mode_col])

    X = ml_df[['Rating','VisitYear','VisitMonth','AttractionId']]
    y = ml_df['mode_encoded']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)

    with st.spinner("Training Visit Mode Classifier..."):
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("✅ Accuracy", f"{acc*100:.1f}%")
    with col2:
        st.metric("🎯 Classes", f"{len(le.classes_)}")

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    fig = px.imshow(cm, text_auto=True,
        x=le.classes_, y=le.classes_,
        color_continuous_scale='Teal',
        title='Confusion Matrix - Visit Mode')
    fig.update_layout(paper_bgcolor='#1A2333', font=dict(color='#94A3B8'))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<p class="section-title">🎯 Predict Visit Mode</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        pred_rating = st.slider("⭐ Rating", 1.0, 5.0, 4.0)
    with col2:
        pred_year = st.slider("📅 Year", 2010, 2025, 2023)
    with col3:
        pred_month = st.slider("📅 Month", 1, 12, 6)
    pred_attraction = st.number_input("🏛️ Attraction ID", 1, 30, 1)

    pred_mode = clf.predict([[pred_rating, pred_year, pred_month, pred_attraction]])[0]
    pred_mode_label = le.inverse_transform([pred_mode])[0]

    mode_colors = {
        'Business': '#3B82F6', 'Family': '#22C55E',
        'Solo': '#F97316', 'Couples': '#EC4899', 'Friends': '#8B5CF6'
    }
    color = mode_colors.get(pred_mode_label, '#06B6D4')

    st.markdown(f"""
    <div style="background:#1A2333; border:2px solid {color}; border-radius:16px;
    padding:2rem; text-align:center; margin-top:1rem;">
        <h2 style="color:{color}; margin:0;">🎯 Predicted Visit Mode: {pred_mode_label}</h2>
        <p style="color:#94A3B8; margin:0.5rem 0 0 0;">Based on Random Forest Classifier</p>
    </div>
    """, unsafe_allow_html=True)

elif page == "🔍 Attraction Recommender":
    st.markdown('<p class="section-title">🔍 Personalized Attraction Recommender</p>', unsafe_allow_html=True)
    st.info("💡 Select a User ID to get personalized attraction recommendations!")

    sample_users = df['UserId'].value_counts().head(50).index.tolist()
    selected_user = st.selectbox("👤 Select User ID", sample_users)
    n_recommendations = st.slider("🔢 Number of Recommendations", 3, 10, 5)

    user_item_matrix = df.pivot_table(
        index='UserId', columns='AttractionId',
        values='Rating', aggfunc='mean'
    ).fillna(0)

    if selected_user in user_item_matrix.index:
        similarity = cosine_similarity(user_item_matrix)
        user_idx = list(user_item_matrix.index).index(selected_user)
        sim_scores = sorted(enumerate(similarity[user_idx]), key=lambda x: x[1], reverse=True)
        similar_users = [user_item_matrix.index[i[0]] for i in sim_scores[1:6]]

        user_visited = df[df['UserId']==selected_user]['AttractionId'].unique()
        recommendations = []
        for sim_user in similar_users:
            sim_user_df = df[df['UserId']==sim_user]
            for _, row in sim_user_df.iterrows():
                if row['AttractionId'] not in user_visited:
                    recommendations.append({
                        'AttractionId': row['AttractionId'],
                        'Attraction': row.get('Attraction', f"Attraction {row['AttractionId']}"),
                        'AttractionType': row.get('AttractionType', 'Unknown'),
                        'Rating': row['Rating']
                    })

        if recommendations:
            rec_df = pd.DataFrame(recommendations).drop_duplicates('AttractionId')
            rec_df = rec_df.sort_values('Rating', ascending=False).head(n_recommendations)

            st.markdown("### 🏛️ Recommended Attractions:")
            for _, row in rec_df.iterrows():
                st.markdown(f"""
                <div style="background:#1A2333; border:1px solid rgba(6,182,212,0.3);
                border-radius:12px; padding:1rem; margin-bottom:0.75rem;">
                    <strong style="color:#06B6D4;">🏛️ {row['Attraction']}</strong><br>
                    <span style="color:#94A3B8; font-size:0.85rem;">
                    Type: {row['AttractionType']} | ⭐ Avg Rating: {row['Rating']:.1f}</span>
                </div>
                """, unsafe_allow_html=True)

            fig = px.bar(rec_df, x='Attraction', y='Rating',
                color='Rating', color_continuous_scale='Teal',
                title='Recommended Attractions by Rating')
            fig.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickangle=45),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No recommendations found for this user!")

elif page == "📋 Data Explorer":
    st.markdown('<p class="section-title">📋 Data Explorer</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        type_filter = 'All'
        if 'AttractionType' in df.columns:
            type_filter = st.selectbox("🏛️ Filter by Type",
                ['All'] + df['AttractionType'].dropna().unique().tolist())
    with col2:
        cont_filter = 'All'
        if 'Continent' in df.columns:
            cont_filter = st.selectbox("🌍 Filter by Continent",
                ['All'] + df['Continent'].dropna().unique().tolist())

    show_cols = ['UserId','AttractionId','Rating','VisitYear','VisitMonth']
    for col in ['Attraction','AttractionType','Country','Continent']:
        if col in df.columns:
            show_cols.append(col)

    show_df = df[show_cols].copy()
    if type_filter != 'All' and 'AttractionType' in df.columns:
        show_df = show_df[show_df['AttractionType'] == type_filter]
    if cont_filter != 'All' and 'Continent' in df.columns:
        show_df = show_df[show_df['Continent'] == cont_filter]

    st.dataframe(show_df.head(500), use_container_width=True, height=400)
    csv = show_df.head(1000).to_csv(index=False)
    st.download_button("📥 Download Data", csv, "tourism_data.csv", "text/csv")

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#94A3B8; font-size:0.8rem; padding:1rem;">
    🌍 Tourism Experience Analytics | Built by <strong style="color:#06B6D4">Taiyba Shaikh</strong> | ML Project
</div>
""", unsafe_allow_html=True)