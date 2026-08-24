import streamlit as st
import pandas as pd
import plotly.express as px

import os

import joblib

from streamlit_option_menu import option_menu

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.predict import (
    load_model,
    predict_traffic
)

def load_metrics():

    return joblib.load(
        "models/model_metrics.pkl"
    )

st.set_page_config(
    page_title="Smart City Traffic Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>

    .main {
        background-color: #f8f9fa;
    }


    h1 {
        color: #0d6efd;
        text-align: center;
    }


    h2 {
        color: #212529;
    }


    .stMetric {

        background-color: white;

        padding: 15px;

        border-radius: 15px;

        box-shadow:
        0px 0px 10px #cccccc;

    }


    </style>

    """,
    unsafe_allow_html=True
)

st.title("🚦 Smart City Traffic Analytics System")

st.markdown("""
Analyze city traffic using **Machine Learning** and predict
future traffic volume using **Random Forest Regression**.
""")

df = load_data("data/traffic.csv")

df = preprocess_data(df)

with st.sidebar:

    selected = option_menu(

        menu_title="Navigation",

        options=[
            "Home",
            "Dataset",
            "Visualizations",
            "Prediction",
            "About"
        ],

        icons=[
            "house",
            "table",
            "bar-chart",
            "cpu",
            "info-circle"
        ],

        default_index=0
    )
    
    
    if selected == "Home":
        
        metrics = load_metrics()


        st.subheader(
            "🤖 Model Performance"
        )


        col4, col5, col6, col7 = st.columns(4)


        col4.metric(
            "Model",
            "Random Forest"
        )


        col5.metric(
            "R² Score",
            metrics["R2 Score"]
        )


        col6.metric(
            "MAE",
            metrics["MAE"]
        )


        col7.metric(
            "RMSE",
            metrics["RMSE"]
        )

        st.header("Dashboard Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            len(df)
        )

        col2.metric(
            "Average Vehicles",
            round(df["Vehicles"].mean(),2)
        )

        col3.metric(
            "Maximum Vehicles",
            df["Vehicles"].max()
        )

        st.subheader("Dataset Preview")

        st.dataframe(df.head(20))
        
        
        
    elif selected == "Dataset":

        st.header("Traffic Dataset")

        st.dataframe(df)

        st.subheader("Dataset Shape")

        st.write(df.shape)

        st.subheader("Missing Values")

        st.write(df.isnull().sum())

        st.subheader("Statistics")

        st.dataframe(df.describe())
        
    elif selected == "Visualizations":

        st.header("📊 Traffic Data Visualization")

        # -------------------------------
        # Vehicle Distribution
        # -------------------------------

        st.subheader("Vehicle Count Distribution")

        fig = px.histogram(
            df,
            x="Vehicles",
            nbins=50,
            color_discrete_sequence=["royalblue"]
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------
        # Junction Analysis
        # -------------------------------

        st.subheader("Traffic at Different Junctions")

        fig = px.box(
            df,
            x="Junction",
            y="Vehicles",
            color="Junction"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------
        # Hourly Traffic
        # -------------------------------

        hourly = (
            df.groupby("Hour")["Vehicles"]
            .mean()
            .reset_index()
        )

        st.subheader("Average Hourly Traffic")

        fig = px.line(
            hourly,
            x="Hour",
            y="Vehicles",
            markers=True
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------
        # Weekly Traffic
        # -------------------------------

        weekday = (
            df.groupby("Weekday")["Vehicles"]
            .mean()
            .reset_index()
        )

        weekday["Weekday"] = [
            "Mon",
            "Tue",
            "Wed",
            "Thu",
            "Fri",
            "Sat",
            "Sun"
        ]

        st.subheader("Weekday Traffic")

        fig = px.bar(
            weekday,
            x="Weekday",
            y="Vehicles",
            color="Vehicles"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------
        # Monthly Traffic
        # -------------------------------

        monthly = (
            df.groupby("Month")["Vehicles"]
            .mean()
            .reset_index()
        )

        st.subheader("Monthly Traffic Trend")

        fig = px.line(
            monthly,
            x="Month",
            y="Vehicles",
            markers=True
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------
        # Correlation Heatmap
        # -------------------------------

        st.subheader("Correlation Heatmap")

        corr = df.corr(numeric_only=True)

        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r"
        )

        st.plotly_chart(fig, use_container_width=True)
            
            
        
        
    elif selected == "Prediction":

        st.header("🚗 Traffic Volume Prediction")

        model = load_model()

        col1, col2 = st.columns(2)

        with col1:

            junction = st.selectbox(
                "Select Junction",
                sorted(df["Junction"].unique())
            )

            year = st.number_input(
                "Year",
                min_value=2015,
                max_value=2035,
                value=2017
            )

            month = st.slider(
                "Month",
                1,
                12,
                1
            )

            day = st.slider(
                "Day",
                1,
                31,
                1
            )

        with col2:

            hour = st.slider(
                "Hour",
                0,
                23,
                12
            )

            minute = st.slider(
                "Minute",
                0,
                59,
                0
            )

            weekday = st.selectbox(
                "Weekday",
                [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday"
                ]
            )

        weekday_map = {
            "Monday":0,
            "Tuesday":1,
            "Wednesday":2,
            "Thursday":3,
            "Friday":4,
            "Saturday":5,
            "Sunday":6
        }

        if st.button("Predict Traffic"):

            prediction = predict_traffic(
                model=model,
                junction=junction,
                year=year,
                month=month,
                day=day,
                hour=hour,
                minute=minute,
                weekday=weekday_map[weekday]
            )

            prediction = round(prediction)

            st.success(f"Predicted Vehicles : {prediction}")
            
            # <--------------------------------->
            result = pd.DataFrame({

            "Junction":[junction],

            "Year":[year],

            "Month":[month],

            "Day":[day],

            "Hour":[hour],

            "Predicted_Vehicles":[prediction]

        })


        file_path = "predictions/prediction_history.csv"


        if os.path.exists(file_path):

            old = pd.read_csv(file_path)

            result = pd.concat(
                [old,result],
                ignore_index=True
            )


        result.to_csv(
            file_path,
            index=False
        )
            # <--------------------------------->
        csv = result.to_csv(
            index=False
        )


        st.download_button(

            label="📥 Download Prediction",

            data=csv,

            file_name=
            "traffic_prediction.csv",

            mime="text/csv"

        )
            # <--------------------------------->
            
        if prediction <= 30:

            st.success("🟢 Low Traffic")

        elif prediction <= 70:
 
            st.warning("🟡 Moderate Traffic")

        else:

            st.error("🔴 Heavy Traffic")
            
        import plotly.graph_objects as go

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prediction,

                title={
                    "text":"Predicted Vehicles"
                },

                gauge={
                    "axis":{"range":[0,200]},

                    "bar":{"color":"royalblue"},

                    "steps":[

                        {
                            "range":[0,30],
                            "color":"lightgreen"
                        },

                        {
                            "range":[30,70],
                            "color":"gold"
                        },

                        {
                            "range":[70,200],
                            "color":"tomato"
                        }

                    ]
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
        
        
    # elif selected == "About":

    #     st.header(
    #         "📌 Feature Importance"
    #     )


    #     model = load_model()


    #     importance = pd.DataFrame({

    #         "Feature":
    #         model.feature_names_in_,


    #         "Importance":
    #         model.feature_importances_

    #     })


    #     importance = importance.sort_values(
    #         by="Importance",
    #         ascending=False
    #     )


    #     fig = px.bar(

    #         importance,

    #         x="Importance",

    #         y="Feature",

    #         orientation="h",

    #         color="Importance"

    #     )


    #     st.plotly_chart(
    #         fig,
    #         use_container_width=True
    #     )
    
    elif selected == "About":

        st.header(
            "ℹ️ About Project"
        )


        st.markdown(
        """

        ## Smart City Traffic Analytics System


        This project uses Machine Learning to analyze
        city traffic patterns and predict vehicle volume.


        ### 🤖 Machine Learning Model

        **Random Forest Regression**


        ### 📊 Features

        - Traffic Data Analysis
        - Time-based Feature Engineering
        - Junction Traffic Analysis
        - Vehicle Prediction
        - Interactive Dashboard


        ### 🛠 Technologies Used

        - Python
        - Pandas
        - NumPy
        - Scikit-Learn
        - Plotly
        - Streamlit


        ### 🎯 Objective

        The objective of this system is to help smart city
        planning by understanding traffic behavior and
        predicting congestion levels.


        ### 📁 Dataset Features

        - DateTime
        - Junction
        - Vehicles
        - ID


        """
        )
        