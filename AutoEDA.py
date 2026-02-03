import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

class EDA:

    def __init__(self, df):
        self.df = df

    def basic_info(self):
        st.write("**Shape:**", self.df.shape)
        st.write("**Data Types:**\n", self.df.dtypes)
        st.write("**First 5 Rows:**\n", self.df.head())

    def missing_values(self):
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df)) * 100
        missing_df = pd.DataFrame({
            "Missing Count": missing,
            "Missing %": missing_pct
        }).sort_values(by="Missing %", ascending=False)
        st.write("**Missing Values:**\n", missing_df)

    def numerical_summary(self):
        num_df = self.df.select_dtypes(include=np.number)
        st.write("**Numerical Summary:**\n", num_df.describe())

    def categorical_summary(self):
        cat_df = self.df.select_dtypes(include="object")
        for col in cat_df.columns:
            st.write(f"**{col} Value Counts:**\n", cat_df[col].value_counts())

    def plot_numerical(self):
        num_cols = self.df.select_dtypes(include=np.number).columns
        for col in num_cols:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(self.df[col], kde=True, ax=ax)
            ax.set_title(f"Distribution of {col}")
            st.pyplot(fig)

    def plot_categorical(self):
        cat_cols = self.df.select_dtypes(include="object").columns
        for col in cat_cols:
            fig, ax = plt.subplots(figsize=(6, 4))
            self.df[col].value_counts().plot(kind="bar", ax=ax)
            ax.set_title(f"Count Plot of {col}")
            st.pyplot(fig)

    def run_all(self):
        self.basic_info()
        self.missing_values()
        self.numerical_summary()
        self.categorical_summary()
        self.plot_numerical()
        self.plot_categorical()
