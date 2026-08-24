"""
visualization.py

This module contains all graphs for traffic analytics.
"""

import matplotlib.pyplot as plt
import seaborn as sns

# Better graph style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def vehicle_distribution(df):
    """
    Distribution of vehicle counts.
    """

    plt.figure(figsize=(10,5))

    sns.histplot(
        df["Vehicles"],
        bins=40,
        kde=True,
        color="royalblue"
    )

    plt.title("Vehicle Count Distribution")
    plt.xlabel("Vehicles")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()
    
    
    
def junction_analysis(df):
    """
    Vehicle count by junction.
    """

    plt.figure(figsize=(8,5))

    sns.boxplot(
        x="Junction",
        y="Vehicles",
        data=df,
        palette="Set2"
    )

    plt.title("Vehicle Distribution Across Junctions")

    plt.tight_layout()
    plt.show()
    
    
    
    
def hourly_traffic(df):
    """
    Average traffic every hour.
    """

    hourly = df.groupby("Hour")["Vehicles"].mean()

    plt.figure(figsize=(12,6))

    sns.lineplot(
        x=hourly.index,
        y=hourly.values,
        marker="o"
    )

    plt.title("Average Traffic by Hour")

    plt.xlabel("Hour")

    plt.ylabel("Average Vehicles")

    plt.grid(True)

    plt.tight_layout()

    plt.show()
    
    
    
def weekday_traffic(df):
    """
    Average traffic by weekday.
    """

    days = [
        "Mon",
        "Tue",
        "Wed",
        "Thu",
        "Fri",
        "Sat",
        "Sun"
    ]

    weekday = df.groupby("Weekday")["Vehicles"].mean()

    plt.figure(figsize=(10,5))

    sns.barplot(
        x=days,
        y=weekday.values,
        palette="viridis"
    )

    plt.title("Average Traffic by Weekday")

    plt.ylabel("Vehicles")

    plt.tight_layout()

    plt.show()
    
def correlation_heatmap(df):
    """
    Correlation heatmap.
    """

    plt.figure(figsize=(10,8))

    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="coolwarm",
        linewidths=.5
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.show()
    
    
def monthly_traffic(df):
    """
    Monthly traffic trend.
    """

    monthly = df.groupby("Month")["Vehicles"].mean()

    plt.figure(figsize=(10,5))

    sns.lineplot(
        x=monthly.index,
        y=monthly.values,
        marker="o",
        color="red"
    )

    plt.title("Monthly Traffic Trend")

    plt.xlabel("Month")

    plt.ylabel("Average Vehicles")

    plt.tight_layout()

    plt.show()