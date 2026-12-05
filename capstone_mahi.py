"""
ISM2411 Capstone - IT Help Desk Analysis
Author: Mahi Patel
Date: December 4th, 2026

Business Questions:
    1. Which ticket priorities create the biggest financial impact from SLA credits, and which categories contribute the most to the credits?
    2. Does the satisfaction of customers change depending on the size of the client and support channel?
    3. As the year goes on, how does help desk ticket demand change, and which months have the most workload?

AI Disclosure: Used AI to troublehshoot coding errors that I made when making a chart. I pasted **my** code that had an error and asked what I did wrong and how to fix it. 
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os 


# -- 1. LOAD -------------------------------------
DATA_FILE = "data/capstone_it_helpdesk.csv"
df = pd.read_csv(DATA_FILE)
print("Dataset shape:")
print("Raw shape:",df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# -- 2: CLEAN ------------------------------------
# Document every decision with a comment explaining WHY.

# Remove exact duplicate rows
# Reason: duplicate rows count the same ticket more than once.
df = df.drop_duplicates()

# Standardize category names
# Reason: Capitalization and spaces split a category into multiple groups when doing analysis.
df["Category"] = df["Category"].str.strip().str.title()

# Fix category spelling errors
# Reason: they're spelling mistakes, and not separate ticket categories.
df["Category"] = df["Category"].replace({
    "Netwrok": "Network",
    "Hard Ware": "Hardware"
})

# Convert the dates into datetime format
# Reason: dates have to be datetime values for month and weekday analysis, and invalid and missing dates become NaT.
df["Opened Date"] = pd.to_datetime(
    df["Opened Date"],
    errors="coerce",
    format="mixed"
)

# Fill the missing support channels with Unknown
# Reason: keeping these tickets keeps them in overall counts without assigning them to the wrong support channel.
df["Channel"] = df["Channel"].fillna("Unknown")

# Convert the billed amounts from text to numeric
# Reason: dollar signs and commas have to be removed to be able to calculate totals. Negative values are kept because they act as SLA credits.
df["Billed Amount"] = pd.to_numeric(
    df["Billed Amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False),
    errors="coerce"
)

# Replace wrong resolution times with missing values
# Reason: 9,999 hours is an unusually high placeholder compared to the 4.5 hour median and it would mess up the analysis.
df.loc[df["Resolution Hours"] == 9999, "Resolution Hours"] = float("nan")

# Keep the missing satisfaction scores
# Reason: blank scores show that customers skipped the survey.

# Check the cleaned dataset
print("\nClean shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# M13 DATA QUALITY ISSUES
# - There's 27 missing dates and 40 more invalid date entries.
# - There's 120 missing support channels.
# - There's 702 missing satisfaction scores because customers has skipped surveys.
# - There's category names with inconsistent capitalization and spaces.
# - There's category spelling errors: "Netwrok" and "hard ware".
# - The Billed Amount is stored as a text with dollar signs and commas.
# - The negative billed amounts act as service-level agreement (SLA) credits.
# - There are 40 exact duplicate rows.
# - There are four records that contain an unusually high resolution time of 9,999 hours.
# - Resolution Hours has a median of 4.5 hours, which makes 9,999 a big outlier.
# - Negative billed amounts closely match with missed deadlines.

# -- 3. DERIVED COLUMNS --------------------------------
df["Weekday"] = df["Opened Date"].dt.day_name()
df["Month"] = df["Opened Date"].dt.month_name()
df["Month Number"] = df["Opened Date"].dt.month

# Make SLA deadlines based on the ticket priority
df["SLA Deadline Hours"] = df["Priority"].map({
    "High": 8,
    "Critical": 4
})

# Identify tickets that missed their SLA deadline
df["Missed Deadline"] = pd.Series(
    pd.NA, index=df.index, dtype="boolean"
)

eligible_tickets = (
    df["Priority"].isin(["High", "Critical"]) &
    df["Resolution Hours"].notna()
)

df.loc[eligible_tickets, "Missed Deadline"] = (
    df.loc[eligible_tickets, "Resolution Hours"] >
    df.loc[eligible_tickets, "SLA Deadline Hours"]
)

# Convert negative billed amounts into positive credit amounts
df["Credit Impact"] = df["Billed Amount"].where(
    df["Billed Amount"] < 0, 0
).abs()

# Create a season column
df["Season"] = df["Opened Date"].dt.month.map(
    lambda month:
        "Winter" if month in [12, 1, 2] else
        "Spring" if month in [3, 4, 5] else
        "Summer" if month in [6, 7, 8] else
        "Fall" if month in [9, 10, 11] else
        None
)

# --4. Descriptive Summary --------------------------
print("\nDescriptive stats (clean):")
print(df.describe())

print("\nTotal number of tickets:")
print(len(df))

print("\nAverage resolution time:")
print(df["Resolution Hours"].mean())

print("\nMedian resolution time:")
print(df["Resolution Hours"].median())

print("\nAverage customer satisfaction:")
print(df["Satisfaction"].mean())

print("\nTickets by priority:")
print(df["Priority"].value_counts())

print("\nTickets by category:")
print(df["Category"].value_counts())

print("\nTickets by support channel:")
print(df["Channel"].value_counts())

print("\nTickets by weekday:")
print(df["Weekday"].value_counts())

print("\nTickets by season:")
print(df["Season"].value_counts())

# --5. BUSINESS QUESTION 1
# Which ticket priorities create the biggest financial impact from SLA credits, and which categories contribute the most to the credits?

# Analysis Code 
credit_tickets = df[df["Credit Impact"] > 0].copy()

priority_credits = (
    credit_tickets.groupby("Priority")["Credit Impact"]
    .agg(["sum", "count"])
    .sort_values("sum", ascending=False)
)

print("\nTotal SLA credit impact by priority:")
print(priority_credits)

category_credits = (
    credit_tickets.groupby("Category")["Credit Impact"]
    .agg(["sum", "count"])
    .sort_values("sum", ascending=False)
)

print("\nTotal SLA credit impact by category:")
print(category_credits)

print("\nCredits where the SLA deadline wasn't missed:")
print(
    (credit_tickets["Missed Deadline"] == False).sum()
)

print("\nCredits without an applicable SLA deadline:")
print(credit_tickets["Missed Deadline"].isna().sum())

#Chart code
os.makedirs("charts", exist_ok=True)

credit_chart_data = (
    credit_tickets.pivot_table(
        index="Category",
        columns="Priority",
        values="Credit Impact",
        aggfunc="sum",
        fill_value=0
    )
)

credit_chart_data.plot(kind="bar", figsize=(10, 6))

plt.title("SLA Credit Impact by Ticket Category and Priority")
plt.xlabel("Ticket Category")
plt.ylabel("Total Credit Impact ($)")
plt.legend(title="Ticket Priority")
plt.tight_layout()
plt.savefig("charts/credits_by_category_priority.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Critical tickets had the biggest financial impact: $58,141.37, which represents 51.9% of the $111,992.54 credit impact, and Network tickets contributed the most by category: $37,933.81, which is 33.9% of the total credits and is slightly more than the Security tickets.


# --6. BUSINESS QUESTION 2 -----------------------------
# Does the satisfaction of customers change depending on the size of the client and support channel?

# Analysis Code

satisfaction_means = df.pivot_table(
    index="Client Size",
    columns="Channel",
    values="Satisfaction",
    aggfunc="mean"
)

satisfaction_counts = df.pivot_table(
    index="Client Size",
    columns="Channel",
    values="Satisfaction",
    aggfunc="count"
)

client_order = ["Small", "Medium", "Enterprise"]
channel_order = ["Chat", "Email", "Phone", "Portal", "Unknown"]

satisfaction_means = satisfaction_means.reindex(
    index=client_order,
    columns=channel_order
)

satisfaction_counts = satisfaction_counts.reindex(
    index=client_order,
    columns=channel_order
)

print("\nAverage customer satisfaction by client size and support channel:")
print(satisfaction_means.round(2))

print("\nNumber of satisfaction survey responses:")
print(satisfaction_counts)

# Chart code
os.makedirs("charts", exist_ok=True)

satisfaction_means.plot(kind="bar", figsize=(10, 6))

plt.title("Average Customer Satisfaction by Client Size and Support Channel")
plt.xlabel("Client Size")
plt.ylabel("Average Satisfaction Score (1–5)")
plt.ylim(0, 5)
plt.legend(title="Support Channel")
plt.tight_layout()
plt.savefig("charts/satisfaction_by_client_and_channel.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: "Chat" had the highest average customer satisfaction from all the client sizes: 4.46 for Small clients, 4.56 for Medium clients, and 4.49 for Enterprise clients, and the highest individual average was 4.56 from Medium clients that used "Chat".

# --7. BUSINESS QUESTION 3 --------------------------
# As the year goes on, how does help desk ticket demand change, and which months have the most workload?

# Analysis Code
dated_tickets = df.dropna(subset=["Opened Date"]).copy()

monthly_tickets = (
    dated_tickets.groupby("Month Number")
    .size()
    .reindex(range(1, 13), fill_value=0)
)

month_names = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_tickets.index = month_names

print("\nNumber of help desk tickets opened each month:")
print(monthly_tickets)

print("\nMonth with highest ticket demand:")
print(monthly_tickets.idxmax())

print("\nHighest monthly ticket count:")
print(monthly_tickets.max())

print("\nMonth with lowest ticket demand:")
print(monthly_tickets.idxmin())

print("\nLowest monthly ticket count:")
print(monthly_tickets.min())

#Chart Code
os.makedirs("charts", exist_ok=True)

monthly_tickets.plot(kind="bar", figsize=(10, 6))

plt.title("Monthly Help Desk Ticket Demand in 2025")
plt.xlabel("Month")
plt.ylabel("Number of Tickets Opened")
plt.tight_layout()
plt.savefig("charts/monthly_ticket_demand.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: September had 568 tickets, which was the highest ticket demand, and was 11.6% of the 4,893 tickets. August had 342 tickets, which was the lowest demand, and was about 7% of the total tickets.

# --8. SAVE CLEAN DATA ---------------------------
df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete. Clean data saved to data/clean_data.csv")
