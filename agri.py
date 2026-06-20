import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
# Replace 'agricultural_yield.csv' with your actual file name
df = pd.read_csv('agricultural_yield.csv')

# ==========================================
# PART A: Understanding the Dataset
# ==========================================

print("--- Q1. Dataset Overview ---")
# How many rows and columns are present?
print(f"Shape of the dataset (Rows, Columns): {df.shape}")
# What are the names of all columns?
print(f"Column Names: {list(df.columns)}")
# Display the first 10 records
print("\nFirst 10 records:")
print(df.head(10))
print("\n" + "="*40 + "\n")


print("--- Q2. Data Types and Missing Values ---")
# Check data types
print("Data Types:")
print(df.dtypes)
# Identify whether missing values are present
print("\nMissing values per column:")
missing_info = df.isnull().sum()
print(missing_info)
# Mention affected columns
missing_cols = missing_info[missing_info > 0].index.tolist()
if missing_cols:
    print(f"\nColumns affected by missing values: {missing_cols}")
else:
    print("\nNo missing values found in the dataset.")
print("\n" + "="*40 + "\n")


print("--- Q3. Descriptive Statistics ---")
# Summary statistics for numerical features
numerical_summary = df.describe()
print(numerical_summary)

# Identify highest mean and standard deviation (excluding 'yield' if appropriate, 
# but mathematically checking across all numerical summaries)
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
means = df[numeric_cols].mean()
stds = df[numeric_cols].std()

print(f"\nFeature with highest mean value: {means.idxmax()} ({means.max():.2f})")
print(f"Feature with highest standard deviation: {stds.idxmax()} ({stds.max():.2f})")
print("\n" + "="*40 + "\n")


# ==========================================
# PART B: Exploratory Data Analysis (EDA)
# ==========================================

# Setting up styles for plotting
sns.set_theme(style="whitegrid")

print("--- Generating Visualizations for Q4 - Q9 ---")

# Q4. Distribution Analysis
features_to_plot = ['rainfall_mm', 'temperature_c', 'fertilizer_kg', 'yield_ton_per_hectare']
plt.figure(figsize=(14, 10))
for i, col in enumerate(features_to_plot, 1):
    if col in df.columns:
        plt.subplot(2, 2, i)
        sns.histplot(df[col], kde=True, color='skyblue')
        plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()
print("[Observation Hint for Q4]: Look at the symmetry, peaks, and spreads of these four histograms to write your 2-3 observations for each.")


# Q5. Crop Type Analysis
if 'crop_type' in df.columns:
    print("\n--- Q5. Crop Type Counts ---")
    crop_counts = df['crop_type'].value_counts()
    print(crop_counts)
    print(f"Most frequent crop: {crop_counts.idxmax()}")
    
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='crop_type', order=crop_counts.index, palette='viridis')
    plt.title('Count Plot of Crop Types')
    plt.xticks(rotation=45)
    plt.show()


# Q6. Soil Type Analysis
if 'soil_type' in df.columns:
    print("\n--- Q6. Soil Type Counts ---")
    soil_counts = df['soil_type'].value_counts()
    print(soil_counts)
    print(f"Most common soil type: {soil_counts.idxmax()}")
    
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='soil_type', order=soil_counts.index, palette='magma')
    plt.title('Count Plot of Soil Types')
    plt.xticks(rotation=45)
    plt.show()


# Q7. Yield Distribution Analysis
if 'yield_ton_per_hectare' in df.columns:
    plt.figure(figsize=(7, 5))
    sns.histplot(df['yield_ton_per_hectare'], kde=True, color='green')
    plt.title('Yield Distribution Analysis')
    plt.show()
    print("[Observation Hint for Q7]: Check if the bell curve is symmetric (Normal Distribution) or skewed, and look for isolated bars at the extreme ends indicating outliers.")


# Q8. Scatter Plot Analysis
plt.figure(figsize=(12, 5))
if 'rainfall_mm' in df.columns and 'yield_ton_per_hectare' in df.columns:
    plt.subplot(1, 2, 1)
    sns.scatterplot(data=df, x='rainfall_mm', y='yield_ton_per_hectare', alpha=0.6, color='blue')
    plt.title('Rainfall vs Yield')

if 'fertilizer_kg' in df.columns and 'yield_ton_per_hectare' in df.columns:
    plt.subplot(1, 2, 2)
    sns.scatterplot(data=df, x='fertilizer_kg', y='yield_ton_per_hectare', alpha=0.6, color='red')
    plt.title('Fertilizer vs Yield')
plt.tight_layout()
plt.show()
print("[Observation Hint for Q8]: Look for a clearer upward or downward linear trendline shape to determine which feature shares a stronger relationship with yield.")


# Q9. Correlation Analysis
print("\n--- Q9. Correlation Analysis ---")
numerical_df = df.select_dtypes(include=['float64', 'int64'])
corr_matrix = numerical_df.corr()
print("Correlation Matrix:")
print(corr_matrix)

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Correlation Heatmap')
plt.show()

if 'yield_ton_per_hectare' in corr_matrix.columns:
    top_corr = corr_matrix['yield_ton_per_hectare'].drop('yield_ton_per_hectare').abs().nlargest(3)
    print("\nTop 3 numerical features most correlated with crop yield (by absolute value):")
    for rank, (feature, val) in enumerate(top_corr.items(), 1):
        actual_val = corr_matrix.loc[feature, 'yield_ton_per_hectare']
        print(f"{rank}. {feature} (Correlation: {actual_val:.2f})")
print("\n" + "="*40 + "\n")


# Q10. Group-Based Analysis
print("--- Q10. Group-Based Analysis ---")
if 'yield_ton_per_hectare' in df.columns:
    if 'crop_type' in df.columns:
        avg_yield_crop = df.groupby('crop_type')['yield_ton_per_hectare'].mean()
        print("Average yield by Crop Type:")
        print(avg_yield_crop)
        print(f"-> Highest average yield crop: {avg_yield_crop.idxmax()} ({avg_yield_crop.max():.2f})\n")
        
    if 'soil_type' in df.columns:
        avg_yield_soil = df.groupby('soil_type')['yield_ton_per_hectare'].mean()
        print("Average yield by Soil Type:")
        print(avg_yield_soil)
        print(f"-> Highest average yield soil: {avg_yield_soil.idxmax()} ({avg_yield_soil.max():.2f})")
print("\n" + "="*40 + "\n")


# ==========================================
# PART C: Data Preparation
# ==========================================

print("--- Q11. Feature Encoding ---")
# Identify categorical columns
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
print(f"Categorical columns identified: {categorical_cols}")

# Demonstration of One-Hot Encoding for these columns
if categorical_cols:
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    print("\nDataset structure after One-Hot Encoding (First 3 rows):")
    print(df_encoded.head(3))