import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Suppress pandas performance and type assignment alerts 
warnings.simplefilter(action='ignore', category=FutureWarning)

# Setup Professional Logging Framework with explicit UTF-8 Encoding
logger = logging.getLogger()
logger.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')

# File Handler System
file_handler = logging.FileHandler("pipeline_execution.log", encoding="utf-8")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Console/Terminal Handler System
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

def generate_enterprise_raw_dataset(filename="raw_sales_data.csv"):
    """Generates a comprehensive enterprise-level dataset with intricate real-world data issues."""
    logging.info("Initiating synthetic generation of messy enterprise dataset...")
    np.random.seed(101)
    nrows = 1200  
    
    start_date = datetime(2023, 1, 1)
    purchase_dates = [start_date + timedelta(days=int(np.random.randint(0, 730))) for _ in range(nrows)]
    dob_dates = [datetime(1970, 1, 1) + timedelta(days=int(np.random.randint(0, 12000))) for _ in range(nrows)]
    
    categories = ['Electronics', 'clothing', '  HOME DECOR ', 'Office Supplies', 'Sports & Outdoors', None]
    regions = ['North America', 'Europe', 'Asia-Pacific', 'LATAM', '  Unknown_Reg ']
    payment_methods = ['Credit Card', 'PayPal', 'UPI', 'Cash', 'DEBIT_CARD', '']
    
    data = {
        'Transaction_ID': [f"TXN-{20000 + i}" for i in range(nrows)],
        'Customer_ID': [f"CUST-{np.random.randint(1000, 1150)}" if np.random.rand() > 0.04 else np.nan for i in range(nrows)],
        'Customer_Segment': np.random.choice(['Corporate', 'Consumer', 'Home Office'], size=nrows, p=[0.3, 0.5, 0.2]),
        'Customer_DOB': dob_dates,
        'Order_Date': purchase_dates,
        'Region': np.random.choice(regions, size=nrows),
        'Product_Category': np.random.choice(categories, size=nrows, p=[0.25, 0.25, 0.2, 0.15, 0.1, 0.05]),
        'Unit_Price': np.random.uniform(15.0, 1200.0, size=nrows),
        'Quantity_Ordered': np.random.choice([1, 2, 3, 4, 5, -2, 500], size=nrows, p=[0.4, 0.3, 0.15, 0.08, 0.04, 0.01, 0.02]),
        'Discount_Rate': np.random.choice([0.0, 0.05, 0.1, 0.15, 0.2, 0.5], size=nrows, p=[0.5, 0.2, 0.1, 0.1, 0.07, 0.03]),
        'Shipping_Cost': np.random.uniform(5.0, 80.0, size=nrows),
        'Payment_Mode': np.random.choice(payment_methods, size=nrows)
    }
    
    df = pd.DataFrame(data)
    
    # Cast explicitly to object type to support messy string corrupt values safely
    df['Order_Date'] = df['Order_Date'].astype(object)
    
    df.loc[df.sample(frac=0.06).index, 'Unit_Price'] = np.nan
    df.loc[df.sample(frac=0.03).index, 'Discount_Rate'] = np.nan
    
    df.loc[50:70, 'Order_Date'] = "2024/11--15"
    df.loc[120:130, 'Order_Date'] = "CORRUPTED_DATE"
    
    duplicates = df.sample(n=42, random_state=101)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    df.to_csv(filename, index=False)
    logging.info(f"[SUCCESS] Enterprise Raw Dataset generated successfully: '{filename}'")

def run_data_wrangling_pipeline(input_file="raw_sales_data.csv"):
    logging.info("Starting Advanced Data Wrangling Pipeline Engine.")
    
    if not os.path.exists(input_file) or os.path.getsize(input_file) == 0:
        generate_enterprise_raw_dataset(input_file)
        
    df = pd.read_csv(input_file)
    initial_row_count = df.shape[0]
    logging.info(f"Loaded source dataset. Current Shape: {df.shape[0]} Rows, {df.shape[1]} Columns")
    
    logging.info("Compiling Automated Corporate Data Dictionary...")
    data_dict = []
    business_relevance_map = {
        'Transaction_ID': 'Unique identifier for each sales transaction line item.',
        'Customer_ID': 'Unique alpha-numeric tracking key assigned to customers.',
        'Customer_Segment': 'Market classification of the operating client archetype.',
        'Customer_DOB': 'Date of Birth of the customer for demographic extraction.',
        'Order_Date': 'The calendar timeline timestamp when final booking occurred.',
        'Region': 'Geographical territory division of customer base operations.',
        'Product_Category': 'Core inventory categorization classification tag.',
        'Unit_Price': 'The list price charged per single ordered asset item.',
        'Quantity_Ordered': 'Total volume units purchased inside individual order matrix.',
        'Discount_Rate': 'Percentage deduction coefficient applied to raw transactional value.',
        'Shipping_Cost': 'Logistic freight delivery distribution pricing matrix.',
        'Payment_Mode': 'Transactional clearing interface selection used by customer.'
    }
    
    for col in df.columns:
        data_dict.append({
            "Variable Name": col,
            "Data Type": str(df[col].dtype),
            "Non-Null Count": df[col].count(),
            "Null Value Count": df[col].isnull().sum(),
            "Null Percentage (%)": round((df[col].isnull().sum() / initial_row_count) * 100, 2),
            "Business Context Matrix": business_relevance_map.get(col, 'Operational KPI Metric Feature.')
        })
    pd.DataFrame(data_dict).to_csv("data_dictionary.csv", index=False)
    
    logging.info("Executing deep structural Quality Profiling...")
    duplicate_count = df.duplicated().sum()
    null_metrics = df.isnull().sum().to_dict()
    
    with open("data_quality_report.txt", "w", encoding="utf-8") as f:
        f.write("========================================================================\n")
        f.write("               ENTERPRISE DATA QUALITY ASSESSMENT REPORT               \n")
        f.write("========================================================================\n")
        f.write(f"Execution Target File : {input_file}\n")
        f.write(f"Timestamp Profile      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Structural Rows  : {initial_row_count}\n")
        f.write(f"Exact Duplicate Items  : {duplicate_count}\n")
        f.write("------------------------------------------------------------------------\n")
        f.write("Missing Value Feature Distribution:\n")
        for k, v in null_metrics.items():
            pct = round((v / initial_row_count) * 100, 2)
            f.write(f" -> Field [{k:18}]: {v:4} Nulls detected | Integrity Ratio: {100 - pct}%\n")
            
    logging.info("Executing Data Cleansing & Transformation Protocols...")
    df_clean = df.drop_duplicates().copy()
    
    for text_col in ['Product_Category', 'Region', 'Payment_Mode', 'Customer_Segment']:
        df_clean[text_col] = df_clean[text_col].astype(str).str.upper().str.strip()
        df_clean[text_col] = df_clean[text_col].replace(['NAN', 'NONE', 'UNKNOWN_REG', ''], 'UNCATEGORIZED')
    
    df_clean['Customer_ID'] = df_clean['Customer_ID'].fillna("CUST-UNKNOWN")
    
    median_unit_price = df_clean['Unit_Price'].median()
    df_clean['Unit_Price'] = df_clean['Unit_Price'].fillna(median_unit_price)
    df_clean['Discount_Rate'] = df_clean['Discount_Rate'].fillna(0.0)
    
    df_clean['Order_Date'] = df_clean['Order_Date'].astype(str).str.replace('--', '-')
    df_clean['Order_Date'] = pd.to_datetime(df_clean['Order_Date'], errors='coerce')
    df_clean['Order_Date'] = df_clean['Order_Date'].bfill().ffill()
    
    df_clean['Customer_DOB'] = pd.to_datetime(df_clean['Customer_DOB'], errors='coerce')
    df_clean['Customer_DOB'] = df_clean['Customer_DOB'].bfill().ffill()
    
    logging.info("Mitigating out-of-bounds continuous outliers via IQR thresholding...")
    df_clean.loc[df_clean['Quantity_Ordered'] <= 0, 'Quantity_Ordered'] = 1
    
    q1 = df_clean['Quantity_Ordered'].quantile(0.25)
    q3 = df_clean['Quantity_Ordered'].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + (1.5 * iqr)
    df_clean.loc[df_clean['Quantity_Ordered'] > upper_bound, 'Quantity_Ordered'] = int(df_clean['Quantity_Ordered'].median())

    logging.info("Executing structural Feature Engineering calculations...")
    df_clean['Customer_Age'] = df_clean['Order_Date'].dt.year - df_clean['Customer_DOB'].dt.year
    
    df_clean['Gross_Revenue'] = round(df_clean['Unit_Price'] * df_clean['Quantity_Ordered'], 2)
    df_clean['Total_Discount_Value'] = round(df_clean['Gross_Revenue'] * df_clean['Discount_Rate'], 2)
    df_clean['Net_Revenue'] = round(df_clean['Gross_Revenue'] - df_clean['Total_Discount_Value'], 2)
    df_clean['Total_Cost'] = round((df_clean['Gross_Revenue'] * 0.65) + df_clean['Shipping_Cost'], 2) 
    df_clean['Net_Profit'] = round(df_clean['Net_Revenue'] - df_clean['Total_Cost'], 2)
    
    df_clean['Order_Value_Segment'] = pd.cut(
        df_clean['Net_Revenue'], 
        bins=[0, 100, 500, float('inf')], 
        labels=['LOW VALUE', 'MID VALUE', 'HIGH VALUE']
    )
    
    output_target = "cleaned_sales_dataset.csv"
    df_clean.to_csv(output_target, index=False)
    
    logging.info("=======================================================")
    logging.info("[SUCCESS] PIPELINE EXECUTION SUCCESSFUL")
    logging.info("=======================================================")
    logging.info(f"Raw Input Rows     : {initial_row_count}")
    logging.info(f"Cleaned Output Rows: {df_clean.shape[0]}")
    logging.info(f"Total Columns Built: {df_clean.shape[1]}")
    logging.info(f"Output Target Paths: '{output_target}' & 'data_dictionary.csv'")

if __name__ == "__main__":
    if os.path.exists("raw_sales_data.csv"):
        os.remove("raw_sales_data.csv")
    run_data_wrangling_pipeline()