import pandas as pd

def load_and_clean_data(filepath):
    df = pd.read_csv(filepath)
    
    # Example cleaning steps
    # 1. Fill missing numeric values
    numeric_cols = ['Age','Annual_Income','Current_Savings','Contribution_Amount',
                    'Employer_Contribution','Total_Annual_Contribution','Years_Contributed',
                    'Annual_Return_Rate','Volatility','Fees_Percentage',
                    'Projected_Pension_Amount','Expected_Annual_Payout','Inflation_Adjusted_Payout',
                    'Years_of_Payout','Transaction_Amount','Anomaly_Score','Debt_Level',
                    'Monthly_Expenses','Savings_Rate','Portfolio_Diversity_Score']
    df[numeric_cols] = df[numeric_cols].fillna(0)

    # 2. Fill missing categorical values
    categorical_cols = ['Gender','Country','Employment_Status','Investment_Type','Fund_Name',
                        'Marital_Status','Education_Level','Health_Status','Home_Ownership_Status',
                        'Investment_Experience_Level','Financial_Goals','Insurance_Coverage',
                        'Tax_Benefits_Eligibility','Government_Pension_Eligibility',
                        'Private_Pension_Eligibility','Pension_Type','Withdrawal_Strategy',
                        'Transaction_Channel','IP_Address','Device_ID','Geo_Location']
    df[categorical_cols] = df[categorical_cols].fillna('Unknown')

    # 3. Ensure correct data types
    df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'], errors='coerce')

    return df
