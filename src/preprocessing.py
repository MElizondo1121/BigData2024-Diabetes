import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pyspark.sql.functions import sum as _sum
from pyspark.sql.functions import when, col
from pyspark.sql.types import DateType, StringType, IntegerType, LongType, FloatType, DoubleType
import sys
import os
import numpy as np
from pyspark.sql import types as T
from pyspark.sql import functions as F
from pyspark.sql import SparkSession
import logging
import time
from joblib import Parallel, delayed
import cProfile
import category_encoders as ce



logging.basicConfig(filename='program_log_pre.txt', level=logging.INFO)

def log_time_and_step(step_name):
    logging.info(f"{step_name}: {time.ctime()}")

def load_data(spark):
    log_time_and_step("Loading Data")
    csv_file_path = "oasis_diabetics.csv"
    df = spark.read.csv(csv_file_path, header=True, inferSchema=True)#.sample(0.1,seed=42)
    return df

def frequency_encoding(df, columns):
    for col in columns:
        freq_encoding = df[col].value_counts().to_dict()
        df[f'{col}_freq'] = df[col].map(freq_encoding)
    return df

def mode_or_mean(series):
    mode_value = series.mode()
    if not mode_value.empty:
        return mode_value.iloc[0]
    else:
        return series.mean()

def prepare_data(df):
    log_time_and_step("Preparing Data")
    numerical_columns = ['AGE', 'DAYS_BETWEEN_VISITS', 'M1060_WEIGHT', 'M1060_HEIGHT']
    date_columns = ['ASMTFFDT', 'SBMSSNDT', 'M0030', 'M0066', 'M0903', 'M0906']

    for col_name in date_columns:
        df = df.withColumn(col_name, col(col_name).cast(DateType()))
    cols_drop= ['Diabetes_targetLabel', 'M0032RNA']
    df = df.drop(*cols_drop)

    cols_over = ['CLCHPSCD','FACINTID','HHSMTNTD','SBMHPSCD','M0010','M0016','M0060',
                 'M2200_THRPY_NEED_NUM','M1017_CHGREG_ICD1','M1021_PRI_DGN_ICD',
                 'M1023_OTH_DGN1_ICD','M1023_OTH_DGN2_ICD','M1023_OTH_DGN3_ICD',
                 'M1023_OTH_DGN4_ICD','M1023_OTH_DGN5_ICD_I10','HHA_AGNCY_ID']
    dummies = ['STATE_ID', 'M0050', 'M0069', 'M0080', 'M0140AIN', 'M0140ASN', 'M0140BLK',
     'M0140HSP', 'M0140HPI', 'M0140WHT', 'M0150C', 'M0150D', 'M0110ETM', 'M1000_DC_IPPS_14_DA',
     'M1000_DC_IRF_14_DA', 'M1000_DC_LTC_14_DA', 'M1000_DC_LTCH_14_DA', 'M1000_DC_OTH_14_DA',
     'M1000_DC_PSYCH_14_DA', 'M1000_DC_SNF_14_DA', 'M1000_DC_NON_14_DA', 'M1030_THH_ENT_NUTR',
     'M1030_THH_IV_INFUS', 'M1030_THH_NONE_ABV', 'M1030_THH_PAR_NUTR', 'M1034_PTNT_OVRAL_STUS',
     'M1036_RSK_ALCOHOL', 'M1036_RSK_DRUGS', 'M1036_RSK_NONE', 'M1036_RSK_OBESITY', 'M1036_RSK_SMOKING',
     'M1036_RSK_UK', 'M1100_PTNT_LVG_STUTN', 'M1200_VISION', 'M1210_HEARG_ABLTY', 'M1220_UNDRSTG_VERBAL_CNTNT',
     'M1230_SPEECH', 'M1240_FRML_PAIN_ASMT', 'M1242_PAIN_FREQ_ACTVTY_MVMT', 'M1300_PRSR_ULCR_RISK_ASMT',
     'M1302_RISK_OF_PRSR_ULCR', 'M1306_UNHLD_STG2_PRSR_ULCR', 'M1322_NBR_PRU_STG1', 'M1324_STG_PRBL_PRU',
     'M1330_STAS_ULCR_PRSNT', 'M1340_SRGCL_WND_PRSNT', 'M1350_LESION_OPEN_WND', 'M1400_WHEN_DYSPNIC',
     'M1410_RESPTX_AIRPR', 'M1410_RESPTX_NONE', 'M1410_RESPTX_OXYGN', 'M1410_RESPTX_VENT', 'M1600_UTI',
     'M1610_UR_INCONT', 'M1615_INCNTNT_TIMING', 'M1620_BWL_INCONT', 'M1630_OSTOMY', 'M1700_COG_FUNCTION',
     'M1710_WHEN_CONFUSD', 'M1720_WHEN_ANXIOUS', 'M1730_STDZ_DPRSN_SCRNG', 'M1730_PHQ2_DPRSN',
     'M1730_PHQ2_LACK_INTRST', 'M1740_BD_DELUSIONS', 'M1740_BD_IMP_DCSN', 'M1740_BD_MEM_DFICT',
     'M1740_BD_NONE', 'M1740_BD_PHYSICAL', 'M1740_BD_SOC_INAPP', 'M1740_BD_VERBAL', 'M1745_BEH_PROB_FRQ',
     'M1750_REC_PSYCH', 'M1800_CU_GROOMING', 'M1810_CU_DRESS_UPR', 'M1820_CU_DRESS_LOW', 'M1830_CRNT_BATHG',
     'M1840_CUR_TOILTG', 'M1845_CUR_TOILTG_HYGN', 'M1850_CUR_TRNSFRNG', 'M1860_CRNT_AMBLTN',
     'M1870_CU_FEEDING', 'M1880_CU_PREP_MEAL', 'M1890_CU_PHONE_USE', 'M1900_PRIOR_ADLIADL_AMBLTN',
     'M1900_PRIOR_ADLIADL_HSEHOLD', 'M1900_PRIOR_ADLIADL_SELF', 'M1900_PRIOR_ADLIADL_TRNSFR',
     'M1910_MLT_FCTR_FALL_RISK_ASMT', 'M2010_HIGH_RISK_DRUG_EDCTN', 'M2020_CRNT_MGMT_ORAL_MDCTN',
     'M2030_CRNT_MGMT_INJCTN_MDCTN', 'M2040_PRIOR_MGMT_INJCTN_MDCTN', 'M2040_PRIOR_MGMT_ORAL_MDCTN',
     'M2110_ADL_IADL_ASTNC_FREQ', 'M2200_THRPY_NEED_NA_NUM', 'M2250_PLAN_SMRY_FALL_PRVNT','M2250_PLAN_SMRY_DPRSN_INTRVTN',
     'M2250_PLAN_SMRY_DBTS_FT_CARE', 'M2250_PLAN_SMRY_PAIN_INTRVTN', 'M2250_PLAN_SMRY_PTNT_SPECF',
     'M2250_PLAN_SMRY_PRSULC_TRTMT', 'M2250_PLAN_SMRY_PRSULC_PRVNT', 'M2410_INPAT_FAC', 'M1017_CHGREG_ICD_NA',
     'M1021_PRI_DGN_SEV', 'M1023_OTH_DGN1_SEV', 'M1023_OTH_DGN2_SEV', 'M1023_OTH_DGN3_SEV', 'M1023_OTH_DGN4_SEV',
     'M1023_OTH_DGN5_SEV_I10', 'M1033_HOSP_RISK_HSTRY_FALLS', 'M1033_HOSP_RISK_WGHT_LOSS',
     'M1033_HOSP_RISK_MLTPL_HOSPZTN', 'M1033_HOSP_RISK_PLTPL_ER_VSTS', 'M1033_HOSP_RISK_RCNT_DCLN',
     'M1033_HOSP_RISK_CMPLY_MED_INSTR', 'M1033_HOSP_RISK_5PLUS_MDCTN', 'M1033_HOSP_RISK_EXHAUSTION',
     'M1033_HOSP_RISK_OTHR', 'M1033_HOSP_RISK_NONE_ABOVE', 'M2102_CARE_TYPE_SRC_ADL', 'M2102_CARE_TYPE_SRC_IADL',
     'M2102_CARE_TYPE_SRC_MDCTN', 'M2102_CARE_TYPE_SRC_PRCDR', 'M2102_CARE_ASTNC_EQUIP_CD', 'M2102_CARE_TYPE_SRC_SPRVSN',
     'M2102_CARE_TYPE_SRC_ADVCY', 'GG0170C_MBLTY_DSCHRG_GOAL_CD', 'GG0170C_MBLTY_PRFMNC_CD', 'M1028_ACTV_DGNS_DML_IND',
     'M1028_ACTV_DGNS_IND', 'M1501_SYMTM_HRT_FAILR_PTNTS', 'M2001_DRUG_RGMN_RVW', 'M2005_MDCTN_INTRVTN',
     'M2016_DRUG_EDCTN_INTRVTN', 'M2301_EMER_USE_AFTR_LAST_ASMT', 'M2401_INTRVTN_SMRY_DBTS_FT', 'M2401_INTRVTN_SMRY_DPRSN',
     'M2401_INTRVTN_SMRY_FALL_PRVNT', 'M2401_INTRVTN_SMRY_PAIN_MNTR', 'M2401_INTRVTN_SMRY_PRSULC_PRVN',
     'M2401_INTRVTN_SMRY_PRSULC_WET']


    columns_to_select = ['BENE_ID', 'ASMT_ID', 'READMISSION'] + dummies
    df_cats = df.select(columns_to_select).toPandas()
    log_time_and_step("Preparing OneHot Data")
    onehot = pd.get_dummies(df_cats[dummies], dtype=int)
    df_cats_dropped = df_cats[['BENE_ID', 'ASMT_ID', 'READMISSION']]
    df_under_55 = pd.concat([df_cats_dropped, onehot], axis=1).drop_duplicates(subset=['BENE_ID', 'ASMT_ID', 'READMISSION'])
    log_time_and_step("Binary Encoding Data")
    columns_to_select = ['BENE_ID', 'ASMT_ID', 'READMISSION'] + cols_over
    df_cats = df.select(columns_to_select).toPandas()
    binary_encoder = ce.BinaryEncoder(cols=cols_over)
    df_cats_binary = binary_encoder.fit_transform(df_cats).drop_duplicates(subset=['BENE_ID', 'ASMT_ID', 'READMISSION'])
    log_time_and_step("Frequency Encoding Data")
    df_cats_freq = frequency_encoding(df_cats, cols_over)
    df_freq_cats = df_cats_freq.drop(cols_over, axis=1).drop_duplicates(subset=['BENE_ID', 'ASMT_ID', 'READMISSION'])
    log_time_and_step("Merging Categorical Data")
    df_cats_freq = pd.merge(df_under_55, df_freq_cats, on=['BENE_ID','ASMT_ID', 'READMISSION'], how='inner').drop_duplicates().fillna(0)
    df_binary_cats = pd.merge(df_under_55, df_cats_binary, on=['BENE_ID','ASMT_ID', 'READMISSION'], how='inner').drop_duplicates().fillna(0)
    log_time_and_step("Merging Numerical Data")
    columns_to_select = ['BENE_ID', 'ASMT_ID', 'READMISSION'] + numerical_columns

    df_nums = df.select(columns_to_select).toPandas()
    df_binary_all = pd.merge(df_nums, df_binary_cats, on=['BENE_ID', 'ASMT_ID', 'READMISSION'], how='inner').drop_duplicates()
    df_freq_all = pd.merge(df_nums, df_cats_freq, on=['BENE_ID', 'ASMT_ID', 'READMISSION'], how='inner').drop_duplicates()

    log_time_and_step("Numerical Cols Formatting")
    df_binary_all[numerical_columns] = df_binary_all[numerical_columns].replace("", np.nan)
    df_freq_all[numerical_columns] = df_freq_all[numerical_columns].replace("", np.nan)
    df_binary_all[numerical_columns] = df_binary_all[numerical_columns].apply(pd.to_numeric, errors='ignore')
    df_freq_all[numerical_columns] = df_freq_all[numerical_columns].apply(pd.to_numeric, errors='ignore')
    means = df_binary_all[numerical_columns].mean()
    df_binary_all[numerical_columns] = df_binary_all[numerical_columns].fillna(means)

    means = df_freq_all[numerical_columns].mean()
    df_freq_all[numerical_columns] = df_freq_all[numerical_columns].fillna(means)

    df_freq_all['number_of_visits'] = df_freq_all.groupby('BENE_ID')['ASMT_ID'].transform('count')
    df_binary_all['number_of_visits'] = df_freq_all.groupby('BENE_ID')['ASMT_ID'].transform('count')

    log_time_and_step("Mode or Mean - Patient level")
    df_freq_all = df_freq_all.groupby(['BENE_ID', 'READMISSION']).agg(mode_or_mean).reset_index()
    df_binary_all = df_binary_all.groupby(['BENE_ID', 'READMISSION']).agg(mode_or_mean).reset_index()

    log_time_and_step("Finishing Preparing Data")
    return df_binary_all, df_freq_all

def main():
    start_time = time.time()
    log_time_and_step("Start Program")
    spark = SparkSession.builder \
      .appName("OASIS_Base") \
      .getOrCreate()
    spark.conf.set("spark.sql.debug.maxToStringFields", 1000)
    spark.sparkContext.setLogLevel("ERROR")

    df = load_data(spark)
    binary_data, freq_data = prepare_data(df)
    freq_data.to_csv("OASIS_CLEANED_frequencyEncode.csv",index=False)
    binary_data.to_csv("OASIS_CLEANED_binaryEncode.csv",index=False)


    spark.stop()  # Stop the Spark session when done
    log_time_and_step("End Program")
    logging.info(f"Total Time: {time.time() - start_time:.2f} seconds")

    # Profile the code

if __name__ == "__main__":
    cProfile.run('main()')
