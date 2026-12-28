import pandas as pd
import numpy as np

def aggregate_fun(data,col,agg_dict):
    df=(data.groupby(col).agg(agg_dict).reset_index())
    return df
def jan_dec_diff(data):
    jan_data=data.groupby("id").first().reset_index()
    dec_data=data.groupby("id").last().reset_index()
    diff_data=pd.merge(jan_data.rename(columns={"price_off_peak_var":"jan_var","price_off_peak_fix":"jan_fix"}),dec_data,on="id")
    diff_data["off_peak_var_jan_dec"]=diff_data["jan_var"]-diff_data["price_off_peak_var"]
    diff_data["off_peak_fix_jan_dec"]=diff_data["jan_fix"]-diff_data["price_off_peak_fix"]
    diff_data.drop(columns=["price_off_peak_var","price_off_peak_fix","jan_var","jan_fix","price_date_y","price_date_x"],inplace=True)
    return diff_data
def cycles(data,col1,col2,desc="mean_by_month"):
    new_col=desc+col1+"_"+col2
    data[new_col]=data[col1]-data[col2]
    return data

def rare_samples_checking(data,col,min_samples=100):
    value_count_dict=data[col].value_counts().to_dict()
    cat_list=[]
    for v, i in value_count_dict.items():
        if i>=min_samples:
            cat_list.append(v)
    return cat_list


def join_tables(df1,df2,merge_col):
    df=pd.merge(df1,df2,on=merge_col)
    return df


def encode_has_gas(col):
    # training CSV holds "t"/"f", the /predict API sends a bool
    encoded=col.map({"t":1,"f":0,True:1,False:0})
    if encoded.isna().any():
        raise ValueError(f"Unexpected has_gas values: {col[encoded.isna()].unique().tolist()}")
    return encoded.astype(int)


def learn_categories(client_data):
    """Common channel/origin values. Learned at training time and reused when serving."""
    return {
        "channel_sales": rare_samples_checking(client_data,"channel_sales"),
        "origin_up": rare_samples_checking(client_data,"origin_up"),
    }


def data_pre_processing(client_data,price_data,categories):
    """Build the feature table: exactly one row per customer id."""
    client_data=client_data.copy()
    price_data=price_data.copy()
    client_date_columns=["date_activ","date_end","date_modif_prod","date_renewal"]
    for d in client_date_columns:
        client_data[d]=pd.to_datetime(client_data[d],format='%Y-%m-%d')
    client_data["has_gas"]=encode_has_gas(client_data["has_gas"])
    price_data["price_date"]=pd.to_datetime(price_data["price_date"],format='%Y-%m-%d')
    monthly_price=aggregate_fun(price_data,["id","price_date"],{
        "price_off_peak_var": "mean",
        "price_off_peak_fix": "mean"
    })
    diff_data=jan_dec_diff(monthly_price)
    final_data=join_tables(diff_data,client_data,"id")
    price_avgs=aggregate_fun(price_data,["id"],{"price_off_peak_var":"mean","price_peak_var":"mean","price_mid_peak_var":"mean","price_off_peak_fix":"mean","price_peak_fix":"mean","price_mid_peak_fix":"mean"})
    price_avgs=cycles(price_avgs,"price_off_peak_var","price_peak_var","mean")
    price_avgs=cycles(price_avgs,"price_peak_var","price_mid_peak_var","mean")
    price_avgs=cycles(price_avgs,"price_off_peak_var","price_mid_peak_var","mean")
    price_avgs=cycles(price_avgs,"price_off_peak_fix","price_peak_fix","mean")
    price_avgs=cycles(price_avgs,"price_peak_fix","price_mid_peak_fix","mean")
    price_avgs=cycles(price_avgs,"price_off_peak_fix","price_mid_peak_fix","mean")
    final_data=join_tables(final_data,price_avgs,"id")
    prices_agg_monthly=aggregate_fun(price_data,["id","price_date"],{"price_off_peak_var":"mean","price_peak_var":"mean","price_mid_peak_var":"mean","price_off_peak_fix":"mean","price_peak_fix":"mean","price_mid_peak_fix":"mean"})
    prices_agg_monthly=cycles(prices_agg_monthly,"price_off_peak_var","price_peak_var","monthly_mean")
    prices_agg_monthly=cycles(prices_agg_monthly,"price_peak_var","price_mid_peak_var","monthly_mean")
    prices_agg_monthly=cycles(prices_agg_monthly,"price_off_peak_var","price_mid_peak_var","monthly_mean")
    prices_agg_monthly=cycles(prices_agg_monthly,"price_off_peak_fix","price_peak_fix","monthly_mean")
    prices_agg_monthly=cycles(prices_agg_monthly,"price_peak_fix","price_mid_peak_fix","monthly_mean")
    prices_agg_monthly=cycles(prices_agg_monthly,"price_off_peak_fix","price_mid_peak_fix","monthly_mean")
    prices_agg_monthly.drop(columns=["price_date","price_off_peak_var","price_peak_var","price_mid_peak_var","price_off_peak_fix","price_peak_fix","price_mid_peak_fix"],inplace=True)
    # Collapse the ~12 monthly rows to one per customer (largest monthly gap). Joining them
    # back as they are repeats each customer ~12 times and leaks customers across the split.
    prices_agg_monthly=prices_agg_monthly.groupby("id").max().reset_index()
    prices_agg_monthly=prices_agg_monthly.rename(columns=lambda c:c.replace("monthly_mean","monthly_max_"))
    final_data=join_tables(final_data,prices_agg_monthly,"id")
    if final_data["id"].duplicated().any():
        raise ValueError("Expected one row per customer id after pre-processing")
    final_data["Tenure"]=((final_data["date_end"]-final_data["date_activ"]).dt.days//365)

    # Fixed list from training: counting categories here would drop them all for one customer
    for c in categories["channel_sales"]:
        final_data[c]=(final_data["channel_sales"]==c).astype(int)
    for c in categories["origin_up"]:
        final_data[f"origin_up_{c}"]=(final_data["origin_up"]==c).astype(int)

    final_data=final_data.drop(columns=["channel_sales","origin_up"])
    final_data=final_data.drop(columns=["date_activ","date_end","date_modif_prod","date_renewal"])

    return final_data
