from src.logger import log_info, log_error 


def clean_data(df):
        
    try :
        # --> Remove duplicates
        df = df.drop_duplicates(subset="url")
        # --> type object to string
        lstr = ["price_category", "size_category", "district", "city", "url"]
        for col in lstr:
            df[col] = df[col].astype(str)
        df = df[df["surface"] < 1000]

        log_info("Data cleaned successfully")
        return df

    except Exception as e:
        log_error(f"Error cleaning data: {str(e)}")
        raise

def handle_missing_values(df):

    try :  

        def fill_group_median(series):
            if series.notnull().sum() > 0:
                return series.fillna(series.median())
            return series

        # --> Latitude
        df["latitude"] = df.groupby(
            ["city", "district"]
        )["latitude"].transform(fill_group_median)
        # --> Longitude
        df["longitude"] = df.groupby(
            ["city", "district"]
        )["longitude"].transform(fill_group_median)
        # --> Global fallback
        df["latitude"] = df["latitude"].fillna(
            df["latitude"].median()
        )
        df["longitude"] = df["longitude"].fillna(
            df["longitude"].median()
        )

        log_info("Missing values handled successfully")
        return df

    except Exception as e:
        log_error(f"Error handling missing values: {str(e)}")
        raise