import pandas as pd
from pathlib import Path

'''The data contains a lot of columns that we dont actually need, hence we only keep columns that are relevant for our analysis
we specify them below. H stands for Home team and A stands for Away team'''

#Columns we need for the model and odds analysis
COLUMNS_TO_KEEP = [
    'Div', 'Date', 'HomeTeam', 'AwayTeam',
    'FTHG', 'FTAG', 'FTR',          #full time goals + result
    'HTHG', 'HTAG', 'HTR',          #half time goals + result
    'HS', 'AS', 'HST', 'AST',       #shots + shots on target for home (H) and away (A) team
    'HF', 'AF', 'HC', 'AC',         #fouls + corners
    'HY', 'AY', 'HR', 'AR',         #yellow + red cards
    'B365H', 'B365D', 'B365A',      #Bet365 odds
    'MaxH', 'MaxD', 'MaxA',         #best available odds
    'AvgH', 'AvgD', 'AvgA',         #average odds
]

def load_season(filepath: Path, league: str) -> pd.DataFrame:
    """
    Load a single season CSV, keep relevant columns,
    drop unplayed matches, and tag with league + season.
    """

    #Create a pandas dataframe out of the CSV file
    df = pd.read_csv(filepath, encoding='utf-8-sig')

    #Keep only columns that exist in this file, so the relevant columns (some seasons miss a few)
    cols = []
    for c in COLUMNS_TO_KEEP:
        if c in df.columns:
            cols.append(c)
    df = df[cols].copy()

    #Drop rows where goals are missing (unplayed matches)
    df = df.dropna(subset=['FTHG', 'FTAG'])

    #Parse dates properly using to_datetime function. 
    #pd.to_datetime() converts that string into a real date object that pandas understands as time
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

    #Tag with league and season (derived from filename, e.g. "2024-25"). these are new columns
    df['League'] = league
    raw = filepath.stem  #e.g N12223
    year_part = raw[-4:] #e.g 2223
    df['Season'] = f"20{year_part[:2]}-{year_part[2:]}"  # e.g. '2022-23'


    return df


def load_league(data_dir: Path, league: str) -> pd.DataFrame:
    """
    Load all seasons for a league from a folder and combine into one DataFrame.
    """

    #Get all relevant csv files, that is why we use a wildcard * to get all csv files from the particular league
    #csv_files is an object with the amount of elements as the amount of csv files in it (need this to loop through in a bit)
    csv_files = sorted(data_dir.glob('*.csv'))

    #Return an error when there are no csv files specified
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    seasons = []
    for f in csv_files:
        seasons.append(load_season(f, league))

    #Paste all records from the csv_files together in one big csv file
    df = pd.concat(seasons, ignore_index=True)

    return df


def load_all_data(base_dir: Path) -> pd.DataFrame:
    """
    Load Premier League and Eredivisie data and combine into one DataFrame.
    """
    #We want to load all premier league data that we have
    pl = load_league(base_dir / 'premier_league', league='Premier League')

    #We want to load all eredivisie data that we have
    ered = load_league(base_dir / 'eredivisie', league='Eredivisie')

    #Get all the records from the premier league data and the eredivisie data into one dataframe. The concat function takes as input a list with its elements and concatenates the elements inside the list
    df = pd.concat([pl, ered], ignore_index=True)

    #Sort records based on date (intuitive)
    df = df.sort_values('Date').reset_index(drop=True)

    return df

