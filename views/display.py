from rich.console import Console
from rich.table import Table
import pandas as pd

console = Console()

def display_predictions(df: pd.DataFrame, league: str) -> None:
    """Display match predictions in a Rich table."""

    #Create the table object with a title, league is needed as input so that we can put it in the title
    table = Table(title=f"{league} — Match Predictions", header_style="bold cyan")

    #Add columns to the table (not yet populating them)
    table.add_column("Date", style="dim")
    table.add_column("Home Team", style="bold")
    table.add_column("Away Team", style="bold")
    table.add_column("λ Home", justify="right")
    table.add_column("λ Away", justify="right")
    table.add_column("Home %", justify="right", style="green")
    table.add_column("Draw %", justify="right", style="yellow")
    table.add_column("Away %", justify="right", style="red")

    #Populate the columns of the table via our input dataframe
    for _, row in df.iterrows():
        table.add_row(
            str(row['Date'].date()),
            row['HomeTeam'],
            row['AwayTeam'],
            f"{row['lambda_home']:.2f}",
            f"{row['lambda_away']:.2f}",
            f"{row['model_home']*100:.1f}%",
            f"{row['model_draw']*100:.1f}%",
            f"{row['model_away']*100:.1f}%",
        )

    #Show table in cmd
    console.print(table)


def display_value_bets(df: pd.DataFrame, league: str) -> None:
    """Display value bets in a Rich table."""

    #This is to determine in a bit which outcome has the best EV per row. It is purely for efficiency reasons, so we don't have to check all three outcomes for each row. Instead we can just check the one with the highest EV and then use this map to get the corresponding label and columns.
    outcome_map = {
        'EV_home': ('Home Win', 'model_home', 'implied_home'),
        'EV_draw': ('Draw',     'model_draw',  'implied_draw'),
        'EV_away': ('Away Win', 'model_away',  'implied_away'),
    }

    #Create table object with title
    table = Table(title=f"{league} — Value Bets", header_style="bold magenta")

    #Specify the columns of interest
    table.add_column("Date", style="dim")
    table.add_column("Home Team", style="bold")
    table.add_column("Away Team", style="bold")
    table.add_column("Bet", style="cyan")
    table.add_column("Model %", justify="right", style="green")
    table.add_column("Implied %", justify="right", style="red")
    table.add_column("EV", justify="right", style="bold yellow")

    #Populate the table by looping over the rows in the input dataframe
    for _, row in df.iterrows():
        #Find which outcome has the highest EV
        best_col = max(['EV_home', 'EV_draw', 'EV_away'], key=lambda c: row[c])

        #best_col is now one of the three strings above which is used to specify the columns that we need in the "outcome_map"
        label, model_col, implied_col = outcome_map[best_col]

        #Now populate the table
        table.add_row(
            str(row['Date'].date()),
            row['HomeTeam'],
            row['AwayTeam'],
            label,
            f"{row[model_col]*100:.1f}%",
            f"{row[implied_col]*100:.1f}%",
            f"{row['best_ev']*100:.1f}%",
        )

    #Print the table
    console.print(table)