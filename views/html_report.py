import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from datetime import date
from analytics.value import backtest



def chart_to_base64(fig) -> str:
    """Convert a matplotlib figure to a base64 encoded string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')



def generate_attack_chart(model: dict) -> str:
    """Bar chart of top 10 attack ratings."""
    attack = pd.Series(model['attack']).sort_values(ascending=True).tail(10)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    bars = ax.barh(attack.index, attack.values, color='#4cc9f0')
    ax.set_title('Top 10 Attack Ratings', color='white', fontsize=14, pad=15)
    ax.set_xlabel('Attack Parameter', color='white')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('#444')
    ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar, val in zip(bars, attack.values):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', color='white', fontsize=9)

    return chart_to_base64(fig)


def generate_defense_chart(model: dict) -> str:
    """Bar chart of top 10 defense ratings."""
    defense = pd.Series(model['defense']).sort_values(ascending=True).tail(10)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    bars = ax.barh(defense.index, defense.values, color='#f72585')
    ax.set_title('Top 10 Defense Ratings', color='white', fontsize=14, pad=15)
    ax.set_xlabel('Defense Parameter', color='white')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('#444')
    ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar, val in zip(bars, defense.values):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', color='white', fontsize=9)

    return chart_to_base64(fig)


def generate_ev_chart(value_bets: pd.DataFrame) -> str:
    """Horizontal bar chart of top 15 value bets by EV."""
    top = value_bets.head(15).copy()
    top['label'] = top['HomeTeam'] + ' vs ' + top['AwayTeam']
    top = top.sort_values('best_ev', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    bars = ax.barh(top['label'], top['best_ev'] * 100, color='#7209b7')
    ax.set_title('Top 15 Value Bets by EV', color='white', fontsize=14, pad=15)
    ax.set_xlabel('Expected Value (%)', color='white')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('#444')
    ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar, val in zip(bars, top['best_ev'].values):
        ax.text(val * 100 + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val*100:.1f}%', va='center', color='white', fontsize=9)

    return chart_to_base64(fig)


def generate_report(
    model: dict,
    value_bets: pd.DataFrame,
    predictions: pd.DataFrame,
    league: str,
    test_season: str,
    output_path: Path
) -> None:
    """Render the full HTML report and write to disk."""

    #Generate charts that we created above
    attack_chart = generate_attack_chart(model)
    defense_chart = generate_defense_chart(model)
    ev_chart = generate_ev_chart(value_bets)

    # Only backtest if results are available
    has_results = 'FTR' in predictions.columns and predictions['FTR'].notna().any()
    bt = backtest(predictions, value_bets) if has_results else None



    #Build top 5 attack and defense tables
    top_attack = pd.Series(model['attack']).sort_values(ascending=False).head(5)
    top_defense = pd.Series(model['defense']).sort_values(ascending=False).head(5)

    #Prepare value bets for template. the reason to define cols is to ensure that the order of the columns is consistent when we pass it to the template. This is important for rendering the table correctly in the HTML report.
    cols = ['Date', 'HomeTeam', 'AwayTeam', 'EV_home', 'EV_draw',
            'EV_away', 'best_ev', 'model_home', 'model_draw', 'model_away',
            'implied_home', 'implied_draw', 'implied_away']
    
    #The purpose of the outcome_map is to map the EV column names to human-readable labels for the betting outcomes. This is used later when we prepare the bets list for rendering in the HTML template.
    outcome_map = {
        'EV_home': 'Home Win',
        'EV_draw': 'Draw',
        'EV_away': 'Away Win',
    }

    bets = []
    for _, row in value_bets.iterrows():
        best_col = max(['EV_home', 'EV_draw', 'EV_away'], key=lambda c: row[c])
        label = outcome_map[best_col]
        model_col = best_col.replace('EV_', 'model_')
        implied_col = best_col.replace('EV_', 'implied_')
        bets.append({
            'date': str(row['Date'].date()),
            'home': row['HomeTeam'],
            'away': row['AwayTeam'],
            'bet': label,
            'model_pct': f"{row[model_col]*100:.1f}%",
            'implied_pct': f"{row[implied_col]*100:.1f}%",
            'ev': f"{row['best_ev']*100:.1f}%",
        })

    #Render template
    env = Environment(loader=FileSystemLoader('templates'))
    template = env.get_template('report.html')

    html = template.render(
        league=league,
        test_season=test_season,
        generated=date.today().strftime('%B %d, %Y'),
        top_attack=top_attack.items(),
        top_defense=top_defense.items(),
        attack_chart=attack_chart,
        defense_chart=defense_chart,
        ev_chart=ev_chart,
        bets=bets,
        bt = bt,
        has_results = has_results
    )

    output_path.write_text(html, encoding='utf-8')
    print(f"Report saved to {output_path}")