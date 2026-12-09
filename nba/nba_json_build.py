from nba_api.stats.endpoints import playergamelog, teamyearbyyearstats
from nba_api.stats.static import players, teams
import pandas as pd
import json
from datetime import datetime
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# -------------------------
# 1. Find player ID
# -------------------------
player_dict = players.find_players_by_full_name('LeBron James')[0]
player_id = player_dict['id']

# -------------------------
# 2. Fetch player game logs
# -------------------------
gamelog = playergamelog.PlayerGameLog(player_id=player_id, season='2024-25')
df = gamelog.get_data_frames()[0]

# Sort by date oldest -> newest
df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
df = df.sort_values('GAME_DATE').reset_index(drop=True)

# -------------------------
# 3. Define points tiers
# -------------------------
def points_tier(points):
    if points < 10:
        return "Low"
    elif 10 <= points < 20:
        return "Medium"
    elif 20 <= points < 30:
        return "High"
    else:
        return "Elite"

# -------------------------
# 4. Fetch opponent season stats (simplified)
# -------------------------
# Precompute opponent season stats from teamyearbyyearstats
team_list = teams.get_teams()
team_stats_dict = {}
for team in team_list:
    try:
        stats = teamyearbyyearstats.TeamYearByYearStats(
            team_id=team['id'], season='2024-25'
        ).get_data_frames()[0]
        team_stats_dict[team['abbreviation']] = stats.iloc[0].to_dict()
    except:
        continue

# -------------------------
# 5. Create samples with last game and last 5 avg
# -------------------------
samples = []

for i in range(5, len(df)):
    last_5 = df.iloc[i-5:i]  # last 5 games
    last_game = df.iloc[i-1]  # previous game
    current_game = df.iloc[i]

    # Rolling averages
    avg_pts = last_5['PTS'].mean()
    avg_fga = last_5['FGA'].mean()
    avg_fg_pct = last_5['FG_PCT'].mean()
    avg_three_pt_made = last_5['FG3M'].mean()
    avg_three_pt_pct = last_5['FG3_PCT'].mean()
    avg_ft_pct = last_5['FT_PCT'].mean()
    avg_minutes = last_5['MIN'].mean()

    # Last game stats
    last_game_pts = int(last_game['PTS'])
    last_game_fga = int(last_game['FGA'])
    last_game_minutes = float(last_game['MIN'])

    # Days rest
    days_rest = (current_game['GAME_DATE'] - last_game['GAME_DATE']).days
    back_to_back = days_rest == 1

    # Opponent
    opp_team = current_game['MATCHUP'].split(' ')[2]
    opp_stats = team_stats_dict.get(opp_team, {})
    
    sample = {
        "player_stats": {
            "pts_avg_last_5": float(avg_pts),
            "fga_avg_last_5": float(avg_fga),
            "fg_pct_avg_last_5": float(avg_fg_pct),
            "three_pt_made_avg_last_5": float(avg_three_pt_made),
            "three_pt_pct_avg_last_5": float(avg_three_pt_pct),
            "ft_pct_avg_last_5": float(avg_ft_pct),
            "minutes_avg_last_5": float(avg_minutes),
            #"last_game_pts": last_game_pts,
            #"last_game_fga": last_game_fga,
            "last_game_minutes": last_game_minutes
        },
        "game_context": {
            "home_game": True if current_game['MATCHUP'].split(' ')[1] == 'vs.' else False,
            "days_rest": int(days_rest),
            "back_to_back_flag": bool(back_to_back),
            "game_number_in_season": int(i+1)
        },
        "opponent_defense": {
            "opp_team": opp_team
        },
        "result": points_tier(current_game['PTS'])
    }

    samples.append(sample)

# -------------------------
# 6. Save JSON
# -------------------------
DATA_DIR.mkdir(parents=True, exist_ok=True)
with open(DATA_DIR / 'lebron_games.json', 'w') as f:
    json.dump(samples, f, indent=4)

print("✅ JSON file created with last game, last 5 avg, and opponent context!")
