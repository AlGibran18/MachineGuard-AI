"""Product mark and card styles that the Streamlit theme options do not cover."""

SHIELD = (
    '<path d="M16 2 28 6v9c0 7.6-5 12.7-12 15C9 27.7 4 22.6 4 15V6z" fill="#0F8F84" stroke="#7FE0D5" stroke-width="1.5"/>'
    '<path d="M8.5 16h4l2.2-6 3.6 11 2.2-5h3" fill="none" stroke="#fff" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
)
ICON = f'<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">{SHIELD}</svg>'
LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="32" viewBox="0 0 200 32">'
    f'{SHIELD}<text x="40" y="22" fill="#fff" font-family="Source Sans, Source Sans Pro, Arial, sans-serif" font-size="19" '
    'font-weight="600">MachineGuard AI</text></svg>'
)

# Containers opt in through their key, which Streamlit exposes as an st-key-* class.
STYLES = """
<style>
[data-testid="stApp"], [data-testid="stHeader"] {background: #EDF2F5;}
[class*="st-key-card_"] {background: #FFFFFF; box-shadow: 0 1px 2px rgba(11, 31, 46, .06);}
[class*="st-key-card_kpi_"] {border-left-width: 4px;}
[class*="st-key-card_kpi_danger_"] {border-left-color: #C62F36;}
[class*="st-key-card_kpi_warning_"] {border-left-color: #C77700;}
[class*="st-key-card_kpi_good_"] {border-left-color: #0F8F84;}
[data-testid="stMetricValue"] {font-weight: 600; font-variant-numeric: tabular-nums;}
[data-testid="stMainBlockContainer"] {padding-top: 3.5rem; max-width: 1500px;}
</style>
"""
