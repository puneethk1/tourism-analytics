# Tourism Experience Analytics
    pip install -r requirements.txt
    python pipeline.py      # cleans data, runs SQL and stats, trains, saves outputs/
    streamlit run app.py
Deploy: push to GitHub (include outputs/), then create an app on Streamlit Community Cloud with app.py. Use Python 3.12.

## Cleaning steps
- City "-" and blanks -> "Unknown"; missing CityId -> 0; text trimmed.
- Duplicate TransactionIds dropped; ratings limited to 1-5 and months to 1-12.
- Joined transactions with user, location, Item and Type tables (row count unchanged).
- Item.xlsx used: it covers every attraction in the transactions.
- Rating is the target, so it is left unscaled; features are scaled for the linear models.
