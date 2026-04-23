import pandas as pd
import sqlite3

def init_db():
    print("Reading hiring_data.csv...")
    try:
        df = pd.read_csv('hiring_data.csv')
    except FileNotFoundError:
        print("Error: hiring_data.csv not found.")
        return

    print("Connecting to SQLite database hiring.db...")
    conn = sqlite3.connect('hiring.db')
    
    print("Saving data to 'candidates' table...")
    df.to_sql('candidates', conn, if_exists='replace', index=False)
    
    print(f"Successfully loaded {len(df)} records into the database.")
    conn.close()

if __name__ == '__main__':
    init_db()
