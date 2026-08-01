import csv
import os
import sqlite3

DATABASE_PATH = "database/manifest.db"
# import pandas as pd
# df = pd.read_csv("data/manifest.csv")
# cols = df.columns
# print(", ".join(cols))

con = sqlite3.connect(DATABASE_PATH)
cur = con.cursor()
if not os.path.exists(DATABASE_PATH):
    cur.execute(
        """CREATE TABLE manifest(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL, 
        label REAL NOT NULL, 
        source_scene TEXT NOT NULL, 
        row INTEGER NOT NULL, 
        col INTEGER NOT NULL, 
        cloud_frac REAL NOT NULL, 
        ocean_frac REAL NOT NULL, 
        invalid_frac REAL NOT NULL, 
        artifact_score REAL NOT NULL
        )"""
    )
manifest_csv = open("data/manifest.csv")
contents = csv.reader(manifest_csv)
insert_records = "INSERT INTO manifest (filename, label, source_scene, row, col, cloud_frac, ocean_frac, invalid_frac, artifact_score) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"

cur.executemany(insert_records, contents)

data = cur.execute("SELECT * FROM manifest LIMIT 3").fetchall()
for row in data:
    print(row)
con.commit()
con.close()
