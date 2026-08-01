import sqlite3

conn = sqlite3.connect("customer.db")

cur = conn.cursor()

cur.execute("""
    CREATE TABLE customers (
    first_name TEXT
    last_name TEXT
    email TEXT
)
""")

conn.commit()
conn.close()
