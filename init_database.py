import sqlite3
conn = sqlite3.connect("users.db")
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS users (UserId INTEGER PRIMARY KEY, Username VARCHAR(255),Password VARCHAR(255))")
conn.commit()
conn.close()
