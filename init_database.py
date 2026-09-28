oimport sqlite3
import os 
from dotenv import load_dotenv 
load_dotenv() 
DATABASE_PASSWORD = os.getenv("DATABASE_PASSWORD") 
user_password = "" 
while user_password != DATABASE_PASSWORD:
	user_password = input("Enter the database's password: ") 
	if user_password != DATABASE_PASSWORD:
		print("Incorrect Password, please try again") 
conn = sqlite3.connect("users.db")
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS users (UserId INTEGER PRIMARY KEY, Username VARCHAR(255),Password VARCHAR(255))")
conn.commit()
conn.close()
<<<<<<< HEAD
print("Database created")

