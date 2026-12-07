# Imports SQLite, which allows Python to create and manage databases
import sqlite3
# Imports os so the program can access environment variables
import os
# Imports load_dotenv to load variables from a .env file
from dotenv import load_dotenv
# Loads the environment variables stored in the .env file
load_dotenv()
# Retrieves the database password from the DATABASE_PASSWORD
# environment variable in the .env file
DATABASE_PASSWORD = os.getenv("DATABASE_PASSWORD")
# Initializes the user's password input as an empty string
user_password = ""
# Keeps asking for the password until the user enters the correct one
while user_password != DATABASE_PASSWORD:
    # Prompts the user to enter the database's password
    user_password = input("Enter the database's password: ")
    # Checks whether the entered password is incorrect
    if user_password != DATABASE_PASSWORD:
        # Displays an error message and repeats the loop
        print("Incorrect Password, please try again")
# Connects to the SQLite database file named users.db
# If the file does not exist, SQLite creates it automatically
conn = sqlite3.connect("users.db")
# Creates a cursor, which is used to execute SQL commands
cursor = conn.cursor()
# Creates the users table if it does not already exist
# UserId is an integer and the primary key for each user
# Username stores the user's username
# Password stores the user's password
# VARCHAR(255) specifies a maximum-style length of 255 characters
# in databases that enforce VARCHAR lengths
cursor.execute(
    "CREATE TABLE IF NOT EXISTS users ("
    "UserId INTEGER PRIMARY KEY, "
    "Username VARCHAR(255), "
    "Password VARCHAR(255))"
)
# Saves the database changes
conn.commit()
# Closes the connection to the database
conn.close()
# Prints a confirmation message after the database setup finishes
print("Database created")
