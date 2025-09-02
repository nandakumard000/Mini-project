import sqlite3
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
import pandas as pd
import attendance2 as attendance_module
app = Flask(__name__)
app.secret_key = 'your_unique_secret_key'  # Add this line

# Database setup
def init_db():
    with sqlite3.connect("users.db") as conn:
        cursor = conn.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
        """)
        conn.commit()

init_db()

@app.route("/", methods=["GET", "POST"])
def login_signup():
    if request.method == "POST":
        action = request.form.get("action")
        username = request.form.get("username")
        password = request.form.get("password")

        with sqlite3.connect("users.db") as conn:
            cursor = conn.cursor()

            if action == "login":
                cursor.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password))
                user = cursor.fetchone()
                if user:
                    flash("Login successful!", "success")
                    return redirect(url_for("home"))
                else:
                    flash("Invalid username or password.", "error")
            elif action == "signup":
                try:
                    cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
                    conn.commit()
                    flash("Signup successful! Please log in.", "success")
                except sqlite3.IntegrityError:
                    flash("Username already exists.", "error")
    return render_template("login_signup.html")

# Paths to Excel files
attendance_file = "attendance.xlsx"
student_list_file = "Student_List.xlsx"
@app.route('/start-recognition', methods=['POST'])
def start_recognition():
    # Call the function that runs face recognition and marks attendance
    attendance_module.run_face_recognition()
    return redirect("/dashboard")  # You can return a response as needed


@app.route('/add-face', methods=['POST'])
def add_face():
    name = request.form.get("name")
    attendance_module.add_new_face(name)
    return jsonify({"status": f"New face data for {name} added"}), 200

@app.route("/dashboard")
def home():
    # Load the attendance and student list data
    attendance_df = pd.read_excel(attendance_file)
    student_list_df = pd.read_excel(student_list_file)

    # Process the attendance data for daily tracking
    attendance_df['Date'] = pd.to_datetime(attendance_df['Date']).dt.date
    unique_attendance_df = attendance_df.drop_duplicates(subset=['Name', 'Date'])
    attendance_dates = unique_attendance_df['Date'].unique()
    print(attendance_df)
    # Prepare daily attendance summary
    daily_attendance = {}
    for date in attendance_dates:
        present_students = unique_attendance_df[unique_attendance_df['Date'] == date]['Name'].unique()
        total_students = student_list_df['Name'].tolist()
        
        # Create an initial summary structure
        summary = {
            'present': len(present_students),
            'absent': len(total_students) - len(present_students)
        }

        # Initialize details list
        details = []

        for name in total_students:
            student_record = {
                'name': name,
                'status': 'Absent'  # Default status
            }
            if name in present_students:
                student_record['status'] = 'Present'  # Change to Present if found in present_students
            
            details.append(student_record)

        daily_attendance[date] = {
            'summary': summary,
            'details': details  # Add the list of student details
        }
       
    # Set a default date to display, e.g., the latest date in daily_attendance
    latest_date = max(daily_attendance.keys())
    return render_template("attendance.html", daily_attendance=daily_attendance, date=latest_date)

if __name__ == "__main__":
    app.run(debug=True)