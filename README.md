# Intern Performance Prediction using Machine Learning

## 📌 Project Overview
This project predicts **intern performance** using Python and Machine Learning.  
The goal is to help organizations understand the factors that contribute to an intern's success.  

- Conducted **Exploratory Data Analysis (EDA)**  
- Built **Logistic Regression** and **Random Forest** models  
- Visualized **feature importance** to identify key factors  
- Extracted actionable insights for improving intern programs  

---

## 🗂 Dataset
The dataset contains **100 interns** with realistic and slightly randomized data to simulate real-world scenarios.  

**Columns:**

| Column                | Description |
|-----------------------|------------|
| Intern_ID             | Unique identifier for each intern |
| Attendance_Rate       | Attendance percentage (50–100%) |
| Tasks_Assigned        | Number of tasks assigned |
| Tasks_Completed       | Number of tasks completed |
| Avg_Task_Score        | Average task score (50–100) |
| Feedback_Score        | Supervisor feedback (1–10) |
| Participation_Score   | Participation in team activities (1–10) |
| Late_Submissions      | Number of late task submissions (0–6) |
| Performance_Status    | Target variable: 1 = Successful, 0 = Not Successful |

**Note:** Randomized elements and exceptions make the model **realistic**, meaning it does not just memorize patterns — it learns real-world variations in intern performance.

---

## 📊 Exploratory Data Analysis (EDA)
Key insights from the dataset:  

- **Attendance_Rate** and **Tasks_Completed** are strongly correlated with performance  
- Interns with high **Feedback_Score** and low **Late_Submissions** tend to perform better  
- Visualizations saved in `visuals/` folder, including feature importance and confusion matrices  

---

## 🖥 Modeling
### Models Used:
1. **Logistic Regression** – Baseline model  
2. **Random Forest Classifier** – Handles non-linear relationships and gives feature importance  

### Evaluation Metrics:
- Accuracy: ~1.0 on this small, realistic dataset  
- Confusion Matrix, Precision, Recall, F1-score included  

**Why the model is realistic:**  
- Dataset includes **randomness and exceptions**, simulating real-life intern performance  
- Even though accuracy is high, the model learns meaningful patterns instead of memorizing perfect data  
- This makes insights from feature importance actionable and trustworthy  

---

## 🔑 Feature Importance
Random Forest feature importance reveals which factors impact intern performance most:

- **Most important:** `Tasks_Completed`, `Attendance_Rate`  
- **Medium importance:** `Avg_Task_Score`, `Late_Submissions`  
- **Least important:** `Participation_Score`, `Feedback_Score`  


---

## 💡 Business Insights
- Encourage interns to **complete tasks on time** and maintain **high attendance**  
- Monitor interns with repeated **late submissions** for additional support  
- Feedback and participation improve performance but are secondary to task completion  

---

## 📌 Technologies Used
- Python (Pandas, NumPy, Matplotlib, Seaborn)  
- Scikit-learn (Logistic Regression, Random Forest)  

---

**Author:** Aimen Safdar  
**Date:** February 2026


