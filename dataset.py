# Generate a 500-row synthetic dataset and save as CSV

import pandas as pd
import random

rows = []
for i in range(1, 501):
    cgpa = round(random.uniform(5.0, 9.5), 1)
    tenth = random.randint(55, 95)
    twelfth = random.randint(55, 95)
    
    python = random.randint(0,1)
    java = random.randint(0,1)
    js = random.randint(0,1)
    sql = random.randint(0,1)
    
    dsa = random.randint(0,2)
    web = random.randint(0,1)
    da = random.randint(0,1)
    ml = random.randint(0,1)
    dl = random.randint(0,1)
    
    projects = random.randint(0,7)
    internships = random.randint(0,2)
    certs = random.randint(0,5)
    hack = random.randint(0,1)
    
    aptitude = random.randint(40, 95)
    comm = random.randint(40, 95)
    teamwork = random.randint(4, 10)
    
    # Placement logic
    score = cgpa + aptitude/20 + projects + internships*2
    
    if score > 15:
        placement = 1
        prob = random.randint(75, 98)
        
        if ml and dl:
            role = 5
            salary = random.randint(15,30)
        elif ml:
            role = 4
            salary = random.randint(10,22)
        elif da and sql:
            role = 2
            salary = random.randint(5,10)
        elif web and js:
            role = 1
            salary = random.randint(4,8)
        else:
            role = 3
            salary = random.randint(8,18)
    else:
        placement = 0
        prob = random.randint(10, 50)
        role = 0
        salary = 0
    
    rows.append([
        i, random.randint(21,24), random.choice(['M','F']), cgpa, tenth, twelfth,
        random.choice(['BCA','BTech','MCA']), random.choice(['CS','IT','AI','DS']),
        python, java, js, sql, dsa, web, da, ml, dl,
        projects, internships, certs, hack,
        aptitude, comm, teamwork,
        placement, prob, role, salary
    ])

columns = [
    "student_id","age","gender","cgpa","tenth_percentage","twelfth_percentage",
    "degree","branch","python","java","javascript","sql","dsa_level","web_dev",
    "data_analysis","machine_learning","deep_learning","projects_count",
    "internships","certifications_count","hackathons","aptitude_score",
    "communication_score","teamwork","placement_status",
    "placement_probability","job_role","salary_lpa"
]

df = pd.DataFrame(rows, columns=columns)

file_path = "C:\\Users\\Dell\\Desktop\\Industrial Project\\career_dataset_500.csv"
df.to_csv(file_path, index=False)

file_path