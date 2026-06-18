from flask import Flask, request
from ultralytics import YOLO
from flask_sqlalchemy import SQLAlchemy
import os
from datetime import datetime


app = Flask(__name__)


# database
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///history.db"

db = SQLAlchemy(app)



class History(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    item = db.Column(db.String(100))

    time = db.Column(db.String(100))



with app.app_context():
    db.create_all()



# AI model
model = YOLO("best.pt", task="detect")



UPLOAD = "uploads"

if not os.path.exists(UPLOAD):
    os.mkdir(UPLOAD)



@app.route("/", methods=["GET","POST"])
def home():

    result = ""


    if request.method == "POST":


        file = request.files["image"]


        path = os.path.join(
            UPLOAD,
            file.filename
        )


        file.save(path)



        predictions = model(
            path,
            conf=0.25
        )[0]



        detected = []


        for box in predictions.boxes:

            cls = int(box.cls[0])

            name = model.names[cls]

            detected.append(name)



        if detected:

            result = ", ".join(detected)



            for x in detected:

                save = History(
                    item=x,
                    time=str(datetime.now())
                )

                db.session.add(save)


            db.session.commit()


        else:

            result="Nothing detected"



    return f"""

<html>

<head>

<title>AI Detector</title>


<style>

body{{
background:#111;
color:white;
text-align:center;
font-family:Arial;
}}

.box{{
background:#222;
padding:30px;
margin:40px auto;
width:60%;
border-radius:20px;
}}

</style>


</head>


<body>


<div class="box">


<h1>🤖 AI Detector</h1>


<form method="POST" enctype="multipart/form-data">

<input type="file" name="image">

<br><br>

<button>
Detect
</button>


</form>


<h2>
{result}
</h2>


<a href="/history">
History
</a>


</div>


</body>

</html>

"""



@app.route("/history")
def history():


    data = History.query.all()


    page = "<h1>Detection History</h1>"


    for x in data:

        page += f"""

        <p>
        {x.item}
        |
        {x.time}
        </p>

        """


    return page



if __name__=="__main__":

    app.run(host="0.0.0.0", port=5000)