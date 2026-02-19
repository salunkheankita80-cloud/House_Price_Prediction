from flask import Flask, render_template, request
import pickle

app = Flask(__name__)
with open("lr_model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'GET':
        return render_template('house price.html')
    elif request.method == 'POST':
        area = int(request.form['area'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])
        age = int(request.form['age'])
        distance = int(request.form['distance'])
        y_pred=model.predict([[area,bedrooms,bathrooms,age,distance]])
        y_pred=round(y_pred[0],2)
        return render_template('house price result prediction.html',lakhs=y_pred)

if __name__ == '__main__':
    app.run(debug=True)
