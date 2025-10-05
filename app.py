import gradio as gr
import joblib

# Load saved model
model = joblib.load("model.pkl")

# Prediction function
def predict(sepal_length, sepal_width, petal_length, petal_width):
    data = [[sepal_length, sepal_width, petal_length, petal_width]]
    return int(model.predict(data)[0])

# Gradio Interface
iface = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Sepal Length"),
        gr.Number(label="Sepal Width"),
        gr.Number(label="Petal Length"),
        gr.Number(label="Petal Width"),
    ],
    outputs="label",
    title="Iris Classifier"
)

iface.launch()
